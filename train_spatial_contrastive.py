"""
train_spatial_contrastive.py
=============================
Training script for SpatialContrastive – mirrors pretrain.py structure.

Usage (single GPU):
    python train_spatial_contrastive.py \
        --config configs/spatial_contrastive.yaml \
        --output_dir output/SpatialContrastive

Usage (multi-GPU with torchrun):
    python -m torch.distributed.run --nproc_per_node=4 \
        train_spatial_contrastive.py \
        --config configs/spatial_contrastive.yaml \
        --output_dir output/SpatialContrastive
"""

import argparse
import datetime
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import ruamel_yaml as yaml
import torch
import torch.backends.cudnn as cudnn
import torch.distributed as dist
import torch.nn as nn
from torch.utils.data import DataLoader

import utils
from utils import warmup_lr_schedule, step_lr_schedule
from models.spatial_contrastive import spatial_contrastive
from data.spatial_detection_dataset import (
    SpatialDetectionDataset,
    spatial_collate_fn,
    spatial_hard_negative_collate_fn,
)


# ─────────────────────────────────────────────────────────────────────────────
#  Training loop  (one epoch)
# ─────────────────────────────────────────────────────────────────────────────

def train(model, data_loader, optimizer, epoch, device, config):
    model.train()

    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter(
        'lr',       utils.SmoothedValue(window_size=50, fmt='{value:.6f}')
    )
    metric_logger.add_meter(
        'loss_ita', utils.SmoothedValue(window_size=50, fmt='{value:.4f}')
    )

    header     = f'Train Epoch: [{epoch}]'
    print_freq = 50

    use_hard_neg = config.get('use_hard_negatives', False)

    for i, batch in enumerate(
        metric_logger.log_every(data_loader, print_freq, header)
    ):
        # Unpack — hard-negative batches carry an extra group_ids tensor
        if use_hard_neg:
            numerical_feats, det_texts, det_mask, captions, group_ids = batch
        else:
            numerical_feats, det_texts, det_mask, captions = batch

        # Learning-rate warmup on epoch 0
        if epoch == 0:
            warmup_lr_schedule(
                optimizer, i,
                config['warmup_steps'], config['warmup_lr'], config['init_lr']
            )

        optimizer.zero_grad()

        numerical_feats = numerical_feats.to(device, non_blocking=True)
        det_mask        = det_mask.to(device,        non_blocking=True)
        # det_texts and captions remain as lists (tokenised inside the model)

        # Ramp alpha up over the first 2 epochs (same schedule as BLIP)
        alpha = config['alpha'] * min(
            1.0, (epoch * len(data_loader) + i) / (2 * len(data_loader))
        )

        loss_ita = model(
            numerical_feats, det_texts, det_mask, captions, alpha=alpha
        )

        loss_ita.backward()
        optimizer.step()

        metric_logger.update(loss_ita=loss_ita.item())
        metric_logger.update(lr=optimizer.param_groups[0]['lr'])

    metric_logger.synchronize_between_processes()
    print('Averaged stats:', metric_logger.global_avg())
    return {
        k: f'{meter.global_avg:.4f}'
        for k, meter in metric_logger.meters.items()
    }


# ─────────────────────────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────────────────────────

def main(args, config):
    utils.init_distributed_mode(args)
    device = torch.device(args.device)

    # Reproducibility
    seed = args.seed + utils.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    cudnn.benchmark = True

    # ── Dataset ────────────────────────────────────────────────────────────
    print('Creating dataset')
    use_hard_neg    = config.get('use_hard_negatives', False)
    n_hard_neg      = config.get('n_hard_negatives', 4)
    dataset = SpatialDetectionDataset(
        ann_files          = config['train_file'],
        max_detections     = config.get('max_detections', 20),
        max_caption_len    = config.get('max_caption_len', 40),
        use_hard_negatives = use_hard_neg,
        n_hard_negatives   = n_hard_neg,
    )
    print(f'Number of training samples: {len(dataset)}')
    if use_hard_neg:
        # Each group yields (1 + n_hard_neg) samples in the flattened batch,
        # so the effective batch size seen by the model is batch_size*(1+n_hard_neg).
        effective_bs = config['batch_size'] * (1 + n_hard_neg)
        print(f'Hard-negative mode: {n_hard_neg} negatives per anchor, '
              f'effective batch size = {effective_bs}')

    num_tasks   = utils.get_world_size()
    global_rank = utils.get_rank()

    if args.distributed:
        sampler = torch.utils.data.DistributedSampler(
            dataset, num_replicas=num_tasks, rank=global_rank, shuffle=True
        )
    else:
        sampler = torch.utils.data.RandomSampler(dataset)

    collate_fn = (
        spatial_hard_negative_collate_fn if use_hard_neg else spatial_collate_fn
    )
    data_loader = DataLoader(
        dataset,
        batch_size  = config['batch_size'],
        sampler     = sampler,
        num_workers = config.get('num_workers', 4),
        pin_memory  = True,
        drop_last   = True,
        collate_fn  = collate_fn,
    )

    # ── Model ──────────────────────────────────────────────────────────────
    print('Creating model')
    freeze_text       = config.get('freeze_text_encoder',     False)
    freeze_scene_emb  = config.get('freeze_scene_bert_embed', False)
    model = spatial_contrastive(
        med_config              = config.get('med_config',   'configs/bert_config.json'),
        embed_dim               = config.get('embed_dim',    256),
        queue_size              = config.get('queue_size',   57600),
        momentum                = config.get('momentum',     0.995),
        scene_layers            = config.get('scene_layers', 4),
        scene_heads             = config.get('scene_heads',  8),
        freeze_text_encoder     = freeze_text,
        freeze_scene_bert_embed = freeze_scene_emb,
    )
    model = model.to(device)

    if freeze_text:
        print('Prompt encoder  (text_encoder)          : FROZEN')
    if freeze_scene_emb:
        print('Class/colour embed (scene bert_embed)   : FROZEN')

    optimizer = torch.optim.AdamW(
        params       = filter(lambda p: p.requires_grad, model.parameters()),
        lr           = config['init_lr'],
        weight_decay = config.get('weight_decay', 0.05),
    )

    start_epoch = 0
    if args.checkpoint:
        ckpt        = torch.load(args.checkpoint, map_location='cpu')
        model.load_state_dict(ckpt['model'])
        optimizer.load_state_dict(ckpt['optimizer'])
        start_epoch = ckpt['epoch'] + 1
        print(f'Resumed from checkpoint: {args.checkpoint}')

    model_without_ddp = model
    if args.distributed:
        model = nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu])
        model_without_ddp = model.module

    # ── Training loop ──────────────────────────────────────────────────────
    print('Start training')
    start_time = time.time()

    for epoch in range(start_epoch, config['max_epoch']):

        if args.distributed:
            data_loader.sampler.set_epoch(epoch)

        # Cosine / step LR decay (step_lr_schedule after warmup epoch)
        step_lr_schedule(
            optimizer, epoch,
            config['init_lr'], config['min_lr'], config['lr_decay_rate']
        )

        train_stats = train(model, data_loader, optimizer, epoch, device, config)

        if utils.is_main_process():
            log_stats = {
                **{f'train_{k}': v for k, v in train_stats.items()},
                'epoch': epoch,
            }
            save_obj = {
                'model':     model_without_ddp.state_dict(),
                'optimizer': optimizer.state_dict(),
                'config':    config,
                'epoch':     epoch,
            }
            torch.save(
                save_obj,
                os.path.join(args.output_dir, f'checkpoint_{epoch:02d}.pth')
            )
            with open(os.path.join(args.output_dir, 'log.txt'), 'a') as f:
                f.write(json.dumps(log_stats) + '\n')

        if args.distributed:
            dist.barrier()

    total_time = time.time() - start_time
    print(f'Training time {datetime.timedelta(seconds=int(total_time))}')


# ─────────────────────────────────────────────────────────────────────────────
#  CLI
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Spatial Contrastive Learning – detection scene vs. caption'
    )
    parser.add_argument('--config',     default='./configs/spatial_contrastive.yaml')
    parser.add_argument('--output_dir', default='output/SpatialContrastive')
    parser.add_argument('--checkpoint', default='',
                        help='Resume from this checkpoint path')
    parser.add_argument('--device',     default='cuda')
    parser.add_argument('--seed',       default=42, type=int)
    parser.add_argument('--world_size', default=1, type=int)
    parser.add_argument('--dist_url',   default='env://')
    parser.add_argument('--distributed', default=True, type=bool)
    args = parser.parse_args()

    config = yaml.load(open(args.config, 'r'), Loader=yaml.Loader)
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    yaml.dump(config, open(os.path.join(args.output_dir, 'config.yaml'), 'w'))

    main(args, config)
