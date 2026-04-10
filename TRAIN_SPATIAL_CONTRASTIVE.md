# `train_spatial_contrastive.py` — Deep Dive

Line-by-line explanation, Mermaid flowchart, and side-by-side comparison with BLIP's `pretrain.py`.

---

## Table of Contents

1. [File Overview](#1-file-overview)
2. [Imports](#2-imports-lines-1-41)
3. [train() — One Epoch](#3-train--one-epoch-lines-48-106)
4. [main() — Setup and Training Loop](#4-main--setup-and-training-loop-lines-113-245)
5. [Training Flowchart](#5-training-flowchart)
6. [Comparison with pretrain.py](#6-comparison-with-pretrainpy)
7. [Why Only One Loss?](#7-why-only-one-loss)

---

## 1. File Overview

`train_spatial_contrastive.py` is the training entry point for the `SpatialContrastive` model.
It mirrors the structure of BLIP's `pretrain.py` but is tailored for detection-based spatial learning:

- **Input**: structured detection JSON (bounding boxes + class labels + colours + spatial captions)
- **Model**: `SceneEncoder` (Transformer over detections) + BERT text encoder + ITC loss with momentum queue
- **Output**: per-epoch checkpoints + training log

---

## 2. Imports (lines 1–41)

```python
import argparse, datetime, json, os, random, time
from pathlib import Path
import numpy as np
import ruamel_yaml as yaml
```

Standard library utilities. `ruamel_yaml` is used (instead of plain PyYAML) to preserve comments
when the config is copied into the output directory.

```python
import torch, torch.backends.cudnn as cudnn
import torch.distributed as dist, torch.nn as nn
from torch.utils.data import DataLoader
```

Core PyTorch imports. `cudnn.benchmark = True` enables auto-tuning of convolution kernels
for the current input shape, which speeds up training after a short warm-up.

```python
import utils
from utils import warmup_lr_schedule, step_lr_schedule
```

BLIP's `utils` module provides:
- `MetricLogger` / `SmoothedValue` — windowed metric averaging across batches
- `init_distributed_mode`, `get_rank`, `get_world_size`, `is_main_process` — distributed helpers
- `warmup_lr_schedule` — linear LR ramp during epoch 0
- `step_lr_schedule` — cosine/step LR decay applied at each epoch start

```python
from models.spatial_contrastive import spatial_contrastive
```

Our model class. Contains:
- `SceneEncoder`: Transformer over per-detection feature vectors (numerical + text)
- `text_encoder` / `text_encoder_m`: BERT encoders (online + momentum) for spatial captions
- Projection heads (`vision_proj`, `text_proj`) → shared 256-dim embedding space
- FIFO momentum queue (default 57,600 entries) for in-batch + queue negatives
- ITC loss with soft-target blending via `alpha`

```python
from data.spatial_detection_dataset import (
    SpatialDetectionDataset,
    spatial_collate_fn,
    spatial_hard_negative_collate_fn,
)
```

Both collate functions are imported so the dataloader can switch between standard mode
(plain batches) and hard-negative mode (anchor + N spatial negatives per group) based on config.

---

## 3. `train()` — One Epoch (lines 48–106)

### 3.1 Setup

```python
def train(model, data_loader, optimizer, epoch, device, config):
    model.train()
```

Puts the model in training mode — enables dropout, activates BatchNorm running-stat updates,
and ensures gradients are computed.

```python
    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr',       SmoothedValue(window_size=50, fmt='{value:.6f}'))
    metric_logger.add_meter('loss_ita', SmoothedValue(window_size=50, fmt='{value:.4f}'))
```

We track two meters: learning rate and ITC loss.
Each `SmoothedValue` maintains a sliding window of the last 50 values for smooth console output.
BLIP's `pretrain.py` tracks four meters (`lr`, `loss_ita`, `loss_itm`, `loss_lm`).

### 3.2 Hard-negative mode detection

```python
    use_hard_neg = config.get('use_hard_negatives', False)
```

Read from config so the same `train()` function handles both modes without branching at the
function signature level.

### 3.3 Batch loop

```python
    for i, batch in enumerate(metric_logger.log_every(data_loader, print_freq, header)):
        if use_hard_neg:
            numerical_feats, det_texts, det_mask, captions, group_ids = batch
        else:
            numerical_feats, det_texts, det_mask, captions = batch
```

`spatial_hard_negative_collate_fn` returns 5 values; the standard collate returns 4.
`group_ids` is a long tensor where `group_ids[i] == group_ids[j]` iff samples `i` and `j`
share the same anchor image. It is available here for future triplet/group-aware losses —
the ITC loss currently treats all samples in the flattened batch as independent negatives,
which already makes hard negatives visible to the loss via in-batch contrasting.

### 3.4 LR warmup

```python
        if epoch == 0:
            warmup_lr_schedule(optimizer, i,
                               config['warmup_steps'], config['warmup_lr'], config['init_lr'])
```

Linear warmup runs only during epoch 0, one call per batch step. After epoch 0 the
`step_lr_schedule` (cosine decay) takes over and is applied once per epoch in `main()`.

### 3.5 Move tensors to device

```python
        optimizer.zero_grad()
        numerical_feats = numerical_feats.to(device, non_blocking=True)
        det_mask        = det_mask.to(device,        non_blocking=True)
```

`non_blocking=True` overlaps the H→D transfer with other compute.
`det_texts` and `captions` are Python lists of strings — the BERT tokenizer runs on-device
inside the model's `forward()`, so they are not tensors at this stage.

### 3.6 Alpha ramp

```python
        alpha = config['alpha'] * min(
            1.0, (epoch * len(data_loader) + i) / (2 * len(data_loader))
        )
```

`alpha` blends soft momentum-queue targets with hard one-hot targets in the ITC loss:

```
sim_target = alpha * P_momentum + (1 - alpha) * one_hot
```

- At step 0: `alpha = 0` → pure one-hot (standard cross-entropy)
- After 2 epochs: `alpha = config['alpha']` (0.4) → 40% soft targets from the momentum encoder

This ramp prevents early training instability when the momentum encoder has not yet
learned a meaningful representation to provide soft labels.

### 3.7 Forward + backward

```python
        loss_ita = model(numerical_feats, det_texts, det_mask, captions, alpha=alpha)
        loss_ita.backward()
        optimizer.step()
```

Single loss, single backward pass. No ITM head, no language model objective.
See [Section 7](#7-why-only-one-loss) for the reasoning.

### 3.8 Logging and return

```python
        metric_logger.update(loss_ita=loss_ita.item())
        metric_logger.update(lr=optimizer.param_groups[0]['lr'])

    metric_logger.synchronize_between_processes()
    return {k: f'{meter.global_avg:.4f}' for k, meter in metric_logger.meters.items()}
```

In multi-GPU training, `synchronize_between_processes()` all-reduces the running sums and counts
across ranks before computing the global average. The returned dict is used by `main()` to
build the JSON log entry.

---

## 4. `main()` — Setup and Training Loop (lines 113–245)

### 4.1 Distributed init and reproducibility

```python
    utils.init_distributed_mode(args)
    device = torch.device(args.device)

    seed = args.seed + utils.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    cudnn.benchmark = True
```

Each rank gets a different seed (`args.seed + rank`) so GPUs draw different random batches.
`cudnn.benchmark = True` auto-selects the fastest convolution algorithm for the current
hardware and input shapes.

### 4.2 Dataset

```python
    dataset = SpatialDetectionDataset(
        ann_files          = config['train_file'],
        max_detections     = config.get('max_detections', 20),
        max_caption_len    = config.get('max_caption_len', 40),
        use_hard_negatives = use_hard_neg,
        n_hard_negatives   = n_hard_neg,
    )
```

`ann_files` is a list of JSON paths (from YAML). The dataset:
- Loads all records that have both `"prompt"` and `"detections"` fields
- In hard-negative mode: groups `"123456.jpg"` (anchor) with `"123456/0.jpg"` … `"123456/3.jpg"` (negatives)
- Drops anchors with fewer than `n_hard_negatives` associated negatives (warns on stderr)

### 4.3 Sampler + DataLoader

```python
    sampler = DistributedSampler(dataset, ...) if args.distributed else RandomSampler(dataset)

    collate_fn = spatial_hard_negative_collate_fn if use_hard_neg else spatial_collate_fn

    data_loader = DataLoader(
        dataset,
        batch_size  = config['batch_size'],
        sampler     = sampler,
        num_workers = config.get('num_workers', 4),
        pin_memory  = True,
        drop_last   = True,
        collate_fn  = collate_fn,
    )
```

`drop_last=True` is required: the momentum queue is written in slices of `batch_size * world_size`.
An incomplete final batch would write a partial slice, corrupting the queue pointer.

`pin_memory=True` enables faster H→D transfers via pinned (page-locked) CPU memory.

### 4.4 Model creation

```python
    freeze_text      = config.get('freeze_text_encoder',     False)
    freeze_scene_emb = config.get('freeze_scene_bert_embed', False)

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
```

All hyperparameters fall back to sensible defaults if absent from the YAML config.

**Freeze controls summary:**

| Flag | What is frozen | Still trainable |
|---|---|---|
| `freeze_text_encoder=True` | Full BERT that encodes spatial captions | SceneEncoder + proj heads |
| `freeze_scene_bert_embed=True` | BertEmbeddings inside SceneEncoder (class/colour lookups) | Transformer layers + numerical MLP + proj heads |
| Both `True` | Both text-encoding sites | Only MLP + Transformer + proj heads |
| Both `False` (default) | Nothing | Everything |

### 4.5 Optimizer

```python
    optimizer = torch.optim.AdamW(
        params       = filter(lambda p: p.requires_grad, model.parameters()),
        lr           = config['init_lr'],
        weight_decay = config.get('weight_decay', 0.05),
    )
```

`filter(requires_grad)` ensures frozen parameters are excluded from optimizer state entirely —
saves memory and prevents gradient accumulation on frozen layers.
BLIP's `pretrain.py` passes `model.parameters()` directly (no freeze controls exist there).

### 4.6 Checkpoint resume

```python
    if args.checkpoint:
        ckpt        = torch.load(args.checkpoint, map_location='cpu')
        model.load_state_dict(ckpt['model'])
        optimizer.load_state_dict(ckpt['optimizer'])
        start_epoch = ckpt['epoch'] + 1
        print(f'Resumed from checkpoint: {args.checkpoint}')
```

`map_location='cpu'` loads the checkpoint to CPU first, avoiding OOM when the GPU already
holds the freshly-initialised model. Optimizer state is restored so momentum buffers
(Adam's `exp_avg`, `exp_avg_sq`) continue from where training stopped.

### 4.7 DDP wrap

```python
    model_without_ddp = model
    if args.distributed:
        model = nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu])
        model_without_ddp = model.module
```

DDP wraps the model AFTER the optimizer is built. The optimizer holds direct references to
the parameter tensors; DDP does not change those tensors, so the references remain valid.
`model_without_ddp` is the unwrapped module used for checkpoint saving (DDP's `.module`
is the original model).

### 4.8 Epoch loop

```python
    for epoch in range(start_epoch, config['max_epoch']):

        if args.distributed:
            data_loader.sampler.set_epoch(epoch)
```

`set_epoch(epoch)` re-seeds the `DistributedSampler` so the shuffle differs each epoch.
Without this, all epochs would see the same ordering.

```python
        step_lr_schedule(optimizer, epoch,
                         config['init_lr'], config['min_lr'], config['lr_decay_rate'])

        train_stats = train(model, data_loader, optimizer, epoch, device, config)
```

`step_lr_schedule` applies cosine/step decay before each epoch. The effective LR is:

```
lr = min_lr + (init_lr - min_lr) * lr_decay_rate ^ epoch
```

### 4.9 Checkpoint saving and logging

```python
        if utils.is_main_process():
            log_stats = {**{f'train_{k}': v for k, v in train_stats.items()}, 'epoch': epoch}
            save_obj  = {
                'model':     model_without_ddp.state_dict(),
                'optimizer': optimizer.state_dict(),
                'config':    config,
                'epoch':     epoch,
            }
            torch.save(save_obj, os.path.join(args.output_dir, f'checkpoint_{epoch:02d}.pth'))
            with open(os.path.join(args.output_dir, 'log.txt'), 'a') as f:
                f.write(json.dumps(log_stats) + '\n')

        if args.distributed:
            dist.barrier()
```

Only rank 0 writes files (avoids duplicate writes). `dist.barrier()` ensures all ranks wait
for rank 0 to finish saving before starting the next epoch. This prevents a fast rank from
overwriting a checkpoint that rank 0 is still writing.

### 4.10 CLI entry point (lines 252–271)

```python
    parser.add_argument('--config',     default='./configs/spatial_contrastive.yaml')
    parser.add_argument('--output_dir', default='output/SpatialContrastive')
    parser.add_argument('--checkpoint', default='')
    parser.add_argument('--device',     default='cuda')
    parser.add_argument('--seed',       default=42, type=int)
    parser.add_argument('--world_size', default=1, type=int)
    parser.add_argument('--dist_url',   default='env://')
    parser.add_argument('--distributed', default=True, type=bool)
```

`dist_url='env://'` uses environment variables (`MASTER_ADDR`, `MASTER_PORT`, `RANK`,
`WORLD_SIZE`) set by `torchrun` / `torch.distributed.run` for the rendezvous backend.

```python
    config = yaml.load(open(args.config, 'r'), Loader=yaml.Loader)
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    yaml.dump(config, open(os.path.join(args.output_dir, 'config.yaml'), 'w'))
```

The config is dumped into the output directory alongside the checkpoints so every
experiment is fully reproducible from its output folder alone.

---

## 5. Training Flowchart

```mermaid
flowchart TD
    A([CLI args + YAML config]) --> B[init_distributed_mode\nset seeds per rank · cudnn.benchmark]
    B --> C[SpatialDetectionDataset\nann_files · max_det · hard_negatives]
    C --> D{use_hard_negatives?}
    D -- yes --> E[spatial_hard_negative_collate_fn\nflatten anchor+N negatives → group_ids]
    D -- no  --> F[spatial_collate_fn\nstandard 4-tuple batches]
    E & F --> G[DataLoader\ndrop_last=True · pin_memory=True]

    G --> H[spatial_contrastive model\nSceneEncoder · BERT TextEncoder\nProjection heads · Momentum Queue]
    H --> I{freeze controls?}
    I -- freeze_text_encoder --> J[freeze BERT caption encoder]
    I -- freeze_scene_bert_embed --> K[freeze BertEmbeddings in SceneEncoder]
    I -- none --> L[all params trainable]
    J & K & L --> M[AdamW optimizer\nfilter requires_grad params]

    M --> N{checkpoint?}
    N -- yes --> O[load_state_dict\nrestore optimizer state\nresume epoch]
    N -- no  --> P[start_epoch = 0]
    O & P --> Q[DDP wrap if distributed]

    Q --> R[[Epoch loop: start_epoch → max_epoch]]

    R --> S{args.distributed?}
    S -- yes --> T[sampler.set_epoch\nre-seed shuffle]
    S -- no  --> U
    T --> U[step_lr_schedule\ncosine decay at epoch start]
    U --> V[[Batch loop]]

    V --> W{epoch == 0?}
    W -- yes --> X[warmup_lr_schedule\nlinear ramp per step]
    W -- no  --> Y

    X --> Y[move tensors to device\nnumerical_feats · det_mask]
    Y --> Z[compute alpha\nramp 0 → 0.4 over 2 epochs]
    Z --> AA[model.forward\nnumerical_feats · det_texts · det_mask · captions · alpha]

    subgraph model_forward [Model forward pass]
        AA --> AB[SceneEncoder\ntokenise class+colour strings\nnumerical MLP\nTransformer]
        AB --> AC[vision_proj → scene_feat 256-dim]
        AA --> AD[BERT text_encoder\ntokenise spatial caption]
        AD --> AE[text_proj → text_feat 256-dim]
        AC & AE --> AF[ITC Loss\nonline sim matrix\nmomentum queue negatives\nsoft targets via alpha]
        AF --> AG[loss_ita scalar]
    end

    AG --> AH[loss_ita.backward\noptimizer.step]
    AH --> AI[update momentum encoders\nEMA: θ_m ← momentum·θ_m + 1-momentum·θ]
    AI --> AJ[log lr · loss_ita]
    AJ --> V

    V -- epoch done --> AK[synchronize_between_processes\nall-reduce metrics]
    AK --> AL{is_main_process?}
    AL -- yes --> AM[save checkpoint_XX.pth\nappend log.txt]
    AL -- no  --> AN
    AM --> AN{args.distributed?}
    AN -- yes --> AO[dist.barrier\nall ranks sync]
    AN -- no  --> AP
    AO & AP --> R

    R -- all epochs done --> AQ([print total time · exit])
```

---

## 6. Comparison with `pretrain.py`

| Aspect | `pretrain.py` (BLIP) | `train_spatial_contrastive.py` (ours) |
|---|---|---|
| **Input to model** | `(image, caption)` — raw pixel tensor + string | `(numerical_feats, det_texts, det_mask, captions, alpha)` — structured detection data |
| **Losses** | `loss_ita + loss_itm + loss_lm` (3 objectives) | `loss_ita` only (1 objective) |
| **What ITC aligns** | Image pixel embedding ↔ caption text | Scene detection embedding ↔ spatial-relationship caption |
| **ITM head** | Yes — binary image-text match classifier | Not applicable (no pixel encoder) |
| **Language model** | Yes — generates captions from image features | Not applicable |
| **Hard negatives** | None | Optional — anchor + N spatial negatives grouped, `group_ids` returned |
| **Freeze controls** | None | `freeze_text_encoder` + `freeze_scene_bert_embed` |
| **Optimizer params** | `model.parameters()` (all params) | `filter(requires_grad, model.parameters())` |
| **Sampler creation** | `create_sampler()` factory from `data/` | Manual `DistributedSampler` vs `RandomSampler` |
| **LAION shard reload** | `data_loader.dataset.reload_laion(epoch)` each epoch | Not present |
| **`set_epoch`** | Always called (assumes distributed always true) | Conditional on `args.distributed` |
| **`dist.barrier()`** | Unconditional at end of each epoch | Wrapped in `if args.distributed:` |
| **Metrics tracked** | `lr`, `loss_ita`, `loss_itm`, `loss_lm` | `lr`, `loss_ita` |
| **Checkpoint structure** | `{model, optimizer, config, epoch}` | `{model, optimizer, config, epoch}` — identical |
| **`drop_last`** | Not set (default `False`) | `True` — required for clean queue writes |
| **Collate function** | `None` (PyTorch default) | `spatial_collate_fn` or `spatial_hard_negative_collate_fn` |
| **Alpha ramp formula** | `alpha * min(1, step / (2 × epoch_steps))` | Identical formula |
| **LR schedule** | warmup (ep 0) + step decay (all eps) | Identical |
| **DDP placement** | After optimizer build | After optimizer build — identical |

### Visual comparison

```mermaid
flowchart LR
    subgraph BLIP ["pretrain.py (BLIP)"]
        direction TB
        B1[Raw image tensor\n+ caption string]
        B2[ViT image encoder]
        B3[BERT text encoder]
        B4[ITC Loss]
        B5[ITM Loss]
        B6[LM Loss]
        B7[loss = ITA + ITM + LM]
        B1 --> B2 --> B4 & B5 & B6
        B1 --> B3 --> B4 & B5 & B6
        B4 & B5 & B6 --> B7
    end

    subgraph OURS ["train_spatial_contrastive.py (ours)"]
        direction TB
        O1[Detection boxes\n+ class/colour texts\n+ spatial caption]
        O2[SceneEncoder\nTransformer over detections]
        O3[BERT text encoder]
        O4[ITC Loss only]
        O5[loss = ITA]
        O1 --> O2 --> O4
        O1 --> O3 --> O4
        O4 --> O5
    end
```

---

## 7. Why Only One Loss?

BLIP's three losses serve distinct purposes that require a full pixel-level image encoder:

| Loss | Purpose | Why not applicable here |
|---|---|---|
| **ITC** | Align image and text in a shared embedding space | ✅ We use this — aligns scene detections with spatial captions |
| **ITM** | Binary classifier: does this image match this caption? | Needs pixel-level image features to attend over for fine-grained matching |
| **LM** | Generate the caption autoregressively given image features | Needs a decoder and pixel-level cross-attention |

Our `SceneEncoder` operates on structured detection outputs (bounding boxes, class labels, colours)
rather than raw pixels. There are no pixel features to feed into an ITM classifier or LM decoder.
The ITC loss is sufficient to learn a semantically rich embedding space that captures
spatial relationships between objects.

**In practice**, ITC-only training converges faster, uses less GPU memory, and produces
embeddings that are directly usable for retrieval without any additional task heads.

---

## 8. Usage

### Single GPU

```bash
python train_spatial_contrastive.py \
    --config configs/spatial_contrastive.yaml \
    --output_dir output/SpatialContrastive
```

### Multi-GPU (4 GPUs)

```bash
python -m torch.distributed.run --nproc_per_node=4 \
    train_spatial_contrastive.py \
    --config configs/spatial_contrastive.yaml \
    --output_dir output/SpatialContrastive
```

### Resume from checkpoint

```bash
python train_spatial_contrastive.py \
    --config configs/spatial_contrastive.yaml \
    --output_dir output/SpatialContrastive \
    --checkpoint output/SpatialContrastive/checkpoint_05.pth
```

### Key config knobs

```yaml
# configs/spatial_contrastive.yaml

batch_size:         32
max_epoch:          30
init_lr:            3.0e-4
queue_size:         57600      # reduce if GPU memory is tight

use_hard_negatives: false      # set true to enable anchor+negative grouping
n_hard_negatives:   4

freeze_text_encoder:     false # freeze full BERT caption encoder
freeze_scene_bert_embed: false # freeze BertEmbeddings inside SceneEncoder only
```
