"""
eval_spatial_retrieval.py
=========================
Retrieval evaluation for the SpatialContrastive model.

Given a checkpoint and a JSON annotation file (same format as training),
encodes all scenes and captions, then reports:
  - Scene -> Caption retrieval  : R@1, R@5, R@10
  - Caption -> Scene retrieval  : R@1, R@5, R@10
  - Mean Recall across both directions

JSON format (identical to training):
--------------------------------------
{
  "results": [
    {
      "image_name": "img001.jpg",
      "prompt": "brown cat is to the left of green tree",
      "detections": [
        {
          "class": "cat",
          "confidence": 0.85,
          "box_norm": {"x1": 0.10, "y1": 0.10, "x2": 0.30, "y2": 0.40},
          "dominant_colours": [
            {"colour": "brown", "fraction": 0.62},
            {"colour": "white", "fraction": 0.25}
          ]
        }
      ]
    }
  ]
}

Usage
-----
# Evaluate a checkpoint:
python eval_spatial_retrieval.py \\
    --checkpoint output/checkpoint_29.pth \\
    --ann_file   data/val_detections.json \\
    --config     configs/spatial_contrastive.yaml

# Save per-sample results:
python eval_spatial_retrieval.py \\
    --checkpoint output/checkpoint_29.pth \\
    --ann_file   data/val_detections.json \\
    --output     results/retrieval_results.json

# Quick run on CPU (no checkpoint, random weights):
python eval_spatial_retrieval.py \\
    --ann_file data/val_detections.json \\
    --device   cpu
"""

import argparse
import importlib.machinery as _ilm
import importlib.util as _ilu
import json
import os
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

# ─────────────────────────────────────────────────────────────────────────────
#  Compatibility bootstrap
#  Must run before any BLIP / data package imports.
# ─────────────────────────────────────────────────────────────────────────────

# Ensure repo root is on sys.path
_REPO = os.path.dirname(os.path.abspath(__file__))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

# Transformers 5.x moved helpers that BLIP's med.py imports from modeling_utils.
import transformers.modeling_utils as _tmu  # noqa: E402

if not hasattr(_tmu, "apply_chunking_to_forward"):
    from transformers.pytorch_utils import apply_chunking_to_forward
    _tmu.apply_chunking_to_forward = apply_chunking_to_forward

if not hasattr(_tmu, "find_pruneable_heads_and_indices"):
    def _find_pruneable_heads_and_indices(heads, n_heads, head_size, already_pruned):
        mask  = torch.ones(n_heads, head_size)
        heads = set(heads) - already_pruned
        for head in heads:
            head -= sum(1 for h in already_pruned if h < head)
            mask[head] = 0
        mask  = mask.view(-1).contiguous().eq(1)
        index = torch.arange(len(mask))[mask].long()
        return heads, index
    _tmu.find_pruneable_heads_and_indices = _find_pruneable_heads_and_indices

if not hasattr(_tmu, "prune_linear_layer"):
    def _prune_linear_layer(layer, index, dim=0):
        W = layer.weight.index_select(dim, index).clone().detach()
        b = (layer.bias[index].clone().detach()
             if layer.bias is not None and dim == 0
             else (layer.bias.clone().detach() if layer.bias is not None else None))
        nl = torch.nn.Linear(
            layer.weight.size(1) if dim == 0 else len(index),
            len(index) if dim == 0 else layer.weight.size(0),
            bias=(b is not None),
        ).to(layer.weight.device)
        nl.weight.data.copy_(W.contiguous())
        if b is not None:
            nl.bias.data.copy_(b.contiguous())
        return nl
    _tmu.prune_linear_layer = _prune_linear_layer


def _stub(name: str, parent: str = None):
    """Register a stub module with a proper __spec__ (needed by transformers 5.x)."""
    mod = types.ModuleType(name)
    mod.__spec__ = _ilm.ModuleSpec(name, loader=None)
    mod.__path__ = []
    sys.modules[name] = mod
    if parent and parent in sys.modules:
        setattr(sys.modules[parent], name.split(".")[-1], mod)
    return mod


_STUBS = [
    ("pycocotools",                      None),
    ("pycocotools.coco",                 "pycocotools"),
    ("pycocotools.mask",                 "pycocotools"),
    ("timm",                             None),
    ("timm.models",                      "timm"),
    ("timm.models.hub",                  "timm.models"),
    ("timm.models.helpers",              "timm.models"),
    ("timm.models.vision_transformer",   "timm.models"),
    ("timm.models.layers",               "timm.models"),
    ("timm.models.layers.helpers",       "timm.models.layers"),
    ("timm.data",                        "timm"),
    ("pycocoevalcap",                    None),
    ("pycocoevalcap.eval",               "pycocoevalcap"),
    ("fairscale",                        None),
    ("fairscale.nn",                     "fairscale"),
]
for _pkg, _par in _STUBS:
    if _pkg not in sys.modules:
        _stub(_pkg, _par)

sys.modules["pycocotools.coco"].COCO                   = type("COCO", (), {})
sys.modules["pycocoevalcap.eval"].COCOEvalCap          = type("COCOEvalCap", (), {})
sys.modules["timm.models.hub"].download_cached_file    = lambda *a, **kw: ""
sys.modules["timm.models.helpers"].load_custom_pretrained = lambda *a, **kw: None
sys.modules["timm.models.helpers"].named_apply         = lambda fn, m, *a, **kw: None
sys.modules["timm.models.helpers"].adapt_input_conv    = lambda *a, **kw: None
sys.modules["timm.models.vision_transformer"].default_cfgs = {}
sys.modules["timm.models.vision_transformer"]._cfg     = lambda *a, **kw: {}
sys.modules["timm.models.vision_transformer"].PatchEmbed = type(
    "PatchEmbed", (torch.nn.Module,),
    {"__init__": lambda s, *a, **kw: torch.nn.Module.__init__(s),
     "forward":  lambda s, x: x},
)
_stub("timm.models.registry", "timm.models")
sys.modules["timm.models.registry"].register_model = lambda fn: fn
sys.modules["timm.models.layers"].DropPath         = type(
    "DropPath", (torch.nn.Module,),
    {"__init__": lambda s, *a, **kw: torch.nn.Module.__init__(s),
     "forward":  lambda s, x: x},
)
sys.modules["timm.models.layers"].to_2tuple        = lambda x: (x, x) if not isinstance(x, tuple) else x
sys.modules["timm.models.layers"].trunc_normal_    = torch.nn.init.trunc_normal_
_stub("fairscale.nn.checkpoint",                        "fairscale.nn")
_stub("fairscale.nn.checkpoint.checkpoint_activations", "fairscale.nn.checkpoint")
sys.modules["fairscale.nn.checkpoint.checkpoint_activations"].checkpoint_wrapper = lambda fn, *a, **kw: fn

# Replace data package with a minimal stub so BLIP's data/__init__.py
# (which pulls in pycocotools, timm, etc.) is never executed.
_data_pkg = types.ModuleType("data")
sys.modules["data"] = _data_pkg


def _load_module(name: str, filepath: str):
    spec = _ilu.spec_from_file_location(name, filepath)
    mod  = _ilu.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_data_utils = _load_module("data.utils",
                            os.path.join(_REPO, "data", "utils.py"))
_data_pkg.utils = _data_utils
_load_module("data.spatial_detection_dataset",
             os.path.join(_REPO, "data", "spatial_detection_dataset.py"))

# ── local imports (after bootstrap) ───────────────────────────────────────────
from data.spatial_detection_dataset import SpatialDetectionDataset, spatial_collate_fn  # noqa: E402
from models.spatial_contrastive import SpatialContrastive  # noqa: E402


# ─────────────────────────────────────────────────────────────────────────────
#  Embedding extraction
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def extract_embeddings(model: SpatialContrastive, loader: DataLoader,
                       device: torch.device, batch_size: int = 64):
    """
    Pass the full dataset through the main (non-momentum) encoders and
    return L2-normalised scene and caption embeddings.

    Returns
    -------
    scene_embeds : (N, embed_dim)  float32
    text_embeds  : (N, embed_dim)  float32
    image_names  : list[str]  length N  (empty string if field absent)
    captions     : list[str]  length N
    """
    model.eval()

    all_scene, all_text = [], []
    all_names, all_captions = [], []

    total   = len(loader.dataset)
    printed = 0

    for batch_idx, (numerical_feats, det_texts, det_mask, captions) in enumerate(loader):
        numerical_feats = numerical_feats.to(device)
        det_mask        = det_mask.to(device)

        # ── Scene embedding ───────────────────────────────────────────────
        scene_cls  = model.scene_encoder(
            numerical_feats, det_texts, det_mask, model.tokenizer
        )                                                        # (B, H)
        scene_feat = F.normalize(model.vision_proj(scene_cls), dim=-1)  # (B, E)

        # ── Caption embedding ─────────────────────────────────────────────
        text_enc = model.tokenizer(
            captions,
            padding='max_length', truncation=True,
            max_length=40, return_tensors='pt',
        ).to(device)
        text_out  = model.text_encoder(
            text_enc.input_ids,
            attention_mask=text_enc.attention_mask,
            return_dict=True,
            mode='text',
        )
        text_feat = F.normalize(
            model.text_proj(text_out.last_hidden_state[:, 0, :]), dim=-1
        )  # (B, E)

        all_scene.append(scene_feat.cpu())
        all_text.append(text_feat.cpu())
        all_captions.extend(captions)

        # Collect image names from the raw dataset samples (if present)
        start = batch_idx * loader.batch_size
        end   = min(start + len(captions), total)
        for rec in loader.dataset.samples[start:end]:
            all_names.append(rec.get('image_name', rec.get('image', '')))

        printed += len(captions)
        if printed % max(batch_size * 4, 1) == 0 or printed == total:
            print(f'  encoded {printed}/{total} samples', end='\r', flush=True)

    print()  # newline after \r progress
    scene_embeds = torch.cat(all_scene, dim=0)   # (N, E)
    text_embeds  = torch.cat(all_text,  dim=0)   # (N, E)
    return scene_embeds, text_embeds, all_names, all_captions


# ─────────────────────────────────────────────────────────────────────────────
#  Retrieval metrics
# ─────────────────────────────────────────────────────────────────────────────

def recall_at_k(sims_matrix: torch.Tensor, ks=(1, 5, 10)):
    """
    Compute R@K for each row in sims_matrix.

    sims_matrix[i, j] = similarity(query_i, gallery_j).
    Ground-truth match for row i is column i (one-to-one pairing).

    Returns dict: {k: recall_float for k in ks}
    """
    N = sims_matrix.size(0)
    # argsort descending: (N, N)
    ranks = sims_matrix.argsort(dim=1, descending=True)
    # For each row i, find the rank of the ground-truth index i
    gt_indices = torch.arange(N, device=sims_matrix.device).unsqueeze(1)  # (N,1)
    # positions where ranks == gt_index (shape N,N), sum across cols to get rank position
    rank_of_gt = (ranks == gt_indices).nonzero(as_tuple=False)[:, 1]      # (N,)

    results = {}
    for k in ks:
        results[k] = (rank_of_gt < k).float().mean().item()
    return results


def itm_rerank(model: SpatialContrastive, scene_embeds: torch.Tensor,
               text_embeds: torch.Tensor, dataset: SpatialDetectionDataset,
               device: torch.device, k_test: int = 128,
               batch_size: int = 32):
    """
    Optional two-stage retrieval: first-stage cosine similarity selects
    top-k_test candidates per query; second stage is not implemented here
    (SpatialContrastive has no ITM head) so this simply re-returns the
    top-k similarity matrix, which callers can use to re-rank.

    Returns
    -------
    scene2text_sims : (N, N) re-scored similarity matrix  (scene -> text)
    text2scene_sims : (N, N) re-scored similarity matrix  (text -> scene)
    """
    # Without an ITM head, the re-ranked matrix is identical to cosine sims.
    sims = scene_embeds @ text_embeds.t()   # (N, N)
    return sims, sims.t()


# ─────────────────────────────────────────────────────────────────────────────
#  Top-K result formatter
# ─────────────────────────────────────────────────────────────────────────────

def build_topk_results(sims_matrix: torch.Tensor, queries: list,
                       gallery: list, k: int = 10):
    """
    For each query, return the top-k gallery items with their scores.

    Returns list of dicts:
      { "query": str, "top_k": [{"rank": 1, "item": str, "score": float}, ...] }
    """
    ranks = sims_matrix.argsort(dim=1, descending=True)[:, :k]   # (N, k)
    scores = sims_matrix.gather(1, ranks)                          # (N, k)

    output = []
    for i, (idx_row, score_row) in enumerate(zip(ranks.tolist(), scores.tolist())):
        output.append({
            "query": queries[i],
            "top_k": [
                {"rank": r + 1, "item": gallery[j], "score": round(s, 6)}
                for r, (j, s) in enumerate(zip(idx_row, score_row))
            ]
        })
    return output


# ─────────────────────────────────────────────────────────────────────────────
#  Main evaluation
# ─────────────────────────────────────────────────────────────────────────────

def evaluate(model: SpatialContrastive, dataset: SpatialDetectionDataset,
             device: torch.device, batch_size: int = 64, k_test: int = 128,
             topk_save: int = 10):
    """
    Run full retrieval evaluation.

    Returns
    -------
    metrics : dict with R@1/5/10 for both directions + mean recall
    s2t_results : list of top-k scene->text retrieval results per query
    t2s_results : list of top-k text->scene retrieval results per query
    """
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,          # 0 for inference to avoid multiprocessing issues
        collate_fn=spatial_collate_fn,
        drop_last=False,
        pin_memory=(device.type == 'cuda'),
    )

    print(f'Extracting embeddings for {len(dataset)} samples ...')
    t0 = time.time()
    scene_embeds, text_embeds, image_names, captions = extract_embeddings(
        model, loader, device, batch_size
    )
    print(f'  done in {time.time()-t0:.1f}s  '
          f'scene_embeds={tuple(scene_embeds.shape)}  '
          f'text_embeds={tuple(text_embeds.shape)}')

    scene_embeds = scene_embeds.to(device)
    text_embeds  = text_embeds.to(device)

    # Cosine similarity matrices
    print('Computing similarity matrices ...')
    sims_s2t = scene_embeds @ text_embeds.t()   # (N, N)  scene queries, text gallery
    sims_t2s = text_embeds  @ scene_embeds.t()  # (N, N)  text  queries, scene gallery

    # Recall metrics
    s2t_recall = recall_at_k(sims_s2t)
    t2s_recall = recall_at_k(sims_t2s)

    mean_recall = np.mean([
        s2t_recall[1],  s2t_recall[5],  s2t_recall[10],
        t2s_recall[1],  t2s_recall[5],  t2s_recall[10],
    ])

    metrics = {
        "n_samples":    len(dataset),
        "scene2text":   {f"R@{k}": round(v * 100, 2) for k, v in s2t_recall.items()},
        "text2scene":   {f"R@{k}": round(v * 100, 2) for k, v in t2s_recall.items()},
        "mean_recall":  round(mean_recall * 100, 2),
    }

    # Top-K formatted retrieval lists
    # scene -> text: query is image_name (or index), gallery is captions
    query_labels   = image_names if any(image_names) else [f"scene_{i}" for i in range(len(captions))]
    s2t_results    = build_topk_results(sims_s2t, query_labels, captions,   k=topk_save)
    t2s_results    = build_topk_results(sims_t2s, captions,     query_labels, k=topk_save)

    return metrics, s2t_results, t2s_results


def print_metrics(metrics: dict):
    s2t = metrics["scene2text"]
    t2s = metrics["text2scene"]
    print()
    print("=" * 54)
    print("  Spatial Contrastive - Retrieval Evaluation")
    print("=" * 54)
    print(f"  Samples : {metrics['n_samples']}")
    print()
    print(f"  Scene -> Caption retrieval")
    print(f"    R@1  : {s2t['R@1']:6.2f}%")
    print(f"    R@5  : {s2t['R@5']:6.2f}%")
    print(f"    R@10 : {s2t['R@10']:6.2f}%")
    print()
    print(f"  Caption -> Scene retrieval")
    print(f"    R@1  : {t2s['R@1']:6.2f}%")
    print(f"    R@5  : {t2s['R@5']:6.2f}%")
    print(f"    R@10 : {t2s['R@10']:6.2f}%")
    print()
    print(f"  Mean Recall (all 6) : {metrics['mean_recall']:6.2f}%")
    print("=" * 54)
    print()


# ─────────────────────────────────────────────────────────────────────────────
#  Model loading helper
# ─────────────────────────────────────────────────────────────────────────────

def load_model(checkpoint: str | None, config: dict, device: torch.device):
    """
    Build SpatialContrastive and optionally load a checkpoint.

    Checkpoint format (saved by train_spatial_contrastive.py):
      { 'model': state_dict, 'epoch': int, 'config': dict }
    or plain state_dict.
    """
    model = SpatialContrastive(
        med_config   = config.get('med_config',   'configs/bert_config.json'),
        embed_dim    = config.get('embed_dim',    256),
        queue_size   = config.get('queue_size',   57600),
        momentum     = config.get('momentum',     0.995),
        scene_layers = config.get('scene_layers', 4),
        scene_heads  = config.get('scene_heads',  8),
    )

    if checkpoint:
        print(f'Loading checkpoint: {checkpoint}')
        ckpt = torch.load(checkpoint, map_location='cpu', weights_only=False)
        state_dict = ckpt.get('model', ckpt)   # handle both wrapper and plain dicts
        msg = model.load_state_dict(state_dict, strict=False)
        if msg.missing_keys:
            print(f'  [warn] missing keys : {msg.missing_keys[:5]}'
                  f'{"..." if len(msg.missing_keys) > 5 else ""}')
        if msg.unexpected_keys:
            print(f'  [warn] unexpected   : {msg.unexpected_keys[:5]}'
                  f'{"..." if len(msg.unexpected_keys) > 5 else ""}')
        epoch = ckpt.get('epoch', '?')
        print(f'  loaded epoch {epoch}')
    else:
        print('No checkpoint provided – using random weights (sanity check only).')

    model.to(device)
    model.eval()
    return model


# ─────────────────────────────────────────────────────────────────────────────
#  Entry point
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description='Retrieval evaluation for SpatialContrastive model',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument('--ann_file',    required=True,
                   help='Path to eval JSON (same format as training JSON)')
    p.add_argument('--checkpoint',  default=None,
                   help='Path to model checkpoint (.pth). Omit to test with random weights.')
    p.add_argument('--config',      default='configs/spatial_contrastive.yaml',
                   help='Path to model config YAML (for architecture params)')
    p.add_argument('--output',      default=None,
                   help='Save full retrieval results to this JSON path')
    p.add_argument('--device',      default='cuda' if torch.cuda.is_available() else 'cpu',
                   help='Device: cuda or cpu')
    p.add_argument('--batch_size',  type=int, default=64,
                   help='Encoding batch size')
    p.add_argument('--max_det',     type=int, default=20,
                   help='Max detections per image (must match training)')
    p.add_argument('--max_cap_len', type=int, default=40,
                   help='Max caption length in words (must match training)')
    p.add_argument('--topk_save',   type=int, default=10,
                   help='Number of top results to save per query in output JSON')
    p.add_argument('--k_test',      type=int, default=128,
                   help='(Reserved) top-k candidates for reranking stage')
    return p.parse_args()


def main():
    args   = parse_args()
    device = torch.device(args.device)
    print(f'Device: {device}')

    # ── Load config ───────────────────────────────────────────────────────────
    config = {}
    if os.path.exists(args.config):
        import yaml as _yaml
        with open(args.config, 'r') as f:
            config = _yaml.safe_load(f) or {}
        print(f'Loaded config from {args.config}')
    else:
        print(f'Config file not found ({args.config}), using defaults.')

    # ── Dataset ───────────────────────────────────────────────────────────────
    dataset = SpatialDetectionDataset(
        ann_files       = args.ann_file,
        max_detections  = args.max_det,
        max_caption_len = args.max_cap_len,
    )
    if len(dataset) == 0:
        raise ValueError(
            f'No valid samples found in {args.ann_file}. '
            'Each record must have both "prompt" and "detections" fields.'
        )

    # ── Model ─────────────────────────────────────────────────────────────────
    model = load_model(args.checkpoint, config, device)

    # ── Evaluate ──────────────────────────────────────────────────────────────
    metrics, s2t_results, t2s_results = evaluate(
        model       = model,
        dataset     = dataset,
        device      = device,
        batch_size  = args.batch_size,
        k_test      = args.k_test,
        topk_save   = args.topk_save,
    )

    print_metrics(metrics)

    # ── Save ──────────────────────────────────────────────────────────────────
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        output_doc = {
            "metrics":              metrics,
            "scene2text_retrieval": s2t_results,
            "text2scene_retrieval": t2s_results,
        }
        with open(out_path, 'w') as f:
            json.dump(output_doc, f, indent=2)
        print(f'Results saved to {out_path}')


if __name__ == '__main__':
    main()
