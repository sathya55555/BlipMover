"""
eval_vector_retrieval.py
========================
Multi-model retrieval benchmark that indexes scene/image embeddings into a
vector store and compares retrieval performance across:

  - SpatialContrastive (our trained model, detection JSON → scene embedding)
  - CLIP              (openai/clip-vit-base-patch32, raw image → embedding)
  - BLIP              (Salesforce/blip-itm-base-coco,  raw image → embedding)
  - BLIP-2            (Salesforce/blip2-opt-2.7b,       raw image → embedding)

All models encode the same text captions from the "prompt" field.
Gallery  = scene / image embeddings (one per record).
Queries  = caption / prompt embeddings (one per record).
Metrics  = R@1, R@5, R@10 for both Text→Scene and Scene→Text directions.

JSON format (same as training):
--------------------------------
{
  "results": [
    {
      "image_name": "123456.jpg",          <- image file name (under --image_dir)
      "prompt": "cat left of dog",         <- spatial caption used as query
      "detections": [ ... ]               <- used only by SpatialContrastive
    }
  ]
}

BLIP / CLIP / BLIP-2 need real image files.  Point --image_dir at the folder
that contains them.  SpatialContrastive uses the "detections" field only.

Usage
-----
# All four models, GPU if available:
python eval_vector_retrieval.py \\
    --ann_file   data/val_detections.json \\
    --image_dir  data/images \\
    --spatial_checkpoint output/checkpoint_29.pth \\
    --models     spatial clip blip blip2 \\
    --output     results/vector_comparison.json

# Quick sanity check (spatial only, no images needed):
python eval_vector_retrieval.py \\
    --ann_file data/val_detections.json \\
    --models   spatial \\
    --device   cpu
"""

# ─────────────────────────────────────────────────────────────────────────────
#  Bootstrap: compatibility shims + stub packages
#  Must happen before any BLIP local-module import.
# ─────────────────────────────────────────────────────────────────────────────
import importlib.machinery as _ilm
import importlib.util as _ilu
import os
import sys
import types

_REPO = os.path.dirname(os.path.abspath(__file__))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

import torch  # noqa: E402 (must follow sys.path fix)
import transformers.modeling_utils as _tmu  # noqa: E402

if not hasattr(_tmu, "apply_chunking_to_forward"):
    from transformers.pytorch_utils import apply_chunking_to_forward
    _tmu.apply_chunking_to_forward = apply_chunking_to_forward

if not hasattr(_tmu, "find_pruneable_heads_and_indices"):
    def _find_pruneable(heads, n_heads, head_size, already_pruned):
        mask = torch.ones(n_heads, head_size)
        heads = set(heads) - already_pruned
        for head in heads:
            head -= sum(1 for h in already_pruned if h < head)
            mask[head] = 0
        mask = mask.view(-1).contiguous().eq(1)
        return heads, torch.arange(len(mask))[mask].long()
    _tmu.find_pruneable_heads_and_indices = _find_pruneable

if not hasattr(_tmu, "prune_linear_layer"):
    _tmu.prune_linear_layer = lambda layer, index, dim=0: layer


def _stub(name: str, parent: str = None):
    mod = types.ModuleType(name)
    mod.__spec__ = _ilm.ModuleSpec(name, loader=None)
    mod.__path__ = []
    sys.modules[name] = mod
    if parent and parent in sys.modules:
        setattr(sys.modules[parent], name.split(".")[-1], mod)
    return mod


for _pkg, _par in [
    ("pycocotools", None), ("pycocotools.coco", "pycocotools"),
    ("timm", None), ("timm.models", "timm"), ("timm.models.hub", "timm.models"),
    ("timm.models.helpers", "timm.models"),
    ("timm.models.vision_transformer", "timm.models"),
    ("timm.models.layers", "timm.models"),
    ("timm.data", "timm"),
    ("pycocoevalcap", None), ("pycocoevalcap.eval", "pycocoevalcap"),
    ("fairscale", None), ("fairscale.nn", "fairscale"),
]:
    if _pkg not in sys.modules:
        _stub(_pkg, _par)

sys.modules["pycocotools.coco"].COCO = type("COCO", (), {})
sys.modules["pycocoevalcap.eval"].COCOEvalCap = type("COCOEvalCap", (), {})
sys.modules["timm.models.hub"].download_cached_file = lambda *a, **kw: ""
sys.modules["timm.models.helpers"].load_custom_pretrained = lambda *a, **kw: None
sys.modules["timm.models.helpers"].named_apply = lambda *a, **kw: None
sys.modules["timm.models.helpers"].adapt_input_conv = lambda *a, **kw: None
sys.modules["timm.models.vision_transformer"].default_cfgs = {}
sys.modules["timm.models.vision_transformer"]._cfg = lambda *a, **kw: {}
sys.modules["timm.models.vision_transformer"].PatchEmbed = type(
    "PatchEmbed", (torch.nn.Module,),
    {"__init__": lambda s, *a, **kw: torch.nn.Module.__init__(s),
     "forward": lambda s, x: x},
)
_stub("timm.models.registry", "timm.models")
sys.modules["timm.models.registry"].register_model = lambda fn: fn
sys.modules["timm.models.layers"].DropPath = type(
    "DropPath", (torch.nn.Module,),
    {"__init__": lambda s, *a, **kw: torch.nn.Module.__init__(s),
     "forward": lambda s, x: x},
)
sys.modules["timm.models.layers"].to_2tuple = (
    lambda x: (x, x) if not isinstance(x, tuple) else x
)
sys.modules["timm.models.layers"].trunc_normal_ = torch.nn.init.trunc_normal_
_stub("fairscale.nn.checkpoint", "fairscale.nn")
_stub("fairscale.nn.checkpoint.checkpoint_activations", "fairscale.nn.checkpoint")
sys.modules["fairscale.nn.checkpoint.checkpoint_activations"].checkpoint_wrapper = (
    lambda fn, *a, **kw: fn
)

_data_pkg = types.ModuleType("data")
sys.modules["data"] = _data_pkg


def _load_module(name: str, filepath: str):
    spec = _ilu.spec_from_file_location(name, filepath)
    mod = _ilu.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_data_utils = _load_module("data.utils", os.path.join(_REPO, "data", "utils.py"))
_data_pkg.utils = _data_utils
_load_module(
    "data.spatial_detection_dataset",
    os.path.join(_REPO, "data", "spatial_detection_dataset.py"),
)

# ─────────────────────────────────────────────────────────────────────────────
#  Real imports (after bootstrap)
# ─────────────────────────────────────────────────────────────────────────────
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch.nn.functional as F
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader

from data.spatial_detection_dataset import SpatialDetectionDataset, spatial_collate_fn
from models.spatial_contrastive import SpatialContrastive


# ─────────────────────────────────────────────────────────────────────────────
#  Vector store  (numpy-backed cosine index; optional FAISS acceleration)
# ─────────────────────────────────────────────────────────────────────────────

class VectorStore:
    """
    Flat cosine-similarity vector store.

    Falls back to pure numpy (always available).
    Automatically uses FAISS if installed for large galleries (>10 k vectors).
    """

    def __init__(self, dim: int, use_faiss: bool = False):
        self.dim = dim
        self._vectors: np.ndarray | None = None  # (N, dim) float32
        self._meta: list = []                    # one item per vector

        self._faiss_index = None
        if use_faiss:
            try:
                import faiss
                self._faiss_index = faiss.IndexFlatIP(dim)  # inner product on unit vecs
                print("  VectorStore: using FAISS IndexFlatIP")
            except ImportError:
                print("  VectorStore: faiss not found, falling back to numpy")

    def add(self, vectors: np.ndarray, metadata: list):
        """Add L2-normalised vectors and associated metadata strings."""
        vecs = vectors.astype(np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        vecs = vecs / np.clip(norms, 1e-8, None)

        self._vectors = (
            np.concatenate([self._vectors, vecs], axis=0)
            if self._vectors is not None
            else vecs
        )
        self._meta.extend(metadata)
        if self._faiss_index is not None:
            self._faiss_index.add(vecs)

    def search(self, queries: np.ndarray, k: int = 10):
        """
        Return top-k indices and cosine scores for each query.

        Returns
        -------
        indices : (Q, k) int
        scores  : (Q, k) float32
        """
        q = queries.astype(np.float32)
        norms = np.linalg.norm(q, axis=1, keepdims=True)
        q = q / np.clip(norms, 1e-8, None)

        if self._faiss_index is not None:
            scores, indices = self._faiss_index.search(q, k)
            return indices, scores

        # numpy fallback: full cosine similarity matrix
        sims = q @ self._vectors.T          # (Q, N)
        top_k = np.argsort(sims, axis=1)[:, ::-1][:, :k]
        scores = np.take_along_axis(sims, top_k, axis=1)
        return top_k, scores

    def __len__(self):
        return len(self._meta)


# ─────────────────────────────────────────────────────────────────────────────
#  Base encoder interface
# ─────────────────────────────────────────────────────────────────────────────

class BaseEncoder:
    name: str = "base"
    needs_images: bool = True

    def encode_scenes(self, records: list, image_dir: str,
                      device: torch.device, batch_size: int) -> np.ndarray:
        raise NotImplementedError

    def encode_texts(self, captions: list,
                     device: torch.device, batch_size: int) -> np.ndarray:
        raise NotImplementedError


# ─────────────────────────────────────────────────────────────────────────────
#  Spatial Contrastive encoder  (detection JSON → scene embedding)
# ─────────────────────────────────────────────────────────────────────────────

class SpatialEncoder(BaseEncoder):
    name = "Spatial (ours)"
    needs_images = False

    def __init__(self, checkpoint: str | None, config: dict, device: torch.device):
        self.model = SpatialContrastive(
            med_config   = config.get("med_config",   "configs/bert_config.json"),
            embed_dim    = config.get("embed_dim",    256),
            queue_size   = config.get("queue_size",   57600),
            momentum     = config.get("momentum",     0.995),
            scene_layers = config.get("scene_layers", 4),
            scene_heads  = config.get("scene_heads",  8),
        )
        if checkpoint:
            ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
            state = ckpt.get("model", ckpt)
            self.model.load_state_dict(state, strict=False)
            print(f"  SpatialEncoder: loaded checkpoint (epoch {ckpt.get('epoch', '?')})")
        else:
            print("  SpatialEncoder: random weights (no checkpoint)")
        self.model.to(device).eval()

    @torch.no_grad()
    def encode_scenes(self, records, image_dir, device, batch_size=32):
        # Build a temporary dataset from records
        import tempfile
        tmp = tempfile.mktemp(suffix=".json")
        with open(tmp, "w") as f:
            json.dump({"results": records}, f)
        ds = SpatialDetectionDataset(
            tmp,
            max_detections  = 20,
            max_caption_len = 40,
        )
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                            collate_fn=spatial_collate_fn, num_workers=0)
        all_feats = []
        for numerical_feats, det_texts, det_mask, _ in loader:
            numerical_feats = numerical_feats.to(device)
            det_mask = det_mask.to(device)
            cls = self.model.scene_encoder(
                numerical_feats, det_texts, det_mask, self.model.tokenizer
            )
            feat = F.normalize(self.model.vision_proj(cls), dim=-1)
            all_feats.append(feat.cpu().numpy())
        os.remove(tmp)
        return np.concatenate(all_feats, axis=0)

    @torch.no_grad()
    def encode_texts(self, captions, device, batch_size=64):
        all_feats = []
        for i in range(0, len(captions), batch_size):
            batch = captions[i: i + batch_size]
            enc = self.model.tokenizer(
                batch, padding="max_length", truncation=True,
                max_length=40, return_tensors="pt"
            ).to(device)
            out = self.model.text_encoder(
                enc.input_ids,
                attention_mask=enc.attention_mask,
                return_dict=True,
                mode="text",
            )
            feat = F.normalize(
                self.model.text_proj(out.last_hidden_state[:, 0, :]), dim=-1
            )
            all_feats.append(feat.cpu().numpy())
        return np.concatenate(all_feats, axis=0)


# ─────────────────────────────────────────────────────────────────────────────
#  CLIP encoder  (CLIPModel via transformers)
# ─────────────────────────────────────────────────────────────────────────────

class CLIPEncoder(BaseEncoder):
    name = "CLIP (ViT-B/32)"
    needs_images = True

    def __init__(self, model_id: str = "openai/clip-vit-base-patch32"):
        from transformers import CLIPModel, CLIPProcessor
        print(f"  CLIPEncoder: loading {model_id}")
        self.model     = CLIPModel.from_pretrained(model_id)
        self.processor = CLIPProcessor.from_pretrained(model_id)
        self.model.eval()

    @torch.no_grad()
    def encode_scenes(self, records, image_dir, device, batch_size=32):
        self.model.to(device)
        all_feats = []
        for i in range(0, len(records), batch_size):
            batch_recs = records[i: i + batch_size]
            images = _load_images(batch_recs, image_dir)
            inputs = self.processor(images=images, return_tensors="pt").to(device)
            pooled = self.model.vision_model(
                pixel_values=inputs["pixel_values"]
            ).pooler_output                                      # (B, 768)
            feats  = F.normalize(self.model.visual_projection(pooled), dim=-1)  # (B, 512)
            all_feats.append(feats.cpu().numpy())
        return np.concatenate(all_feats, axis=0)

    @torch.no_grad()
    def encode_texts(self, captions, device, batch_size=64):
        self.model.to(device)
        all_feats = []
        for i in range(0, len(captions), batch_size):
            batch  = captions[i: i + batch_size]
            inputs = self.processor(text=batch, return_tensors="pt",
                                    padding=True, truncation=True,
                                    max_length=77).to(device)
            pooled = self.model.text_model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"]
            ).pooler_output                                      # (B, 512)
            feats  = F.normalize(self.model.text_projection(pooled), dim=-1)    # (B, 512)
            all_feats.append(feats.cpu().numpy())
        return np.concatenate(all_feats, axis=0)


# ─────────────────────────────────────────────────────────────────────────────
#  BLIP encoder  (BlipModel via transformers)
# ─────────────────────────────────────────────────────────────────────────────

class BLIPEncoder(BaseEncoder):
    name = "BLIP (base-coco)"
    needs_images = True

    def __init__(self, model_id: str = "Salesforce/blip-itm-base-coco"):
        from transformers import BlipModel, BlipProcessor
        print(f"  BLIPEncoder: loading {model_id}")
        self.model     = BlipModel.from_pretrained(model_id)
        self.processor = BlipProcessor.from_pretrained(model_id)
        self.model.eval()

    @torch.no_grad()
    def encode_scenes(self, records, image_dir, device, batch_size=32):
        self.model.to(device)
        all_feats = []
        for i in range(0, len(records), batch_size):
            batch_recs = records[i: i + batch_size]
            images = _load_images(batch_recs, image_dir)
            inputs = self.processor(images=images, return_tensors="pt").to(device)
            pooled = self.model.vision_model(
                pixel_values=inputs["pixel_values"]
            ).pooler_output                                      # (B, 768)
            feats  = F.normalize(self.model.visual_projection(pooled), dim=-1)  # (B, 512)
            all_feats.append(feats.cpu().numpy())
        return np.concatenate(all_feats, axis=0)

    @torch.no_grad()
    def encode_texts(self, captions, device, batch_size=64):
        self.model.to(device)
        all_feats = []
        for i in range(0, len(captions), batch_size):
            batch  = captions[i: i + batch_size]
            inputs = self.processor(text=batch, return_tensors="pt",
                                    padding=True, truncation=True,
                                    max_length=40).to(device)
            pooled = self.model.text_model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"]
            ).pooler_output                                      # (B, 768)
            feats  = F.normalize(self.model.text_projection(pooled), dim=-1)    # (B, 512)
            all_feats.append(feats.cpu().numpy())
        return np.concatenate(all_feats, axis=0)


# ─────────────────────────────────────────────────────────────────────────────
#  BLIP-2 encoder  (Blip2Model via transformers)
# ─────────────────────────────────────────────────────────────────────────────

class BLIP2Encoder(BaseEncoder):
    name = "BLIP-2 (opt-2.7b)"
    needs_images = True

    def __init__(self, model_id: str = "Salesforce/blip2-opt-2.7b"):
        from transformers import Blip2Model, Blip2Processor
        print(f"  BLIP2Encoder: loading {model_id}  (may take a while...)")
        # fp16 to fit in GPU memory; falls back to fp32 on CPU
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        self.model     = Blip2Model.from_pretrained(model_id, torch_dtype=dtype)
        self.processor = Blip2Processor.from_pretrained(model_id)
        self.dtype     = dtype
        self.model.eval()

    @torch.no_grad()
    def encode_scenes(self, records, image_dir, device, batch_size=8):
        self.model.to(device)
        all_feats = []
        for i in range(0, len(records), batch_size):
            batch_recs = records[i: i + batch_size]
            images = _load_images(batch_recs, image_dir)
            inputs = self.processor(images=images, return_tensors="pt").to(device)
            # get_qformer_features: runs ViT + Q-Former; returns (B, num_query_tokens, qformer_hidden)
            qformer_out = self.model.get_qformer_features(
                pixel_values=inputs["pixel_values"].to(self.dtype)
            )
            # pool over query tokens → (B, qformer_hidden)
            feats = qformer_out.last_hidden_state.mean(dim=1).float()
            feats = F.normalize(feats, dim=-1)
            all_feats.append(feats.cpu().numpy())
        return np.concatenate(all_feats, axis=0)

    @torch.no_grad()
    def encode_texts(self, captions, device, batch_size=32):
        self.model.to(device)
        all_feats = []
        for i in range(0, len(captions), batch_size):
            batch  = captions[i: i + batch_size]
            inputs = self.processor(text=batch, return_tensors="pt",
                                    padding=True, truncation=True,
                                    max_length=40).to(device)
            # Use Q-Former's built-in text encoder (lightweight, no full LLM)
            qformer_text_out = self.model.qformer(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
            )
            # CLS token of Q-Former text encoder
            feats = qformer_text_out.last_hidden_state[:, 0, :].float()
            feats = F.normalize(feats, dim=-1)
            all_feats.append(feats.cpu().numpy())
        return np.concatenate(all_feats, axis=0)


# ─────────────────────────────────────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _load_images(records: list, image_dir: str) -> list:
    """Load PIL images for a batch of records. Falls back to blank on missing file."""
    images = []
    for rec in records:
        img_name = rec.get("image_name", rec.get("image", ""))
        img_path = os.path.join(image_dir, img_name) if image_dir else img_name
        try:
            images.append(Image.open(img_path).convert("RGB"))
        except (FileNotFoundError, OSError):
            images.append(Image.new("RGB", (224, 224), color=(128, 128, 128)))
    return images


def recall_at_k(sims: np.ndarray, ks=(1, 5, 10)) -> dict:
    """
    Compute R@K assuming ground-truth for row i is column i.
    sims: (N, N) cosine similarity matrix.
    """
    N = sims.shape[0]
    ranks = np.argsort(sims, axis=1)[:, ::-1]          # (N, N) descending
    gt = np.arange(N)
    rank_of_gt = (ranks == gt[:, None]).argmax(axis=1)  # (N,)
    return {k: float((rank_of_gt < k).mean()) for k in ks}


def build_topk_results(sims: np.ndarray, query_labels: list,
                       gallery_labels: list, k: int = 10) -> list:
    top_k_idx = np.argsort(sims, axis=1)[:, ::-1][:, :k]
    results = []
    for i, idx_row in enumerate(top_k_idx):
        results.append({
            "query": query_labels[i],
            "top_k": [
                {"rank": r + 1,
                 "item": gallery_labels[j],
                 "score": round(float(sims[i, j]), 6)}
                for r, j in enumerate(idx_row)
            ],
        })
    return results


def print_comparison_table(all_metrics: dict):
    """Print a formatted side-by-side comparison table."""
    models = list(all_metrics.keys())
    header_cols = ["Model", "S->T R@1", "S->T R@5", "S->T R@10",
                   "T->S R@1", "T->S R@5", "T->S R@10", "Mean R"]
    col_w = [max(len(m) for m in models + [header_cols[0]]) + 2] + [10] * 7

    def row(cells):
        return "  ".join(str(c).ljust(w) for c, w in zip(cells, col_w))

    sep = "-" * (sum(col_w) + 2 * len(col_w))
    print()
    print("=" * (sum(col_w) + 2 * len(col_w)))
    print("  Vector Retrieval Benchmark")
    print("=" * (sum(col_w) + 2 * len(col_w)))
    print(row(header_cols))
    print(sep)
    for model_name, m in all_metrics.items():
        s2t = m["scene2text"]
        t2s = m["text2scene"]
        cells = [
            model_name,
            f"{s2t['R@1']:.2f}%",
            f"{s2t['R@5']:.2f}%",
            f"{s2t['R@10']:.2f}%",
            f"{t2s['R@1']:.2f}%",
            f"{t2s['R@5']:.2f}%",
            f"{t2s['R@10']:.2f}%",
            f"{m['mean_recall']:.2f}%",
        ]
        print(row(cells))
    print(sep)
    best_mean = max(all_metrics, key=lambda k: all_metrics[k]["mean_recall"])
    print(f"  Best mean recall: {best_mean}  ({all_metrics[best_mean]['mean_recall']:.2f}%)")
    print()


# ─────────────────────────────────────────────────────────────────────────────
#  Per-model evaluation
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_encoder(encoder: BaseEncoder, records: list, captions: list,
                     image_dir: str, device: torch.device,
                     batch_size: int, topk_save: int) -> tuple[dict, list, list]:
    """
    Run one encoder: encode gallery + queries, build vector store, compute metrics.

    Returns (metrics_dict, s2t_topk_list, t2s_topk_list)
    """
    N = len(records)
    image_names = [r.get("image_name", r.get("image", f"item_{i}"))
                   for i, r in enumerate(records)]

    print(f"\n  [{encoder.name}]")

    # ── Scene / image embeddings ──────────────────────────────────────────────
    t0 = time.time()
    print("    encoding scenes ...", end="", flush=True)
    scene_embs = encoder.encode_scenes(records, image_dir, device, batch_size)
    print(f" done ({time.time()-t0:.1f}s)  shape={scene_embs.shape}")

    # ── Text / caption embeddings ─────────────────────────────────────────────
    t0 = time.time()
    print("    encoding texts  ...", end="", flush=True)
    text_embs = encoder.encode_texts(captions, device, batch_size)
    print(f" done ({time.time()-t0:.1f}s)  shape={text_embs.shape}")

    # ── Build vector stores ───────────────────────────────────────────────────
    dim = scene_embs.shape[1]
    scene_store = VectorStore(dim, use_faiss=(N > 10_000))
    text_store  = VectorStore(dim, use_faiss=(N > 10_000))
    scene_store.add(scene_embs, image_names)
    text_store.add(text_embs,   captions)

    # ── Similarity matrices ───────────────────────────────────────────────────
    # Normalise queries to unit norm for cosine sim
    se = scene_embs / np.linalg.norm(scene_embs, axis=1, keepdims=True).clip(1e-8)
    te = text_embs  / np.linalg.norm(text_embs,  axis=1, keepdims=True).clip(1e-8)

    sims_s2t = se @ te.T   # (N, N)  scene queries, text gallery
    sims_t2s = te @ se.T   # (N, N)  text  queries, scene gallery

    # ── Metrics ───────────────────────────────────────────────────────────────
    s2t_recall = recall_at_k(sims_s2t)
    t2s_recall = recall_at_k(sims_t2s)
    mean_recall = np.mean(list(s2t_recall.values()) + list(t2s_recall.values()))

    metrics = {
        "n_samples": N,
        "scene2text": {f"R@{k}": round(v * 100, 2) for k, v in s2t_recall.items()},
        "text2scene": {f"R@{k}": round(v * 100, 2) for k, v in t2s_recall.items()},
        "mean_recall": round(float(mean_recall) * 100, 2),
    }

    s2t_results = build_topk_results(sims_s2t, image_names, captions,   k=topk_save)
    t2s_results = build_topk_results(sims_t2s, captions,    image_names, k=topk_save)

    s2t = metrics["scene2text"]
    t2s = metrics["text2scene"]
    print(f"    S->T  R@1={s2t['R@1']:.1f}%  R@5={s2t['R@5']:.1f}%  R@10={s2t['R@10']:.1f}%")
    print(f"    T->S  R@1={t2s['R@1']:.1f}%  R@5={t2s['R@5']:.1f}%  R@10={t2s['R@10']:.1f}%")
    print(f"    Mean  {metrics['mean_recall']:.2f}%")

    return metrics, s2t_results, t2s_results


# ─────────────────────────────────────────────────────────────────────────────
#  Encoder factory
# ─────────────────────────────────────────────────────────────────────────────

def build_encoder(name: str, args, config: dict,
                  device: torch.device) -> BaseEncoder | None:
    try:
        if name == "spatial":
            return SpatialEncoder(args.spatial_checkpoint, config, device)
        if name == "clip":
            return CLIPEncoder(args.clip_model)
        if name == "blip":
            return BLIPEncoder(args.blip_model)
        if name == "blip2":
            return BLIP2Encoder(args.blip2_model)
    except Exception as e:
        print(f"  [warn] could not load encoder '{name}': {e}")
    return None


# ─────────────────────────────────────────────────────────────────────────────
#  Entry point
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Multi-model vector retrieval benchmark",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # Data
    p.add_argument("--ann_file",   required=True,
                   help="Annotation JSON (same format as training)")
    p.add_argument("--image_dir",  default="",
                   help="Directory containing image files (needed for BLIP/CLIP/BLIP2)")
    # Models
    p.add_argument("--models",     nargs="+",
                   default=["spatial"],
                   choices=["spatial", "clip", "blip", "blip2"],
                   help="Which encoders to evaluate")
    p.add_argument("--spatial_checkpoint", default=None,
                   help="Path to SpatialContrastive .pth checkpoint")
    p.add_argument("--spatial_config",     default="configs/spatial_contrastive.yaml",
                   help="YAML config for spatial model architecture")
    p.add_argument("--clip_model",  default="openai/clip-vit-base-patch32")
    p.add_argument("--blip_model",  default="Salesforce/blip-itm-base-coco")
    p.add_argument("--blip2_model", default="Salesforce/blip2-opt-2.7b")
    # Runtime
    p.add_argument("--device",      default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--batch_size",  type=int, default=32)
    p.add_argument("--topk_save",   type=int, default=10,
                   help="Top-K results to save in the output JSON")
    # Output
    p.add_argument("--output",      default=None,
                   help="Save full results to this JSON path")
    return p.parse_args()


def main():
    args   = parse_args()
    device = torch.device(args.device)
    print(f"Device : {device}")
    print(f"Models : {args.models}")

    # ── Load config (for spatial model architecture) ──────────────────────────
    config = {}
    if os.path.exists(args.spatial_config):
        import yaml as _yaml
        with open(args.spatial_config) as f:
            config = _yaml.safe_load(f) or {}

    # ── Load dataset ──────────────────────────────────────────────────────────
    from data.spatial_detection_dataset import SpatialDetectionDataset
    ds = SpatialDetectionDataset(
        args.ann_file,
        max_detections  = config.get("max_detections",  20),
        max_caption_len = config.get("max_caption_len", 40),
    )
    if len(ds) == 0:
        raise ValueError(f"No valid samples in {args.ann_file}")

    records  = ds.samples
    captions = [r["prompt"] for r in records]
    print(f"Samples: {len(records)}")

    if any(m in args.models for m in ("clip", "blip", "blip2")) and not args.image_dir:
        print("[warn] --image_dir not set; BLIP/CLIP/BLIP2 will use blank placeholder images")

    # ── Run each encoder ──────────────────────────────────────────────────────
    all_metrics = {}
    all_s2t     = {}
    all_t2s     = {}

    print("\nEncoding gallery and queries for each model...")
    for model_name in args.models:
        encoder = build_encoder(model_name, args, config, device)
        if encoder is None:
            continue
        metrics, s2t, t2s = evaluate_encoder(
            encoder, records, captions,
            image_dir  = args.image_dir,
            device     = device,
            batch_size = args.batch_size,
            topk_save  = args.topk_save,
        )
        label = encoder.name
        all_metrics[label] = metrics
        all_s2t[label]     = s2t
        all_t2s[label]     = t2s

    # ── Comparison table ──────────────────────────────────────────────────────
    if all_metrics:
        print_comparison_table(all_metrics)

    # ── Save output ───────────────────────────────────────────────────────────
    if args.output and all_metrics:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        doc = {
            "summary": {
                name: {
                    "scene2text": m["scene2text"],
                    "text2scene": m["text2scene"],
                    "mean_recall": m["mean_recall"],
                }
                for name, m in all_metrics.items()
            },
            "per_model_results": {
                name: {
                    "scene2text_topk": all_s2t[name],
                    "text2scene_topk": all_t2s[name],
                }
                for name in all_metrics
            },
        }
        with open(out_path, "w") as f:
            json.dump(doc, f, indent=2)
        print(f"Results saved to {out_path}")


if __name__ == "__main__":
    main()
