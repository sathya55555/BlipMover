# Spatial Contrastive Learning

Learn spatial relationships between object detections and natural language descriptions by aligning structured scene representations with text captions.

---

## Motivation

Standard vision-language models align raw images with text. This project instead aligns **structured detection scenes** (bounding boxes + class labels + colours from a RAM-DINO pipeline) with **spatial-relationship captions** like:

> *"brown cat is to the left of green tree which is below sky"*

This forces the model to learn **where** objects are relative to each other, not just **what** objects are present.

---

## System Overview

```
RAM-DINO Pipeline JSON
  {image_name, prompt, detections[{class, box_norm, confidence, colours}]}
           |
           v
  SpatialDetectionDataset
  (loader + padding)
           |
           +----------------------+
           |                      |
    Scene Encoder           Text Encoder
  (DetectionNumericalMLP    (BERT in text
   + BertEmbeddings         mode, CLS token)
   + TransformerEncoder)
           |                      |
    vision_proj             text_proj
           |                      |
    L2-normalise            L2-normalise
           |                      |
           +-------> ITC Loss <---+
                   (contrastive)
```

---

## Data Pipeline

### Input JSON Format

```json
{
  "results": [
    {
      "image_name": "img001.jpg",
      "prompt": "brown cat is to the left of green tree",
      "detections": [
        {
          "class": "cat",
          "confidence": 0.85,
          "box_norm": { "x1": 0.10, "y1": 0.10, "x2": 0.30, "y2": 0.40 },
          "dominant_colours": [
            { "colour": "brown", "fraction": 0.62 },
            { "colour": "white", "fraction": 0.25 }
          ]
        }
      ]
    }
  ]
}
```

The `prompt` field is the spatial-relationship caption added on top of the standard RAM-DINO output.

### Dataset Preprocessing

```mermaid
flowchart TD
    A[JSON record] --> B{Has prompt\nand detections?}
    B -- No --> C[Skip]
    B -- Yes --> D[For each detection]
    D --> E[Parse box_norm\nx1 y1 x2 y2]
    E --> F[Compute w h area aspect]
    F --> G[9 numerical features\nx1 y1 x2 y2 w h area aspect conf]
    D --> H[Build text string\nclass: cat. colours: brown white]
    G --> I[Stack to tensor\nmax_det x 9]
    H --> J[List of strings\nlength max_det]
    I --> K[Pad with zeros\nto MAX_DETECTIONS=20]
    J --> L[Pad with\nclass: padding. colours: none]
    K --> M[det_mask bool\nTrue=real False=pad]
    L --> M
    M --> N[caption = pre_caption\nof prompt string]
    N --> O[Return\nnumerical_feats det_texts det_mask caption]
```

**Per-detection features (9 values):**

| Index | Feature | Description |
|-------|---------|-------------|
| 0 | x1 | Left edge of bbox (normalised 0-1) |
| 1 | y1 | Top edge of bbox (normalised 0-1) |
| 2 | x2 | Right edge of bbox (normalised 0-1) |
| 3 | y2 | Bottom edge of bbox (normalised 0-1) |
| 4 | width | x2 - x1 |
| 5 | height | y2 - y1 |
| 6 | area | width x height |
| 7 | aspect | width / height |
| 8 | confidence | DINO detection score |

---

## Model Architecture

### Scene Encoder (replaces ViT in BLIP)

```mermaid
flowchart TD
    A["Input: (B, max_det, 9) numerical_feats\n+ list[list[str]] det_texts\n+ (B, max_det) det_mask"]

    A --> B[DetectionNumericalMLP]
    A --> C[Tokenise det_texts\nBERT tokenizer]

    B --> D["Linear(9→256) → ReLU → LN\n→ Linear(256→768) → LN"]
    D --> E["num_emb: (B, max_det, 768)"]

    C --> F[BertEmbeddings\ntoken + position lookup\nno full BERT encoder pass]
    F --> G[Mean-pool over token dim]
    G --> H["sem_emb: (B, max_det, 768)"]

    E --> I["Element-wise add\ndet_emb = num_emb + sem_emb"]
    H --> I
    I --> J["(B, max_det, 768)"]

    J --> K["Prepend learnable CLS token\n(B, 1+max_det, 768)"]
    K --> L["TransformerEncoder\n4 layers, 8 heads, Pre-LN\nwith padding mask from det_mask"]
    L --> M["Take CLS output\n(B, 768)"]
    M --> N["vision_proj: Linear(768→256)"]
    N --> O["L2 normalise\nscene_feat: (B, 256)"]
```

**Key design choices:**
- The **numerical MLP** handles geometry (position, size, aspect, confidence)
- **BertEmbeddings** (not full BERT) provides cheap semantic grounding for class/colour tokens — just the embedding look-up table, no attention layers
- Both branches are **summed** (not concatenated) to keep the per-detection token at hidden_dim without a projection
- Pre-LN (norm_first=True) stabilises training with the shallow 4-layer Transformer

### Text Caption Encoder

```mermaid
flowchart TD
    A["Input: list of captions\ne.g. 'brown cat is to the left of green tree'"]
    A --> B["BertTokenizer\npadding=max_length, max_length=40"]
    B --> C["BertModel from models/med.py\nmode='text' (self-attention only, no cross-attention)"]
    C --> D["last_hidden_state[:, 0, :]\nCLS token output\n(B, 768)"]
    D --> E["text_proj: Linear(768→256)"]
    E --> F["L2 normalise\ntext_feat: (B, 256)"]
```

### Full Model: SpatialContrastive

```mermaid
flowchart LR
    subgraph Main["Main Encoders (trained via backprop)"]
        SE["Scene Encoder"]
        TE["Text Encoder\nBertModel"]
        VP["vision_proj\nLinear 768->256"]
        TP["text_proj\nLinear 768->256"]
    end

    subgraph Mom["Momentum Encoders (EMA, no grad)"]
        SEM["Scene Encoder m"]
        TEM["Text Encoder m"]
        VPM["vision_proj_m"]
        TPM["text_proj_m"]
    end

    subgraph Queue["FIFO Queue (57,600 negatives)"]
        IQ["image_queue\n(256, Q)"]
        TQ["text_queue\n(256, Q)"]
    end

    SE --> VP --> sf["scene_feat (B,256)"]
    TE --> TP --> tf["text_feat (B,256)"]

    SEM --> VPM --> sfm["scene_feat_m (B,256)"]
    TEM --> TPM --> tfm["text_feat_m (B,256)"]

    sfm --> IQ
    tfm --> TQ

    sf --> Loss["ITC Loss"]
    tf --> Loss
    IQ --> Loss
    TQ --> Loss
```

---

## ITC Loss (Image-Text Contrastive)

This is identical to BLIP's ITC loss, but substituting the scene encoder for the ViT image encoder.

```mermaid
flowchart TD
    A["scene_feat (B, E)\ntext_feat  (B, E)"] --> B["Momentum update\np_m = m * p_m + (1-m) * p\nm = 0.995"]

    B --> C["scene_feat_m (B, E)\ntext_feat_m  (B, E)"]

    C --> D["Concat with queue\nscene_feat_all = [scene_feat_m | image_queue]  (E, B+Q)\ntext_feat_all  = [text_feat_m  | text_queue ]  (E, B+Q)"]

    D --> E["Momentum similarities / temp\nsim_s2t_m = scene_feat_m @ text_feat_all\nsim_t2s_m = text_feat_m  @ scene_feat_all"]

    E --> F["Soft targets\nsim_targets = one-hot diagonal (I)\nsim_s2t_targets = alpha*softmax(sim_s2t_m) + (1-alpha)*I\nsim_t2s_targets = alpha*softmax(sim_t2s_m) + (1-alpha)*I"]

    A --> G["Main similarities / temp\nsim_s2t = scene_feat @ text_feat_all\nsim_t2s = text_feat  @ scene_feat_all"]

    F --> H["Cross-entropy with soft targets\nloss_s2t = -sum(log_softmax(sim_s2t) * sim_s2t_targets)\nloss_t2s = -sum(log_softmax(sim_t2s) * sim_t2s_targets)\nloss_ita = (loss_s2t + loss_t2s) / 2"]
    G --> H

    H --> I["Dequeue and enqueue\nwrite scene_feat_m and text_feat_m\ninto FIFO queue at ptr"]
```

**Why soft targets?**
Hard one-hot targets assume that in a batch of N pairs, image_i matches only text_i. The momentum encoders are more stable (EMA weights), so their similarity scores are used to soften the targets — if two scenes are genuinely similar, the loss does not penalise the model for finding them close together.

**Alpha ramp-up:** Alpha is ramped from 0 to 0.4 over the first 2 epochs. At epoch 0, targets are pure one-hot (alpha=0); by epoch 2, 40% of the target is the momentum distribution.

---

## Training

```mermaid
flowchart TD
    A["configs/spatial_contrastive.yaml"] --> B["Build SpatialContrastive\nmodel"]
    B --> C["SpatialDetectionDataset\n(train JSON files)"]
    C --> D["DataLoader\nbatch_size=32\ncollate=spatial_collate_fn"]

    D --> E["Epoch loop (30 epochs)"]

    E --> F["Epoch 0 only:\nwarmup_lr_schedule\n warmup_lr -> init_lr over warmup_steps"]
    F --> G["Per-step:\ncompute alpha ramp\nalpha = 0.4 * min(1, step / (2*epoch_len))"]
    G --> H["Forward pass\nmodel(numerical_feats, det_texts,\n det_mask, captions, alpha)"]
    H --> I["loss_ita.backward()"]
    I --> J["optimizer.step() AdamW\nwd=0.05"]
    J --> K["End of epoch:\nstep_lr_schedule\nlr *= 0.9"]
    K --> L["Save checkpoint_XX.pth\n{model, optimizer, epoch, config}"]
    L --> E
```

### Learning Rate Schedule

| Phase | Schedule | Formula |
|-------|----------|---------|
| Epoch 0 | Linear warmup | `warmup_lr + step/warmup_steps * (init_lr - warmup_lr)` |
| Epochs 1+ | Step decay | `lr * decay_rate^epoch` (decay_rate=0.9) |

### Key Hyperparameters

| Parameter | Value | Notes |
|-----------|-------|-------|
| embed_dim | 256 | Shared embedding space dimension |
| queue_size | 57,600 | Number of FIFO negatives |
| momentum | 0.995 | EMA coefficient |
| temperature | 0.07 (learnable) | Clamped to [0.001, 0.5] |
| alpha | 0.4 (max) | Soft-label blend weight |
| scene_layers | 4 | Detection Transformer depth |
| scene_heads | 8 | Detection Transformer attention heads |
| batch_size | 32 | Per-GPU |
| init_lr | 3e-4 | AdamW peak learning rate |

---

## Inference / Retrieval Evaluation

```mermaid
flowchart TD
    A["eval JSON\n(same format as train JSON)"] --> B["SpatialDetectionDataset"]
    B --> C["DataLoader\nbatch_size=64 shuffle=False"]
    C --> D["model.eval() + no_grad"]

    D --> E["Scene Encoder\n(main, not momentum)"]
    D --> F["Text Encoder\n(main, not momentum)"]

    E --> G["vision_proj + L2-norm\nscene_embeds (N, 256)"]
    F --> H["text_proj + L2-norm\ntext_embeds  (N, 256)"]

    G --> I["Cosine similarity matrix\nsims_s2t = scene_embeds @ text_embeds.T  (N, N)\nsims_t2s = text_embeds  @ scene_embeds.T (N, N)"]
    H --> I

    I --> J["Recall@K computation\nGT for row i is column i\nR@K = fraction of queries where GT rank < K"]

    J --> K["Print metrics\nR@1  R@5  R@10\nfor both directions\nMean Recall"]
    J --> L["Optional: save JSON\n{metrics, scene2text top-K, text2scene top-K}"]
```

**Retrieval metrics:** For a dataset of N (scene, caption) pairs, the ground-truth match for scene_i is always caption_i. R@K measures the fraction of scenes where the correct caption appears in the top-K ranked results.

---

## File Structure

```
BLIP-main/
|
+-- models/
|   +-- spatial_contrastive.py   # DetectionNumericalMLP, SceneEncoder, SpatialContrastive
|   +-- med.py                   # BERT model (BertModel, BertEmbeddings, ...)
|   +-- blip.py                  # init_tokenizer()
|
+-- data/
|   +-- spatial_detection_dataset.py  # SpatialDetectionDataset, spatial_collate_fn
|
+-- configs/
|   +-- spatial_contrastive.yaml      # all hyperparameters
|   +-- bert_config.json              # BERT architecture config
|
+-- train_spatial_contrastive.py      # training script (mirrors pretrain.py)
+-- eval_spatial_retrieval.py         # retrieval evaluation script
+-- test_spatial_contrastive.py       # smoke tests (12 tests, CPU-only)
```

---

## Running

```bash
# Training (single GPU)
python train_spatial_contrastive.py \
    --config configs/spatial_contrastive.yaml \
    --output_dir output/SpatialContrastive

# Training (4 GPUs)
python -m torch.distributed.run --nproc_per_node=4 \
    train_spatial_contrastive.py \
    --config configs/spatial_contrastive.yaml \
    --output_dir output/SpatialContrastive

# Evaluation
python eval_spatial_retrieval.py \
    --checkpoint output/SpatialContrastive/checkpoint_29.pth \
    --ann_file   data/val_detections.json \
    --output     results/retrieval.json

# Smoke tests (no GPU, no data required)
python test_spatial_contrastive.py
```

---

## Comparison with BLIP Pretrain

| Component | BLIP | Spatial Contrastive |
|-----------|------|---------------------|
| Visual input | Raw image pixels | Structured detections (JSON) |
| Visual encoder | ViT (Vision Transformer) | DetectionNumericalMLP + BertEmbeddings + TransformerEncoder |
| Text encoder | BERT (med.py) | Same BERT (med.py) |
| Contrastive loss | ITC (image-text) | ITC (scene-text), identical formula |
| Momentum queue | 57,600 negatives | 57,600 negatives |
| Soft targets | alpha * P_m + (1-alpha) * I | Identical |
| Multi-task | ITC + ITM + LM | ITC only |
| What it learns | General visual semantics | Spatial relationships between objects |
