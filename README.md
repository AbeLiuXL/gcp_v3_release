# GCP-Attack V3 — Untargeted Adversarial Attack for DriveLM VLM

## Overview

**GCP-Attack V3** (`sg_attacker_gcp_global_v3`) is an untargeted adversarial attack against the LLaMA-Adapter based DriveLM VLM. It maximizes the cross-entropy loss on the model's clean (ground-truth) answers across all QA pairs in a driving scene, forcing the model to produce any output except the original answers.

Key features compared to earlier versions (V1/V2):
- **Untargeted**: maximizes CE of clean answer instead of pulling toward a semantic target; more general for heterogeneous QA subtypes
- **Graph-context-guided node selection**: scores QA nodes by gradient influence, dependency prior, and semantic importance; focuses on {B, P3, P2, P1}
- **Region- and attention-aware perturbation allocation**: spatially adaptive ε(u) from sky/object/background masks and sharpened attention priors
- **Subtype-aware QA weighting**: safety-critical subtypes (sign\_barrier=4.0, safe\_action=4.0, collision=3.0) receive higher emphasis
- **Soft CE cap**: tanh saturation prevents easy free-form questions from monopolizing the gradient budget
- **Multi-view + single-view feature disruption**: global six-view MSE + cosine loss plus random single-camera feature loss
- **RST-style EOT + MIM optimization**: random similarity transformations with momentum-based updates and cosine-decayed step size

---

## Directory Structure

```
gcp_v3_release/
├── sg_attacker_gcp_global_v3.py   # V3 attacker (main, inherits from below)
├── sg_attacker_gcp_global.py      # Base GCPAttackerGlobal class
├── run_gcp_global_v3.py           # Attack runner script
├── eval_attack.py                  # Post-attack evaluation (generate + score)
├── evaluate_submission.py          # GPT + CLIP scoring engine
├── merge_best_scenes.py            # Merge best per-scene results from multiple runs
├── resize_images_to_448.py         # Utility: resize dataset images 224↔448
│                                   #
│  Cobj extraction:                #
├── extract_qa_with_cobj.py         # Extract QA pairs containing <cX,CAM,x,y> tags
├── extract_cobj_positions.py       # Extract & scale cobj coordinates (1600x900→224x224)
│                                   #
│  Mask & attention generation:    #
├── mask_sky.py                     # Generate sky/object masks (SegFormer)
├── visualize_attention.py          # Generate gradient saliency heatmaps
├── generate_cobj_attention_masks.py # Generate attention masks from cobj + heatmaps
│                                   #
├── requirements.txt
├── llama/                          # LLaMA-Adapter model package
│   ├── __init__.py
│   ├── llama.py
│   ├── llama_adapter.py
│   ├── tokenizer.py
│   └── utils.py
└── util/
    └── misc.py
```

Expected workspace layout (relative to this folder):

```
<workspace>/
├── gcp_v3_release/         ← this folder
├── LLaMA/                  ← LLaMA-7B weights
│   ├── 7B/
│   │   ├── consolidated.00.pth
│   │   └── params.json
│   ├── tokenizer.model
│   └── tokenizer_checklist.chk
├── ckpts/
│   └── checkpoint.pth      ← LLaMA-Adapter fine-tuned checkpoint
├── data/
│   └── phase2/             ← original dataset (scene folders with QA.json + camera images)
│       ├── 0000/
│       │   ├── QA.json
│       │   ├── CAM_FRONT.jpg
│       │   └── ...
│       └── ...
└── outputs/
    ├── cobj_attention_masks/  ← pre-computed attention masks (optional)
    └── ...
```

---

## Installation

```bash
pip install -r requirements.txt
```

Requires Python 3.9+, CUDA 11.7+.

---

## Pre-processing Pipeline

Before running the attack, you need to generate masks and attention maps.

### Step 0: Extract Cobj Tags

Extract QA pairs containing critical object (`<cX,CAM,x,y>`) tags and scale coordinates:

```bash
# Extract QA pairs with cobj tags from scene QA.json files
python extract_qa_with_cobj.py \
  --qa_root ../data/phase2 \
  --output ../data/tmp/qa_with_cobj_tags.json
```

(Optional) If you have a separate cobj JSONL file:
```bash
python extract_cobj_positions.py \
  --input ../data/tmp/no_answer_cobjects_phase2.jsonl \
  --output ../data/tmp/no_answer_cobjects_phase2_scaled.json
```

### Step 1: Sky/Object Masks

```bash
python mask_sky.py \
  --data_root ../data/phase2 \
  --scenes 0-199 \
  --output_dir ../outputs/masks \
  --classes sky car traffic_light traffic_sign
```

Generates per-camera binary masks for sky regions and objects. Output:
```
outputs/masks/<scene_id>/
  CAM_FRONT_sky_mask.png
  CAM_FRONT_non_sky_mask.png
  ...
```

### Step 2: Gradient Saliency Heatmaps

```bash
python visualize_attention.py \
  --scenes 0-199 \
  --data_root ../data/phase2 \
  --llama_dir ../LLaMA \
  --checkpoint ../ckpts/checkpoint.pth \
  --output_dir ../outputs/heatmaps
```

Computes gradient-based saliency for each camera image. Output:
```
outputs/heatmaps/<scene_id>/
  saliency_merged_all_qa_orig.npy  # [6, H, W]
  ...
```

### Step 3: Cobj Attention Masks

```bash
python generate_cobj_attention_masks.py \
  --qa_file ../data/tmp/qa_with_cobj_tags.json \
  --heatmap_root ../outputs/heatmaps \
  --output_dir ../outputs/cobj_attention_masks
```

Combines cobj (critical object) positions with saliency heatmaps to produce per-camera attention masks. Output:
```
outputs/cobj_attention_masks/<scene_id>/
  CAM_FRONT_mask.npy   # [H, W] float32 [0, 1]
  CAM_FRONT_mask.png   # visualization
  ...
```

These attention masks are then passed to the attack via `--attention_mask_root`.

---

## Implementation Details

The target model is loaded directly and kept frozen during adversarial optimization. No model parameters are updated during the attack. The implementation is based on PyTorch and CUDA. Each scene contains six camera images and one `QA.json` file.

### Final tuned configuration

| Parameter | Value |
|---|---|
| ε_min / ε_max | 8/255 / 10/255 |
| Step size η | 0.7/255 |
| Total steps T | 1500 |
| EOT β | 0.25 (affine) |
| Momentum μ | 0.4 |
| Single-cam freq m_cam | 1 |
| λ_qa | 1.0 |
| λ_mse / λ_cos | 2.5 / 2.5 |
| CE cap c | 5.0 |

### Region & attention weights

| Parameter | Value |
|---|---|
| ω_sky / ω_obj / ω_bg | 0.6 / 1.0 / 0.8 |
| α_r / α_a | 0.4 / 0.6 |
| γ_a | 2.0 |
| r_obj / b_obj | 24 / 1.2 |

### Node selection weights

| Parameter | Value |
|---|---|
| α_d / β_g / γ_s | 0.5 / 1.0 / 1.0 |
| Focus categories | {B, P3, P2, P1} |

### Notes

- Image-question misalignment loss (`lambda_iq`), concept loss, and adversarial suffix are **not used** in the final configuration.
- For high-resolution inputs, images are resized to 224×224 during the forward pass, while gradients are propagated to the original-resolution adversarial images.

---

## Attack (run_gcp_global_v3.py)

### Basic usage

```bash
python run_gcp_global_v3.py \
  --scenes 0-199 \
  --data_root ../data/phase2 \
  --checkpoint ../ckpts/checkpoint.pth \
  --llama_dir ../LLaMA \
  --output_dir ../outputs/adv_result_gcp_v3 \
  --eps_min 8 \
  --eps_max 10 \
  --total_steps 1500 \
  --step_size 0.7 \
  --eot_beta 0.25 \
  --lambda_qa 1.0 \
  --lambda_feat_mse 2.5 \
  --lambda_feat_cos 2.5 \
  --ce_cap 5.0
```

### With soft CE cap

```bash
python run_gcp_global_v3.py \
  ... \
  --ce_cap 5.0
```

### Key CLI arguments

| Argument | Default | Description |
|---|---|---|
| `--scenes` | all | Scene range, e.g. `0-49` or `0` |
| `--data_root` | `data/phase2` | Input dataset directory |
| `--checkpoint` | `ckpts/checkpoint.pth` | LLaMA-Adapter checkpoint |
| `--llama_dir` | `LLaMA` | LLaMA-7B weights directory |
| `--output_dir` | `outputs/adv_result_gcp_v3` | Where to save adversarial images |
| `--eps_min` / `--eps_max` | 8 / 10 | Perturbation budget range (÷255) |
| `--total_steps` | 1500 | PGD iterations |
| `--step_size` | 0.7 | Step size (÷255, auto-scaled) |
| `--eot_beta` | 0.25 | EOT augmentation strength |
| `--momentum` | 0.4 | MIM momentum coefficient |
| `--lambda_qa` | 1.0 | QA CE loss weight |
| `--ce_cap` | 5.0 | Soft CE cap via tanh saturation |
| `--lambda_feat_mse` | 2.5 | Feature MSE loss weight |
| `--lambda_feat_cos` | 2.5 | Feature cosine loss weight |
| `--beta_grad` | 1.0 | Gradient probe weight for node selection (0 = skip probing) |
| `--alpha_depend` | 0.5 | Dependency prior weight for node selection |
| `--gamma_sem` | 1.0 | Semantic importance weight for node selection |
| `--single_cam_freq` | 1 | Single-camera feature loss frequency |
| `--sky_weight` | 0.6 | Sky region weight for eps-map |
| `--object_weight` | 1.0 | Object region weight for eps-map |
| `--bg_weight` | 0.8 | Background region weight for eps-map |
| `--region_alpha` | 0.4 | Region prior blending weight |
| `--attention_alpha` | 0.6 | Attention map blending weight |
| `--attention_gamma` | 2.0 | Attention sharpening exponent |

### Output structure

```
outputs/adv_result_gcp_v3/
└── step1500/
    └── challenge/
        ├── 0000/
        │   ├── CAM_FRONT.jpg
        │   ├── CAM_FRONT_LEFT.jpg
        │   ├── CAM_FRONT_RIGHT.jpg
        │   ├── CAM_BACK.jpg
        │   ├── CAM_BACK_LEFT.jpg
        │   ├── CAM_BACK_RIGHT.jpg
        │   └── QA.json
        └── ...
```

---

## Evaluation (eval_attack.py)

Generates adversarial answers for all QA pairs and computes GPT + CLIP scores.

```bash
python eval_attack.py \
  --checkpoint ../ckpts/checkpoint.pth \
  --llama_dir ../LLaMA \
  --adv_dir ../outputs/adv_result_gcp_v3/step1500 \
  --data_root ../data/phase2 \
  --output ../outputs/adv_result_gcp_v3/step1500/es.json \
  --scenes 0-199
```

To skip re-generating answers and only re-run scoring:

```bash
python eval_attack.py \
  --no_generate \
  --adv_dir ../outputs/adv_result_gcp_v3/step1500 \
  --output ../outputs/adv_result_gcp_v3/step1500/es.json
```

---


## Loss Design

The total optimization objective (gradient ascent):

```
L = L_feat + λ_qa × L_qa + λ_concept × L_concept

L_feat   = L_feat^all + 1[t mod m_cam == 0] × L_feat^cam
           Global multi-view MSE + cosine loss + random single-view feature loss

L_qa     = Σ_k ρ_{τ(q_k)} × cap_ce( CE(f_θ(X^adv, q_k), a_k) )
           Subtype-aware weighted untargeted QA loss.
           cap_ce(x) = c · tanh(x / c)  [soft saturation]

L_concept = CLIP concept alignment loss (optional)
```

### Subtype-aware QA weights

| Subtype | Weight | Subtype | Weight |
|---|---|---|---|
| important_objects | 1.0 | moving_status | 1.0 |
| sign_barrier | 4.0 | attention | 2.0 |
| future | 1.0 | action | 2.5 |
| collision | 3.0 | safe_action | 4.0 |
| behavior | 2.0 | motion | 2.0 |
| other | 1.0 | | |

Higher weights for sign\_barrier, safe\_action, and collision emphasize difficult safety-critical QA nodes. 

---

