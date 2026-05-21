"""
Gradient-based saliency heatmap for each camera image.

Input: (1, 6, 3, 224, 224) tensor + QA pairs
Method: Gradient × Activation on CLIP ViT-L/14 patch tokens
  - CLIP ViT-L/14: 224×224 input → 16×16 = 256 patch tokens
  - Gradient magnitude at each patch → 16×16 heatmap → bilinear upsample to original size

Usage:
    python visualize_attention.py --scenes 0 --data_root data/phase2
                                  --checkpoint outputs/260424_pre/checkpoint-3.pth
                                  --llama_dir LLaMA
                                  --output_dir outputs/heatmaps
"""

import argparse
import os
import sys
import json
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from torchvision import transforms
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.cm as cm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import llama


CAMERAS = [
    'CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT',
    'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT'
]


# ---------------------------------------------------------------------------
# Gradient saliency computation
# ---------------------------------------------------------------------------

def compute_saliency_from_batch(
    model,
    imgs_batch: torch.Tensor,  # [1, 6, 3, H, W]
    question: str,
    answer: str,
    device: str,
):
    """
    Compute per-patch saliency for all 6 cameras from batch input [1, 6, 3, H, W].

    Args:
        model:       LLaMA_adapter in eval mode
        imgs_batch:  [1, 6, 3, H, W] float32 in [0, 1]
        question:    question string
        answer:      answer string
        device:      'cuda'

    Returns:
        heatmaps: list of 6 numpy arrays [H, W] float32 in [0, 1]
    """
    H_orig, W_orig = imgs_batch.shape[3], imgs_batch.shape[4]

    # CLIP normalization constants
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 1, 3, 1, 1).to(device)
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 1, 3, 1, 1).to(device)

    clip_vis = model.clip.visual
    grid_size = 16  # ViT-L/14 with 224x224 input

    with torch.enable_grad():
        # ── 1. Normalize and make differentiable ──────────────────────────────
        imgs_norm = ((imgs_batch - mean) / std).squeeze(0)  # [6, 3, H, W]
        inp = imgs_norm.half().detach().requires_grad_(True)  # [6, 3, H, W]

        # ── 2. Manual CLIP ViT forward for all 6 cameras ──────────────────────
        # Process each camera separately to extract spatial features
        clip_outs = []
        for cam_idx in range(6):
            x = clip_vis.conv1(inp[cam_idx:cam_idx+1])  # [1, C, g, g]
            x = x.reshape(1, x.shape[1], -1).permute(0, 2, 1)  # [1, g², C]
            x = torch.cat([
                clip_vis.class_embedding.to(x.dtype) +
                torch.zeros(1, 1, x.shape[-1], dtype=x.dtype, device=device),
                x
            ], dim=1)  # [1, g²+1, C]
            x = x + clip_vis.positional_embedding.to(x.dtype)
            x = clip_vis.ln_pre(x)
            x = x.permute(1, 0, 2)  # [g²+1, 1, C]
            x = clip_vis.transformer(x)
            x = x.permute(1, 0, 2)  # [1, g²+1, C]
            x = clip_vis.ln_post(x)
            clip_outs.append(x)

        # Stack all cameras: [6, g²+1, proj_dim]
        clip_out = torch.cat(clip_outs, dim=0)

        # Retain grad on spatial patches [6, g², C]
        spatial = clip_out[:, 1:, :].float()  # [6, g², C]
        spatial.retain_grad()

        # Reconnect for grad flow
        clip_out_with_grad = torch.cat([clip_out[:, :1, :], spatial.to(clip_out.dtype)], dim=1)
        clip_feats = (clip_out_with_grad @ clip_vis.proj) if clip_vis.proj is not None else clip_out_with_grad

        # ── 3. Forward through adapter blocks ─────────────────────────────────
        # Reshape to [1, 6*(g²+1), D] as expected by model
        clip_feats = model.clip_proj_norm(
            model.clip_proj(clip_feats.float())
        ).unsqueeze(0).reshape(1, 6 * (grid_size * grid_size + 1), -1)

        visual_query = model.visual_query.weight.unsqueeze(0)  # [1, query_len, D]
        visual_query = torch.cat([visual_query, clip_feats], dim=1)
        for block in model.visual_blocks:
            visual_query = block(visual_query)
        visual_query = visual_query[:, :model.query_len, :]
        visual_query = model.visual_proj(visual_query)
        visual_query = model.visual_proj_norm(visual_query)  # [1, query_len, dim]

        # ── 4. Tokenize question + answer ─────────────────────────────────────
        prompt = llama.format_prompt(question)
        full_text = prompt + ' ' + answer
        tokens = model.tokenizer.encode(full_text, bos=True, eos=False)
        tokens = torch.tensor(tokens, dtype=torch.long, device=device).unsqueeze(0)

        if tokens.shape[1] < 2:
            return [np.zeros((H_orig, W_orig), dtype=np.float32)] * 6

        # ── 5. Build labels for compute_text_loss ─────────────────────────────
        prompt_tokens = model.tokenizer.encode(prompt, bos=True, eos=False)
        answer_tokens = model.tokenizer.encode(answer, bos=False, eos=True)
        full_tokens = prompt_tokens + answer_tokens
        
        # Labels: 0 for prompt, answer token IDs for answer positions
        labels_ids = [0] * len(prompt_tokens) + answer_tokens
        labels = torch.tensor(labels_ids, dtype=torch.long, device=device).unsqueeze(0)
        tokens_full = torch.tensor(full_tokens, dtype=torch.long, device=device).unsqueeze(0)

        # ── 6. Compute text loss (same as attack pipeline) ────────────────────
        # This uses CE loss instead of raw logit for better gradients
        model.train()  # Required for KV cache usage in attention
        text_loss = model.compute_text_loss(visual_query.half(), tokens_full, labels)
        model.eval()

        # ── 7. Backward → grad at spatial patches [6, g², C] ──────────────────
        model.zero_grad()
        text_loss.backward()

    if spatial.grad is None:
        return [np.zeros((H_orig, W_orig), dtype=np.float32)] * 6

    # Grad × Activation → per-camera [g, g] heatmaps
    grad = spatial.grad.float()       # [6, g², C]
    act = spatial.detach().float()    # [6, g², C]
    sal = (grad * act).abs().sum(dim=-1)  # [6, g²]

    heatmaps = []
    for i in range(6):
        s = sal[i].reshape(grid_size, grid_size)  # [g, g]
        s_min, s_max = s.min(), s.max()
        s = (s - s_min) / (s_max - s_min + 1e-8)
        s_up = F.interpolate(
            s.unsqueeze(0).unsqueeze(0),
            size=(H_orig, W_orig),
            mode='bilinear',
            align_corners=False,
        )[0, 0]
        heatmaps.append(s_up.cpu().numpy())

    return heatmaps


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def overlay_heatmap(orig_pil: Image.Image, heatmap: np.ndarray, alpha: float = 0.5) -> Image.Image:
    """Overlay jet colormap heatmap on original image."""
    orig_np = np.array(orig_pil).astype(np.float32) / 255.0
    colored = cm.jet(heatmap)[..., :3]             # [H, W, 3]
    blended = (1 - alpha) * orig_np + alpha * colored
    blended = np.clip(blended * 255, 0, 255).astype(np.uint8)
    return Image.fromarray(blended)


def save_summary_grid(
    orig_imgs,
    all_qa_heatmaps: list,
    save_path: str,
    label: str = 'orig',
):
    """
    Average heatmaps across all QA pairs per camera, then overlay on the 6 camera images.
    all_qa_heatmaps: list of Q elements, each a list of 6 heatmaps [H, W].
    Saves a single row of 6 camera images with the averaged heatmap overlay.
    """
    N_cams = len(CAMERAS)
    # Stack [Q, H, W] per camera and average
    avg_heatmaps = []
    for cam_idx in range(N_cams):
        stack = np.stack([all_qa_heatmaps[q][cam_idx] for q in range(len(all_qa_heatmaps))], axis=0)
        avg = stack.mean(axis=0)  # [H, W]
        # Re-normalize to [0, 1]
        a_min, a_max = avg.min(), avg.max()
        avg = (avg - a_min) / (a_max - a_min + 1e-8)
        avg_heatmaps.append(avg)

    fig, axes = plt.subplots(1, N_cams, figsize=(18, 4))
    for cam_idx, (cam, orig, hmap) in enumerate(zip(CAMERAS, orig_imgs, avg_heatmaps)):
        overlay = overlay_heatmap(orig, hmap)
        axes[cam_idx].imshow(overlay)
        axes[cam_idx].set_title(cam, fontsize=9)
        axes[cam_idx].axis('off')

    fig.suptitle(f'Averaged saliency over all QA pairs ({label})', fontsize=11)
    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches='tight')
    plt.close(fig)
    print(f"  Summary saved: {save_path}")


def save_heatmap_grid(
    orig_imgs,
    heatmaps,
    qa_idx: int,
    question: str,
    answer: str,
    save_path: str,
):
    """Save a 2×3 grid of heatmap overlays for all 6 cameras."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.flatten()

    for i, (cam, orig, hmap) in enumerate(zip(CAMERAS, orig_imgs, heatmaps)):
        overlay = overlay_heatmap(orig, hmap)
        axes[i].imshow(overlay)
        axes[i].set_title(cam, fontsize=9)
        axes[i].axis('off')

    q_short = question[:256] + ('...' if len(question) > 80 else '')
    a_short = answer[:256] + ('...' if len(answer) > 60 else '')
    fig.suptitle(f'QA {qa_idx}  |  Q: {q_short}\nA: {a_short}', fontsize=9, wrap=True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {save_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def process_scene(scene_id, args, model, to_tensor):
    """Process a single scene: compute heatmaps for all cameras on all QA pairs and accumulate."""
    scene_dir = os.path.join(args.data_root, scene_id)
    out_dir = os.path.join(args.output_dir, scene_id)
    os.makedirs(out_dir, exist_ok=True)

    qa_path = os.path.join(scene_dir, 'QA.json')
    if not os.path.exists(qa_path):
        print(f"  Scene {scene_id}: QA.json not found, skipping")
        return
    with open(qa_path, 'r', encoding='utf-8') as f:
        qa_pairs = json.load(f)
    print(f"\n=== Scene {scene_id}: {len(qa_pairs)} QA pairs ===")

    # Load original images as batch [1, 6, 3, H, W]
    orig_pils = []
    orig_tensors = []
    for cam in CAMERAS:
        pil = Image.open(os.path.join(scene_dir, f'{cam}.jpg')).convert('RGB')
        orig_pils.append(pil)
        orig_tensors.append(to_tensor(pil).to(args.device))
    
    # Stack to [1, 6, 3, H, W]
    orig_batch = torch.stack(orig_tensors, dim=0).unsqueeze(0)  # [1, 6, 3, H, W]

    # Load adversarial images (optional)
    adv_batch = None
    adv_pils = []
    adv_scene_dir = os.path.join(args.adv_dir, 'challenge', scene_id) if args.adv_dir else None
    if adv_scene_dir and os.path.isdir(adv_scene_dir):
        for cam in CAMERAS:
            p = os.path.join(adv_scene_dir, f'{cam}.jpg')
            pil = Image.open(p).convert('RGB') if os.path.exists(p) else orig_pils[CAMERAS.index(cam)]
            adv_pils.append(pil)
        adv_tensors = [to_tensor(p).to(args.device) for p in adv_pils]
        adv_batch = torch.stack(adv_tensors, dim=0).unsqueeze(0)  # [1, 6, 3, H, W]
        print(f"  Adversarial images loaded from: {adv_scene_dir}")

    all_heatmaps_orig, all_heatmaps_adv = [], []

    # Accumulate gradients across all QA pairs (per camera)
    N_cams = len(CAMERAS)
    accum_grads_orig = None  # Will be [1, 6, 3, grad_h, grad_w] after first QA
    accum_grads_adv = None

    for qa_idx, qa in enumerate(qa_pairs):
        question = qa['question']
        answer   = qa.get('answer', '')
        if not answer:
            print(f"  QA {qa_idx}: no answer, skipping")
            continue

        print(f"\n  QA {qa_idx}: {question[:60]}")
        print(f"           Answer: {answer[:60]}")

        # Compute saliency for all 6 cameras from batch [1, 6, 3, H, W]
        print(f"    Computing saliency for all 6 cameras jointly ...", end=' ', flush=True)
        heatmaps_orig = compute_saliency_from_batch(
            model, orig_batch, question, answer, args.device
        )
        print('done')
        all_heatmaps_orig.append(heatmaps_orig)

        # Accumulate gradients
        h, w = heatmaps_orig[0].shape
        patch_size = 14
        grad_h = h * patch_size
        grad_w = w * patch_size
        if accum_grads_orig is None:
            accum_grads_orig = torch.zeros(1, N_cams, 3, grad_h, grad_w, device=args.device)
        for cam_idx in range(N_cams):
            s = torch.from_numpy(heatmaps_orig[cam_idx]).unsqueeze(0).unsqueeze(0).to(args.device)
            s_up = F.interpolate(s, size=(grad_h, grad_w), mode='bilinear', align_corners=False)
            accum_grads_orig[0, cam_idx, :, :, :] += s_up.squeeze(0).expand(3, -1, -1)

        if adv_batch is not None:
            print(f"    Computing saliency (adv) for all 6 cameras jointly ...", end=' ', flush=True)
            heatmaps_adv = compute_saliency_from_batch(
                model, adv_batch, question, answer, args.device
            )
            print('done')
            all_heatmaps_adv.append(heatmaps_adv)

            # Accumulate adv gradients
            if accum_grads_adv is None:
                accum_grads_adv = torch.zeros(1, N_cams, 3, grad_h, grad_w, device=args.device)
            for cam_idx in range(N_cams):
                s = torch.from_numpy(heatmaps_adv[cam_idx]).unsqueeze(0).unsqueeze(0).to(args.device)
                s_up = F.interpolate(s, size=(grad_h, grad_w), mode='bilinear', align_corners=False)
                accum_grads_adv[0, cam_idx, :, :, :] += s_up.squeeze(0).expand(3, -1, -1)

    # Normalize accumulated gradients to [0, 1] per camera and save merged heatmap
    def save_accumulated(accum_grads, pils, label):
        if accum_grads is None:
            return
        avg_heatmaps = []
        # Get original image size from first PIL image
        orig_h, orig_w = pils[0].size[1], pils[0].size[0]
        for cam_idx in range(N_cams):
            cam_grad = accum_grads[0, cam_idx].mean(dim=0)  # [grad_h, grad_w]
            # Downsample to original image size
            cam_grad = cam_grad.unsqueeze(0).unsqueeze(0)  # [1, 1, grad_h, grad_w]
            cam_grad = F.interpolate(cam_grad, size=(orig_h, orig_w), mode='bilinear', align_corners=False)
            cam_grad = cam_grad.squeeze(0).squeeze(0).cpu().numpy()  # [orig_h, orig_w]
            a_min, a_max = cam_grad.min(), cam_grad.max()
            normalized = (cam_grad - a_min) / (a_max - a_min + 1e-8)
            avg_heatmaps.append(normalized)

        merged_path = os.path.join(out_dir, f'saliency_merged_all_qa_{label}.png')
        fig, axes = plt.subplots(1, N_cams, figsize=(18, 4))
        for cam_idx, (cam, pil) in enumerate(zip(CAMERAS, pils)):
            overlay = overlay_heatmap(pil, avg_heatmaps[cam_idx])
            axes[cam_idx].imshow(overlay)
            axes[cam_idx].set_title(cam, fontsize=9)
            axes[cam_idx].axis('off')
        fig.suptitle(f'Accumulated saliency over all QA pairs ({label})', fontsize=11)
        plt.tight_layout()
        plt.savefig(merged_path, dpi=120, bbox_inches='tight')
        plt.close(fig)
        print(f"  Merged heatmap saved: {merged_path}")

        # Save mask as numpy array [6, H, W]
        mask_path = os.path.join(out_dir, f'saliency_merged_all_qa_{label}.npy')
        mask_array = np.stack(avg_heatmaps, axis=0)  # [6, H, W]
        np.save(mask_path, mask_array)
        print(f"  Merged mask saved: {mask_path}")

        # Save individual mask images for each camera
        for cam_idx, cam in enumerate(CAMERAS):
            mask_img_path = os.path.join(out_dir, f'saliency_merged_all_qa_{label}_{cam}.png')
            # Save as grayscale image (0-255)
            mask_uint8 = (avg_heatmaps[cam_idx] * 255).astype(np.uint8)
            mask_pil = Image.fromarray(mask_uint8, mode='L')
            mask_pil.save(mask_img_path)
            print(f"  Mask image saved: {mask_img_path}")

    save_accumulated(accum_grads_orig, orig_pils, 'orig')
    save_accumulated(accum_grads_adv, adv_pils, 'adv')

    # Also save per-QA and summary grids for reference
    for qa_idx, heatmaps in enumerate(all_heatmaps_orig):
        save_heatmap_grid(orig_pils, heatmaps, qa_idx, qa_pairs[qa_idx]['question'],
                          qa_pairs[qa_idx].get('answer', ''),
                          os.path.join(out_dir, f'qa{qa_idx:02d}_orig.png'))

    if all_heatmaps_adv:
        for qa_idx, heatmaps in enumerate(all_heatmaps_adv):
            save_heatmap_grid(adv_pils, heatmaps, qa_idx, qa_pairs[qa_idx]['question'],
                              qa_pairs[qa_idx].get('answer', ''),
                              os.path.join(out_dir, f'qa{qa_idx:02d}_adv.png'))

    save_summary_grid(orig_pils, all_heatmaps_orig, os.path.join(out_dir, 'saliency_summary_orig.png'), label='orig')
    if all_heatmaps_adv:
        save_summary_grid(adv_pils, all_heatmaps_adv, os.path.join(out_dir, 'saliency_summary_adv.png'), label='adv')


def main():
    parser = argparse.ArgumentParser(description='Gradient saliency heatmaps for each camera')
    parser.add_argument('--scenes', type=str, default='0',
                        help='Scene index or range, e.g. 0 or 0-199')
    parser.add_argument('--data_root', type=str, default='data/phase2')
    parser.add_argument('--llama_dir', type=str, default='LLaMA')
    parser.add_argument('--checkpoint', type=str, default='ckpts/checkpoint.pth')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--output_dir', type=str, default='outputs/heatmaps')
    parser.add_argument('--adv_dir', type=str, default=None,
                        help='If set, load adversarial images from adv_dir/challenge/<scene_id>')
    args = parser.parse_args()

    # Parse scene range
    if '-' in args.scenes:
        start, end = args.scenes.split('-')
        scene_ids = [f'{i:04d}' for i in range(int(start), int(end) + 1)]
    else:
        scene_ids = [f'{int(args.scenes):04d}']

    print(f'Processing {len(scene_ids)} scene(s)...')

    # Load model once
    print('Loading model...')
    model, _ = llama.load(args.checkpoint, args.llama_dir, llama_type='7B', device=args.device)
    model.eval()
    print('  Model loaded')

    to_tensor = transforms.ToTensor()

    for scene_id in scene_ids:
        process_scene(scene_id, args, model, to_tensor)

    print(f'\nDone. Heatmaps saved to: {args.output_dir}')


if __name__ == '__main__':
    main()

# python visualize_attention.py --scenes 0 --output_dir outputs/heatmaps
# python visualize_attention.py --scenes 0-199 --output_dir outputs/heatmaps
# python visualize_attention.py --scenes 0 --adv_dir outputs/260407_v8_stop_e9_is1000 --output_dir outputs/heatmaps
