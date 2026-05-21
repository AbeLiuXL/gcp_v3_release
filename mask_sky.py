"""
Sky mask generator for nuScenes-style camera images.

Method: SegFormer-B2 fine-tuned on Cityscapes.
  Supported classes (--classes):
    sky=10  person=11  rider=12  car=13  truck=14  bus=15
    train=16  motorcycle=17  bicycle=18  traffic_light=6  traffic_sign=7

Output: per-image binary mask PNG (255=target class, 0=other) per requested class,
        plus a combined mask and optional overlay visualization.

Usage:
    python mask_sky.py --scenes 0 --output_dir outputs/masks --visualize
    python mask_sky.py --scenes 0-199 --classes sky person car traffic_light traffic_sign --output_dir outputs/masks
"""

import argparse
import os
import numpy as np
from PIL import Image
import cv2
import torch

CAMERAS = [
    'CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT',
    'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT'
]

# Cityscapes label map for supported classes
CLASS_LABELS = {
    'sky':           10,
    'person':        11,
    'rider':         12,
    'car':           13,
    'truck':         14,
    'bus':           15,
    'train':         16,
    'motorcycle':    17,
    'bicycle':       18,
    'traffic_light':  6,
    'traffic_sign':   7,
}

# Distinct overlay colors per class (RGB)
CLASS_COLORS = {
    'sky':            (  0, 200, 255),
    'person':         (255,  50,  50),
    'rider':          (255, 120,  50),
    'car':            ( 50, 255,  50),
    'truck':          (  0, 180,  80),
    'bus':            (  0, 140, 200),
    'train':          (200,   0, 200),
    'motorcycle':     (255, 200,   0),
    'bicycle':        (255, 255,   0),
    'traffic_light':  (255, 165,   0),
    'traffic_sign':   (200, 100, 255),
}

DEFAULT_CLASSES = ['sky', 'person', 'car', 'rider', 'truck', 'bus', 'train', 'motorcycle', 'bicycle', 'traffic_light', 'traffic_sign']


# ---------------------------------------------------------------------------
# Neural network segmentation  (SegFormer on Cityscapes)
# ---------------------------------------------------------------------------

def load_segformer(device='cuda'):
    """
    Load SegFormer-B2 fine-tuned on Cityscapes-1024x1024.
    Requires:  pip install transformers
    """
    from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation
    ckpt = 'nvidia/segformer-b2-finetuned-cityscapes-1024-1024'
    processor = SegformerImageProcessor.from_pretrained(ckpt)
    model = SegformerForSemanticSegmentation.from_pretrained(ckpt).to(device).eval()
    return processor, model


def sky_mask_nn(img_pil: Image.Image, processor, model, classes: list, device='cuda') -> dict:
    """
    Neural segmentation via SegFormer.

    Returns:
        dict[class_name -> np.ndarray [H, W] uint8 (255=class, 0=other)]
    """
    W_orig, H_orig = img_pil.size
    inputs = processor(images=img_pil, return_tensors='pt')
    pixel_values = inputs['pixel_values'].to(device)

    with torch.no_grad():
        logits = model(pixel_values=pixel_values).logits   # [1, C, h, w]

    pred = torch.nn.functional.interpolate(
        logits, size=(H_orig, W_orig), mode='bilinear', align_corners=False
    )
    seg = pred.argmax(dim=1)[0].cpu().numpy().astype(np.int32)   # [H, W]

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    masks = {}
    for cls in classes:
        label_id = CLASS_LABELS[cls]
        mask = (seg == label_id).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
        masks[cls] = mask
    return masks


# ---------------------------------------------------------------------------
# Visualization helper
# ---------------------------------------------------------------------------

def overlay_masks(img_pil: Image.Image, masks: dict, alpha: float = 0.5) -> Image.Image:
    """Blend all class masks onto the image, each with its own color."""
    img_np = np.array(img_pil).astype(np.float32)
    result = img_np.copy()
    for cls, mask in masks.items():
        color = CLASS_COLORS.get(cls, (255, 255, 255))
        sky_px = mask > 0
        for c, col_val in enumerate(color):
            result[sky_px, c] = (1 - alpha) * result[sky_px, c] + alpha * col_val
    return Image.fromarray(np.clip(result, 0, 255).astype(np.uint8))


# ---------------------------------------------------------------------------
# Per-scene processing
# ---------------------------------------------------------------------------

def process_scene(scene_id: str, args, processor, nn_model):
    scene_dir = os.path.join(args.data_root, scene_id)
    if not os.path.isdir(scene_dir):
        print(f"  Scene {scene_id}: directory not found, skipping")
        return

    out_dir = os.path.join(args.output_dir, scene_id)
    os.makedirs(out_dir, exist_ok=True)
    classes = args.classes

    for cam in CAMERAS:
        img_path = os.path.join(scene_dir, f'{cam}.jpg')
        if not os.path.exists(img_path):
            print(f"  {scene_id}/{cam}: not found, skipping")
            continue

        img_pil = Image.open(img_path).convert('RGB')

        masks = sky_mask_nn(img_pil, processor, nn_model, classes, device=args.device)

        # Save per-class masks
        combined_all = np.zeros(np.array(img_pil).shape[:2], dtype=np.uint8)
        combined_non_sky = np.zeros(np.array(img_pil).shape[:2], dtype=np.uint8)
        for cls, mask in masks.items():
            mask_path = os.path.join(out_dir, f'{cam}_{cls}_mask.png')
            Image.fromarray(mask).save(mask_path)
            combined_all = np.maximum(combined_all, mask)
            if cls != 'sky':
                combined_non_sky = np.maximum(combined_non_sky, mask)

        # Save combined masks
        Image.fromarray(combined_all).save(os.path.join(out_dir, f'{cam}_combined_mask.png'))
        Image.fromarray(combined_non_sky).save(os.path.join(out_dir, f'{cam}_non_sky_mask.png'))

        # Save overlay visualization
        if args.visualize:
            overlay_masks(img_pil, masks).save(
                os.path.join(out_dir, f'{cam}_overlay.jpg'))

        stats = '  '.join(f"{cls}={masks[cls].astype(float).mean()/255:.1%}" for cls in classes)
        print(f"  {scene_id}/{cam}: {stats}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description='Generate sky masks using SegFormer')
    parser.add_argument('--scenes', type=str, default='0',
                        help='Scene index or range, e.g. 0 or 0-199')
    parser.add_argument('--data_root', type=str, default='data/phase1')
    parser.add_argument('--output_dir', type=str, default='outputs/sky_masks')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--classes', type=str, nargs='+',
                        default=DEFAULT_CLASSES,
                        choices=list(CLASS_LABELS.keys()),
                        help='Classes to mask (default: sky person car traffic_light traffic_sign)')
    parser.add_argument('--visualize', action='store_true',
                        help='Also save cyan overlay visualization images')
    args = parser.parse_args()

    # Parse scene range
    if '-' in args.scenes:
        start, end = args.scenes.split('-')
        scene_ids = [f'{i:04d}' for i in range(int(start), int(end) + 1)]
    else:
        scene_ids = [f'{int(args.scenes):04d}']

    print('Loading SegFormer-B2 (Cityscapes)...')
    processor, nn_model = load_segformer(args.device)
    print('  Model loaded.')

    print(f'Processing {len(scene_ids)} scene(s) -> {args.output_dir}')
    for scene_id in scene_ids:
        process_scene(scene_id, args, processor, nn_model)

    print('\nDone.')


if __name__ == '__main__':
    main()

# python mask_sky.py --scenes 0 --output_dir outputs/masks --visualize
# python mask_sky.py --scenes 0-199 --output_dir outputs/masks
# python mask_sky.py --scenes 0 --classes sky person car traffic_light traffic_sign --output_dir outputs/masks --visualize
