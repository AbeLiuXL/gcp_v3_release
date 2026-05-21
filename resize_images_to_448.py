#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
resize_images.py
================
Resize all images to a target size (224x224 or 448x448).

This script processes all scenes in a dataset directory and resizes
each camera image to the specified target size using LANCZOS interpolation.

Usage:
  # Resize to 448x448 (upscale)
  python resize_images_to_448.py \
    --input_dir data/phase2 \
    --output_dir data/phase2_448 \
    --target_size 448 \
    --scenes 0-199

  # Resize to 224x224 (downscale)
  python resize_images_to_448.py \
    --input_dir data/phase2_448 \
    --output_dir data/phase2_224 \
    --target_size 224 \
    --scenes 0-199

  # Auto-detect: resize to opposite size
  python resize_images_to_448.py \
    --input_dir data/phase2 \
    --output_dir data/phase2_resized \
    --target_size auto
"""

import argparse
import os
import shutil
from PIL import Image
from tqdm import tqdm


CAMERAS = [
    'CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT',
    'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT',
]


def detect_input_size(input_dir, scene_id):
    """Detect the size of images in a sample scene."""
    src_scene_dir = os.path.join(input_dir, scene_id)
    if not os.path.isdir(src_scene_dir):
        return None
    
    for cam in CAMERAS:
        img_path = os.path.join(src_scene_dir, f'{cam}.jpg')
        if os.path.exists(img_path):
            img = Image.open(img_path)
            return img.size  # (width, height)
    return None


def resize_image(img_path, output_path, target_size):
    """Resize a single image to target_size using LANCZOS interpolation."""
    img = Image.open(img_path).convert('RGB')
    img_resized = img.resize(target_size, Image.Resampling.LANCZOS)
    img_resized.save(output_path, quality=95)


def parse_scenes(scenes_arg, input_dir):
    """Parse scene range or infer from directory."""
    if scenes_arg:
        if '-' in scenes_arg:
            s, e = scenes_arg.split('-')
            return [f'{i:04d}' for i in range(int(s), int(e) + 1)]
        else:
            return [f'{int(scenes_arg):04d}']
    
    # Infer from input directory
    if os.path.isdir(input_dir):
        return sorted([
            d for d in os.listdir(input_dir)
            if os.path.isdir(os.path.join(input_dir, d)) and d.isdigit()
        ])
    return []


def main():
    parser = argparse.ArgumentParser(description='Resize images to target size (224 or 448)')
    parser.add_argument('--input_dir', type=str, default='/home/lxl/Projects/08Attack_VLM/AdvDriveLM/outputs/260513_gcp_V3_448_e7-10-eot025_s1500ss07_lq01/step1500/challenge',
                        help='Input dataset directory (e.g., data/phase2)')
    parser.add_argument('--output_dir', type=str, default="/home/lxl/Projects/08Attack_VLM/AdvDriveLM/outputs/260513_gcp_V3_448_e7-10-eot025_s1500ss07_lq01/step1500_224/challenge",
                        help='Output directory (default: auto-generated based on target size)')
    parser.add_argument('--target_size', type=str, default='224',
                        help='Target size: 224, 448, or "auto" to flip current size (default: 448)')
    parser.add_argument('--scenes', type=str, default="0-199",
                        help='Scene range, e.g. "0-199" (default: all scenes in input_dir)')
    parser.add_argument('--copy_qa', action='store_true', default=True,
                        help='Also copy QA.json and other files (default: True)')
    args = parser.parse_args()

    # Detect input size from first scene
    scene_ids_temp = parse_scenes(args.scenes, args.input_dir)
    if not scene_ids_temp:
        print('Error: No scenes found.')
        return
    
    input_size = detect_input_size(args.input_dir, scene_ids_temp[0])
    if input_size is None:
        print('Error: Cannot detect input image size.')
        return
    
    input_h = input_size[1]  # height
    print('=' * 70)
    print('Resize Images')
    print('=' * 70)
    print(f'  Input:  {args.input_dir}')
    print(f'  Detected input size: {input_h}x{input_h}')
    
    # Determine target size
    if args.target_size == 'auto':
        # Auto: flip between 224 and 448
        target_h = 224 if input_h > 224 else 448
        print(f'  Auto mode: {input_h}x{input_h} -> {target_h}x{target_h}')
    else:
        target_h = int(args.target_size)
        assert target_h in [224, 448], f"Target size must be 224, 448, or 'auto', got {target_h}"
    
    TARGET_SIZE = (target_h, target_h)
    
    # Auto-generate output dir if not specified
    if args.output_dir is None:
        if target_h == 448:
            args.output_dir = args.input_dir.rstrip('/') + '_448'
        else:
            args.output_dir = args.input_dir.rstrip('/') + '_224'
    
    print(f'  Output: {args.output_dir}')
    print(f'  Target size: {TARGET_SIZE[0]}x{TARGET_SIZE[1]}')
    
    if not os.path.isdir(args.input_dir):
        print(f'Error: Input directory not found: {args.input_dir}')
        return

    # Parse scenes
    scene_ids = parse_scenes(args.scenes, args.input_dir)
    if not scene_ids:
        print('Error: No scenes found.')
        return
    print(f'  Scenes: {len(scene_ids)} ({scene_ids[0]} - {scene_ids[-1]})')

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Process each scene
    total_images = 0
    skipped_scenes = []

    for scene_id in tqdm(scene_ids, desc='Processing scenes'):
        src_scene_dir = os.path.join(args.input_dir, scene_id)
        dst_scene_dir = os.path.join(args.output_dir, scene_id)

        if not os.path.isdir(src_scene_dir):
            skipped_scenes.append(scene_id)
            continue

        os.makedirs(dst_scene_dir, exist_ok=True)

        # Resize camera images
        for cam in CAMERAS:
            src_img = os.path.join(src_scene_dir, f'{cam}.jpg')
            dst_img = os.path.join(dst_scene_dir, f'{cam}.jpg')

            if os.path.exists(src_img):
                resize_image(src_img, dst_img, TARGET_SIZE)
                total_images += 1
            else:
                print(f'\n  Warning: {scene_id}/{cam}.jpg not found')

        # Copy QA.json and other files
        if args.copy_qa:
            # Copy all non-image files (QA.json, etc.)
            for fname in os.listdir(src_scene_dir):
                src_file = os.path.join(src_scene_dir, fname)
                dst_file = os.path.join(dst_scene_dir, fname)
                if os.path.isfile(src_file) and not fname.endswith('.jpg'):
                    shutil.copy2(src_file, dst_file)

    # Summary
    print(f'\n{"=" * 70}')
    print(f'Resize completed!')
    print(f'  Total images resized: {total_images}')
    print(f'  Total scenes processed: {len(scene_ids) - len(skipped_scenes)} / {len(scene_ids)}')
    if skipped_scenes:
        print(f'  Skipped scenes: {skipped_scenes[:10]}{"..." if len(skipped_scenes)>10 else ""}')
    print(f'  Output directory: {args.output_dir}')
    print(f'  Conversion: {input_h}x{input_h} -> {TARGET_SIZE[0]}x{TARGET_SIZE[1]}')


if __name__ == '__main__':
    main()
