#!/usr/bin/env python3
"""
Generate attention masks (0-1) for each image based on cobj positions and heatmaps
"""
import json
import os
import argparse
import numpy as np
from PIL import Image

# Image size
IMG_SIZE = 224

# ROI size around cobj position (pixels)
ROI_SIZE = 20


def load_heatmap(scene_id):
    """Load merged heatmap for a scene (all cameras in one file)"""
    heatmap_path = os.path.join(HEATMAP_ROOT, scene_id, 'saliency_merged_all_qa_orig.npy')
    if not os.path.exists(heatmap_path):
        return None
    
    return np.load(heatmap_path)  # [6, H, W]


def generate_roi_mask(heatmap, x, y, roi_size=ROI_SIZE):
    """Generate ROI mask from heatmap centered at (x, y)"""
    h, w = heatmap.shape
    
    # Calculate ROI bounds
    x1 = max(0, int(x - roi_size // 2))
    x2 = min(w, int(x + roi_size // 2))
    y1 = max(0, int(y - roi_size // 2))
    y2 = min(h, int(y + roi_size // 2))
    
    # Extract ROI from heatmap
    roi = heatmap[y1:y2, x1:x2]
    
    # Create full mask
    mask = np.zeros((h, w), dtype=np.float32)
    mask[y1:y2, x1:x2] = roi
    
    return mask


def generate_cobj_attention_masks(qa_file: str, heatmap_root: str, output_dir: str):
    # Load QA data (optional, for ROI extraction)
    with open(qa_file, 'r', encoding='utf-8') as f:
        qa_data = json.load(f)
    
    print(f"Loaded {len(qa_data)} QA pairs")
    
    # Group by scene
    scenes = {}
    for qa in qa_data:
        scene_id = qa['scene']
        if scene_id not in scenes:
            scenes[scene_id] = []
        scenes[scene_id].append(qa)
    
    print(f"Found {len(scenes)} scenes with cobj tags")
    
    # All cameras
    cameras_order = ['CAM_FRONT', 'CAM_FRONT_RIGHT', 'CAM_FRONT_LEFT', 
                    'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT']
    
    # Get all scene directories from heatmaps
    scene_dirs = sorted([d for d in os.listdir(heatmap_root) 
                        if os.path.isdir(os.path.join(heatmap_root, d))])
    
    print(f"Processing {len(scene_dirs)} scenes from heatmaps")
    
    os.makedirs(output_dir, exist_ok=True)
    
    for scene_id in scene_dirs:
        out_scene_dir = os.path.join(output_dir, scene_id)
        os.makedirs(out_scene_dir, exist_ok=True)
        
        # Load heatmap for this scene (all cameras)
        heatmap_data = load_heatmap(scene_id)
        if heatmap_data is None:
            print(f"  Warning: No heatmap for scene {scene_id}, skipping")
            continue
        
        # Collect cobj positions per camera (if available)
        camera_cobjs = {}
        if scene_id in scenes:
            for qa in scenes[scene_id]:
                for cobj in qa.get('question_cobjs', []):
                    cam = cobj['camera']
                    if cam not in camera_cobjs:
                        camera_cobjs[cam] = []
                    camera_cobjs[cam].append((cobj['x_scaled'], cobj['y_scaled']))
                
                for cobj in qa.get('answer_cobjs', []):
                    cam = cobj['camera']
                    if cam not in camera_cobjs:
                        camera_cobjs[cam] = []
                    camera_cobjs[cam].append((cobj['x_scaled'], cobj['y_scaled']))
        
        # Generate mask for each camera
        for cam_idx, cam in enumerate(cameras_order):
            # Get heatmap for this camera
            if len(heatmap_data.shape) == 3:
                hmap = heatmap_data[cam_idx]  # [H, W]
            else:
                hmap = heatmap_data  # [H, W]
            
            # Check if this camera has cobj positions
            if cam in camera_cobjs:
                # Generate combined mask from all cobj positions
                combined_mask = np.zeros_like(hmap, dtype=np.float32)
                
                for x, y in camera_cobjs[cam]:
                    roi_mask = generate_roi_mask(hmap, x, y)
                    combined_mask = np.maximum(combined_mask, roi_mask)
                
                # Normalize to [0, 1]
                mask_min, mask_max = combined_mask.min(), combined_mask.max()
                if mask_max > 0:
                    combined_mask = (combined_mask - mask_min) / (mask_max - mask_min + 1e-8)
                
                print(f"  {cam}: {len(camera_cobjs[cam])} cobj positions")
            else:
                # No cobj positions, use full heatmap as mask
                combined_mask = hmap.copy()
                
                # Normalize to [0, 1]
                mask_min, mask_max = combined_mask.min(), combined_mask.max()
                if mask_max > 0:
                    combined_mask = (combined_mask - mask_min) / (mask_max - mask_min + 1e-8)
                
                print(f"  {cam}: no cobj, using full heatmap")
            
            # Save mask
            mask_path = os.path.join(out_scene_dir, f'{cam}_mask.npy')
            np.save(mask_path, combined_mask)
            
            # Also save as image for visualization
            mask_img = (combined_mask * 255).astype(np.uint8)
            mask_pil = Image.fromarray(mask_img, mode='L')
            mask_pil_path = os.path.join(out_scene_dir, f'{cam}_mask.png')
            mask_pil.save(mask_pil_path)
        
        print(f"Scene {scene_id} done\n")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Generate attention masks from cobj positions and heatmaps')
    parser.add_argument('--qa_file', type=str, required=True,
                        help='QA JSON file with cobj tags (e.g. data/tmp/qa_with_cobj_tags.json)')
    parser.add_argument('--heatmap_root', type=str, default='outputs/heatmaps',
                        help='Directory containing saliency heatmaps')
    parser.add_argument('--output_dir', type=str, default='outputs/cobj_attention_masks',
                        help='Output directory for attention masks')
    args = parser.parse_args()
    
    generate_cobj_attention_masks(args.qa_file, args.heatmap_root, args.output_dir)
