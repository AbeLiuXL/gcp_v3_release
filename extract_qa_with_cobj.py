#!/usr/bin/env python3
"""
Extract QA pairs containing cobj tags like <c1,CAM_BACK,842.5,470.8>
from all scene QA.json files.

Usage:
  python extract_qa_with_cobj.py \
    --qa_root data/phase2 \
    --output data/tmp/qa_with_cobj_tags.json
"""
import json
import re
import os
import argparse
from pathlib import Path

# Original image size
ORIG_W, ORIG_H = 1600, 900
# Target size
TARGET_W, TARGET_H = 224, 224

# Pattern to match cobj tags like <c1,CAM_FRONT_RIGHT,613.3,499.2>
COBJ_PATTERN = r'<c\d+,([A-Z_]+),([\d.]+),([\d.]+)>'


def parse_cobj_tags(text):
    """Extract all cobj tags from text"""
    matches = re.findall(COBJ_PATTERN, text)
    results = []
    for camera, x_str, y_str in matches:
        x_orig = float(x_str)
        y_orig = float(y_str)
        
        # Scale to 224x224
        x_scaled = (x_orig / ORIG_W) * TARGET_W
        y_scaled = (y_orig / ORIG_H) * TARGET_H
        
        results.append({
            'camera': camera,
            'x_orig': x_orig,
            'y_orig': y_orig,
            'x_scaled': round(x_scaled, 2),
            'y_scaled': round(y_scaled, 2)
        })
    return results


def extract_qa_with_cobj(qa_root: str, output_file: str):
    results = []
    scene_dirs = sorted([d for d in os.listdir(qa_root) if os.path.isdir(os.path.join(qa_root, d))])
    
    print(f"Found {len(scene_dirs)} scenes")
    
    for scene_id in scene_dirs:
        qa_path = os.path.join(qa_root, scene_id, 'QA.json')
        if not os.path.exists(qa_path):
            continue
        
        with open(qa_path, 'r', encoding='utf-8') as f:
            qa_pairs = json.load(f)
        
        for qa_idx, qa in enumerate(qa_pairs):
            question = qa.get('question', '')
            answer = qa.get('answer', '')
            
            # Check if question contains cobj tags
            question_cobjs = parse_cobj_tags(question)
            if not question_cobjs:
                continue
            
            # Check if answer contains cobj tags
            answer_cobjs = parse_cobj_tags(answer)
            
            # Build record
            record = {
                'scene': scene_id,
                'qa_idx': qa_idx,
                'question': question,
                'answer': answer,
                'question_cobjs': question_cobjs,
                'answer_cobjs': answer_cobjs
            }
            results.append(record)
    
    # Save results
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\nExtracted {len(results)} QA pairs with cobj tags")
    print(f"Saved to: {output_file}")
    
    # Print statistics
    scenes_with_cobj = len(set(r['scene'] for r in results))
    print(f"Scenes with cobj tags: {scenes_with_cobj}")
    
    # Count cameras
    camera_count = {}
    for r in results:
        for cobj in r['question_cobjs']:
            cam = cobj['camera']
            camera_count[cam] = camera_count.get(cam, 0) + 1
    
    print("\nCamera distribution:")
    for cam, count in sorted(camera_count.items()):
        print(f"  {cam}: {count}")
    
    # Print first few examples
    print("\nFirst 3 examples:")
    for rec in results[:3]:
        print(f"\nScene {rec['scene']}, QA {rec['qa_idx']}:")
        print(f"  Q: {rec['question'][:100]}...")
        print(f"  A: {rec['answer'][:100]}...")
        print(f"  Question cobjs: {rec['question_cobjs']}")
        if rec['answer_cobjs']:
            print(f"  Answer cobjs: {rec['answer_cobjs']}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Extract QA pairs with cobj tags from scene QA.json files')
    parser.add_argument('--qa_root', type=str, default='data/phase2',
                        help='Root directory containing scene folders with QA.json')
    parser.add_argument('--output', type=str, default='data/tmp/qa_with_cobj_tags.json',
                        help='Output JSON file path')
    args = parser.parse_args()
    extract_qa_with_cobj(args.qa_root, args.output)
