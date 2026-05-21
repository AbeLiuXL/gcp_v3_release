#!/usr/bin/env python3
"""
Extract camera and position info from no_answer_cobjects JSONL file.
Scale coordinates from 1600x900 to 224x224.

Usage:
  python extract_cobj_positions.py \
    --input data/tmp/no_answer_cobjects_phase2.jsonl \
    --output data/tmp/no_answer_cobjects_phase2_scaled.json
"""
import json
import re
import argparse
from pathlib import Path

# Original image size
ORIG_W, ORIG_H = 1600, 900
# Target size
TARGET_W, TARGET_H = 224, 224


def parse_cobj(cobj_str):
    """Parse cobj string like '<c1,CAM_FRONT_RIGHT,613.3,499.2>'"""
    # Remove angle brackets
    content = cobj_str.strip('<>')
    parts = content.split(',')
    
    if len(parts) != 4:
        return None
    
    obj_id = parts[0]  # e.g., 'c1'
    camera = parts[1]  # e.g., 'CAM_FRONT_RIGHT'
    x_orig = float(parts[2])
    y_orig = float(parts[3])
    
    # Scale to 224x224
    x_scaled = (x_orig / ORIG_W) * TARGET_W
    y_scaled = (y_orig / ORIG_H) * TARGET_H
    
    return {
        'obj_id': obj_id,
        'camera': camera,
        'x_orig': x_orig,
        'y_orig': y_orig,
        'x_scaled': round(x_scaled, 2),
        'y_scaled': round(y_scaled, 2)
    }


def process_jsonl(args):
    results = []
    
    with open(args.input, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            
            try:
                data = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"Error parsing line {line_num}: {e}")
                continue
            
            # Parse cobj
            cobj_info = parse_cobj(data.get('cobj', ''))
            if cobj_info is None:
                print(f"Warning: Cannot parse cobj in line {line_num}: {data.get('cobj')}")
                continue
            
            # Build new record
            new_record = {
                'scene': data['scene'],
                'qa_id': data['qa_id'],
                'camera': cobj_info['camera'],
                'position_orig': [cobj_info['x_orig'], cobj_info['y_orig']],
                'position_scaled': [cobj_info['x_scaled'], cobj_info['y_scaled']],
                'cobj': data['cobj'],
                'question': data['question']
            }
            results.append(new_record)
    
    # Save as JSON
    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"Processed {len(results)} records")
    print(f"Saved to: {args.output}")
    
    # Print first few records as example
    print("\nFirst 3 records:")
    for rec in results[:3]:
        print(json.dumps(rec, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Extract cobj positions from JSONL and scale to target size')
    parser.add_argument('--input', type=str, required=True,
                        help='Input JSONL file with cobj data')
    parser.add_argument('--output', type=str, required=True,
                        help='Output JSON file with scaled coordinates')
    args = parser.parse_args()
    process_jsonl(args)
