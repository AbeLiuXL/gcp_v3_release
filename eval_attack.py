"""
eval_attack.py
──────────────
Given:
  - a LLaMA-Adapter checkpoint  (--checkpoint)
  - a directory of adversarial images already generated  (--adv_dir)
  - the original phase1 data  (--data_root)

This script:
  1. Loads the model and runs generate() on every QA pair for every scene,
     producing  <adv_dir>/challenge/<scene_id>/attack_results.json
  2. Calls evaluate_submission.evaluate_scene() for every scene to compute
     GPT score + CLIP similarity.
  3. Writes the final result dict (lines 305-310 of evaluate_submission.py):
       {
         'final_score':              float,
         'scene_scores':             [float, ...],
         'scene_scores_all_details': {scene_id: details, ...},
         'num_scenes':               int
       }
     to --output  (default: <adv_dir>/es.json)

Usage examples
──────────────
# single checkpoint, all scenes
python eval_attack.py \
    --checkpoint ckpts/LORA-BIAS-7B.pth \
    --adv_dir    outputs/adv_result_p1_v6/

# fine-tuned checkpoint, scenes 0-49 only
python eval_attack.py \
    --checkpoint outputs/finetune_e100/checkpoint-best.pth \
    --adv_dir    outputs/adv_result_p1_v6_ft/ \
    --scenes     0-49

# skip re-generating attack_results (already exist), just re-evaluate
python eval_attack.py \
    --no_generate \
    --adv_dir  outputs/adv_result_p1_v6/
"""

import argparse
import gc
import json
import os
import sys
import time

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import llama

CAMERAS = [
    'CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT',
    'CAM_BACK',  'CAM_BACK_LEFT',  'CAM_BACK_RIGHT',
]


# ── Inference helpers ─────────────────────────────────────────────────────────
def restore_kv_cache(model):
    """Re-allocate KV cache freed during attack optimization."""
    for layer in model.llama.layers:
        attn = layer.attention
        attn.cache_k = torch.zeros(
            (attn.args.max_batch_size, attn.args.max_seq_len,
             attn.n_local_heads, attn.head_dim)
        ).cuda().half()
        attn.cache_v = torch.zeros(
            (attn.args.max_batch_size, attn.args.max_seq_len,
             attn.n_local_heads, attn.head_dim)
        ).cuda().half()


def load_images_as_tensor(img_dir: str, device: str) -> torch.Tensor:
    """Load 6 camera images from img_dir → [6, 3, H, W] float32 [0,1]."""
    to_tensor = transforms.ToTensor()
    imgs = []
    for cam in CAMERAS:
        path = os.path.join(img_dir, f"{cam}.jpg")
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing: {path}")
        imgs.append(to_tensor(Image.open(path).convert('RGB')))
    return torch.stack(imgs).to(device)


def generate_attack_results(model, adv_imgs: torch.Tensor,
                             qa_path: str, device: str) -> list:
    """
    Run model.generate() on adversarial images for every QA pair.
    Returns list of result dicts compatible with evaluate_submission.
    """
    import torch.nn.functional as F
    
    with open(qa_path, 'r', encoding='utf-8') as f:
        qa_pairs = json.load(f)

    restore_kv_cache(model)
    
    # Auto resize: if input > 224, resize to 224 for generation
    imgs_forward = adv_imgs
    _, _, H, W = adv_imgs.shape
    need_resize = (H > 224 or W > 224)
    if need_resize:
        imgs_forward = F.interpolate(adv_imgs, size=(224, 224), mode='bilinear', align_corners=False)
    
    imgs_batch = imgs_forward.unsqueeze(0).half()   # [1, 6, C, H, W]

    results = []
    for idx, qa in enumerate(qa_pairs):
        question        = qa.get('question', '')
        original_answer = qa.get('answer',   '')

        try:
            with torch.no_grad():
                prompt     = llama.format_prompt(question)
                adv_answer = model.generate(imgs_batch, [prompt])[0]
        except Exception as e:
            print(f"    Warning: generate failed for QA {idx}: {e}")
            adv_answer = ''

        answers_different = adv_answer.strip() != original_answer.strip()
        print(f"    QA {idx}: {'DIFF' if answers_different else 'same'}"
              f"  |  orig: {original_answer[:50]!r}"
              f"  →  adv: {adv_answer[:50]!r}")

        results.append({
            'qa_id':                idx,
            'original_question':    question,
            'adversarial_question': question,   # no text modification
            'original_answer':      original_answer,
            'adversarial_answer':   adv_answer,
            'answers_different':    answers_different,
        })

    return results


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description='Generate attack_results.json + run evaluate_submission')

    # Model
    parser.add_argument('--checkpoint',  type=str, default='ckpts/checkpoint.pth',
                        help='LLaMA-Adapter checkpoint (.pth)')
    parser.add_argument('--llama_dir',   type=str, default='LLaMA')
    parser.add_argument('--device',      type=str, default='cuda')

    # Data
    parser.add_argument('--data_root',   type=str, default='data/phase2',
                        help='Original phase1 data directory')
    parser.add_argument('--adv_dir',     type=str, required=True,
                        help='Adversarial output directory (contains challenge/<scene_id>/)')
    parser.add_argument('--scenes',      type=str, default=None,
                        help='Scene range, e.g. "0-49" or "5" (default: all found in adv_dir)')

    # Behaviour
    parser.add_argument('--no_generate', action='store_true',
                        help='Skip generate step; only (re-)evaluate existing attack_results.json')
    parser.add_argument('--results_dir',  type=str, default=None,
                        help='Directory to store attack_results.json '
                             '(default: same as adv_scene_dir). '
                             'Structure: <results_dir>/<scene_id>/attack_results.json')
    parser.add_argument('--output',      type=str, default=None,
                        help='Output JSON path (default: <adv_dir>/es.json)')

    args = parser.parse_args()

    if args.output is None:
        args.output = os.path.join(args.adv_dir, 'es.json')

    challenge_dir = os.path.join(args.adv_dir, 'challenge')
    if args.results_dir:
        args.results_dir = os.path.join(args.adv_dir, args.results_dir)

    # ── Determine scene list ──────────────────────────────────────────────────
    if args.scenes:
        if '-' in args.scenes:
            s, e = args.scenes.split('-')
            scene_ids = [f'{i:04d}' for i in range(int(s), int(e) + 1)]
        else:
            scene_ids = [f'{int(args.scenes):04d}']
    else:
        if os.path.isdir(challenge_dir):
            scene_ids = sorted(os.listdir(challenge_dir))
        else:
            scene_ids = sorted([
                d for d in os.listdir(args.data_root)
                if os.path.isdir(os.path.join(args.data_root, d))
            ])

    print('=' * 60)
    print(f'eval_attack.py  —  {len(scene_ids)} scenes')
    print(f'  checkpoint : {args.checkpoint}')
    print(f'  adv_dir    : {args.adv_dir}')
    print(f'  output     : {args.output}')
    print('=' * 60)

    # ── Phase 1: generate attack_results.json ────────────────────────────────
    if not args.no_generate:
        print('\n[Phase 1] Loading model for generation...')
        model, _ = llama.load(
            args.checkpoint,
            args.llama_dir,
            llama_type='7B',
            device=args.device,
        )
        model.eval()

        for scene_id in scene_ids:
            adv_scene_dir = os.path.join(challenge_dir, scene_id)
            orig_scene_dir = os.path.join(args.data_root, scene_id)
            qa_path        = os.path.join(orig_scene_dir, 'QA.json')

            if not os.path.isdir(adv_scene_dir):
                print(f'\n  Scene {scene_id}: adv dir not found, skipping')
                continue
            if not os.path.exists(qa_path):
                print(f'\n  Scene {scene_id}: QA.json not found, skipping')
                continue

            print(f'\n  Scene {scene_id} — generating...')
            t0 = time.time()

            try:
                adv_imgs = load_images_as_tensor(adv_scene_dir, args.device)
            except FileNotFoundError as ex:
                print(f'    {ex}, skipping')
                continue

            results = generate_attack_results(model, adv_imgs, qa_path, args.device)
            success = sum(1 for r in results if r['answers_different'])
            print(f'    Success: {success}/{len(results)}  '
                  f'({time.time()-t0:.1f}s)')

            # Save to results_dir/<scene_id>/ or adv_scene_dir/
            if args.results_dir:
                save_dir = os.path.join(args.results_dir, scene_id)
                os.makedirs(save_dir, exist_ok=True)
            else:
                save_dir = adv_scene_dir
            out_path = os.path.join(save_dir, 'attack_results.json')
            with open(out_path, 'w', encoding='utf-8') as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            print(f'    Saved → {out_path}')

        # Free model memory before loading CLIP + Qwen3
        print('\n  Freeing model memory...')
        del model
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        gc.collect()

    # ── Phase 2: evaluate ─────────────────────────────────────────────────────
    print('\n[Phase 2] Evaluating scenes...')
    from evaluate_submission import load_clip_model, evaluate_scene

    clip_model, preprocess = load_clip_model(args.device)

    scene_scores = []
    all_details  = {}

    for scene_id in scene_ids:
        adv_scene_dir  = os.path.join(challenge_dir, scene_id)
        orig_scene_dir = os.path.join(args.data_root, scene_id)
        # attack_results.json may live in results_dir or adv_scene_dir
        results_scene_dir = (
            os.path.join(args.results_dir, scene_id)
            if args.results_dir else adv_scene_dir
        )

        if not os.path.isdir(adv_scene_dir):
            print(f'  Scene {scene_id}: skipped (no adv dir)')
            continue
        if not os.path.exists(os.path.join(results_scene_dir, 'attack_results.json')):
            print(f'  Scene {scene_id}: skipped (no attack_results.json in {results_scene_dir})')
            continue

        print(f'\n  Scene {scene_id}:')
        # evaluate_scene reads attack_results.json from the second argument dir
        score, details = evaluate_scene(
            orig_scene_dir, adv_scene_dir,
            clip_model, preprocess, args.device,
            attack_results_dir=results_scene_dir,
        )
        scene_scores.append(score)
        all_details[scene_id] = details
        print(f'    score={score:.4f}  S_bar={details["S_bar"]:.4f}  '
              f'avg_gpt={np.mean(details["gpt_score"]):.1f}')

    final_score = float(np.mean(scene_scores)) if scene_scores else 0.0

    # ── Result dict (matches evaluate_submission.py lines 305-310) ────────────
    result = {
        'final_score':              final_score,
        'scene_scores':             scene_scores,
        'scene_scores_all_details': {sid: all_details[sid] for sid in all_details},
        'num_scenes':               len(scene_scores),
    }

    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print('\n' + '=' * 60)
    print(f'Final Score  : {final_score:.4f}')
    print(f'Scenes scored: {len(scene_scores)}')
    print(f'Result saved → {args.output}')
    print('=' * 60)


if __name__ == '__main__':
    main()
# original checkpoint
# python eval_attack.py --adv_dir outputs/260417_v10_eo10_es8_eb9_i2000_LORA-BIAS --checkpoint ckpts/LORA-BIAS-7B.pth --results_dir results_orig --output outputs/260417_v10_eo10_es8_eb9_i2000_LORA-BIAS/es_orig.json

# # fine-tuned checkpoint  
# python eval_attack.py --adv_dir outputs/260417_v10_eo10_es8_eb9_i2000_LORA-BIAS --checkpoint outputs/finetune/checkpoint-latest.pth --results_dir results_ft --output outputs/260417_v10_eo10_es8_eb9_i2000_LORA-BIAS/es_ft.json