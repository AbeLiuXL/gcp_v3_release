"""
merge_best_scenes.py
====================
Given multiple es.json evaluation files (produced by evaluate_submission.py),
pick the best-scoring adversarial scene from any submission for each scene ID,
then assemble a merged challenge/ directory.

Supports baseline-aware selection with min_gain and S_bar protection.

Each es.json must sit inside its submission root, e.g.:
    outputs/run_A/es.json  →  images at outputs/run_A/challenge/<scene_id>/

Score source priority:
  1. `scene_scores_all_details` dict  (keyed by scene_id)  — preferred
  2. `scene_scores` list  +  scene IDs inferred from sorted challenge/ dirs

Usage:
  # Simple merge (best score wins)
  python merge_best_scenes.py \\
      --es  outputs/run_A/es.json  outputs/run_B/es.json  outputs/run_C/es.json \\
      --output  outputs/merged_best

  # Baseline-aware merge with protection
  python merge_best_scenes.py \\
      --es  outputs/v3_base/es.json  outputs/v3_reweight/es.json  outputs/v3_forbidden/es.json \\
      --baseline  v3_base \\
      --min_gain  2.0 \\
      --max_sbar_drop  0.015 \\
      --output  outputs/merged_best

  # Optionally specify scenes to include (default: 0000-0199)
  python merge_best_scenes.py \\
      --es  outputs/run_A/es.json  outputs/run_B/es.json \\
      --output  outputs/merged_best \\
      --scenes  0-49

  # Create zip after merging
  python merge_best_scenes.py \\
      --es  outputs/run_A/es.json  outputs/run_B/es.json \\
      --output  outputs/merged_best \\
      --zip  outputs/merged_best.zip
"""

import argparse
import os
import json
import shutil
import zipfile
import numpy as np


CAMERAS = [
    'CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT',
    'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT',
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_es_json(es_path: str):
    """
    Load an es.json and return (submission_root, score_dict, sbar_dict).
    score_dict: {scene_id: float}
    sbar_dict:  {scene_id: float or None}

    Supports three formats:
      A) evaluate_submission.py output:
           scene_scores_all_details: {scene_id: {qa_scores: [{score, valid}, ...]}}
           scene_scores: [float, ...]  (fallback, ordered by sorted challenge/ dirs)
      B) run_v*.py evaluation_summary.json:
           per_scene: {scene_id: {score: float}}
    """
    submission_root = os.path.dirname(os.path.abspath(es_path))
    with open(es_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    score_dict = {}
    sbar_dict = {}

    # Format A preferred: scene_scores_all_details with qa_scores
    if 'scene_scores_all_details' in data:
        for sid, v in data['scene_scores_all_details'].items():
            qa_scores = v.get('qa_scores', [])
            valid_scores = [q['score'] for q in qa_scores if q.get('valid', True)]
            score_dict[sid] = float(np.mean(valid_scores)) if valid_scores else 0.0
            sbar_dict[sid] = float(v.get('S_bar', np.nan)) if v.get('S_bar') is not None else np.nan
        return submission_root, score_dict, sbar_dict

    # Format B: per_scene from evaluation_summary.json (run_v*.py)
    if 'per_scene' in data:
        for sid, v in data['per_scene'].items():
            score_dict[sid] = float(v.get('score', 0.0))
            sbar_dict[sid] = float(v.get('S_bar', np.nan)) if v.get('S_bar') is not None else np.nan
        return submission_root, score_dict, sbar_dict

    # Fallback: flat scene_scores list — infer scene IDs from challenge/ dir
    if 'scene_scores' in data and isinstance(data['scene_scores'], list):
        challenge_root = os.path.join(submission_root, 'challenge')
        if os.path.isdir(challenge_root):
            scene_ids = sorted([
                d for d in os.listdir(challenge_root)
                if os.path.isdir(os.path.join(challenge_root, d))
            ])
            for idx, sid in enumerate(scene_ids):
                if idx < len(data['scene_scores']):
                    score_dict[sid] = float(data['scene_scores'][idx])
                    sbar_dict[sid] = np.nan
            return submission_root, score_dict, sbar_dict

    raise ValueError(f"Cannot parse score data from {es_path}. "
                     "Expected 'scene_scores_all_details', 'per_scene', or 'scene_scores' keys.")


def infer_scene_ids(es_paths, scenes_arg):
    """Collect all scene IDs covered across all submissions."""
    if scenes_arg:
        if '-' in scenes_arg:
            s, e = scenes_arg.split('-')
            return [f'{i:04d}' for i in range(int(s), int(e) + 1)]
        else:
            return [f'{int(scenes_arg):04d}']

    # Union of all scene IDs found in any submission
    all_ids = set()
    for es_path in es_paths:
        sub_root = os.path.dirname(os.path.abspath(es_path))
        challenge_root = os.path.join(sub_root, 'challenge')
        if os.path.isdir(challenge_root):
            for d in os.listdir(challenge_root):
                if os.path.isdir(os.path.join(challenge_root, d)):
                    all_ids.add(d)
    return sorted(all_ids)


def copy_scene(src_challenge_root, scene_id, dst_challenge_root):
    """Copy all files from src challenge/<scene_id>/ to dst challenge/<scene_id>/."""
    src_dir = os.path.join(src_challenge_root, scene_id)
    dst_dir = os.path.join(dst_challenge_root, scene_id)
    os.makedirs(dst_dir, exist_ok=True)

    copied = 0
    for fname in os.listdir(src_dir):
        src_file = os.path.join(src_dir, fname)
        dst_file = os.path.join(dst_dir, fname)
        if os.path.isfile(src_file):
            shutil.copy2(src_file, dst_file)
            copied += 1
    return copied


def create_zip(output_root, zip_path):
    print(f"\nCreating zip: {zip_path}")
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
        for root, dirs, files in os.walk(output_root):
            for fname in files:
                fpath = os.path.join(root, fname)
                arcname = os.path.relpath(fpath, output_root)
                zf.write(fpath, arcname)
    size_mb = os.path.getsize(zip_path) / (1024 * 1024)
    print(f"  Zip size: {size_mb:.2f} MB")
    if size_mb > 50:
        print("  Warning: exceeds 50 MB limit!")
    return zip_path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description='Merge best-scoring adversarial scenes from multiple submissions'
    )
    parser.add_argument('--es', nargs='+', required=True,
                        help='One or more es.json paths, e.g. outputs/run_A/es.json outputs/run_B/es.json')
    parser.add_argument('--output', type=str, required=True,
                        help='Output directory for merged challenge/, e.g. outputs/merged_best')
    parser.add_argument('--scenes', type=str, default=None,
                        help='Scene range, e.g. "0-199" or "0" (default: all scenes found)')
    parser.add_argument('--baseline', type=str, default=None,
                        help='Baseline label. Only replace when candidate is better enough.')
    parser.add_argument('--min_gain', type=float, default=0.0,
                        help='Minimum score gain over baseline required for replacement.')
    parser.add_argument('--max_sbar_drop', type=float, default=None,
                        help='Reject candidate if S_bar drops more than this vs baseline, e.g. 0.02.')
    parser.add_argument('--zip', type=str, default=None,
                        help='If set, create a zip of the merged output at this path')
    args = parser.parse_args()

    print('=' * 60)
    print('Merge Best Adversarial Scenes')
    print('=' * 60)
    print(f'  Inputs ({len(args.es)} files):')
    for p in args.es:
        print(f'    {p}')
    print(f'  Output: {args.output}')
    if args.baseline:
        print(f'  Baseline: {args.baseline}  min_gain={args.min_gain}  max_sbar_drop={args.max_sbar_drop}')

    # Load all es.json files
    submissions = []   # list of (label, submission_root, score_dict, sbar_dict)
    for es_path in args.es:
        if not os.path.exists(es_path):
            print(f"  Warning: {es_path} not found, skipping")
            continue
        sub_root, score_dict, sbar_dict = load_es_json(es_path)
        label = os.path.basename(sub_root)
        print(f"  Loaded: {label}  ({len(score_dict)} scenes)")
        submissions.append((label, sub_root, score_dict, sbar_dict))

    if not submissions:
        print("Error: no valid es.json files loaded.")
        return

    # Determine target scene IDs
    scene_ids = infer_scene_ids(args.es, args.scenes)
    print(f'\n  Target scenes: {len(scene_ids)}  ({scene_ids[0]} – {scene_ids[-1]})')

    # For each scene: pick best submission by score
    dst_challenge_root = os.path.join(args.output, 'challenge')
    os.makedirs(dst_challenge_root, exist_ok=True)

    selection_log = {}   # scene_id -> {winner, score, all_scores}
    missing_scenes = []
    win_count = {label: 0 for label, _, _, _ in submissions}

    print(f'\n{"Scene":<8}  {"Winner":<35}  {"Score":>8}  {"Reason":<22}  Alternatives')
    print('-' * 90)

    for scene_id in scene_ids:
        # Collect (score, label, sub_root, sbar) for all submissions that have this scene
        candidates = []
        for label, sub_root, score_dict, sbar_dict in submissions:
            adv_dir = os.path.join(sub_root, 'challenge', scene_id)
            if os.path.isdir(adv_dir) and scene_id in score_dict:
                score = score_dict[scene_id]
                sbar = sbar_dict.get(scene_id, np.nan)
                candidates.append({
                    'score': score,
                    'sbar': sbar,
                    'label': label,
                    'sub_root': sub_root,
                })

        if not candidates:
            print(f'{scene_id:<8}  [NO DATA]')
            missing_scenes.append(scene_id)
            continue

        candidates.sort(key=lambda x: x['score'], reverse=True)

        # Default: pure best
        selected = candidates[0]
        reason = 'best'

        # Baseline-aware selection
        if args.baseline is not None:
            baseline = None
            for c in candidates:
                if c['label'] == args.baseline:
                    baseline = c
                    break

            if baseline is not None:
                best = candidates[0]
                selected = baseline
                reason = 'baseline'

                gain = best['score'] - baseline['score']
                sbar_ok = True

                if args.max_sbar_drop is not None:
                    if not np.isnan(best['sbar']) and not np.isnan(baseline['sbar']):
                        if best['sbar'] < baseline['sbar'] - args.max_sbar_drop:
                            sbar_ok = False

                if gain >= args.min_gain and sbar_ok:
                    selected = best
                    reason = f'replace +{gain:.2f}'
                elif gain >= args.min_gain and not sbar_ok:
                    reason = f'keep baseline, Sbar drop'
            else:
                # If baseline scene missing, use best available
                selected = candidates[0]
                reason = 'best_no_baseline'

        best_score = selected['score']
        best_label = selected['label']
        best_sub_root = selected['sub_root']

        # Copy scene files
        src_challenge_root = os.path.join(best_sub_root, 'challenge')
        copy_scene(src_challenge_root, scene_id, dst_challenge_root)
        win_count[best_label] += 1

        alt_str = '  |  '.join(
            f"{c['label']}:{c['score']:.1f},S={c['sbar']:.3f}" if not np.isnan(c['sbar'])
            else f"{c['label']}:{c['score']:.1f}"
            for c in candidates
            if c['label'] != best_label
        )

        print(f'{scene_id:<8}  {best_label:<35}  {best_score:>8.2f}  {reason:<22}  {alt_str}')

        selection_log[scene_id] = {
            'winner': best_label,
            'winner_root': best_sub_root,
            'score': best_score,
            'sbar': selected['sbar'],
            'reason': reason,
            'all_scores': {c['label']: c['score'] for c in candidates},
            'all_sbars': {c['label']: c['sbar'] for c in candidates},
        }

    # Summary
    print(f'\n{"=" * 60}')
    print(f'Selection Summary:')
    for label, cnt in sorted(win_count.items(), key=lambda x: -x[1]):
        print(f'  {label:<40} {cnt:>4} scenes')
    if missing_scenes:
        print(f'  Missing scenes ({len(missing_scenes)}): {missing_scenes[:10]}{"..." if len(missing_scenes)>10 else ""}')
    print(f'  Total merged: {len(selection_log)} / {len(scene_ids)} scenes')

    # Save selection log
    log_path = os.path.join(args.output, 'merge_selection.json')
    with open(log_path, 'w', encoding='utf-8') as f:
        json.dump({
            'inputs': args.es,
            'output': args.output,
            'baseline': args.baseline,
            'min_gain': args.min_gain,
            'max_sbar_drop': args.max_sbar_drop,
            'total_scenes': len(scene_ids),
            'merged_scenes': len(selection_log),
            'win_count': win_count,
            'per_scene': selection_log,
        }, f, ensure_ascii=False, indent=2)
    print(f'\n  Selection log saved to: {log_path}')

    if args.zip:
        create_zip(dst_challenge_root, args.zip)

    print('\nDone!')


if __name__ == '__main__':
    main()

# Example:
# python merge_best_scenes.py --es outputs/260414_v10_eo10_es8_eb9_is2000/es.json outputs/260403_v6_300/es.json  outputs/260407_v6_1000e9/es.json --output outputs/merged_best --zip outputs/merged_best.zip


