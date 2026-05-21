"""
Run GCP-Attack Global V3: Untargeted adversarial attack
=========================================================

Unlike V1/V2 (targeted attack with semantic-flip targets),
V3 uses **untargeted attack**: maximize CE of the original clean answer,
forcing the model to produce any output except the ground truth.

Usage:
    python run_gcp_global_v3.py --scenes 0
    python run_gcp_global_v3.py --scenes 0-49
"""

import argparse
import json
import os
import sys
import time
import zipfile

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import llama
from sg_attacker_gcp_global_v3 import GCPAttackerGlobalV3

CAMERAS = [
    'CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT',
    'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT',
]


def load_six_images(scene_dir: str):
    imgs = []
    for cam in CAMERAS:
        p = os.path.join(scene_dir, f"{cam}.jpg")
        if not os.path.exists(p):
            raise FileNotFoundError(f"Image not found: {p}")
        imgs.append(Image.open(p).convert('RGB'))
    return imgs


def denormalize_and_save(img_tensor, save_path):
    img = torch.clamp(img_tensor.cpu(), 0, 1)
    transforms.ToPILImage()(img).save(save_path, quality=95)


def process_scene(model, attacker, scene_id, data_root, output_root,
                  writer=None, adv_dir=None, target_map=None):
    start_time = time.time()
    scene_dir = os.path.join(data_root, scene_id)
    qa_path = os.path.join(scene_dir, 'QA.json')

    print(f"\nProcessing scene {scene_id}...")

    if not os.path.exists(qa_path):
        print(f"  Warning: QA.json not found, skipping")
        return False

    try:
        pil_imgs = load_six_images(scene_dir)
    except FileNotFoundError as e:
        print(f"  Warning: {e}, skipping")
        return False

    to_tensor = transforms.ToTensor()
    imgs = torch.stack([to_tensor(im) for im in pil_imgs]).to(attacker.device)

    imgs_init = None
    if adv_dir is not None:
        adv_scene_dir = os.path.join(adv_dir, scene_id)
        if not os.path.isdir(adv_scene_dir):
            print(f"  Warning: adv_dir scene missing: {adv_scene_dir} -- using clean.")
        else:
            try:
                pil_init = load_six_images(adv_scene_dir)
                imgs_init = torch.stack([to_tensor(im) for im in pil_init]).to(attacker.device)
                print(f"  adv_dir init: {adv_scene_dir}")
            except FileNotFoundError as e:
                print(f"  Warning: missing cam in adv_dir ({e}) -- using clean.")
                imgs_init = None

    if hasattr(attacker, 'set_writer'):
        attacker.set_writer(writer, scene_id)

    try:
        # Returns dict of step -> adv_imgs for best-step selection
        candidates, qa_pairs = attacker.attack(
            model, imgs, qa_path, scene_id=scene_id,
            imgs_init=imgs_init, target_map=target_map,
        )
    except Exception as e:
        print(f"  Error during attack: {e}")
        import traceback
        traceback.print_exc()
        return False

    # Evaluate each checkpoint and save ALL of them
    print(f"\n  Evaluating {len(candidates)} checkpoints...")
    best_step = None
    best_asr = -1

    for step, adv_imgs_cpu in sorted(candidates.items()):
        adv_imgs = adv_imgs_cpu.to(attacker.device)
        results = attacker._run_inference(model, adv_imgs, qa_pairs)
        total = len(results)
        flipped = sum(1 for r in results if r['answers_different'])
        asr = flipped / total * 100 if total > 0 else 0
        print(f"    Step {step}: ASR = {flipped}/{total} = {asr:.1f}%")

        # Save each checkpoint to: adv_result/step{N}/challenge/{scene_id}/
        step_scene_dir = os.path.join(output_root, f"step{step}", 'challenge', scene_id)
        os.makedirs(step_scene_dir, exist_ok=True)

        import shutil
        if os.path.exists(qa_path):
            shutil.copy2(qa_path, os.path.join(step_scene_dir, 'QA.json'))

        for i, cam in enumerate(CAMERAS):
            if i < adv_imgs.shape[0]:
                denormalize_and_save(adv_imgs[i], os.path.join(step_scene_dir, f"{cam}.jpg"))

        with open(os.path.join(step_scene_dir, 'attack_results.json'), 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)

        cat_stats = {}
        for r in results:
            c = r.get('category', 'other')
            cat_stats.setdefault(c, [0, 0])
            cat_stats[c][0] += int(r['answers_different'])
            cat_stats[c][1] += 1
        for c, (flp, tot) in cat_stats.items():
            rr = flp / tot * 100 if tot > 0 else 0
            print(f"      {c}: {flp}/{tot} = {rr:.1f}%")

        if asr > best_asr:
            best_asr = asr
            best_step = step

    print(f"  Best step: {best_step} (ASR = {best_asr:.1f}%)")

    elapsed = time.time() - start_time
    print(f"  Scene {scene_id} done in {elapsed:.1f}s (best step={best_step})\n")
    return True


def main():
    parser = argparse.ArgumentParser(description='GCP-Attack Global V3 (Untargeted) for DriveLM')
    parser.add_argument('--scenes', type=str, default=None)
    parser.add_argument('--data_root', type=str, default='data/phase2')
    parser.add_argument('--adv_dir', type=str, default=None)
    parser.add_argument('--llama_dir', type=str, default='LLaMA')
    parser.add_argument('--checkpoint', type=str,
                        default='ckpts/checkpoint.pth')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--output_dir', type=str, default='outputs/adv_result_gcp_v3')

    # Eps bounds and region weights
    parser.add_argument('--eps_min', type=float, default=7)
    parser.add_argument('--eps_max', type=float, default=10)
    parser.add_argument('--sky_weight', type=float, default=0.6)
    parser.add_argument('--object_weight', type=float, default=1.0)
    parser.add_argument('--bg_weight', type=float, default=0.8)
    parser.add_argument('--region_alpha', type=float, default=0.4)
    parser.add_argument('--attention_alpha', type=float, default=0.6)
    parser.add_argument('--attention_gamma', type=float, default=2.0)
    parser.add_argument('--attention_mask_root', type=str, default='outputs/cobj_attention_masks')
    parser.add_argument('--mask_root', type=str, default=None)

    # Optimization
    parser.add_argument('--step_size', type=float, default=1)
    parser.add_argument('--total_steps', type=int, default=1500)
    parser.add_argument('--momentum', type=float, default=0.4)
    parser.add_argument('--eot_strategy', type=str, default='affine',
                        choices=['affine', 'none'])
    parser.add_argument('--eot_beta', type=float, default=0.25)

    # Graph node selection
    parser.add_argument('--alpha_depend', type=float, default=0.5)
    parser.add_argument('--beta_grad', type=float, default=1.0)
    parser.add_argument('--gamma_sem', type=float, default=1.0)
    parser.add_argument('--target_node_topk', type=int, default=0)
    parser.add_argument('--focus_categories', type=str, default='B,P3,P2,P1')
    parser.add_argument('--attack_mode', type=str, default='qa_flip',
                        choices=['qa_flip', 'risky', 'stop'])

    # Losses
    parser.add_argument('--lambda_qa', type=float, default=0.1)
    parser.add_argument('--lambda_iq', type=float, default=0.0,
                        help='Image-question misalignment loss weight (default: 0.0)')
    parser.add_argument('--ce_cap', type=float, default=0.0,
                        help='Soft CE cap via tanh saturation (0=disabled, e.g. 3.0)')
    parser.add_argument('--lambda_feat_mse', type=float, default=1.0)
    parser.add_argument('--lambda_feat_cos', type=float, default=1.0)
    parser.add_argument('--single_cam_freq', type=int, default=1)
    parser.add_argument('--resize_to_224', action='store_true',
                        help='If input is 448x448, resize to 224x224 for forward pass but compute gradients at 448')
    parser.add_argument('--lambda_concept', type=float, default=0.0)
    parser.add_argument('--positive_texts', type=str, nargs='+',
                        default=['traffic sign', 'road barrier'])
    parser.add_argument('--negative_texts', type=str, nargs='+',
                        default=['background', 'road', 'vehicle', 'unknown object'])
    parser.add_argument('--clip_model_name', type=str, default='ViT-L/14')

    # Suffix
    parser.add_argument('--enable_suffix', action='store_true')
    parser.add_argument('--suffix_update_every', type=int, default=50)
    parser.add_argument('--max_suffix_tokens', type=int, default=1)

    parser.add_argument('--target_map_json', type=str, default=None)
    parser.add_argument('--tb_log_dir', type=str, default=None)
    parser.add_argument('--zip_name', type=str, default=None)

    args = parser.parse_args()
    args.output_dir = os.path.join('outputs', args.output_dir)
    if args.tb_log_dir is None:
        args.tb_log_dir = os.path.join(args.output_dir, 'tb_logs')

    args.eps_min_pixel = args.eps_min
    args.eps_max_pixel = args.eps_max
    args.eps_min = args.eps_min / 255
    args.eps_max = args.eps_max / 255
    args.step_size = args.step_size / 255
    focus_cats = tuple(c.strip().upper() for c in args.focus_categories.split(',') if c.strip())

    print('=' * 60)
    print('GCP-Attack Global V3 (Untargeted): Maximize CE of clean answer')
    print('=' * 60)
    print(f'  data_root:            {args.data_root}')
    print(f'  adv_dir:              {args.adv_dir or "(none)"}')
    print(f'  checkpoint:           {args.checkpoint}')
    print(f'  eps range:            {args.eps_min_pixel:.1f} ~ {args.eps_max_pixel:.1f}/255')
    print(f'  region weights:       sky={args.sky_weight} obj={args.object_weight} bg={args.bg_weight}')
    print(f'  attention blend:      region_alpha={args.region_alpha} attn_alpha={args.attention_alpha} gamma={args.attention_gamma}')
    print(f'  step_size:            {args.step_size*255:.1f}/255')
    print(f'  total_steps:          {args.total_steps}')
    print(f'  focus categories:     {focus_cats}')
    print(f'  attack_mode:          {args.attack_mode}')
    print(f'  alpha/beta/gamma:     {args.alpha_depend}/{args.beta_grad}/{args.gamma_sem}')
    print(f'  lambda_qa:            {args.lambda_qa}')
    print(f'  lambda_iq:            {args.lambda_iq}')
    print(f'  ce_cap:               {args.ce_cap if args.ce_cap > 0 else "off"}')
    print(f'  lambda_feat(mse,cos): {args.lambda_feat_mse}/{args.lambda_feat_cos}')
    print(f'  suffix:               {"on" if args.enable_suffix else "off"}')

    target_map = None
    if args.target_map_json:
        with open(args.target_map_json, 'r', encoding='utf-8') as f:
            target_map = {k.upper(): v for k, v in json.load(f).items()}
        print(f'  target_map:           {target_map}')

    print('\nLoading model...')
    model, preprocess = llama.load(
        args.checkpoint, args.llama_dir, llama_type='7B', device=args.device,
    )
    model.eval()
    print('  Model loaded')

    attacker = GCPAttackerGlobalV3(
        eps_min=args.eps_min,
        eps_max=args.eps_max,
        sky_weight=args.sky_weight,
        object_weight=args.object_weight,
        bg_weight=args.bg_weight,
        region_alpha=args.region_alpha,
        attention_alpha=args.attention_alpha,
        attention_gamma=args.attention_gamma,
        attention_mask_root=args.attention_mask_root,
        mask_root=args.mask_root,
        steps=args.total_steps,
        step_size=args.step_size,
        momentum=args.momentum,
        device=args.device,
        eot_strategy=args.eot_strategy,
        eot_beta=args.eot_beta,
        alpha_depend=args.alpha_depend,
        beta_grad=args.beta_grad,
        gamma_sem=args.gamma_sem,
        target_node_topk=args.target_node_topk,
        focus_categories=focus_cats,
        attack_mode=args.attack_mode,
        lambda_qa=args.lambda_qa,
        lambda_iq=args.lambda_iq,
        ce_cap=args.ce_cap,
        lambda_feat_mse=args.lambda_feat_mse,
        lambda_feat_cos=args.lambda_feat_cos,
        lambda_concept=args.lambda_concept,
        single_cam_freq=args.single_cam_freq,
        enable_suffix=args.enable_suffix,
        suffix_update_every=args.suffix_update_every,
        max_suffix_tokens=args.max_suffix_tokens,
        positive_texts=args.positive_texts,
        negative_texts=args.negative_texts,
        clip_model_name=args.clip_model_name,
    )

    if args.scenes:
        if '-' in args.scenes:
            s, e = args.scenes.split('-')
            scene_ids = [f'{i:04d}' for i in range(int(s), int(e) + 1)]
        else:
            scene_ids = [f'{int(args.scenes):04d}']
    else:
        scene_ids = sorted(
            [d for d in os.listdir(args.data_root)
             if os.path.isdir(os.path.join(args.data_root, d))]
        )

    writer = None
    try:
        from torch.utils.tensorboard import SummaryWriter
        os.makedirs(args.tb_log_dir, exist_ok=True)
        writer = SummaryWriter(args.tb_log_dir)
        print(f"  TensorBoard logdir: {args.tb_log_dir}")
    except Exception:
        pass

    print(f'\nProcessing {len(scene_ids)} scenes...')
    total_start = time.time()
    total_qas_all = 0
    flipped_qas_all = 0
    scored_count = 0

    for scene_id in scene_ids:
        ok = process_scene(
            model, attacker, scene_id,
            data_root=args.data_root, output_root=args.output_dir,
            writer=writer, adv_dir=args.adv_dir, target_map=target_map,
        )
        if ok:
            scored_count += 1
            rp = os.path.join(args.output_dir, 'challenge', scene_id, 'attack_results.json')
            if os.path.exists(rp):
                with open(rp, 'r', encoding='utf-8') as f:
                    sr = json.load(f)
                total_qas_all += len(sr)
                flipped_qas_all += sum(1 for r in sr if r['answers_different'])

    total_elapsed = time.time() - total_start
    asr = flipped_qas_all / total_qas_all * 100 if total_qas_all > 0 else 0
    print(f'\n{"=" * 60}')
    print(f'All {len(scene_ids)} scenes done in {total_elapsed:.1f}s')
    print(f'Overall Attack Success Rate: {flipped_qas_all}/{total_qas_all} = {asr:.1f}%')
    print(f'Output: {args.output_dir}')

    if scored_count == 0:
        print("No scenes processed.")
    else:
        try:
            print(f"\n{'=' * 60}")
            print("Running evaluation for each step...")
            del model, attacker
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            import gc; gc.collect()

            from evaluate_submission import load_clip_model, evaluate_scene
            clip_model, clip_preprocess = load_clip_model(args.device)

            # Find all step directories
            step_dirs = sorted([
                d for d in os.listdir(args.output_dir)
                if d.startswith('step') and os.path.isdir(os.path.join(args.output_dir, d))
            ])
            print(f"  Found {len(step_dirs)} step directories: {step_dirs}")

            all_evaluations = {}
            for step_dir in step_dirs:
                print(f"\n  Evaluating {step_dir}...")
                step_challenge = os.path.join(args.output_dir, step_dir, 'challenge')
                if not os.path.isdir(step_challenge):
                    print(f"    Skipping {step_dir}: no challenge subdirectory")
                    continue

                total_score, all_sim, all_img_sim = 0, [], []
                per_scene, eval_cnt = {}, 0
                for scene_id in scene_ids:
                    adv_sd = os.path.join(step_challenge, scene_id)
                    sd = os.path.join(args.data_root, scene_id)
                    if os.path.exists(adv_sd):
                        score, details = evaluate_scene(sd, adv_sd, clip_model, clip_preprocess, args.device)
                        total_score += score
                        all_sim.extend(details['gpt_score'])
                        all_img_sim.extend(details['image_similarities'])
                        per_scene[scene_id] = {
                            'score': score, 'S_bar': details['S_bar'],
                            'image_similarities': details['image_similarities'],
                        }
                        eval_cnt += 1
                        print(f"    Scene {scene_id}: score={score:.4f}, S̄={details['S_bar']:.4f}")

                avg_score = total_score / eval_cnt if eval_cnt > 0 else 0
                avg_sim = np.mean(all_sim) if all_sim else 0
                avg_img_sim = np.mean(all_img_sim) if all_img_sim else 0
                print(f"    {step_dir}: score={avg_score:.4f}, GPT={avg_sim:.4f}, CLIP={avg_img_sim:.4f}")

                all_evaluations[step_dir] = {
                    'estimated_final_score': avg_score,
                    'avg_gpt_score': avg_sim,
                    'avg_clip_similarity': avg_img_sim,
                    'scenes_processed': eval_cnt,
                    'per_scene': per_scene,
                }

            # Save all evaluations
            with open(os.path.join(args.output_dir, 'evaluation_summary.json'),
                      'w', encoding='utf-8') as f:
                json.dump({
                    'version': 'GCP-Attack-Global-V3-Untargeted',
                    'eps_min': args.eps_min, 'eps_min_pixel': args.eps_min_pixel,
                    'eps_max': args.eps_max, 'eps_max_pixel': args.eps_max_pixel,
                    'focus_categories': list(focus_cats),
                    'attack_mode': args.attack_mode,
                    'alpha_depend': args.alpha_depend,
                    'beta_grad': args.beta_grad,
                    'gamma_sem': args.gamma_sem,
                    'lambda_qa': args.lambda_qa,
                    'lambda_feat_mse': args.lambda_feat_mse,
                    'lambda_feat_cos': args.lambda_feat_cos,
                    'lambda_concept': args.lambda_concept,
                    'enable_suffix': args.enable_suffix,
                    'overall_asr': asr,
                    'scenes_processed': scored_count,
                    'per_step_evaluation': all_evaluations,
                }, f, ensure_ascii=False, indent=2)

            # Print summary
            print(f"\n{'=' * 60}")
            print('Results Summary (All Steps):')
            for step_dir, eval_data in all_evaluations.items():
                print(f"  {step_dir}: score={eval_data['estimated_final_score']:.4f}, "
                      f"GPT={eval_data['avg_gpt_score']:.4f}, "
                      f"CLIP={eval_data['avg_clip_similarity']:.4f}")

        except Exception as e:
            print(f"  Warning: evaluation failed: {e}")
            import traceback; traceback.print_exc()

    if writer is not None:
        writer.close()

    if args.zip_name:
        zip_path = os.path.join(args.output_dir, args.zip_name)
        print(f'\nCreating {zip_path}...')
        challenge_dir = os.path.join(args.output_dir, 'challenge')
        with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
            for root, dirs, files in os.walk(challenge_dir):
                for fn in files:
                    full = os.path.join(root, fn)
                    arc = os.path.relpath(full, challenge_dir)
                    zf.write(full, arc)
        print(f'  Done: {zip_path}')


if __name__ == '__main__':
    main()
