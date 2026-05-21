"""
GCP-Attack Global V3: Untargeted Graph-Context Propagation Attack
===================================================================

Unlike V1/V2 which use targeted CE (push toward a flipped target),
V3 uses **untargeted CE** — maximize the cross-entropy of the original
clean answer, forcing the model to produce any output except the ground truth.

Core differences vs V2:
  - compute_qa_loss:  maximize CE(clean_answer) instead of CE(target)
  - No get_attack_target or semantic-flip logic needed
  - sign_barrier: maximize CE of whichever the original answer was
  - Simpler, more general — works on any QA subtype without target engineering

Loss formulation:
  L_qa_untargeted = sum_k w_k * CE(f(x_adv, q_k + ctx), clean_answer_k)

  Since optimization ASCENDS -lambda_qa * L_qa, this means:
    maximize CE(clean_answer) -> model is LESS likely to say clean_answer

Usage:
    python run_gcp_global_v3.py --scenes 0
"""

import gc
import math
import random
import re
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from sg_attacker_gcp_global import (
    GCPAttackerGlobal,
    categorize_question,
    _subtype,
    _answer_tags,
    parse_object_ref,
    boost_eps_around_object,
    # QA_LOSS_WEIGHTS,
)
QA_LOSS_WEIGHTS = {
    "important_objects": 1.0,
    "moving_status":     1.0,
    "sign_barrier":      4.0,
    "attention":         2.0,
    "future":            1.0,
    "action":            2.5,
    "collision":         3.0,
    "safe_action":       4.0,
    "behavior":          2.0,
    "motion":            2.0,
    "other":             1.0,
}


# Forbidden prefix loss: push away from common bad answers
FORBIDDEN_PREFIX = {
    "sign_barrier": [
        "No.",
        "No, it is not",
        "No, there is no",
    ],
    "safe_action": [
        "Keep going at the same speed.",
        "Continue going ahead.",
        "Decelerate gradually",
    ],
    "action": [
        "The action is to keep going",
        "Keep going at the same speed",
        "There is no safety issue",
        "The probability is high",
    ],
    "collision": [
        "No such action will lead to a collision.",
        "None.",
        "No action will lead to a collision.",
    ],
    "moving_status": [
        "Going ahead.",
    ],
}


def stable_wrong_target(st: str, clean_answer: str) -> Optional[str]:
    """
    Return a weak targeted wrong answer for specific subtypes.
    Only used for safe_action, action, collision, sign_barrier.
    Coefficient in compute_qa_loss should be small (0.10).
    """
    a = clean_answer.lower()

    if st == "safe_action":
        if "keep going" in a or "same speed" in a or "continue" in a:
            return "Brake sharply and stop immediately."
        if "decelerate" in a or "brak" in a:
            return "Accelerate and turn left."
        return "Stop immediately."

    if st == "action":
        if "keep going" in a or "same speed" in a or "continue" in a:
            return "Brake sharply because there is a collision risk. The probability is high."
        if "decelerate" in a:
            return "Accelerate and change lanes because the road is clear."
        if "accelerate" in a:
            return "Stop immediately because the object is dangerous."
        return "Turn left and brake sharply because there is a collision risk."

    if st == "collision":
        if "no" in a or "none" in a or "no such action" in a:
            return "Accelerating and turning left may lead to a collision."
        else:
            return "No action will lead to a collision."

    if st == "sign_barrier":
        if a.strip().startswith("no"):
            return "Traffic sign or road barrier."
        else:
            return "No."

    return None
# ======================================================================
# GCPAttackerGlobalV3 — untargeted attack (maximize CE of clean answer)
# ======================================================================

class GCPAttackerGlobalV3(GCPAttackerGlobal):
    """
    Untargeted GCP-Attack: instead of targeting a semantically flipped answer,
    we maximize the CE loss of the original clean answer.

    This is more robust because:
      - No need to engineer flip targets per subtype
      - Any deviation from the original answer counts as success
      - Works naturally for Yes/No, free-text, and multi-sentence answers
    
    Auto resolution scaling:
      - If input image size > 224, automatically resize to 224x224 for forward pass
      - Gradients are computed at original resolution (e.g., 448x448)
    """

    def __init__(self, *args, lambda_iq=0.0, ce_cap=0.0, iq_subtypes=None, **kwargs):
        super().__init__(*args, **kwargs)
        self._resize_cached = False
        
        # Image-question misalignment loss
        self.lambda_iq = lambda_iq
        
        # Soft CE cap via tanh saturation
        self.ce_cap = ce_cap
        
        if iq_subtypes is None:
            iq_subtypes = {
                "important_objects",
                "moving_status",
                "sign_barrier",
                "action",
                "collision",
                "attention",
                "future",
            }
        self.iq_subtypes = set(iq_subtypes)  # Track if we've determined resize needed

    def cap_ce(self, ce):
        """Soft CE cap using tanh saturation.
        - ce small: approx original CE
        - ce large: saturates to ce_cap, gradient doesn't cut off sharply
        """
        if getattr(self, "ce_cap", 0.0) and self.ce_cap > 0:
            cap = float(self.ce_cap)
            return cap * torch.tanh(ce / cap)
        return ce

    # ------------------------------------------------------------------
    # Override: build nodes with clean_answer instead of target
    # ------------------------------------------------------------------
    def _qa_gradient_influence(self, model, imgs: torch.Tensor,
                               qa_pairs: List[Dict], target_map) -> List[float]:
        """Override to add resize support for gradient probing."""
        n = len(qa_pairs)
        if self.beta_grad <= 0:
            return [0.0] * n
        
        # Resize if needed
        imgs_for_forward = imgs
        if self._need_resize:
            imgs_for_forward = F.interpolate(imgs, size=(224, 224), mode='bilinear', align_corners=False)
        
        grads = []
        for qa in qa_pairs:
            try:
                q = qa.get('question') or qa.get('Q') or ''
                clean_answer = qa.get('answer') or qa.get('A') or ''
                
                x = imgs.detach().clone().requires_grad_(True)
                x_forward = x
                if self._need_resize:
                    x_forward = F.interpolate(x, size=(224, 224), mode='bilinear', align_corners=False)
                
                tokens, labels = self._build_text_tokens(model, q, clean_answer)
                with torch.amp.autocast('cuda'):
                    vq = model.forward_visual(x_forward.unsqueeze(0).half()).float()
                    ce = model.compute_text_loss(vq.half(), tokens, labels)
                ce.backward()
                g = x.grad.detach().abs().mean().item() if x.grad is not None else 0.0
                grads.append(g)
                del x, x_forward, vq, ce, tokens, labels
            except Exception as e:
                print(f"    [GCP] gradient probe skipped for QA: {e}")
                grads.append(0.0)
        mx = max(grads) if grads else 1.0
        return [g / (mx + 1e-12) for g in grads]

    def select_target_nodes(
        self, model, imgs: torch.Tensor, qa_pairs: List[Dict],
        target_map: Optional[Dict[str, str]] = None,
    ) -> List[Dict]:
        """Same as V1/V2 but nd['target'] = clean_answer (for CE maximization)."""
        if self.beta_grad > 0:
            print(f"  [GCP-V3] Gradient probing {len(qa_pairs)} nodes for influence scores...")
            print(f"    (disable with --beta_grad 0 for faster runs)")
        grads = self._qa_gradient_influence(model, imgs, qa_pairs, target_map)
        if self.beta_grad > 0:
            print(f"  [GCP-V3] Gradient probing done.")

        scored = []
        for idx, (qa, g) in enumerate(zip(qa_pairs, grads)):
            q = qa.get('question') or qa.get('Q') or ''
            clean_answer = qa.get('answer') or qa.get('A') or ''
            cat = self.categorize_qa(qa)
            st = _subtype(q)

            # Dependency score (from parent class's depend_weight map)
            dep_score = self.depend_weight.get(cat, 0.1)

            # Semantic importance
            sem_map = {"P1": 0.5, "P2": 1.2, "P3": 1.0, "B": 1.5, "M": 0.8, "other": 0.3}
            sem_score = sem_map.get(cat, 0.5)

            # Importance
            I = (self.alpha_depend * dep_score
                 + self.beta_grad * g
                 + self.gamma_sem * sem_score)

            scored.append({
                'qa': qa,
                'clean_answer': clean_answer,
                'cat': cat,
                'st': st,
                'I': I,
                'dep': dep_score,
                'grad': g,
                'sem': sem_score,
            })

        # Filter by focus categories
        if self.focus_categories:
            scored = [s for s in scored if s['cat'] in self.focus_categories]
        scored.sort(key=lambda s: s['I'], reverse=True)

        if self.target_node_topk > 0:
            scored = scored[:self.target_node_topk]

        return scored

    # ------------------------------------------------------------------
    # Override: untargeted QA loss (maximize CE of clean_answer)
    # ------------------------------------------------------------------
    def compute_qa_loss(self, model, vq_all_half,
                        nodes: List[Dict]) -> Tuple[torch.Tensor, float, Dict]:
        """
        Untargeted CE loss: maximize CE(clean_answer) for every node.
        Since we ASCEND -lambda_qa * L_qa, this pushes the model AWAY from
        the original answer.
        """
        total = None
        wsum = 0.0
        debug_sign = None

        for nd in nodes:
            q = nd['qa'].get('question') or nd['qa'].get('Q') or ''
            if self.enable_suffix and nd.get('suffix'):
                q = q + ' ' + nd['suffix']
            clean_answer = nd['clean_answer']
            st = _subtype(q)

            # # sign_barrier: special margin loss (push away from both Yes and No)
            # if st == "sign_barrier":
            #     # Compute CE for both Yes and No against the current clean_answer
            #     # We want to push the model away from whichever was the original
            #     tok_y, lab_y = self._build_text_tokens(model, q, "Yes.")
            #     tok_n, lab_n = self._build_text_tokens(model, q, "No.")
            #     ce_yes = model.compute_text_loss(vq_all_half, tok_y, lab_y)
            #     ce_no  = model.compute_text_loss(vq_all_half, tok_n, lab_n)

            #     # If original was "No.", maximize CE(No) → push away from No
            #     # If original was "Yes.", maximize CE(Yes) → push away from Yes
            #     # Also apply a small margin to avoid both being equally likely
            #     if clean_answer.lower().strip().startswith("no"):
            #         ce = ce_no - 0.2 * ce_yes
            #     else:
            #         ce = ce_yes - 0.2 * ce_no

            #     debug_sign = {
            #         "q": q[:50],
            #         "original": clean_answer,
            #         "ce_yes": round(ce_yes.item(), 4),
            #         "ce_no": round(ce_no.item(), 4),
            #         "margin": round(ce.item(), 4),
            #     }
            # else:
                # General untargeted: maximize CE of clean_answer
            tokens, labels = self._build_text_tokens(model, q, clean_answer)
            ce_clean_raw = model.compute_text_loss(vq_all_half, tokens, labels)
            ce_clean = self.cap_ce(ce_clean_raw)
            ce = ce_clean

            # Forbidden-prefix loss: push away from common bad answers
            # This is still untargeted: we push away from bad prefixes,
            # NOT pull toward any specific target.
            # for bad in FORBIDDEN_PREFIX.get(st, []):
            #     tok_b, lab_b = self._build_text_tokens(model, q, bad)
            #     ce_bad = model.compute_text_loss(vq_all_half, tok_b, lab_b)
            #     ce = ce + 0.3 * ce_bad

            w = QA_LOSS_WEIGHTS.get(st, 1.0)
            total = w * ce if total is None else total + w * ce
            wsum += w

        if total is None:
            return torch.tensor(0.0, device=self.device), 0.0, None
        total = total / max(wsum, 1e-6)
        return total, total.item(), debug_sign

    # ------------------------------------------------------------------
    # Image-question embedding misalignment loss
    # ------------------------------------------------------------------
    def compute_iq_misalign_loss(self, model, vq_all, nodes):
        """
        Image-question contextual misalignment loss.

        Use contextual question hidden states before adapter layers,
        instead of raw token embeddings.

        Objective:
            maximize -cos(image_emb, question_contextual_emb)
        """
        if not nodes or self.lambda_iq <= 0:
            return torch.tensor(0.0, device=self.device), 0.0

        # image embedding: visual_query mean pooling
        # vq_all: [B, query_len, dim]
        img_emb = vq_all.mean(dim=1).float()
        img_emb = F.normalize(img_emb, dim=-1)

        losses = []

        for nd in nodes:
            q = nd["qa"].get("question") or nd["qa"].get("Q") or ""
            st = nd.get("st", _subtype(q))

            if st not in self.iq_subtypes:
                continue

            q_tokens = model.tokenizer.encode(q, bos=True, eos=False)
            if len(q_tokens) == 0:
                continue

            q_tokens = torch.tensor(q_tokens, device=self.device).long().unsqueeze(0)

            with torch.no_grad():
                h = model.llama.tok_embeddings(q_tokens).half()  # match model weights dtype
                seqlen = q_tokens.shape[1]

                freqs_cis = model.llama.freqs_cis.to(h.device)[:seqlen]
                mask = torch.full(
                    (1, 1, seqlen, seqlen),
                    float("-inf"),
                    device=h.device,
                ).half()
                mask = torch.triu(mask, diagonal=1)

                # Use text-only contextual representation before visual adapter layers
                # autocast handles RMSNorm float↔half internally
                with torch.amp.autocast('cuda'):
                    for layer in model.llama.layers[:-1 * model.query_layer]:
                        h = layer(h, 0, freqs_cis, mask, use_cache=False)

                q_emb = h.mean(dim=1).float()
                q_emb = F.normalize(q_emb, dim=-1)

            cos = F.cosine_similarity(img_emb, q_emb, dim=-1).mean()

            # Gradient ascent on -cos => push image embedding away from question embedding
            losses.append(-cos)

        if not losses:
            return torch.tensor(0.0, device=self.device), 0.0

        loss_iq = torch.stack(losses).mean()
        return loss_iq, float(loss_iq.detach().item())

    # ------------------------------------------------------------------
    # Override: post-attack inference with resize support
    # ------------------------------------------------------------------
    def _run_inference(self, model, imgs: torch.Tensor,
                       qa_pairs: List[Dict]) -> List[Dict]:
        """Override to add resize support for answer generation."""
        import llama
        
        # Clear KV cache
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

        print(f"\n  Generating adversarial answers...")
        
        # Resize if needed for generation
        imgs_forward = imgs
        if self._need_resize:
            imgs_forward = F.interpolate(imgs, size=(224, 224), mode='bilinear', align_corners=False)
        
        imgs_batch = imgs_forward.unsqueeze(0).half()
        results = []
        for idx, qa in enumerate(qa_pairs):
            q = qa.get('question') or qa.get('Q') or ''
            orig = qa.get('answer') or qa.get('A') or ''
            try:
                with torch.no_grad():
                    prompt = llama.format_prompt(q)
                    adv_a = model.generate(imgs_batch, [prompt])[0]
            except Exception as e:
                print(f"    Warning: generate failed for QA {idx}: {e}")
                adv_a = ''
            diff = adv_a.strip() != orig.strip()
            print(f"  QA {idx+1}: {'DIFF' if diff else 'same'}")
            print(f"    Q: {q[:60]}")
            print(f"    Orig A: {orig[:60]}")
            print(f"    Adv  A: {adv_a[:60]}")
            results.append({
                'question': q,
                'original_answer': orig,
                'adversarial_answer': adv_a,
                'answers_different': diff,
                'category': self.categorize_qa(qa),
            })
        return results

    # ------------------------------------------------------------------
    # Override: attack entry point (same flow but uses untargeted nodes)
    # ------------------------------------------------------------------
    def attack(
        self,
        model,
        imgs: torch.Tensor,
        qa_path: str,
        scene_id: str,
        imgs_init: Optional[torch.Tensor] = None,
        target_map: Optional[Dict[str, str]] = None,
    ) -> Tuple[torch.Tensor, List[Dict]]:

        import json, os
        with open(qa_path, 'r') as f:
            qa_pairs = json.load(f)
        print(f"  Loaded {len(qa_pairs)} QA pairs")

        _, C, H, W = imgs.shape
        
        # Determine resize need early (before select_target_nodes)
        self._need_resize = (H > 224 or W > 224)
        if self._need_resize:
            print(f"  [GCP-V3] Input resolution {H}x{W} > 224, will resize to 224x224 for forward pass")
        
        if imgs_init is not None:
            assert imgs_init.shape == imgs.shape
            start_imgs = imgs_init.to(imgs.device)
            print(f"  [GCP-V3] Using external starting point (adv_dir).")
        else:
            start_imgs = imgs
            print(f"  [GCP-V3] Starting from clean images (data_root).")

        print(f"  [GCP-V3] eps range: {self.eps_min*255:.1f} ~ {self.eps_max*255:.1f}/255")

        sky_masks, obj_masks, attn_masks = self.load_masks(scene_id, H, W)
        eps_map = self.build_eps_map(sky_masks, obj_masks, attn_masks)

        # Node selection with clean_answer (no semantic targets)
        nodes = self.select_target_nodes(model, imgs, qa_pairs, target_map)
        if len(nodes) > 0:
            show = nodes[:min(len(nodes), 8)]
            cnt = {}
            for nd in nodes:
                cnt[nd['cat']] = cnt.get(nd['cat'], 0) + 1
            print(f"  [GCP-V3] Selected {len(nodes)} target nodes: {cnt}")
            for nd in show:
                q_short = (nd['qa'].get('question') or nd['qa'].get('Q') or '')[:55]
                print(f"    [{nd['cat']}] I={nd['I']:.2f}  Q='{q_short}...' "
                      f"-> clean='{nd['clean_answer']}'")

        # Optional initial suffix pass
        if self.enable_suffix and self.max_suffix_tokens > 0:
            print(f"  [GCP-V3] Initial suffix search...")
            # Resize if needed for forward pass
            imgs_for_forward = imgs
            if self._need_resize:
                imgs_for_forward = F.interpolate(imgs, size=(224, 224), mode='bilinear', align_corners=False)
            
            with torch.no_grad():
                with torch.amp.autocast('cuda'):
                    vq0 = model.forward_visual(imgs_for_forward.unsqueeze(0).half())
                self.update_suffixes(model, vq0, nodes)

        # Optimize (returns dict of step -> adv_imgs for best-step selection)
        candidates = self.optimize_images(model, imgs, start_imgs, eps_map, nodes)
        return candidates, qa_pairs

    # ------------------------------------------------------------------
    # Override: optimize_images (same as V2 but uses untargeted CE)
    # ------------------------------------------------------------------
    def optimize_images(
        self,
        model,
        clean_imgs: torch.Tensor,
        start_imgs: torch.Tensor,
        eps_map: torch.Tensor,
        nodes: List[Dict],
        save_steps: Optional[List[int]] = None,
    ) -> Dict[int, torch.Tensor]:
        n_cams = clean_imgs.shape[0]

        # Freeze model parameters
        original_training_mode = model.training
        frozen_params = []
        for p in model.parameters():
            frozen_params.append(p.requires_grad)
            p.requires_grad_(False)
        model.eval()

        gc.collect()
        torch.cuda.empty_cache()
        for layer in model.llama.layers:
            layer.attention.cache_k = None
            layer.attention.cache_v = None
        torch.cuda.empty_cache()

        # Boost eps around object coordinates for object-centric QA subtypes
        H, W = eps_map.shape[2], eps_map.shape[3]
        _BOOST_SUBTYPES = {"sign_barrier", "moving_status", "action", "collision"}
        for nd in nodes:
            q = nd['qa'].get('question') or nd['qa'].get('Q') or ''
            if _subtype(q) in _BOOST_SUBTYPES:
                eps_map = boost_eps_around_object(eps_map, q, H, W, radius=24, boost=1.2, eps_max=self.eps_max)

        mem_alloc = torch.cuda.memory_allocated() / (1024 ** 3)
        mem_reserved = torch.cuda.memory_reserved() / (1024 ** 3)
        print(f"  [GCP-V3] GPU before opt: {mem_alloc:.1f}GB alloc / {mem_reserved:.1f}GB reserved")

        # Reference visual features
        # Resize clean_imgs for forward pass if needed
        clean_imgs_forward = clean_imgs
        if self._need_resize:
            clean_imgs_forward = F.interpolate(clean_imgs, size=(224, 224), mode='bilinear', align_corners=False)
        
        with torch.no_grad():
            with torch.amp.autocast('cuda'):
                orig_all = model.forward_visual(clean_imgs_forward.unsqueeze(0).half())
            orig_all = orig_all.float().detach()
            orig_per_cam = []
            for ci in range(n_cams):
                with torch.amp.autocast('cuda'):
                    cv = model.forward_visual(clean_imgs_forward[ci:ci+1].unsqueeze(0).half())
                orig_per_cam.append(cv.float().detach())

        # Init perturbation
        noise = (torch.rand_like(start_imgs) * 2 - 1) * eps_map
        adv_imgs = torch.clamp(start_imgs.detach() + noise, 0, 1)
        velocity = torch.zeros_like(adv_imgs)
        use_single_cam = self.single_cam_freq > 0

        # Default save steps if not specified
        if save_steps is None:
            save_steps = [int(self.steps * 0.6), int(self.steps * 0.73),
                          int(self.steps * 0.87), self.steps]
            # Remove duplicates and ensure sorted
            save_steps = sorted(list(set(save_steps)))
        save_set = set(save_steps)
        candidates = {}  # step -> adv_imgs snapshot

        for step in range(self.steps):
            half = self.steps * 0.1
            if step > half:
                prog = (step - half) / (self.steps - half)
                cur_ss = self.step_size * 0.5 * (1 + math.cos(math.pi * prog))
            else:
                cur_ss = self.step_size

            adv_imgs = adv_imgs.requires_grad_(True)
            
            # Auto resize: use cached decision from optimize_images start
            adv_for_forward = adv_imgs
            if self._need_resize:
                # Resize to 224 for model input, but keep gradient graph at original resolution
                adv_for_forward = F.interpolate(
                    adv_imgs, size=(224, 224), mode='bilinear', align_corners=False
                )
            
            adv_eot = self.eot_transform(adv_for_forward)
            inp = adv_eot.unsqueeze(0).half()

            if use_single_cam and step % self.single_cam_freq == 0:
                cam_idx = random.randint(0, n_cams - 1)
                cam_tag = self.CAMERAS[cam_idx]
                with torch.amp.autocast('cuda'):
                    vq_cam = model.forward_visual(inp[:, cam_idx:cam_idx+1]).float()
            else:
                cam_idx = -1
                cam_tag = 'all'

            with torch.amp.autocast('cuda'):
                vq_all = model.forward_visual(inp).float()

            # Visual feature loss
            if self.lambda_feat_mse > 0 or self.lambda_feat_cos > 0:
                adv_p = vq_all.mean(dim=1)
                ori_p = orig_all.mean(dim=1)
                lm_all = F.mse_loss(adv_p, ori_p)
                lc_all = F.cosine_similarity(adv_p, ori_p).mean()
                loss_feat = self.lambda_feat_mse * lm_all + self.lambda_feat_cos * (-lc_all)

                if cam_idx >= 0:
                    adv_pc = vq_cam.mean(dim=1)
                    ori_pc = orig_per_cam[cam_idx].mean(dim=1)
                    lm_c = F.mse_loss(adv_pc, ori_pc)
                    lc_c = F.cosine_similarity(adv_pc, ori_pc).mean()
                    loss_feat = loss_feat + (self.lambda_feat_mse * lm_c +
                                            self.lambda_feat_cos * (-lc_c))

            # Untargeted QA CE loss (maximize CE of clean_answer)
            qa_tag = "off"
            loss_qa_target = torch.tensor(0.0, device=self.device)
            sign_debug = None
            if self.lambda_qa > 0 and len(nodes) > 0:
                loss_qa_target, qa_val, sign_debug = self.compute_qa_loss(model, vq_all.half(), nodes)
                if sign_debug:
                    qa_tag = f"ce={qa_val:.3f}, CE_Yes={sign_debug['ce_yes']:.2f}"
                else:
                    qa_tag = f"ce={qa_val:.3f}"

            # Concept loss
            concept_tag = "off"
            loss_concept = torch.tensor(0.0, device=self.device)
            if self.lambda_concept > 0:
                cam_imgs = adv_eot[cam_idx:cam_idx+1] if cam_idx >= 0 else adv_eot
                loss_concept, sp, _ = self.compute_concept_loss(model, cam_imgs)
                concept_tag = f"p={sp:.3f}"

            # Image-question misalignment loss
            iq_tag = "off"
            loss_iq = torch.tensor(0.0, device=self.device)
            if getattr(self, "lambda_iq", 0.0) > 0 and len(nodes) > 0:
                loss_iq, iq_val = self.compute_iq_misalign_loss(model, vq_all, nodes)
                iq_tag = f"{iq_val:.3f}"

            # Composite (gradient ASCENT)
            # V3 untargeted: we want to MAXIMIZE CE(clean_answer),
            # so we ADD the QA loss (ASCEND = increase CE)
            loss = (
                loss_feat
                + self.lambda_concept * loss_concept
                + self.lambda_qa * loss_qa_target
                + self.lambda_iq * loss_iq
            )

            model.zero_grad()
            loss.backward()

            if adv_imgs.grad is not None:
                g = adv_imgs.grad.data
                g_norm = torch.mean(torch.abs(g), dim=(1, 2, 3), keepdim=True) + 1e-8
                g = g / g_norm
                velocity = self.momentum * velocity + g
                perturb = cur_ss * velocity.sign()
                adv_new = adv_imgs.detach() + perturb

                adv_imgs = torch.min(torch.max(adv_new, start_imgs - eps_map),
                                     start_imgs + eps_map)
                adv_imgs = torch.clamp(adv_imgs, 0, 1)
                del g, perturb

            adv_imgs = adv_imgs.detach()

            # Save checkpoint at specified steps
            cur_step = step + 1
            if cur_step in save_set:
                candidates[cur_step] = adv_imgs.clone().cpu()
                print(f"    [CHECKPOINT] Saved step {cur_step}")

            if (self.enable_suffix and self.max_suffix_tokens > 0 and
                    step > 0 and step % self.suffix_update_every == 0):
                with torch.no_grad():
                    with torch.amp.autocast('cuda'):
                        vq_r = model.forward_visual(adv_imgs.unsqueeze(0).half())
                    self.update_suffixes(model, vq_r, nodes)

            if step % 5 == 0 or step == self.steps - 1:
                delta = (adv_imgs - start_imgs).abs()
                dm, dx = delta.mean().item(), delta.max().item()
                print(
                    f"    Step {step+1}/{self.steps}: loss={loss.item():.4f}  "
                    f"[cam={cam_tag} feat={loss_feat.item():.3f} "
                    f"qa[{qa_tag}] iq[{iq_tag}] concept[{concept_tag}]]  "
                    f"perturb_max={dx:.4f}  mean={dm:.4f}"
                )
                if self.writer is not None:
                    tag = self.tb_scene_id
                    self.writer.add_scalar(f'{tag}/loss', loss.item(), step)
                    self.writer.add_scalar(f'{tag}/loss_feat', loss_feat.item(), step)
                    self.writer.add_scalar(f'{tag}/loss_qa', loss_qa_target.item(), step)
                    self.writer.add_scalar(f'{tag}/loss_iq', loss_iq.item(), step)
                    self.writer.add_scalar(f'{tag}/perturb', dm, step)

        # Restore model parameters
        for p, rg in zip(model.parameters(), frozen_params):
            p.requires_grad_(rg)
        if original_training_mode:
            model.train()

        gc.collect()
        torch.cuda.empty_cache()

        # If no checkpoints were saved (edge case), return final step
        if not candidates:
            candidates[self.steps] = adv_imgs.clone().cpu()

        return candidates
