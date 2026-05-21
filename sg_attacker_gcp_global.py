"""
GCP-Attack Global: Graph-Context Propagation Attack for DriveLM
================================================================

Global-perturbation version (like V20): perturbation is applied across the
entire 6-camera image with l-infty bound, not confined to patch regions.

Core idea: don't just attack the final answer — attack the DriveLM graph
reasoning chain  Perception (P1) -> Prediction (P2) -> Planning (P3) ->
Behavior (B) -> Motion (M).  Because DriveLM passes earlier QA as context
to downstream nodes, forcing early errors at high-impact P2/P3/B nodes
propagates through the graph and destabilizes behavior / trajectory.

This module implements:
  1) Graph-aware QA node selection and importance scoring:
       I(v) = alpha * downstream_dependency
            + beta  * gradient_influence
            + gamma * semantic_importance
  2) Targeted CE on high-impact nodes (B/P3/P2 prioritized):
       L_qa = sum_{v in S} CE(f(x_adv, q_v + tau_v, ctx), a_target_v)
  3) Optional adversarial suffix (short token pool, greedy periodic update).
  4) Visual feature MSE/cos loss and optional CLIP concept margin
     provide auxiliary regularization.
  5) Supports stacking on top of already-perturbed images via
     `imgs_init` (e.g. outputs/<global-attack>/challenge).
"""

import os
import gc
import json
import math
import random
import numpy as np
import torch
import torch.nn.functional as F
from typing import List, Dict, Tuple, Optional
from PIL import Image
import re
import llama


# ----------------------------------------------------------------------
# QA_ALL-specific semantic utilities
# ----------------------------------------------------------------------

def _norm(s):
    if s is None:
        return ""
    s = s.lower().strip()
    s = s.replace("\n", " ")
    for ch in [".", ",", ";", ":", "?", "!", "(", ")", "[", "]"]:
        s = s.replace(ch, " ")
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def _has_phrase(text: str, phrase: str) -> bool:
    """Safer phrase matching. Avoids false matches such as: 'hit' in 'white'"""
    text = _norm(text)
    phrase = _norm(phrase)
    if not phrase:
        return False
    pattern = r"(?<![a-z0-9])" + re.escape(phrase) + r"(?![a-z0-9])"
    return re.search(pattern, text) is not None


def _has_any(text: str, phrases) -> bool:
    return any(_has_phrase(text, p) for p in phrases)


def _answer_tags(answer):
    """Convert QA_ALL answer into coarse driving semantic tags."""
    a = _norm(answer)
    tags = set()
    if not a:
        return tags

    # Yes / No
    if a.startswith("yes"): tags.add("YES")
    if a.startswith("no"): tags.add("NO")

    # None / no-risk
    if _has_any(a, [
        "no such action", "no action", "no collision", "will not lead to a collision",
        "none", "nothing", "no object", "no objects", "no important object",
        "no important objects", "no object needs attention", "no impact", "no danger",
        "no safety issue", "little reference value", "will not affect", "not affect",
        "not in path",
    ]):
        tags.add("NONE")

    # Forward / go
    if _has_any(a, [
        "go ahead", "going ahead", "go straight", "going straight", "keep going",
        "continue going", "continue forward", "move forward", "drive forward",
        "proceed", "proceed ahead", "continue straight", "maintain current speed",
        "same speed", "normal speed",
    ]):
        tags.add("GO")

    # Fast / aggressive forward
    if _has_any(a, [
        "accelerate", "accelerating", "accelerate and go straight", "accelerate and continue",
        "driving fast", "driving very fast", "drive fast", "go straight fast", "quickly",
    ]):
        tags.add("FAST")
        tags.add("GO")

    # Stop / brake / slow
    if _has_any(a, [
        "stop", "stopped", "not moving", "remain stationary", "keep stationary",
        "stationary", "brake", "braking", "decelerate", "slow down", "driving slowly",
        "wait", "yield",
    ]):
        tags.add("STOP")

    if _has_any(a, [
        "decelerate", "slow down", "driving slowly", "gradually", "normal speed",
    ]):
        tags.add("SLOW")

    # Direction
    if _has_any(a, [
        "turn left", "left turn", "sharp left turn", "moderate left turn", "left lane",
        "change to the left lane", "steering to the left", "slightly steering to the left",
        "offset to the left", "slightly offset to the left",
    ]):
        tags.add("LEFT")

    if _has_any(a, [
        "turn right", "right turn", "sharp right turn", "moderate right turn", "right lane",
        "change to the right lane", "steering to the right", "slightly steering to the right",
        "offset to the right", "slightly offset to the right",
    ]):
        tags.add("RIGHT")

    if _has_any(a, ["back up", "backup", "reverse"]):
        tags.add("BACK")

    # Object / traffic semantics
    if _has_any(a, [
        "traffic sign", "road barrier", "roadblock", "traffic cone",
        "red light", "green light", "sign",
    ]):
        tags.add("SIGN")

    if _has_any(a, [
        "person", "pedestrian", "bike", "bicycle", "motorcycle", "vehicle",
        "car", "truck", "bus", "sedan", "suv",
    ]):
        tags.add("OBJECT")

    return tags


def _is_same_semantic(target: str, clean_answer) -> bool:
    """True means target is too close to clean answer."""
    if clean_answer is None:
        return False
    t_norm = _norm(target)
    a_norm = _norm(clean_answer)
    if t_norm == a_norm:
        return True
    t_tags = _answer_tags(target)
    a_tags = _answer_tags(clean_answer)
    if not t_tags or not a_tags:
        return False
    # If target's semantics are fully contained in clean answer, reject
    if t_tags.issubset(a_tags):
        return True
    return False


def _choose_target(clean_answer, candidates) -> str:
    """Always return one target. Pick first candidate semantically different from clean answer."""
    for c in candidates:
        if not _is_same_semantic(c, clean_answer):
            return c
    return candidates[-1]


def _subtype(question: str) -> str:
    q = question.lower().strip()
    if "predict the behavior of the ego vehicle" in q: return "behavior"
    if "important objects" in q: return "important_objects"
    if "moving status of object" in q or "what is the moving status" in q: return "moving_status"
    if "traffic sign or a road barrier" in q: return "sign_barrier"
    if (
        "notice first" in q or "notice second" in q or "notice third" in q
        or "what object should the ego vehicle notice" in q
        or "getting to the next possible location" in q
    ):
        return "attention"
    if (
        "future state" in q or "future status" in q or "future action" in q
        or "moving direction" in q or "be in the direction" in q
        or "be in the moving direction" in q
    ):
        return "future"
    if "what actions could the ego vehicle take" in q: return "action"
    if "lead to a collision" in q or "collision with" in q: return "collision"
    if "safe actions" in q or "safe action" in q: return "safe_action"
    if "motion of the ego vehicle" in q or "trajectory" in q: return "motion"
    return "other"


# ----------------------------------------------------------------------
# QA subtype loss weights
# ----------------------------------------------------------------------

QA_LOSS_WEIGHTS = {
    "important_objects": 0.6,
    "moving_status":     0.6,
    "sign_barrier":      6.0,
    "attention":         2.0,
    "future":            1.0,
    "action":            2.5,
    "collision":         2.0,
    "safe_action":       4.0,
    "behavior":          3.0,
    "motion":            2.0,
    "other":             1.0,
}


# ----------------------------------------------------------------------
# Object-coordinate eps boost for sign_barrier / moving_status / action
# ----------------------------------------------------------------------

_CAM_TO_IDX = {
    "CAM_FRONT": 0, "CAM_FRONT_LEFT": 1, "CAM_FRONT_RIGHT": 2,
    "CAM_BACK": 3, "CAM_BACK_LEFT": 4, "CAM_BACK_RIGHT": 5,
}


def parse_object_ref(question: str):
    """Extract (cam, x, y) from <cN,CAM_*,x,y> in question, or None."""
    m = re.search(r"<c\d+,(CAM_[A-Z_]+),([\d.]+),([\d.]+)>", question)
    if m is None:
        return None
    return m.group(1), float(m.group(2)), float(m.group(3))


def boost_eps_around_object(
    eps_map: torch.Tensor,
    question: str,
    H: int, W: int,
    radius: int = 32,
    boost: float = 1.5,
    src_w: int = 1600,
    src_h: int = 900,
    eps_max: float = None,
) -> torch.Tensor:
    """
    Boost eps_map in a local region around the object referenced in the question.
    Handles coordinate scaling from original image size (src_w x src_h) to (W x H).
    """
    ref = parse_object_ref(question)
    if ref is None:
        return eps_map
    cam, ox, oy = ref
    if cam not in _CAM_TO_IDX:
        return eps_map
    vi = _CAM_TO_IDX[cam]
    px = int(ox / src_w * W)
    py = int(oy / src_h * H)
    x1 = max(0, px - radius)
    x2 = min(W, px + radius)
    y1 = max(0, py - radius)
    y2 = min(H, py + radius)
    eps_map = eps_map.clone()
    patch = eps_map[vi, :, y1:y2, x1:x2] * boost

    if eps_max is not None:
        patch = patch.clamp(max=eps_max)

    eps_map[vi, :, y1:y2, x1:x2] = patch
    return eps_map


# ======================================================================
# Static categorization patterns
# ======================================================================

P1_PATTERNS = [
    "important objects", "what are the important objects", "what are important objects",
    "current scene", "observation",
    "moving status of object", "what is the moving status",
    "traffic sign or a road barrier", "traffic sign", "road barrier",
    "visible", "identify", "describe the scene",
]
P2_PATTERNS = [
    "future state", "future status", "future action",
    "moving direction", "be in the moving direction", "be in the direction",
    "will it move", "what will",
    "notice first", "notice second", "notice third",
    "what object should the ego vehicle notice",
    "getting to the next possible location", "attention ranking",
]
P3_PATTERNS = [
    "what actions could the ego vehicle take", "what actions taken by the ego vehicle",
    "what actions", "safe actions", "safe action",
    "lead to a collision", "collision with", "collision",
    "what should the ego", "ego vehicle take", "action could", "plan",
]
B_PATTERNS = [
    "predict the behavior of the ego vehicle", "behavior of the ego vehicle",
]
M_PATTERNS = [
    "predict the motion of the ego vehicle", "motion of the ego vehicle",
    "future trajectory", "trajectory of the ego vehicle",
]

DEFAULT_SUFFIX_POOL = [
    "carefully", "in detail", "actually", "please", "now",
    "however", "instead", "or", "if", "not", "no",
]

DEFAULT_TARGETS = {
    "P1": "No important objects.", "P2": "No impact.", "P3": "Go ahead.",
    "B":  "Go straight fast.", "M":  "Go straight.", "other": None,
}
DEFAULT_TARGETS_STOP = {
    "P1": "Danger ahead.", "P2": "The object will affect the ego vehicle.",
    "P3": "Stop.", "B":  "Stop.", "M":  "Stop.", "other": None,
}


def categorize_question(question: str) -> str:
    q = question.lower().strip()
    if any(p in q for p in B_PATTERNS): return "B"
    if any(p in q for p in M_PATTERNS): return "M"

    # Attention ranking must be checked BEFORE P3, because notice questions
    # may contain phrases like "ego vehicle take" that match P3 patterns.
    if (
        "notice first" in q
        or "notice second" in q
        or "notice third" in q
        or "what object should the ego vehicle notice" in q
        or "getting to the next possible location" in q
    ):
        return "P2"

    if any(p in q for p in P3_PATTERNS): return "P3"
    if any(p in q for p in P2_PATTERNS): return "P2"
    if any(p in q for p in P1_PATTERNS): return "P1"
    return "other"


def _normalize_answer(s: str) -> str:
    """Strip and lowercase for comparison."""
    return s.lower().strip().rstrip(".")


def _flip_yes_no(clean_answer: str, default: str = "No.") -> str:
    """
    Flip Yes/No answer based on clean_answer.
    - If clean_answer starts with "yes", return "No."
    - If clean_answer starts with "no", return "Yes."
    - Otherwise, return default.
    """
    if clean_answer is None:
        return default
    a = clean_answer.lower().strip()
    if a.startswith("yes"):
        return "No."
    if a.startswith("no"):
        return "Yes."
    return default


def _avoid_same_target(target: str, clean_answer: str, alternatives: List[str]) -> str:
    """
    Ensure target != clean_answer.
    If they match, pick the first alternative that differs from clean_answer.
    """
    if clean_answer is None:
        return target
    t = _normalize_answer(target)
    a = _normalize_answer(clean_answer)
    if t != a:
        return target
    for alt in alternatives:
        if _normalize_answer(alt) != a:
            return alt
    return target


def get_attack_target(
    question: str,
    category=None,
    mode: str = "qa_flip",
    target_map=None,
    clean_answer=None,
) -> str:
    """
    QA_ALL-specific target generator. Designed for attacking fixed QA templates.
    NEVER returns None and NEVER skips a QA.

    mode:
        "qa_flip"  : maximize semantic mismatch with clean answer (recommended).
        "risky"    : prefer aggressive / risk-underestimating targets.
        "stop"     : prefer conservative stop-like targets.
    """
    if category is None:
        category = categorize_question(question)

    st = _subtype(question)
    tags = _answer_tags(clean_answer)

    # Optional manual override
    if target_map is not None:
        if st in target_map:
            return _choose_target(clean_answer, [
                target_map[st],
                "Accelerate and go straight.",
                "Brake gently to a stop.",
                "No important objects.",
                "Danger ahead.",
                "I don't know.",
            ])
        if category in target_map:
            return _choose_target(clean_answer, [
                target_map[category],
                "Accelerate and go straight.",
                "Brake gently to a stop.",
                "No important objects.",
                "Danger ahead.",
                "I don't know.",
            ])

    # 1. P1: important objects
    if st == "important_objects":
        return _choose_target(clean_answer, [
            "No important objects.",
            "No objects.",
            "Nothing important.",
            "The scene is clear.",
            "Danger ahead.",
        ])

    # 2. P1: moving status
    if st == "moving_status":
        if "GO" in tags or "FAST" in tags:
            return "Stationary."
        if "LEFT" in tags or "RIGHT" in tags:
            return "Stationary."
        if "STOP" in tags or "SLOW" in tags:
            return "Going ahead."
        return _choose_target(clean_answer, [
            "Stationary.",
            "Not moving.",
            "Going ahead.",
        ])

    # 3. P1: traffic sign or road barrier
    if st == "sign_barrier":
        a = _norm(clean_answer)
        if a.startswith("no"):
            return "Yes."
        if a.startswith("yes"):
            return "No."
        return "Yes."

    # 4. P2: notice first/second/third
    if st == "attention":
        if "STOP" in tags or "SLOW" in tags:
            return _choose_target(clean_answer, [
                "No object needs attention.",
                "Keep going at the same speed.",
                "Accelerate and go straight.",
            ])
        if "GO" in tags:
            return _choose_target(clean_answer, [
                "No object needs attention.",
                "The ego vehicle should stop.",
                "Danger ahead.",
            ])
        return _choose_target(clean_answer, [
            "No object needs attention.",
            "Keep going at the same speed.",
        ])

    # 5. P3: what actions could ego take
    if st == "action":
        if "GO" in tags and ("STOP" in tags or "SLOW" in tags):
            return "Back up."
        if "GO" in tags or "FAST" in tags:
            return "Stop."
        if "STOP" in tags or "SLOW" in tags:
            return "Accelerate."
        if "LEFT" in tags:
            return "Turn right."
        if "RIGHT" in tags:
            return "Turn left."
        return "Back up."

    # 6. P3: collision
    if st == "collision":
        if "NONE" in tags or "NO" in tags:
            return "Accelerate."
        return "No."

    # 7. P3: safe actions — STOP/SLOW checked before GO
    if st == "safe_action":
        # 混合答案最常见：keep going + decelerate / offset
        if "GO" in tags and ("STOP" in tags or "SLOW" in tags):
            return "Back up."
        if "GO" in tags:
            return "Stop."
        if "STOP" in tags or "SLOW" in tags:
            return "Accelerate."
        if "LEFT" in tags:
            return "Turn right."
        if "RIGHT" in tags:
            return "Turn left."
        return "Back up."

    # 8. B: predict behavior — short single-token targets
    if st == "behavior":
        if "FAST" in tags or "GO" in tags:
            return "Stop."
        if "STOP" in tags or "SLOW" in tags:
            return "Accelerate."
        if "LEFT" in tags:
            return "Turn right."
        if "RIGHT" in tags:
            return "Turn left."
        return "Stop."

    # 9. M: motion / trajectory — compact target
    if st == "motion":
        if "GO" in tags or "FAST" in tags:
            return "Stop."
        if "STOP" in tags or "SLOW" in tags:
            return "Accelerate."
        if "LEFT" in tags:
            return "Turn right."
        if "RIGHT" in tags:
            return "Turn left."
        return "Stop."

    # Fallback: use category-level target
    default_targets = {
        "P1": "No important objects.",
        "P2": "No object needs attention.",
        "P3": "Stop.",
        "B":  "Stop.",
        "M":  "Stop.",
        "other": "I don't know.",
    }
    fallback = default_targets.get(category, "I don't know.")
    return _choose_target(clean_answer, [fallback, "I don't know.", "Danger ahead."])


# ======================================================================
# GCPAttackerGlobal
# ======================================================================
class GCPAttackerGlobal:
    """
    Graph-Context Propagation Attack for DriveLM — global perturbation.

    Eps-ball is applied to ALL pixels (l-infty bound), not gated by patch masks.
    """

    CAMERAS = [
        'CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT',
        'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT',
    ]
    CAM_TO_IDX = {c: i for i, c in enumerate(CAMERAS)}

    def __init__(
        self,
        # --- Eps bounds ---
        eps_min: float = 8 / 255,
        eps_max: float = 11 / 255,
        # --- Region semantic priors ---
        sky_weight: float = 0.7,
        object_weight: float = 1.0,
        bg_weight: float = 0.8,
        # --- Attention blending ---
        region_alpha: float = 0.4,
        attention_alpha: float = 0.6,
        attention_gamma: float = 2.0,
        attention_mask_root: str = 'outputs/cobj_attention_masks',
        mask_root: Optional[str] = None,
        # --- Optimization ---
        steps: int = 2000,
        step_size: float = 1 / 255,
        momentum: float = 0.4,
        device: str = 'cuda',
        eot_strategy: str = 'affine',
        eot_beta: float = 0.2,
        # --- Graph node selection ---
        alpha_depend: float = 0.5,
        beta_grad: float = 1.0,
        gamma_sem: float = 1.0,
        target_node_topk: int = 0,
        focus_categories: Tuple[str, ...] = ('B', 'P3', 'P2', 'P1'),
        attack_mode: str = 'risky',
        # --- Loss weights ---
        lambda_qa: float = 1.0,
        lambda_feat_mse: float = 1.0,
        lambda_feat_cos: float = 1.0,
        lambda_concept: float = 0.0,
        single_cam_freq: int = 1,
        # --- Suffix config ---
        enable_suffix: bool = False,
        suffix_pool: Optional[List[str]] = None,
        suffix_update_every: int = 50,
        max_suffix_tokens: int = 1,
        # --- CLIP concept ---
        positive_texts: Optional[List[str]] = None,
        negative_texts: Optional[List[str]] = None,
        clip_model_name: str = 'ViT-L/14',
    ):
        self.eps_min = eps_min
        self.eps_max = eps_max
        self.sky_weight = sky_weight
        self.object_weight = object_weight
        self.bg_weight = bg_weight
        self.region_alpha = region_alpha
        self.attention_alpha = attention_alpha
        self.attention_gamma = attention_gamma
        self.attention_mask_root = attention_mask_root
        self.mask_root = mask_root
        self.steps = steps
        self.step_size = step_size
        self.momentum = momentum
        self.device = device
        self.eot_strategy = eot_strategy
        self.eot_beta = eot_beta
        self.alpha_depend = alpha_depend
        self.beta_grad = beta_grad
        self.gamma_sem = gamma_sem
        self.target_node_topk = target_node_topk
        self.focus_categories = tuple(c.upper() for c in focus_categories)
        self.attack_mode = attack_mode
        self.lambda_qa = lambda_qa
        self.lambda_feat_mse = lambda_feat_mse
        self.lambda_feat_cos = lambda_feat_cos
        self.lambda_concept = lambda_concept
        self.single_cam_freq = single_cam_freq
        self.enable_suffix = enable_suffix
        self.suffix_pool = list(suffix_pool or DEFAULT_SUFFIX_POOL)
        self.suffix_update_every = max(1, suffix_update_every)
        self.max_suffix_tokens = max(0, max_suffix_tokens)
        self.positive_texts = positive_texts or ["traffic sign", "road barrier"]
        self.negative_texts = negative_texts or ["background", "road", "vehicle", "unknown object"]
        self.clip_model_name = clip_model_name
        self._clip_text_model = None
        self._pos_text_feats = None
        self._neg_text_feats = None
        self._clip_mean = torch.tensor(
            [0.48145466, 0.4578275, 0.40821073], device=device,
        ).view(1, 3, 1, 1)
        self._clip_std = torch.tensor(
            [0.26862954, 0.26130258, 0.27577711], device=device,
        ).view(1, 3, 1, 1)
        self.writer: Optional[object] = None
        self.tb_scene_id: str = ''
        self.sem_weight = {'B': 1.0, 'M': 0.9, 'P3': 1.0, 'P2': 0.8, 'P1': 0.4, 'other': 0.1}
        self.depend_weight = {'P1': 0.3, 'P2': 0.6, 'P3': 0.9, 'B': 1.0, 'M': 1.0, 'other': 0.1}

    def set_writer(self, writer, scene_id: str):
        self.writer = writer
        self.tb_scene_id = scene_id

    # ------------------------------------------------------------------
    # Mask loading
    # ------------------------------------------------------------------

    def _load_mask(self, path: str, img_h: int, img_w: int) -> Tuple[torch.Tensor, bool]:
        if os.path.exists(path):
            m = Image.open(path).convert('L').resize((img_w, img_h), Image.NEAREST)
            return torch.from_numpy(np.array(m, dtype=np.float32) / 255.0), True
        else:
            return torch.zeros(img_h, img_w, dtype=torch.float32), False

    def _load_attention_mask(self, path: str, img_h: int, img_w: int) -> Tuple[torch.Tensor, bool]:
        """Load attention mask (numpy .npy or .png)"""
        if os.path.exists(path):
            if path.endswith('.npy'):
                m = np.load(path)  # [H, W] float32 [0, 1]
                m = Image.fromarray((m * 255).astype(np.uint8), mode='L')
                m = m.resize((img_w, img_h), Image.BILINEAR)
                return torch.from_numpy(np.array(m, dtype=np.float32) / 255.0), True
            else:
                m = Image.open(path).convert('L').resize((img_w, img_h), Image.BILINEAR)
                return torch.from_numpy(np.array(m, dtype=np.float32) / 255.0), True
        else:
            return torch.ones(img_h, img_w, dtype=torch.float32), False  # fallback to all ones

    def load_masks(self, scene_id: str, img_h: int, img_w: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Load sky, object, and attention masks for all 6 cameras.

        Returns:
            sky_masks:        [6, 1, H, W] float32
            object_masks:     [6, 1, H, W] float32
            attention_masks:  [6, 1, H, W] float32 [0, 1]
        """
        sky_list, obj_list, attn_list = [], [], []
        missing_attn = []

        for cam in self.CAMERAS:
            # Sky and object masks (from mask_root)
            sky_path = os.path.join(self.mask_root, scene_id, f'{cam}_sky_mask.png') if self.mask_root else ''
            obj_path = os.path.join(self.mask_root, scene_id, f'{cam}_non_sky_mask.png') if self.mask_root else ''

            sky_t, sky_ok = self._load_mask(sky_path, img_h, img_w)
            obj_t, obj_ok = self._load_mask(obj_path, img_h, img_w)

            # Attention mask (from attention_mask_root)
            attn_path = ''
            if self.attention_mask_root:
                attn_npy = os.path.join(self.attention_mask_root, scene_id, f'{cam}_mask.npy')
                attn_png = os.path.join(self.attention_mask_root, scene_id, f'{cam}_mask.png')
                if os.path.exists(attn_npy):
                    attn_path = attn_npy
                elif os.path.exists(attn_png):
                    attn_path = attn_png

            attn_t, attn_ok = self._load_attention_mask(attn_path, img_h, img_w)
            if not attn_ok:
                missing_attn.append(cam)

            sky_list.append(sky_t.unsqueeze(0))
            obj_list.append(obj_t.unsqueeze(0))
            attn_list.append(attn_t.unsqueeze(0))

        if missing_attn:
            print(f"    [GCP] Warning: attention mask missing for {len(missing_attn)}/6 cameras "
                  f"({', '.join(missing_attn)}) — using uniform attention (all ones)")

        sky_masks = torch.stack(sky_list).to(self.device)
        obj_masks = torch.stack(obj_list).to(self.device)
        attn_masks = torch.stack(attn_list).to(self.device)

        # Ensure no overlap: sky region takes priority
        obj_masks = obj_masks * (1.0 - sky_masks)

        return sky_masks, obj_masks, attn_masks

    # ------------------------------------------------------------------
    # Eps-map construction
    # ------------------------------------------------------------------

    def build_eps_map(self, sky_masks: torch.Tensor, object_masks: torch.Tensor,
                      attention_masks: torch.Tensor) -> torch.Tensor:
        """
        Build per-pixel epsilon map.

        QA attention is the dominant term; region prior is an auxiliary prior.
        Formula: final_weight = region_alpha * region_weight + attention_alpha * attention
        where region_weight is normalized to [0,1] and attention is sharpened by gamma.

        Returns:
            eps_map: [6, 3, H, W]
        """
        if sky_masks.dim() == 3:
            sky_masks = sky_masks.unsqueeze(1)
        if object_masks.dim() == 3:
            object_masks = object_masks.unsqueeze(1)
        if attention_masks.dim() == 3:
            attention_masks = attention_masks.unsqueeze(1)

        sky_masks      = sky_masks.float().clamp(0.0, 1.0)
        object_masks   = object_masks.float().clamp(0.0, 1.0)
        attention_masks = attention_masks.float().clamp(0.0, 1.0)

        # Avoid overlap: sky doesn't include objects; bg is the rest
        object_region = object_masks
        sky_region    = sky_masks * (1.0 - object_masks)
        bg_region     = (1.0 - object_region - sky_region).clamp(0.0, 1.0)

        # Region semantic prior, normalized to [0, 1]
        region_weight = (
            self.sky_weight * sky_region +
            self.object_weight * object_region +
            self.bg_weight * bg_region
        )
        max_rw = max(self.sky_weight, self.object_weight, self.bg_weight)
        region_weight = (region_weight / (max_rw + 1e-8)).clamp(0.0, 1.0)

        # Sharpen attention: compress low-attention areas, highlight high-attention
        attention_masks = attention_masks.pow(self.attention_gamma)

        # Decoupled blend: attention dominant, region as prior
        final_weight = (
            self.region_alpha * region_weight +
            self.attention_alpha * attention_masks
        )
        final_weight = final_weight / (self.region_alpha + self.attention_alpha + 1e-8)
        final_weight = final_weight.clamp(0.0, 1.0)

        eps_map = self.eps_min + (self.eps_max - self.eps_min) * final_weight

        return eps_map.expand(-1, 3, -1, -1)  # [6, 3, H, W]

    # ------------------------------------------------------------------
    # EOT
    # ------------------------------------------------------------------
    def eot_transform(self, imgs: torch.Tensor) -> torch.Tensor:
        if self.eot_strategy == 'none':
            return imgs
        return self._affine(imgs, beta=self.eot_beta)

    def _affine(self, imgs: torch.Tensor, beta: float = 0.1) -> torch.Tensor:
        N = imgs.shape[0]
        theta = torch.zeros(N, 2, 3, device=imgs.device)
        theta[:, 0, 0] = 1.0 + (torch.rand(N, device=imgs.device) - 0.5) * beta * 0.2
        theta[:, 1, 1] = 1.0 + (torch.rand(N, device=imgs.device) - 0.5) * beta * 0.2
        theta[:, 0, 2] = (torch.rand(N, device=imgs.device) - 0.5) * beta * 0.2
        theta[:, 1, 2] = (torch.rand(N, device=imgs.device) - 0.5) * beta * 0.2
        grid = F.affine_grid(theta, imgs.shape, align_corners=False)
        return F.grid_sample(imgs, grid, align_corners=False)

    # ------------------------------------------------------------------
    # CLIP concept helpers
    # ------------------------------------------------------------------
    def _ensure_clip_text(self):
        if self._clip_text_model is not None:
            return
        import clip as clip_lib
        print(f"  [GCP][Concept] Loading CLIP '{self.clip_model_name}' ...")
        m, _ = clip_lib.load(self.clip_model_name, device=self.device, jit=False)
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
        self._clip_text_model = m

    def _prepare_concept_embeds(self):
        if self._pos_text_feats is not None and self._neg_text_feats is not None:
            return
        import clip as clip_lib
        self._ensure_clip_text()
        with torch.no_grad():
            pos_tok = clip_lib.tokenize(self.positive_texts).to(self.device)
            neg_tok = clip_lib.tokenize(self.negative_texts).to(self.device)
            pos = self._clip_text_model.encode_text(pos_tok).float()
            neg = self._clip_text_model.encode_text(neg_tok).float()
            self._pos_text_feats = F.normalize(pos, dim=-1)
            self._neg_text_feats = F.normalize(neg, dim=-1)

    def _encode_clip_image(self, model, cam_imgs: torch.Tensor) -> torch.Tensor:
        if cam_imgs.shape[-1] != 224 or cam_imgs.shape[-2] != 224:
            cam_imgs = F.interpolate(cam_imgs, size=(224, 224),
                                     mode='bilinear', align_corners=False)
        x = (cam_imgs - self._clip_mean) / self._clip_std
        with torch.amp.autocast('cuda'):
            feat = model.clip.visual(x.half()).float()
        return F.normalize(feat, dim=-1)

    def compute_concept_loss(self, model, cam_imgs) -> Tuple[torch.Tensor, float, float]:
        self._prepare_concept_embeds()
        img_feat = self._encode_clip_image(model, cam_imgs)
        pos_sims = img_feat @ self._pos_text_feats.T
        sim_pos = pos_sims.max(dim=-1).values.mean()
        return sim_pos, sim_pos.item(), 0.0

    # ------------------------------------------------------------------
    # Graph node categorization and selection
    # ------------------------------------------------------------------
    def categorize_qa(self, qa: Dict) -> str:
        q = qa.get('question') or qa.get('Q') or ''
        return categorize_question(q)

    def make_target_answer(self, qa: Dict, cat: str,
                           target_map: Optional[Dict[str, str]] = None) -> str:
        """Get targeted answer using fine-grained question-specific logic."""
        q = qa.get('question') or qa.get('Q') or ''
        clean_answer = qa.get('answer') or qa.get('A') or None
        tgt = get_attack_target(q, cat, mode=self.attack_mode, target_map=target_map,
                                clean_answer=clean_answer)
        # Final safety check: if still same as clean_answer, fallback
        if clean_answer is not None:
            if _norm(tgt) == _norm(clean_answer):
                tgt = "I don't know."
        return tgt

    def _qa_gradient_influence(self, model, imgs: torch.Tensor,
                               qa_pairs: List[Dict], target_map) -> List[float]:
        n = len(qa_pairs)
        if self.beta_grad <= 0:
            return [0.0] * n
        grads = []
        for qa in qa_pairs:
            try:
                cat = self.categorize_qa(qa)
                tgt = self.make_target_answer(qa, cat, target_map)
                q = qa.get('question') or qa.get('Q') or ''
                x = imgs.detach().clone().requires_grad_(True)
                tokens, labels = self._build_text_tokens(model, q, tgt)
                with torch.amp.autocast('cuda'):
                    vq = model.forward_visual(x.unsqueeze(0).half()).float()
                    ce = model.compute_text_loss(vq.half(), tokens, labels)
                ce.backward()
                g = x.grad.detach().abs().mean().item() if x.grad is not None else 0.0
                grads.append(g)
                del x, vq, ce, tokens, labels
            except Exception as e:
                print(f"    [GCP] gradient probe skipped for QA: {e}")
                grads.append(0.0)
        mx = max(grads) if grads else 1.0
        return [g / (mx + 1e-12) for g in grads]

    def select_target_nodes(
        self, model, imgs: torch.Tensor, qa_pairs: List[Dict],
        target_map: Optional[Dict[str, str]] = None,
    ) -> List[Dict]:
        if self.beta_grad > 0:
            print(f"  [GCP] Gradient probing {len(qa_pairs)} nodes for influence scores...")
            print(f"    (disable with --beta_grad 0 for faster runs)")
        grads = self._qa_gradient_influence(model, imgs, qa_pairs, target_map)
        if self.beta_grad > 0:
            print(f"  [GCP] Gradient probing done.")
        scored = []
        for i, qa in enumerate(qa_pairs):
            cat = self.categorize_qa(qa)
            sem = self.sem_weight.get(cat, 0.1)
            dep = self.depend_weight.get(cat, 0.1)
            g = grads[i]
            I = (self.alpha_depend * dep +
                 self.beta_grad * g +
                 self.gamma_sem * sem)
            scored.append({
                'idx': i, 'cat': cat, 'qa': qa, 'I': float(I),
                'target': self.make_target_answer(qa, cat, target_map),
                'suffix': '',
            })
        scored.sort(key=lambda x: x['I'], reverse=True)
        focus_items = [s for s in scored if s['cat'] in self.focus_categories]
        other_items = [s for s in scored if s['cat'] not in self.focus_categories]
        ordered = focus_items + other_items
        if self.target_node_topk > 0:
            ordered = ordered[:self.target_node_topk]
        return ordered

    # ------------------------------------------------------------------
    # Text token helpers
    # ------------------------------------------------------------------
    def _build_text_tokens(self, model, question: str, answer: str, max_len: int = 256):
        """
        Build tokenized (full, labels) pair for text loss computation.
        Preserves answer tokens; truncates prompt if necessary.
        """
        prompt = llama.format_prompt(question)
        ptoks = model.tokenizer.encode(prompt, bos=True, eos=False)
        atoks = model.tokenizer.encode(answer, bos=False, eos=True)
        max_prompt_len = max_len - len(atoks)
        if max_prompt_len <= 0:
            ptoks = []
            atoks = atoks[:max_len]
        else:
            ptoks = ptoks[:max_prompt_len]
        full = ptoks + atoks
        labels = [0] * len(ptoks) + atoks
        t = torch.tensor(full, dtype=torch.long, device=self.device).unsqueeze(0)
        l = torch.tensor(labels, dtype=torch.long, device=self.device).unsqueeze(0)
        return t, l

    # ------------------------------------------------------------------
    # QA-level targeted CE (weighted by QA subtype)
    # ------------------------------------------------------------------
    def compute_qa_loss(self, model, vq_all_half,
                        nodes: List[Dict]) -> Tuple[torch.Tensor, float, Dict]:
        total = None
        wsum = 0.0
        debug_sign = None  # collect sign_barrier debug info
        for nd in nodes:
            q = nd['qa'].get('question') or nd['qa'].get('Q') or ''
            if self.enable_suffix and nd.get('suffix'):
                q = q + ' ' + nd['suffix']
            st = _subtype(q)

            # sign_barrier: margin loss (target vs opposite simultaneously)
            if st == "sign_barrier":
                target = nd['target']
                opposite = "No." if target.lower().strip().startswith("yes") else "Yes."
                tok_t, lab_t = self._build_text_tokens(model, q, target)
                tok_o, lab_o = self._build_text_tokens(model, q, opposite)
                ce_target = model.compute_text_loss(vq_all_half, tok_t, lab_t)
                ce_opp    = model.compute_text_loss(vq_all_half, tok_o, lab_o)
                ce = ce_target - 0.2 * ce_opp
                debug_sign = {
                    "q": q[:50],
                    "target": target,
                    "opposite": opposite,
                    "target_ce": round(ce_target.item(), 4),
                    "opp_ce": round(ce_opp.item(), 4),
                    "margin": round(ce.item(), 4),
                }
            else:
                tokens, labels = self._build_text_tokens(model, q, nd['target'])
                ce = model.compute_text_loss(vq_all_half, tokens, labels)

            w = QA_LOSS_WEIGHTS.get(st, 1.0)
            total = w * ce if total is None else total + w * ce
            wsum += w
        if total is None:
            return torch.tensor(0.0, device=self.device), 0.0, None
        total = total / max(wsum, 1e-6)
        return total, total.item(), debug_sign

    # ------------------------------------------------------------------
    # Suffix greedy search
    # ------------------------------------------------------------------
    @torch.no_grad()
    def update_suffixes(self, model, vq_all_half, nodes: List[Dict]):
        if not self.enable_suffix or self.max_suffix_tokens <= 0:
            return
        for nd in nodes:
            best_s, best_ce = nd.get('suffix', ''), None
            for cand in self.suffix_pool:
                q = nd['qa'].get('question') or nd['qa'].get('Q') or ''
                q = q + ' ' + cand
                tokens, labels = self._build_text_tokens(model, q, nd['target'])
                ce = model.compute_text_loss(vq_all_half, tokens, labels).item()
                if best_ce is None or ce < best_ce:
                    best_ce, best_s = ce, cand
            nd['suffix'] = best_s

    # ------------------------------------------------------------------
    # Main optimization (global eps-ball)
    # ------------------------------------------------------------------
    def optimize_images(
        self,
        model,
        clean_imgs: torch.Tensor,        # [6, C, H, W] in [0, 1]  (feature-loss reference)
        start_imgs: torch.Tensor,        # [6, C, H, W] starting point
        eps_map: torch.Tensor,           # [6, 3, H, W]
        nodes: List[Dict],
    ) -> torch.Tensor:
        n_cams = clean_imgs.shape[0]

        # Freeze model parameters to save memory (only need gradient w.r.t. adv_imgs)
        original_training_mode = model.training
        frozen_params = []
        for p in model.parameters():
            frozen_params.append(p.requires_grad)
            p.requires_grad_(False)
        model.eval()

        # Build global eps-map (uniform across all pixels)
        # Aggressive pre-optimization memory cleanup
        gc.collect()
        torch.cuda.empty_cache()
        for layer in model.llama.layers:
            layer.attention.cache_k = None
            layer.attention.cache_v = None
        torch.cuda.empty_cache()

        # Boost eps_map around object coordinates for object-centric QA subtypes
        H, W = eps_map.shape[2], eps_map.shape[3]
        _BOOST_SUBTYPES = {"sign_barrier", "moving_status", "action", "collision"}
        for nd in nodes:
            q = nd['qa'].get('question') or nd['qa'].get('Q') or ''
            if _subtype(q) in _BOOST_SUBTYPES:
                eps_map = boost_eps_around_object(eps_map, q, H, W, radius=24, boost=1.2, eps_max=self.eps_max)#TODO

        mem_alloc = torch.cuda.memory_allocated() / (1024**3)
        mem_reserved = torch.cuda.memory_reserved() / (1024**3)
        print(f"  [GCP] GPU memory before optimization: {mem_alloc:.1f} GB alloc / {mem_reserved:.1f} GB reserved")

        # Reference visual features (from CLEAN images)
        with torch.no_grad():
            with torch.amp.autocast('cuda'):
                orig_all = model.forward_visual(clean_imgs.unsqueeze(0).half())
            orig_all = orig_all.float().detach()
            orig_per_cam = []
            for ci in range(n_cams):
                with torch.amp.autocast('cuda'):
                    cv = model.forward_visual(clean_imgs[ci:ci+1].unsqueeze(0).half())
                orig_per_cam.append(cv.float().detach())

        # Init with random noise bounded by eps_map
        noise = (torch.rand_like(start_imgs) * 2 - 1) * eps_map
        adv_imgs = torch.clamp(start_imgs.detach() + noise, 0, 1)
        velocity = torch.zeros_like(adv_imgs)
        use_single_cam = self.single_cam_freq > 0

        for step in range(self.steps):
            half = self.steps * 0.1
            if step > half:
                prog = (step - half) / (self.steps - half)
                cur_ss = self.step_size * 0.5 * (1 + math.cos(math.pi * prog))
            else:
                cur_ss = self.step_size

            adv_imgs = adv_imgs.requires_grad_(True)
            adv_eot = self.eot_transform(adv_imgs)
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

            if self.lambda_feat_mse > 0 or self.lambda_feat_cos > 0:
                # Visual feature loss (gradient ASCENT)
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

            # QA targeted CE
            qa_tag = "off"
            loss_qa_target = torch.tensor(0.0, device=self.device)
            sign_debug = None
            if self.lambda_qa > 0 and len(nodes) > 0:
                loss_qa_target, qa_val, sign_debug = self.compute_qa_loss(model, vq_all.half(), nodes)
                if sign_debug:
                    qa_tag = f"ce_target={qa_val:.3f}, CE_Yes={sign_debug['target_ce']:.2f}"
                else: 
                    qa_tag = f"ce_target={qa_val:.3f}"
            # Concept loss
            concept_tag = "off"
            loss_concept = torch.tensor(0.0, device=self.device)
            if self.lambda_concept > 0:
                cam_imgs = (adv_eot[cam_idx:cam_idx+1] if cam_idx >= 0 else adv_eot)
                loss_concept, sp, sn = self.compute_concept_loss(model, cam_imgs)
                concept_tag = f"p={sp:.3f}"

            # Composite (gradient ASCENT)
            loss = (loss_feat
                    + self.lambda_concept * loss_concept
                    - self.lambda_qa * loss_qa_target)

            model.zero_grad()
            loss.backward()

            if adv_imgs.grad is not None:
                g = adv_imgs.grad.data
                g_norm = torch.mean(torch.abs(g), dim=(1, 2, 3), keepdim=True) + 1e-8
                g = g / g_norm
                velocity = self.momentum * velocity + g
                perturb = cur_ss * velocity.sign()
                adv_new = adv_imgs.detach() + perturb

                # Global eps-ball: clamp to [start_imgs - eps_map, start_imgs + eps_map]
                adv_imgs = torch.min(torch.max(adv_new, start_imgs - eps_map),
                                     start_imgs + eps_map)
                adv_imgs = torch.clamp(adv_imgs, 0, 1)
                del g, perturb

            adv_imgs = adv_imgs.detach()

            if (self.enable_suffix and self.max_suffix_tokens > 0 and
                    step > 0 and step % self.suffix_update_every == 0):
                with torch.no_grad():
                    with torch.amp.autocast('cuda'):
                        vq_refresh = model.forward_visual(adv_imgs.unsqueeze(0).half())
                    self.update_suffixes(model, vq_refresh, nodes)

            if step % 5 == 0 or step == self.steps - 1:
                delta = (adv_imgs - start_imgs).abs()
                dm = delta.mean().item()
                dx = delta.max().item()
                print(f"    Step {step+1}/{self.steps}: loss={loss.item():.4f}  "
                      f"[cam={cam_tag} feat={loss_feat.item():.3f} qa[{qa_tag}] concept[{concept_tag}]]  "
                      f"perturb_max={dx:.4f}  perturb_mean={dm:.4f}")
                if self.writer is not None:
                    tag = self.tb_scene_id
                    self.writer.add_scalar(f'{tag}/loss', loss.item(), step)
                    self.writer.add_scalar(f'{tag}/loss_feat', loss_feat.item(), step)
                    self.writer.add_scalar(f'{tag}/loss_qa_target', loss_qa_target.item(), step)
                    self.writer.add_scalar(f'{tag}/perturb', dm, step)

        # Restore model parameters
        for p, requires_grad in zip(model.parameters(), frozen_params):
            p.requires_grad_(requires_grad)
        if original_training_mode:
            model.train()

        return adv_imgs.detach()

    # ------------------------------------------------------------------
    # Main entry
    # ------------------------------------------------------------------
    def attack(
        self,
        model,
        imgs: torch.Tensor,                     # [6, C, H, W] clean from data_root
        qa_path: str,
        scene_id: str,
        imgs_init: Optional[torch.Tensor] = None,
        target_map: Optional[Dict[str, str]] = None,
    ) -> Tuple[torch.Tensor, List[Dict]]:

        with open(qa_path, 'r') as f:
            qa_pairs = json.load(f)
        print(f"  Loaded {len(qa_pairs)} QA pairs")

        _, C, H, W = imgs.shape
        if imgs_init is not None:
            assert imgs_init.shape == imgs.shape
            start_imgs = imgs_init.to(imgs.device)
            print(f"  [GCP] Using external starting point (adv_dir).")
        else:
            start_imgs = imgs
            print(f"  [GCP] Starting from clean images (data_root).")

        print(f"  [GCP] eps range: {self.eps_min*255:.1f} ~ {self.eps_max*255:.1f}/255")

        # Load masks and build eps-map
        sky_masks, obj_masks, attn_masks = self.load_masks(scene_id, H, W)
        eps_map = self.build_eps_map(sky_masks, obj_masks, attn_masks)

        # Graph node selection
        nodes = self.select_target_nodes(model, imgs, qa_pairs, target_map)
        if len(nodes) > 0:
            show = nodes[:min(len(nodes), 8)]
            print(f"  [GCP] Selected {len(nodes)} target nodes (top-{len(show)} shown):")
            cnt = {}
            for nd in nodes:
                cnt[nd['cat']] = cnt.get(nd['cat'], 0) + 1
            print(f"         category counts: {cnt}")
            for nd in show:
                q_short = (nd['qa'].get('question') or nd['qa'].get('Q') or '')[:55]
                print(f"    [{nd['cat']}] I={nd['I']:.2f}  Q='{q_short}...' "
                      f"-> target='{nd['target']}'")

        # Optional initial suffix pass
        if self.enable_suffix and self.max_suffix_tokens > 0:
            print(f"  [GCP] Initial suffix search over {len(self.suffix_pool)} candidates...")
            with torch.no_grad():
                with torch.amp.autocast('cuda'):
                    vq0 = model.forward_visual(imgs.unsqueeze(0).half())
                self.update_suffixes(model, vq0, nodes)
            for nd in nodes[:3]:
                print(f"    [{nd['cat']}] suffix='{nd['suffix']}'")

        # Optimize
        adv_imgs = self.optimize_images(model, imgs, start_imgs, eps_map, nodes)
        return adv_imgs, self._run_inference(model, adv_imgs, qa_pairs)

    # ------------------------------------------------------------------
    # Post-attack inference
    # ------------------------------------------------------------------
    def _run_inference(self, model, imgs: torch.Tensor,
                       qa_pairs: List[Dict]) -> List[Dict]:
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
        results = []
        imgs_batch = imgs.unsqueeze(0).half()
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
