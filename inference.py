"""
CAMELYON16 / PatchCamelyon (PCam) Inference Pipeline.

Implements the 3-stage histopathology analysis pipeline from:
Bejnordi et al. (JAMA, 2017) - Diagnostic Assessment of Deep Learning Algorithms
for Detection of Lymph Node Metastases in Women With Breast Cancer:
  1. Tissue Segmentation (background filtering)
  2. Patch-Level CNN Classification (sliding-window batched inference)
  3. Slide/Region-Level Aggregation & Probability Heatmap Visualization
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import cv2
import matplotlib
import numpy as np
import timm
import torch
from PIL import Image

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

AVAILABLE_MODELS: Dict[str, str] = {
    "ResNet-50 (TIA Toolbox PCam)": "1aurent/resnet50.tiatoolbox-pcam",
    "ResNet-34 (TIA Toolbox PCam)": "1aurent/resnet34.tiatoolbox-pcam",
    "ResNet-18 (TIA Toolbox PCam)": "1aurent/resnet18.tiatoolbox-pcam",
}


@dataclass
class PatchResult:
    probability: float
    x: int
    y: int
    size: int
    image: Image.Image


@dataclass
class InferenceResult:
    verdict: str
    is_positive: bool
    max_prob: float
    mean_tissue_prob: float
    positive_area_pct: float
    total_patches: int
    tissue_patches: int
    positive_patches: int
    inference_time_sec: float
    device_used: str
    mode: str  # "single_patch" or "sliding_window"
    prob_map: np.ndarray  # float32 (H, W) in [0, 1]
    tissue_mask: np.ndarray  # bool (H, W)
    tissue_mask_vis: np.ndarray  # uint8 RGB (H, W, 3)
    heatmap_rgb: np.ndarray  # uint8 RGB (H, W, 3)
    overlay_rgb: np.ndarray  # uint8 RGB (H, W, 3)
    patch_probs: List[float] = field(default_factory=list)
    top_patches: List[PatchResult] = field(default_factory=list)


def get_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_model(model_key: str, device: str | None = None):
    """Load a pretrained PatchCamelyon model from Hugging Face via timm."""
    if model_key not in AVAILABLE_MODELS:
        raise ValueError(f"Unknown model key: {model_key}")
    repo_id = AVAILABLE_MODELS[model_key]
    dev = device or get_device()

    model = timm.create_model(f"hf-hub:{repo_id}", pretrained=True)
    model.eval()
    model.to(dev)

    data_cfg = timm.data.resolve_model_data_config(model)
    transform = timm.data.create_transform(**data_cfg, is_training=False)
    return model, transform, dev


def compute_tissue_mask(
    rgb: np.ndarray,
    brightness_thresh: int = 228,
    saturation_thresh: int = 16,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Segment H&E histological tissue from white glass-slide background.

    Returns:
        mask: boolean array (H, W) where True indicates tissue.
        vis: uint8 RGB visualization (H, W, 3) showing detected tissue contours.
    """
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    # Tissue pixels are either stained (higher saturation) or darker than white slide
    mask = (hsv[:, :, 1] > saturation_thresh) | (gray < brightness_thresh)
    mask_u8 = mask.astype(np.uint8) * 255

    # Light morphological cleanup for larger images
    h, w = rgb.shape[:2]
    if min(h, w) >= 192:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, k)
        mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, k)

    tissue_bool = mask_u8 > 0

    # Create clean visualization: dim background, highlight tissue boundary in teal
    vis = rgb.copy()
    bg_tint = np.full_like(rgb, (235, 240, 248), dtype=np.uint8)
    vis[~tissue_bool] = (0.35 * vis[~tissue_bool] + 0.65 * bg_tint[~tissue_bool]).astype(
        np.uint8
    )

    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(vis, contours, -1, (0, 180, 160), 2)

    return tissue_bool, vis


def render_heatmap_and_overlay(
    rgb: np.ndarray,
    prob_map: np.ndarray,
    evaluated_mask: np.ndarray,
    alpha: float = 0.45,
) -> Tuple[np.ndarray, np.ndarray]:
    """Render a Turbo probability heatmap and a semi-transparent overlay on the H&E image."""
    clipped = np.clip(prob_map, 0.0, 1.0)
    cmap = matplotlib.colormaps["turbo"]
    colored = (cmap(clipped)[:, :, :3] * 255.0).astype(np.uint8)

    # Mask non-evaluated background as clean neutral gray on standalone heatmap
    heatmap_rgb = colored.copy()
    heatmap_rgb[~evaluated_mask] = (242, 244, 248)

    # On overlay, blend smoothly weighted by alpha (stronger highlight for higher probabilities)
    overlay = rgb.astype(np.float32).copy()
    weight = np.where(evaluated_mask, alpha * np.clip(clipped * 1.4, 0.12, 1.0), 0.0)
    weight_3 = weight[:, :, None]
    overlay = (1.0 - weight_3) * overlay + weight_3 * colored.astype(np.float32)
    overlay_rgb = np.clip(overlay, 0, 255).astype(np.uint8)

    return heatmap_rgb, overlay_rgb


def _grid_positions(length: int, patch_size: int, stride: int) -> List[int]:
    if length <= patch_size:
        return [0]
    positions = list(range(0, length - patch_size + 1, stride))
    if positions[-1] != length - patch_size:
        positions.append(length - patch_size)
    return positions


def run_inference(
    image: Image.Image,
    model: torch.nn.Module,
    transform,
    device: str,
    patch_size: int = 96,
    stride: int = 48,
    threshold: float = 0.5,
    min_tissue_ratio: float = 0.15,
    heatmap_alpha: float = 0.5,
    batch_size: int = 64,
    use_tissue_mask: bool = True,
) -> InferenceResult:
    """Run end-to-end tissue masking, CNN patch inference, and heatmap aggregation."""
    t0 = time.perf_counter()

    rgb_pil = image.convert("RGB")
    rgb = np.array(rgb_pil)
    h, w = rgb.shape[:2]

    tissue_mask, tissue_mask_vis = compute_tissue_mask(rgb)

    # Case 1: Single patch (e.g., 96x96 PCam patch)
    if max(h, w) <= patch_size + 32:
        tensor = transform(rgb_pil).unsqueeze(0).to(device)
        with torch.inference_mode():
            logits = model(tensor)
            prob = float(torch.softmax(logits, dim=-1)[0, 1].item())

        prob_map = np.full((h, w), prob, dtype=np.float32)
        eval_mask = np.ones((h, w), dtype=bool)
        heatmap_rgb, overlay_rgb = render_heatmap_and_overlay(
            rgb, prob_map, eval_mask, alpha=heatmap_alpha
        )

        is_pos = prob >= threshold
        verdict = (
            "Metastasis Suspected" if is_pos else "Normal (No Metastasis Detected)"
        )
        elapsed = time.perf_counter() - t0
        return InferenceResult(
            verdict=verdict,
            is_positive=is_pos,
            max_prob=prob,
            mean_tissue_prob=prob,
            positive_area_pct=100.0 if is_pos else 0.0,
            total_patches=1,
            tissue_patches=1,
            positive_patches=1 if is_pos else 0,
            inference_time_sec=elapsed,
            device_used=device,
            mode="single_patch",
            prob_map=prob_map,
            tissue_mask=tissue_mask,
            tissue_mask_vis=tissue_mask_vis,
            heatmap_rgb=heatmap_rgb,
            overlay_rgb=overlay_rgb,
            patch_probs=[prob],
            top_patches=[PatchResult(probability=prob, x=0, y=0, size=min(h, w), image=rgb_pil)],
        )

    # Case 2: Sliding-window inference on larger histological region
    ys = _grid_positions(h, patch_size, stride)
    xs = _grid_positions(w, patch_size, stride)

    all_coords: List[Tuple[int, int]] = [(y, x) for y in ys for x in xs]
    total_patches = len(all_coords)

    selected_coords: List[Tuple[int, int]] = []
    for y, x in all_coords:
        if not use_tissue_mask:
            selected_coords.append((y, x))
        else:
            patch_mask = tissue_mask[y : y + patch_size, x : x + patch_size]
            if float(patch_mask.mean()) >= min_tissue_ratio:
                selected_coords.append((y, x))

    # Fallback if image had very faint staining and everything was filtered
    if not selected_coords:
        selected_coords = all_coords

    patch_probs: List[float] = []
    patch_tensors: List[torch.Tensor] = []

    for y, x in selected_coords:
        crop = rgb_pil.crop((x, y, x + patch_size, y + patch_size))
        patch_tensors.append(transform(crop))

    with torch.inference_mode():
        for i in range(0, len(patch_tensors), batch_size):
            batch = torch.stack(patch_tensors[i : i + batch_size]).to(device)
            logits = model(batch)
            probs = torch.softmax(logits, dim=-1)[:, 1].detach().cpu().numpy()
            patch_probs.extend(probs.tolist())

    # Aggregate overlapping windows into a continuous spatial probability map
    prob_sum = np.zeros((h, w), dtype=np.float32)
    prob_cnt = np.zeros((h, w), dtype=np.float32)

    for (y, x), p in zip(selected_coords, patch_probs):
        prob_sum[y : y + patch_size, x : x + patch_size] += p
        prob_cnt[y : y + patch_size, x : x + patch_size] += 1.0

    evaluated_mask = prob_cnt > 0
    prob_map = np.zeros((h, w), dtype=np.float32)
    prob_map[evaluated_mask] = prob_sum[evaluated_mask] / prob_cnt[evaluated_mask]

    # Smooth probability map slightly for clean visual transition between windows
    blur_k = max(3, (stride // 2) | 1)
    if blur_k <= 31:
        smoothed = cv2.GaussianBlur(prob_map, (blur_k, blur_k), 0)
        prob_map = np.where(evaluated_mask, smoothed, 0.0)

    # Restrict visual heatmap to detected tissue when tissue masking is enabled
    visual_mask = evaluated_mask & tissue_mask if use_tissue_mask else evaluated_mask
    if not visual_mask.any():
        visual_mask = evaluated_mask

    heatmap_rgb, overlay_rgb = render_heatmap_and_overlay(
        rgb, prob_map, visual_mask, alpha=heatmap_alpha
    )

    # Slide/region-level diagnostic metrics extracted from the aggregated probability heatmap
    max_prob = float(prob_map[visual_mask].max()) if visual_mask.any() else 0.0
    mean_tissue_prob = (
        float(prob_map[visual_mask].mean()) if visual_mask.any() else 0.0
    )
    positive_area_pct = (
        float((prob_map[visual_mask] >= threshold).mean() * 100.0)
        if visual_mask.any()
        else 0.0
    )
    positive_patches = sum(1 for p in patch_probs if p >= threshold)
    is_pos = max_prob >= threshold
    verdict = "Metastasis Suspected" if is_pos else "Normal (No Metastasis Detected)"

    # Top-3 most suspicious patches (non-overlapping preference)
    ranked = sorted(
        zip(patch_probs, selected_coords), key=lambda item: item[0], reverse=True
    )
    top_patches: List[PatchResult] = []
    for p, (y, x) in ranked:
        if len(top_patches) >= 3:
            break
        # Avoid nearly identical overlapping crops in the top-3 gallery
        if any(
            abs(y - tp.y) < patch_size // 2 and abs(x - tp.x) < patch_size // 2
            for tp in top_patches
        ):
            continue
        crop = rgb_pil.crop((x, y, x + patch_size, y + patch_size))
        top_patches.append(PatchResult(probability=float(p), x=x, y=y, size=patch_size, image=crop))

    elapsed = time.perf_counter() - t0
    return InferenceResult(
        verdict=verdict,
        is_positive=is_pos,
        max_prob=max_prob,
        mean_tissue_prob=mean_tissue_prob,
        positive_area_pct=positive_area_pct,
        total_patches=total_patches,
        tissue_patches=len(selected_coords),
        positive_patches=positive_patches,
        inference_time_sec=elapsed,
        device_used=device,
        mode="sliding_window",
        prob_map=prob_map,
        tissue_mask=tissue_mask,
        tissue_mask_vis=tissue_mask_vis,
        heatmap_rgb=heatmap_rgb,
        overlay_rgb=overlay_rgb,
        patch_probs=patch_probs,
        top_patches=top_patches,
    )
