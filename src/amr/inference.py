"""End-to-end plate inference combining 5-fold ensemble, breakpoints, ranking, and Grad-CAM."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from .breakpoints import interpret_zone_diameter
from .constants import (
    ABX_FULL_NAMES,
    OUTPUTS_DIR,
    PANEL_LAYOUTS,
    PLATE_SIZE_PX,
    PROCESSED_DIR,
    identify_panel_type,
)
from .disc_detector import detect_discs_4x4, extract_disc_patch, normalize_plate_image
from .models import (
    DiscPatchZoneNet,
    PolarZoneNet,
    build_polar_patch_tensor,
    build_spatial_patch_tensor,
)
from .ranking import rank_plate_antibiotics
from .xai import compute_gradcam_batch, render_disc_xai_overlay


@lru_cache(maxsize=1)
def load_ensemble_models():
    """Load vocab and all 5-fold spatial + polar checkpoints once."""
    ckpt_dir = OUTPUTS_DIR / "checkpoints"
    with open(ckpt_dir / "vocab.json", "r", encoding="utf-8") as f:
        vocab = json.load(f)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    spatial_models = []
    polar_models = []
    for fold in range(5):
        sp_p = ckpt_dir / f"spatial_fold{fold}.pt"
        po_p = ckpt_dir / f"polar_fold{fold}.pt"
        if sp_p.exists():
            m_sp = DiscPatchZoneNet(len(vocab["species"]), len(vocab["abx"])).to(device)
            m_sp.load_state_dict(torch.load(sp_p, map_location=device))
            m_sp.eval()
            spatial_models.append(m_sp)
        if po_p.exists():
            m_po = PolarZoneNet(len(vocab["species"]), len(vocab["abx"])).to(device)
            m_po.load_state_dict(torch.load(po_p, map_location=device))
            m_po.eval()
            polar_models.append(m_po)

    return vocab, spatial_models, polar_models, device


def predict_plate(
    img_bgr_or_gray: np.ndarray,
    species: str,
    panel_type: str = "panel_entero_urine",
    apply_intrinsic_override: bool = False,
    ground_truth_df: pd.DataFrame | None = None,
) -> dict:
    """Run full antibiotic-wise prediction, breakpoint S/I/R, ranking, and XAI on a plate image."""
    vocab, spatial_models, polar_models, device = load_ensemble_models()
    sp_to_idx = {s: i for i, s in enumerate(vocab["species"])}
    abx_to_idx = {a: i for i, a in enumerate(vocab["abx"])}

    gray, was_auto_cropped = normalize_plate_image(img_bgr_or_gray)
    centers, confs, px_per_mm = detect_discs_4x4(gray, already_normalized=True)
    layout = PANEL_LAYOUTS[panel_type]

    sp_idx_val = sp_to_idx.get(species, 0)
    spatial_tensors = []
    polar_tensors = []
    abx_indices = []
    disc_meta = []

    for r_i in range(4):
        for c_i in range(4):
            abx_code = layout[r_i][c_i]
            cx, cy = float(centers[r_i, c_i, 0]), float(centers[r_i, c_i, 1])
            spatial_tensors.append(build_spatial_patch_tensor(gray, cx, cy, out_size=96, half_size_px=224))
            polar_tensors.append(build_polar_patch_tensor(gray, cx, cy, px_per_mm=px_per_mm))
            abx_indices.append(abx_to_idx.get(abx_code, 0))
            disc_meta.append((r_i, c_i, abx_code, cx, cy, float(confs[r_i, c_i])))

    x_sp = torch.from_numpy(np.stack(spatial_tensors)).to(device)
    x_po = torch.from_numpy(np.stack(polar_tensors)).to(device)
    sp_t = torch.full((16,), sp_idx_val, dtype=torch.long, device=device)
    abx_t = torch.tensor(abx_indices, dtype=torch.long, device=device)
    ppm_t = torch.full((16,), px_per_mm, dtype=torch.float32, device=device)

    # Ensemble across all folds; compute Grad-CAM on fold 0 spatial model (or average across folds)
    sp_mus, sp_stds, cams = [], [], []
    for m_sp in spatial_models:
        mu, std, cam_160, _ = compute_gradcam_batch(m_sp, x_sp, sp_t, abx_t, ppm_t)
        sp_mus.append(mu)
        sp_stds.append(std)
        cams.append(cam_160)

    po_mus, po_stds = [], []
    with torch.no_grad():
        for m_po in polar_models:
            mu_p, lstd_p = m_po(x_po, sp_t, abx_t)
            po_mus.append(mu_p.cpu().numpy())
            po_stds.append(torch.exp(lstd_p).cpu().numpy())

    mean_sp = np.mean(sp_mus, axis=0)
    mean_po = np.mean(po_mus, axis=0) if po_mus else mean_sp
    pred_diam = np.clip(0.5 * mean_sp + 0.5 * mean_po, 6.0, 48.0)
    pred_std = 0.5 * (np.mean(sp_stds, axis=0) + (np.mean(po_stds, axis=0) if po_stds else np.mean(sp_stds, axis=0))) + 0.5 * np.abs(mean_sp - mean_po)
    mean_cam = np.mean(cams, axis=0)

    # Full-plate annotated RGB image + individual disc XAI overlays
    plate_annotated = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    gt_lookup = {}
    if ground_truth_df is not None and not ground_truth_df.empty:
        for _, gr in ground_truth_df.iterrows():
            gt_lookup[gr["abx_code"]] = gr

    rows = []
    disc_overlays = {}
    sir_colors = {
        "S": (50, 220, 90),
        "I": (245, 195, 45),
        "R": (235, 65, 65),
        "N. read": (200, 90, 220),
    }

    for idx, (r_i, c_i, abx_code, cx, cy, disc_conf) in enumerate(disc_meta):
        d_pred = float(round(pred_diam[idx], 1))
        d_std = float(round(pred_std[idx], 2))
        bp = interpret_zone_diameter(
            species, abx_code, d_pred, apply_intrinsic_alert_override=apply_intrinsic_override
        )
        gt = gt_lookup.get(abx_code)
        true_d = float(gt["diam_mm"]) if gt is not None and pd.notna(gt["diam_mm"]) else None
        true_sir = str(gt["sir_label"]) if gt is not None else None

        # Draw circle on full plate
        col = sir_colors.get(bp.sir, (0, 220, 255))
        rad_px = max(6, int(round((d_pred / 2.0) * px_per_mm)))
        cv2.circle(plate_annotated, (int(round(cx)), int(round(cy))), rad_px, col, 3, lineType=cv2.LINE_AA)
        label_txt = f"{abx_code} {d_pred:.0f}mm ({bp.sir})"
        cv2.rectangle(
            plate_annotated,
            (int(round(cx)) - 42, int(round(cy)) + 16),
            (int(round(cx)) + 58, int(round(cy)) + 34),
            (18, 22, 28),
            -1,
        )
        cv2.putText(
            plate_annotated,
            label_txt,
            (int(round(cx)) - 39, int(round(cy)) + 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            col,
            1,
            cv2.LINE_AA,
        )

        # Render disc-level Grad-CAM + zone boundary overlay
        raw_patch = extract_disc_patch(gray, cx, cy, half_size_px=224, out_size_px=224)
        disc_overlays[abx_code] = render_disc_xai_overlay(
            raw_patch, mean_cam[idx], d_pred, px_per_mm, true_diam_mm=true_d, half_size_px=224
        )

        rows.append(
            {
                "abx_code": abx_code,
                "abx_name": ABX_FULL_NAMES.get(abx_code, abx_code),
                "grid_pos": f"R{r_i+1}C{c_i+1}",
                "disc_conf": round(disc_conf, 3),
                "pred_diam_mm": d_pred,
                "pred_std_mm": d_std,
                "sir_pred": bp.sir,
                "bp_r_lt": bp.bp_r_lt,
                "bp_s_ge": bp.bp_s_ge,
                "margin_to_s_mm": bp.margin_to_s_mm,
                "is_intrinsic_r": bp.is_intrinsic_r_alert,
                "is_atu": bp.is_atu_borderline,
                "reasoning": bp.reasoning,
                "true_diam_mm": true_d,
                "true_sir": true_sir,
            }
        )

    pred_df = pd.DataFrame(rows)
    ranked_df, rank_summary = rank_plate_antibiotics(pred_df)

    return {
        "species": species,
        "panel_type": panel_type,
        "px_per_mm": round(px_per_mm, 3),
        "auto_cropped": was_auto_cropped,
        "ranked_table": ranked_df,
        "summary": rank_summary,
        "plate_annotated_rgb": plate_annotated,
        "disc_xai_overlays": disc_overlays,
    }
