"""Grad-CAM explainability, zone-region agreement, and error-correlation analysis."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy import stats

from .breakpoints import interpret_zone_diameter
from .constants import OUTPUTS_DIR, PROCESSED_DIR
from .models import DiscPatchZoneNet


def compute_gradcam_batch(
    model: DiscPatchZoneNet,
    x: torch.Tensor,
    sp_idx: torch.Tensor,
    abx_idx: torch.Tensor,
    ppm: torch.Tensor,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute Grad-CAM on layer4 of DiscPatchZoneNet for a batch of patches.

    Returns: (pred_diam, pred_std, cam_160 [B,160,160], pred_mask_160 [B,160,160]).
    """
    model.eval()
    activations = {}
    gradients = {}

    def fwd_hook(_, __, out):
        activations["val"] = out

    def bwd_hook(_, __, grad_out):
        gradients["val"] = grad_out[0]

    h_f = model.layer4.register_forward_hook(fwd_hook)
    h_b = model.layer4.register_full_backward_hook(bwd_hook)
    try:
        model.zero_grad(set_to_none=True)
        x_req = x.detach().clone().requires_grad_(True)
        mu, lstd, mask_logits = model(x_req, sp_idx, abx_idx, ppm)
        mu.sum().backward()

        act = activations["val"].detach()   # (B, C, 20, 20)
        grad = gradients["val"].detach()    # (B, C, 20, 20)
        weights = grad.mean(dim=(2, 3), keepdim=True)  # (B, C, 1, 1)
        cam = torch.relu((weights * act).sum(dim=1))   # (B, 20, 20)

        # Normalize each sample's Grad-CAM to [0, 1]
        b_size, feat_h, feat_w = cam.shape
        cam_flat = cam.view(b_size, -1)
        c_max = cam_flat.max(dim=1, keepdim=True)[0].clamp(min=1e-6)
        cam_norm = (cam_flat / c_max).view(b_size, feat_h, feat_w)

        cam_up = torch.nn.functional.interpolate(
            cam_norm.unsqueeze(1), size=(160, 160), mode="bilinear", align_corners=False
        ).squeeze(1).cpu().numpy()
        mask_up = torch.nn.functional.interpolate(
            torch.sigmoid(mask_logits.detach()), size=(160, 160), mode="bilinear", align_corners=False
        ).squeeze(1).cpu().numpy()

        return (
            mu.detach().cpu().numpy(),
            torch.exp(lstd.detach()).cpu().numpy(),
            cam_up,
            mask_up,
        )
    finally:
        h_f.remove()
        h_b.remove()


def evaluate_cam_zone_agreement(
    cam_160: np.ndarray,
    pred_mask_160: np.ndarray,
    true_diam_mm: float,
    px_per_mm: float,
    half_size_px: int = 224,
) -> dict:
    """Measure agreement between Grad-CAM / predicted mask and verified inhibition zone."""
    coords = np.linspace(-half_size_px, half_size_px, 160, dtype=np.float32)
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    dist_mm = np.sqrt(xx ** 2 + yy ** 2) / px_per_mm
    true_r = true_diam_mm / 2.0

    # Verified inhibition zone disk (+1.5mm tolerance) and boundary annulus
    gt_disk = dist_mm <= (true_r + 1.5)
    if true_diam_mm <= 6.5:
        gt_boundary = dist_mm <= 5.0
    else:
        gt_boundary = np.abs(dist_mm - true_r) <= 2.5

    cam_sum = float(cam_160.sum()) + 1e-8
    energy_in_zone = float(cam_160[gt_disk].sum() / cam_sum)
    energy_on_boundary = float(cam_160[gt_boundary].sum() / cam_sum)

    # Pointing game: peak Grad-CAM pixel inside verified zone (+2mm tolerance)
    py, px = np.unravel_index(np.argmax(cam_160), cam_160.shape)
    peak_r_mm = float(dist_mm[py, px])
    pointing_in_zone = int(peak_r_mm <= (true_r + 2.0))
    peak_to_boundary_mm = float(abs(peak_r_mm - true_r))

    # IoU between binarized Grad-CAM (>= 0.4) and ground-truth disk
    cam_bin = cam_160 >= 0.4
    gt_exact = dist_mm <= true_r
    inter = float(np.logical_and(cam_bin, gt_exact).sum())
    union = float(np.logical_or(cam_bin, gt_exact).sum()) + 1e-8
    cam_iou = inter / union

    # Auxiliary segmentation mask IoU against verified zone
    pm_bin = pred_mask_160 >= 0.5
    pm_inter = float(np.logical_and(pm_bin, gt_exact).sum())
    pm_union = float(np.logical_or(pm_bin, gt_exact).sum()) + 1e-8
    seg_iou = pm_inter / pm_union

    return {
        "energy_in_zone": round(energy_in_zone, 4),
        "energy_on_boundary": round(energy_on_boundary, 4),
        "pointing_in_zone": pointing_in_zone,
        "peak_to_boundary_mm": round(peak_to_boundary_mm, 3),
        "cam_zone_iou": round(cam_iou, 4),
        "aux_mask_iou": round(seg_iou, 4),
    }


def render_disc_xai_overlay(
    patch_gray_or_bgr: np.ndarray,
    cam_160: np.ndarray,
    pred_diam_mm: float,
    px_per_mm: float,
    true_diam_mm: float | None = None,
    half_size_px: int = 224,
) -> np.ndarray:
    """Create RGB overlay showing Grad-CAM heatmap, predicted zone circle, and optional verified circle."""
    if patch_gray_or_bgr.ndim == 2:
        base_rgb = cv2.cvtColor(patch_gray_or_bgr, cv2.COLOR_GRAY2RGB)
    else:
        base_rgb = cv2.cvtColor(patch_gray_or_bgr, cv2.COLOR_BGR2RGB)
    h, w = base_rgb.shape[:2]

    cam_resized = cv2.resize(cam_160, (w, h), interpolation=cv2.INTER_LINEAR)
    cam_u8 = np.clip(cam_resized * 255.0, 0, 255).astype(np.uint8)
    heat_bgr = cv2.applyColorMap(cam_u8, cv2.COLORMAP_JET)
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)

    # Blend heatmap weighted by activation intensity so clear background stays sharp
    alpha = 0.42 * cam_resized[..., None]
    blended = np.clip(base_rgb * (1.0 - alpha) + heat_rgb * alpha, 0, 255).astype(np.uint8)

    scale = w / (2.0 * half_size_px)
    center = (w // 2, h // 2)
    # Predicted circle in bright cyan
    pred_r_px = max(2, int(round((pred_diam_mm / 2.0) * px_per_mm * scale)))
    cv2.circle(blended, center, pred_r_px, (0, 235, 255), 2, lineType=cv2.LINE_AA)

    # Verified SIRscan circle (if provided) in bright lime green (dashed/thin)
    if true_diam_mm is not None and not np.isnan(true_diam_mm):
        true_r_px = max(2, int(round((true_diam_mm / 2.0) * px_per_mm * scale)))
        cv2.circle(blended, center, true_r_px, (60, 255, 80), 2, lineType=cv2.LINE_AA)

    return blended


def run_oof_xai_analysis(batch_size: int = 64) -> dict:
    """Run out-of-fold Grad-CAM + verified zone agreement + error correlation across all 5 folds."""
    oof_path = OUTPUTS_DIR / "metrics" / "oof_predictions.csv"
    ckpt_dir = OUTPUTS_DIR / "checkpoints"
    fig_dir = OUTPUTS_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(oof_path)
    with open(ckpt_dir / "vocab.json", "r", encoding="utf-8") as f:
        vocab = json.load(f)
    sp_to_idx = {s: i for i, s in enumerate(vocab["species"])}
    abx_to_idx = {a: i for i, a in enumerate(vocab["abx"])}

    z = np.load(PROCESSED_DIR / "patch_cache.npz")
    spatial_u8 = z["spatial"]

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    records = [{} for _ in range(len(df))]
    sample_overlays = []

    for fold in range(5):
        model = DiscPatchZoneNet(len(vocab["species"]), len(vocab["abx"])).to(device)
        model.load_state_dict(torch.load(ckpt_dir / f"spatial_fold{fold}.pt", map_location=device))
        model.eval()

        fold_indices = np.where(df["fold"].values == fold)[0]
        for start in range(0, len(fold_indices), batch_size):
            b_idx = fold_indices[start : start + batch_size]
            x_raw = torch.from_numpy(spatial_u8[b_idx].astype(np.float32) / 255.0).to(device)
            x = torch.nn.functional.interpolate(x_raw, size=(96, 96), mode="bilinear", align_corners=False)
            sp_i = torch.tensor(df.iloc[b_idx]["species"].map(sp_to_idx).values, dtype=torch.long, device=device)
            abx_i = torch.tensor(df.iloc[b_idx]["abx_code"].map(abx_to_idx).values, dtype=torch.long, device=device)
            ppm = torch.tensor(df.iloc[b_idx]["px_per_mm"].values, dtype=torch.float32, device=device)

            pred_mu, pred_std, cam_160, mask_160 = compute_gradcam_batch(model, x, sp_i, abx_i, ppm)
            for j, row_idx in enumerate(b_idx):
                row = df.iloc[row_idx]
                if row["is_valid_diam"]:
                    metrics = evaluate_cam_zone_agreement(
                        cam_160[j],
                        mask_160[j],
                        float(row["diam_mm"]),
                        float(row["px_per_mm"]),
                    )
                    records[row_idx] = metrics
                    if len(sample_overlays) < 12 and row_idx % 280 == 0:
                        raw_patch = (spatial_u8[row_idx, 0] * 1.0).astype(np.uint8)
                        ov = render_disc_xai_overlay(
                            raw_patch,
                            cam_160[j],
                            float(pred_mu[j]),
                            float(row["px_per_mm"]),
                            true_diam_mm=float(row["diam_mm"]),
                        )
                        sample_overlays.append((row, ov, metrics))

    xai_df = pd.DataFrame(records)
    merged = pd.concat([df.reset_index(drop=True), xai_df], axis=1)
    valid = merged[merged["is_valid_diam"]].copy()
    valid["abs_error_mm"] = np.abs(valid["spatial_pred_mm"] - valid["diam_mm"])
    valid["ens_abs_error_mm"] = np.abs(valid["ensemble_pred_mm"] - valid["diam_mm"])
    valid["is_error_gt2mm"] = valid["abs_error_mm"] > 2.0

    # Evaluate S/I/R error groups
    valid["spatial_sir_pred"] = [
        interpret_zone_diameter(r["species"], r["abx_code"], r["spatial_pred_mm"]).sir
        for _, r in valid.iterrows()
    ]
    sir_eval = valid[valid["is_valid_sir"] & valid["spatial_sir_pred"].isin(["S", "I", "R"])].copy()
    sir_eval["is_sir_mismatch"] = sir_eval["spatial_sir_pred"] != sir_eval["sir_label"]

    # Statistical tests (Spearman correlations & Mann-Whitney U)
    rho_bnd, p_bnd = stats.spearmanr(valid["abs_error_mm"], valid["energy_on_boundary"])
    rho_iou, p_iou = stats.spearmanr(valid["abs_error_mm"], valid["cam_zone_iou"])
    rho_seg, p_seg = stats.spearmanr(valid["abs_error_mm"], valid["aux_mask_iou"])
    rho_unc, p_unc = stats.spearmanr(valid["abs_error_mm"], valid["spatial_std_mm"])
    rho_peak, p_peak = stats.spearmanr(valid["abs_error_mm"], valid["peak_to_boundary_mm"])

    acc_grp = valid[~valid["is_error_gt2mm"]]
    err_grp = valid[valid["is_error_gt2mm"]]
    u_bnd, u_bnd_p = stats.mannwhitneyu(acc_grp["energy_on_boundary"], err_grp["energy_on_boundary"], alternative="two-sided")
    u_seg, u_seg_p = stats.mannwhitneyu(acc_grp["aux_mask_iou"], err_grp["aux_mask_iou"], alternative="two-sided")

    sir_ok = sir_eval[~sir_eval["is_sir_mismatch"]]
    sir_bad = sir_eval[sir_eval["is_sir_mismatch"]]

    summary = {
        "n_evaluated_discs": int(len(valid)),
        "overall_xai_alignment": {
            "mean_energy_in_zone": round(float(valid["energy_in_zone"].mean()), 4),
            "mean_energy_on_boundary": round(float(valid["energy_on_boundary"].mean()), 4),
            "pointing_game_accuracy_pct": round(float(valid["pointing_in_zone"].mean() * 100.0), 2),
            "mean_peak_to_boundary_mm": round(float(valid["peak_to_boundary_mm"].mean()), 3),
            "mean_cam_zone_iou": round(float(valid["cam_zone_iou"].mean()), 4),
            "mean_aux_mask_iou": round(float(valid["aux_mask_iou"].mean()), 4),
        },
        "error_relationship": {
            "accurate_le2mm_n": int(len(acc_grp)),
            "error_gt2mm_n": int(len(err_grp)),
            "accurate_mean_boundary_energy": round(float(acc_grp["energy_on_boundary"].mean()), 4),
            "error_mean_boundary_energy": round(float(err_grp["energy_on_boundary"].mean()), 4),
            "mannwhitney_boundary_energy_p": float(u_bnd_p),
            "accurate_mean_aux_mask_iou": round(float(acc_grp["aux_mask_iou"].mean()), 4),
            "error_mean_aux_mask_iou": round(float(err_grp["aux_mask_iou"].mean()), 4),
            "mannwhitney_aux_mask_iou_p": float(u_seg_p),
            "accurate_pointing_pct": round(float(acc_grp["pointing_in_zone"].mean() * 100.0), 2),
            "error_pointing_pct": round(float(err_grp["pointing_in_zone"].mean() * 100.0), 2),
            "sir_correct_mean_aux_iou": round(float(sir_ok["aux_mask_iou"].mean()), 4),
            "sir_mismatch_mean_aux_iou": round(float(sir_bad["aux_mask_iou"].mean()), 4) if len(sir_bad) else None,
            "spearman_abs_err_vs_boundary_energy": {"rho": round(float(rho_bnd), 4), "p": float(p_bnd)},
            "spearman_abs_err_vs_cam_iou": {"rho": round(float(rho_iou), 4), "p": float(p_iou)},
            "spearman_abs_err_vs_aux_mask_iou": {"rho": round(float(rho_seg), 4), "p": float(p_seg)},
            "spearman_abs_err_vs_peak_dist_mm": {"rho": round(float(rho_peak), 4), "p": float(p_peak)},
            "spearman_abs_err_vs_pred_uncertainty": {"rho": round(float(rho_unc), 4), "p": float(p_unc)},
        },
    }

    merged.to_csv(OUTPUTS_DIR / "metrics" / "oof_predictions_with_xai.csv", index=False)
    with open(OUTPUTS_DIR / "metrics" / "xai_error_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Save summary plots
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    axes[0].boxplot(
        [acc_grp["aux_mask_iou"].values, err_grp["aux_mask_iou"].values],
        tick_labels=[f"Error <= 2mm\n(n={len(acc_grp)})", f"Error > 2mm\n(n={len(err_grp)})"],
    )
    axes[0].set_title("Zone-Mask IoU vs Prediction Error")
    axes[0].set_ylabel("Aux Inhibition-Zone IoU")

    axes[1].boxplot(
        [acc_grp["peak_to_boundary_mm"].values, err_grp["peak_to_boundary_mm"].values],
        tick_labels=["Error <= 2mm", "Error > 2mm"],
    )
    axes[1].set_title("Grad-CAM Peak Distance to True Edge")
    axes[1].set_ylabel("|r_peak - r_true| (mm)")

    axes[2].scatter(valid["spatial_std_mm"], valid["abs_error_mm"], alpha=0.2, s=10)
    axes[2].set_xlabel("Predicted Uncertainty (sigma, mm)")
    axes[2].set_ylabel("Absolute Error |pred - true| (mm)")
    axes[2].set_title(f"Uncertainty Calibration (rho={rho_unc:.3f})")
    plt.tight_layout()
    fig.savefig(fig_dir / "xai_error_analysis.png", dpi=180)
    plt.close(fig)

    # Save 3x4 sample Grad-CAM + zone boundary montage
    if sample_overlays:
        fig2, axs = plt.subplots(3, 4, figsize=(14, 10.5))
        for ax, (r_info, ov, met) in zip(axs.ravel(), sample_overlays):
            ax.imshow(ov)
            ax.set_title(
                f"{r_info['sample_id']} {r_info['abx_code']} ({r_info['sir_label']})\n"
                f"Pred {r_info['spatial_pred_mm']:.1f} vs True {r_info['diam_mm']:.0f}mm | Pt={met['pointing_in_zone']}",
                fontsize=8.5,
            )
            ax.axis("off")
        for ax in axs.ravel()[len(sample_overlays):]:
            ax.axis("off")
        fig2.suptitle("Grad-CAM + Predicted (Cyan) vs Verified SIRscan (Green) Boundaries", fontsize=12)
        plt.tight_layout()
        fig2.savefig(fig_dir / "gradcam_zone_montage.png", dpi=180)
        plt.close(fig2)

    return summary


if __name__ == "__main__":
    res = run_oof_xai_analysis()
    print(json.dumps(res, indent=2))
