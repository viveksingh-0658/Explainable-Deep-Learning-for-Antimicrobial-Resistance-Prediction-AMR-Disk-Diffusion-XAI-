"""Generate publication-grade 300-DPI paper figures in outputs/figures/paper/."""

from __future__ import annotations

import shutil
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from scipy import stats

from src.amr.inference import predict_plate

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs" / "figures" / "paper"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def make_fig1_dataset() -> Path:
    """Create 300-DPI Figure 1 comparing raw SIRscan scan vs verified reference."""
    orig = cv2.cvtColor(
        cv2.imread(str(ROOT / "doi_10_5061_dryad_5dv41nsfj__v20241013/images_original/1.1.1. original.jpg")),
        cv2.COLOR_BGR2RGB,
    )
    meas = cv2.cvtColor(
        cv2.imread(str(ROOT / "doi_10_5061_dryad_5dv41nsfj__v20241013/images_measured/1.1.1. measured.jpg")),
        cv2.COLOR_BGR2RGB,
    )
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), gridspec_kw={"width_ratios": [1.0, 1.38]})
    axes[0].imshow(orig)
    axes[0].set_title("(a) Raw 1024x1024 4x4 SIRscan Plate Scan (1.1.1)", fontsize=10.5, fontweight="bold")
    axes[0].axis("off")
    axes[1].imshow(meas)
    axes[1].set_title("(b) Independently Verified SIRscan Reference (Zones & S/I/R)", fontsize=10.5, fontweight="bold")
    axes[1].axis("off")
    out_p = OUT_DIR / "fig1_dataset_comparison.png"
    plt.tight_layout()
    fig.savefig(out_p, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_p


def make_fig2_architecture() -> Path:
    """Create clean IEEE-style pipeline architecture diagram (Figure 2)."""
    fig, ax = plt.subplots(figsize=(14.0, 6.6))
    ax.set_xlim(0, 104)
    ax.set_ylim(0, 54)
    ax.axis("off")

    def draw_box(x, y, w, h, title, body, fc="#F0F5FA", ec="#1E3A5F", tc="#1E3A5F", title_fs=9.5, body_fs=7.8):
        box = mpatches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.6,rounding_size=1.2",
            facecolor=fc, edgecolor=ec, linewidth=1.6,
        )
        ax.add_patch(box)
        ax.text(x + w / 2, y + h - 1.8, title, ha="center", va="top", fontsize=title_fs, fontweight="bold", color=tc)
        if body:
            ax.text(x + w / 2, y + (h - 3.2) / 2 + 0.3, body, ha="center", va="center", fontsize=body_fs, color="#1F2937", linespacing=1.26)

    def arrow(x1, y1, x2, y2, color="#334155"):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_width=0.42,head_length=0.6", color=color, lw=1.6),
        )

    ax.text(52, 52.0, "Proposed Disc-Centric Dual-View Deep Learning & XAI Pipeline", ha="center", va="center",
            fontsize=12.5, fontweight="bold", color="#0F172A")

    # Column 1: Input & Conditioning
    draw_box(1.5, 25.5, 14.5, 19.0, "1. Input",
             "Agar Plate Scan\n(Any Resolution /\nBordered Photo)\n+\nMicrobe Name\n& 4x4 Panel Type",
             fc="#E8F1FA", ec="#1D4ED8", tc="#1E3A8A")

    draw_box(1.5, 4.0, 14.5, 13.0, "Conditioning",
             "Species Emb (16-d)\n+ Antibiotic Emb (16-d)\n+ Calibrated px/mm",
             fc="#F1F5F9", ec="#475569", tc="#1E293B", title_fs=9.2, body_fs=7.6)

    # Column 2: CV Calibration
    draw_box(19.5, 24.5, 19.0, 21.0, "2. CV Calibration",
             "Multi-Scale 4x4\nAuto-Framing (1024x1024)\n\nDisc Localization\n(16 discs/plate -> 3,600)\n\n6mm Disc Calibration\n(mean 8.44 px/mm)\nReflect-Padded 448x448",
             fc="#F0FDF4", ec="#15803D", tc="#14532D")

    # Column 3: Dual Views
    draw_box(42.5, 34.0, 23.0, 14.0, "3A. Spatial Branch",
             "3-Ch Patch (96x96):\nRaw + CLAHE + Sobel\n\nDiscPatchZoneNet\n(316,739 params; ResBlocks)\n-> mu_sp, sigma_sp, 12x12 Mask",
             fc="#FFF7ED", ec="#C2410C", tc="#7C2D12")

    draw_box(42.5, 15.0, 23.0, 14.0, "3B. Polar Branch",
             "cv2.warpPolar (64x128):\nAngle x Radius (0-25 mm)\n\nPolarZoneNet\n(202,050 params; Conv1d)\n-> mu_po, sigma_po",
             fc="#FDF4FF", ec="#7E22CE", tc="#581C87")

    # Column 4 & 5: Ensemble & Clinical Output
    draw_box(69.5, 32.0, 14.5, 15.0, "4. Ensemble",
             "0.5 Spatial +\n0.5 Polar\n\nMAE: 2.387 mm\nRMSE: 4.299 mm\nCA: 88.58%",
             fc="#EEF2FF", ec="#3730A3", tc="#312E81")

    draw_box(87.5, 31.5, 14.5, 16.0, "5. Clinical Output",
             "Verified EUCAST\nBreakpoints -> S/I/R\n(+ATU & Intrinsic R)\n\nMargin-Based\nAntibiotic Ranking",
             fc="#ECFDF5", ec="#047857", tc="#064E3B")

    # Bottom Right: XAI & Microbe-Only Support (generous width & padding)
    draw_box(69.5, 4.0, 32.5, 18.0, "6. XAI & Microbe-Only Support",
             "layer4 Grad-CAM Heatmap + Predicted (Cyan)\n"
             "vs Verified (Green) Inhibition-Zone Rings\n"
             "Pointing Game: 76.88% | IoU Drop p = 1.08e-43\n"
             "Uncertainty vs Error: Spearman rho = 0.320\n"
             "Microbe-Only: Wilson 95% CI + Caveats",
             fc="#FEF2F2", ec="#B91C1C", tc="#7F1D1D", body_fs=7.6)

    # Clean non-crossing arrows
    arrow(16.6, 35.0, 18.9, 35.0)
    arrow(39.1, 38.0, 41.9, 41.0)
    arrow(39.1, 29.5, 41.9, 23.0)
    # Conditioning routes cleanly below CV box into left-bottom of 3B and up the channel between Col 2 & 3 into 3A
    ax.plot([16.6, 40.3, 40.3], [10.5, 10.5, 36.5], color="#64748B", lw=1.4, linestyle="--")
    arrow(40.3, 36.5, 41.9, 36.5, color="#64748B")
    arrow(40.3, 18.0, 41.9, 18.0, color="#64748B")

    arrow(66.1, 41.0, 68.9, 40.0)
    arrow(66.1, 22.5, 68.9, 36.0)
    arrow(84.6, 39.5, 86.9, 39.5)
    arrow(66.1, 35.5, 69.0, 16.5, color="#B91C1C")

    out_p = OUT_DIR / "fig2_architecture_pipeline.png"
    plt.tight_layout()
    fig.savefig(out_p, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_p


def make_fig3_xai_error() -> Path:
    """Create 300-DPI Figure 3 with panel labels (a), (b), (c) from verified OOF data."""
    oof = pd.read_csv(ROOT / "outputs/metrics/oof_predictions_with_xai.csv")
    valid = oof[oof["is_valid_diam"]].copy()
    valid["abs_error_mm"] = np.abs(valid["spatial_pred_mm"] - valid["diam_mm"])
    acc = valid[valid["abs_error_mm"] <= 2.0]
    err = valid[valid["abs_error_mm"] > 2.0]
    _, u_p = stats.mannwhitneyu(acc["aux_mask_iou"], err["aux_mask_iou"], alternative="two-sided")
    rho_unc, p_unc = stats.spearmanr(valid["abs_error_mm"], valid["spatial_std_mm"])

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))
    axes[0].boxplot(
        [acc["aux_mask_iou"].values, err["aux_mask_iou"].values],
        tick_labels=[f"Error <= 2 mm\n(n={len(acc)})", f"Error > 2 mm\n(n={len(err)})"],
        patch_artist=True,
        boxprops=dict(facecolor="#DBEAFE", color="#1E3A8A"),
        medianprops=dict(color="#DC2626", linewidth=2),
    )
    axes[0].set_title(f"(a) Zone-Mask IoU vs Error\n(Mann-Whitney p = {u_p:.2e})", fontsize=10.5, fontweight="bold")
    axes[0].set_ylabel("Auxiliary Inhibition-Zone IoU", fontsize=9.5)
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    axes[1].boxplot(
        [acc["peak_to_boundary_mm"].values, err["peak_to_boundary_mm"].values],
        tick_labels=[f"Error <= 2 mm\n(n={len(acc)})", f"Error > 2 mm\n(n={len(err)})"],
        patch_artist=True,
        boxprops=dict(facecolor="#DCFCE7", color="#166534"),
        medianprops=dict(color="#DC2626", linewidth=2),
    )
    axes[1].set_title("(b) Grad-CAM Peak Distance to Edge", fontsize=10.5, fontweight="bold")
    axes[1].set_ylabel("|r_peak - r_true| (mm)", fontsize=9.5)
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)

    axes[2].scatter(valid["spatial_std_mm"], valid["abs_error_mm"], alpha=0.22, s=11, color="#1D4ED8", edgecolors="none")
    axes[2].set_xlabel("Predicted Uncertainty sigma (mm)", fontsize=9.5)
    axes[2].set_ylabel("Absolute Error |pred - true| (mm)", fontsize=9.5)
    axes[2].set_title(f"(c) Uncertainty Calibration\n(Spearman rho = {rho_unc:.3f}, p = {p_unc:.2e})", fontsize=10.5, fontweight="bold")
    axes[2].grid(True, linestyle="--", alpha=0.4)

    out_p = OUT_DIR / "fig3_xai_error_analysis.png"
    plt.tight_layout()
    fig.savefig(out_p, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_p


def make_fig4_montage() -> Path:
    """Export high-res Figure 4 from verified gradcam_zone_montage.png."""
    src = ROOT / "outputs/figures/gradcam_zone_montage.png"
    out_p = OUT_DIR / "fig4_gradcam_zone_montage.png"
    shutil.copyfile(src, out_p)
    return out_p


def make_fig5_case_study(sample_id: str = "2.1.1") -> Path:
    """Create 300-DPI Figure 5 case study for ESBL E. coli isolate 2.1.1."""
    plates = pd.read_csv(ROOT / "data/processed/plates.csv", keep_default_na=False)
    meas = pd.read_csv(ROOT / "data/processed/measurements.csv", keep_default_na=False)
    meas["diam_mm"] = pd.to_numeric(meas["diam_mm"], errors="coerce")

    p_row = plates[plates["sample_id"] == sample_id].iloc[0]
    gt_df = meas[meas["sample_id"] == sample_id].copy()
    orig_raw = Path(p_row["orig_image_path"])
    orig_path = orig_raw if orig_raw.exists() else (ROOT / orig_raw)
    if not orig_path.exists():
        orig_path = ROOT / "doi_10_5061_dryad_5dv41nsfj__v20241013" / "images_original" / orig_raw.name
    meas_raw = Path(p_row["meas_image_path"])
    meas_path = meas_raw if meas_raw.exists() else (ROOT / meas_raw)
    if not meas_path.exists():
        meas_path = ROOT / "doi_10_5061_dryad_5dv41nsfj__v20241013" / "images_measured" / meas_raw.name
    orig_bgr = cv2.imread(str(orig_path))
    meas_rgb = cv2.cvtColor(cv2.imread(str(meas_path)), cv2.COLOR_BGR2RGB)
    res = predict_plate(orig_bgr, p_row["species"], p_row["panel_type"], ground_truth_df=gt_df)

    fig = plt.figure(figsize=(13.5, 8.2))
    gs = fig.add_gridspec(2, 12, height_ratios=[1.25, 0.9], hspace=0.28, wspace=0.18)

    ax_a = fig.add_subplot(gs[0, 0:4])
    ax_a.imshow(cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2RGB))
    ax_a.set_title(f"(a) Raw SIRscan Plate ({sample_id})\n{p_row['species']} ({p_row['resistance_mechanism']})", fontsize=9.8, fontweight="bold")
    ax_a.axis("off")

    ax_b = fig.add_subplot(gs[0, 4:8])
    ax_b.imshow(res["plate_annotated_rgb"])
    best_s = res["summary"]["best_systemic"]
    ax_b.set_title(
        f"(b) Ensemble Prediction ({res['px_per_mm']:.2f} px/mm)\nBest Systemic: {best_s['abx_code']} ({best_s['pred_diam_mm']:.1f} mm, {best_s['sir_pred']})",
        fontsize=9.8, fontweight="bold",
    )
    ax_b.axis("off")

    ax_c = fig.add_subplot(gs[0, 8:12])
    ax_c.imshow(meas_rgb)
    ax_c.set_title("(c) Verified SIRscan Reference\n(Green=S, Yellow=I, Red=R)", fontsize=9.8, fontweight="bold")
    ax_c.axis("off")

    tbl = res["ranked_table"]
    pick_abx = tbl["abx_code"].tolist()[:4]
    panel_tags = ["(d)", "(e)", "(f)", "(g)"]
    for idx, (code, tag) in enumerate(zip(pick_abx, panel_tags)):
        ax_d = fig.add_subplot(gs[1, idx * 3 : (idx + 1) * 3])
        row = tbl[tbl["abx_code"] == code].iloc[0]
        ax_d.imshow(res["disc_xai_overlays"][code])
        t_str = f"{row['true_diam_mm']:.0f}mm ({row['true_sir']})" if pd.notna(row["true_diam_mm"]) else "N/A"
        ax_d.set_title(
            f"{tag} Rank #{row['rank']}: {code}\nPred {row['pred_diam_mm']:.1f}mm ({row['sir_pred']}) | True {t_str}",
            fontsize=8.8, fontweight="bold",
        )
        ax_d.axis("off")

    out_p = OUT_DIR / "fig5_case_study_2_1_1.png"
    fig.savefig(out_p, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_p


if __name__ == "__main__":
    p1 = make_fig1_dataset()
    p2 = make_fig2_architecture()
    p3 = make_fig3_xai_error()
    p4 = make_fig4_montage()
    p5 = make_fig5_case_study("2.1.1")
    for p in (p1, p2, p3, p4, p5):
        print(f"Generated {p} ({p.stat().st_size / 1024:.1f} KB)")
