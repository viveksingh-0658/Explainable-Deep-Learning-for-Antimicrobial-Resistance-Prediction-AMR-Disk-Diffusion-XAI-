"""Interactive Streamlit Application for Explainable AMR Prediction & AST Ranking."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from src.amr.breakpoints import load_breakpoints
from src.amr.constants import OUTPUTS_DIR, PANEL_LAYOUTS, PROCESSED_DIR, PROJECT_ROOT, RAW_DATASET_DIR
from src.amr.inference import predict_plate
from src.amr.microbe_only import get_microbe_ast_summary

st.set_page_config(
    page_title="Explainable AMR Disk-Diffusion Analyzer",
    page_icon=":microscope:",
    layout="wide",
)


@st.cache_data
def load_manifest():
    plates = pd.read_csv(PROCESSED_DIR / "plates.csv", keep_default_na=False)
    meas = pd.read_csv(PROCESSED_DIR / "measurements.csv", keep_default_na=False)
    meas["diam_mm"] = pd.to_numeric(meas["diam_mm"], errors="coerce")
    with open(PROCESSED_DIR / "dataset_audit.json", "r", encoding="utf-8") as f:
        audit = json.load(f)
    return plates, meas, audit


def load_json_if_exists(path: Path) -> dict | None:
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


plates_df, meas_df, audit_info = load_manifest()
species_list = sorted(plates_df["species"].unique().tolist())

st.title("Explainable Antimicrobial Resistance (AMR) Disk-Diffusion System")
st.caption(
    "Dataset: Dryad SIRscan (`doi:10.5061/dryad.5dv41nsfj`, 225 isolates / 3,600 disc measurements) | "
    "Disc-Centric Spatial & Polar CNN Ensemble | EUCAST Breakpoints | Grad-CAM XAI"
)

tab1, tab2, tab3 = st.tabs([
    "1. Plate Image + Microbe Mode",
    "2. Microbe-Only Mode (AST Empirical)",
    "3. Benchmark, XAI & Dataset Verification",
])

with tab1:
    st.subheader("Antibiotic-Wise Zone Diameter, Breakpoint S/I/R, Ranking & Explainability")
    col_cfg1, col_cfg2 = st.columns([1, 2])

    with col_cfg1:
        source_mode = st.radio(
            "Image Input Source",
            ["Select Verified Dataset Plate", "Upload Custom Plate Image"],
            horizontal=False,
        )
        apply_intrinsic_ovr = st.checkbox(
            "Apply EUCAST Intrinsic Resistance Override",
            value=False,
            help="When enabled, species-intrinsic resistant combinations (e.g., Klebsiella + AM10) are forced to R.",
        )

        img_bgr = None
        selected_gt_df = None
        selected_meas_path = None

        if source_mode == "Select Verified Dataset Plate":
            sample_ids = sorted(plates_df["sample_id"].tolist())
            sel_sid = st.selectbox("Select Isolate Sample ID", sample_ids, index=0)
            p_row = plates_df[plates_df["sample_id"] == sel_sid].iloc[0]
            default_sp = p_row["species"]
            default_panel = p_row["panel_type"]
            selected_species = st.selectbox(
                "Microbe Species",
                species_list,
                index=species_list.index(default_sp),
            )
            panel_keys = list(PANEL_LAYOUTS.keys())
            selected_panel = st.selectbox(
                "4x4 Antibiotic Panel Layout",
                panel_keys,
                index=panel_keys.index(default_panel),
            )
            orig_raw = Path(p_row["orig_image_path"])
            orig_path = orig_raw if orig_raw.exists() else (PROJECT_ROOT / orig_raw)
            if not orig_path.exists():
                orig_path = RAW_DATASET_DIR / "images_original" / orig_raw.name
            meas_raw = Path(p_row["meas_image_path"])
            meas_path = meas_raw if meas_raw.exists() else (PROJECT_ROOT / meas_raw)
            if not meas_path.exists():
                meas_path = RAW_DATASET_DIR / "images_measured" / meas_raw.name
            img_bgr = cv2.imread(str(orig_path)) if orig_path.exists() else None
            selected_meas_path = str(meas_path) if meas_path.exists() else None
            selected_gt_df = meas_df[meas_df["sample_id"] == sel_sid].copy()
            st.info(
                f"Isolate `{sel_sid}` | SIRscan Species: **{default_sp}** | "
                f"Mechanism: **{p_row['resistance_mechanism']}**"
            )
            if img_bgr is None:
                st.warning("Raw plate image not found in this lightweight package. Switch to 'Upload Custom Plate Image' or use the Complete archive.")
        else:
            uploaded = st.file_uploader("Upload 4x4 SIRscan Plate Image (JPG/PNG)", type=["jpg", "jpeg", "png"])
            selected_species = st.selectbox("Microbe Species", species_list, index=0)
            selected_panel = st.selectbox("4x4 Antibiotic Panel Layout", list(PANEL_LAYOUTS.keys()), index=0)
            if uploaded is not None:
                pil_img = Image.open(uploaded).convert("RGB")
                img_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

    with col_cfg2:
        if img_bgr is not None:
            with st.spinner("Running 4x4 disc detection, 5-fold ensemble prediction, and Grad-CAM XAI..."):
                res = predict_plate(
                    img_bgr,
                    species=selected_species,
                    panel_type=selected_panel,
                    apply_intrinsic_override=apply_intrinsic_ovr,
                    ground_truth_df=selected_gt_df,
                )

            summ = res["summary"]
            best_sys = summ["best_systemic"]
            best_all = summ["best_overall"]

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Best Systemic Option", f"{best_sys.get('abx_code', '-')}", f"{best_sys.get('pred_diam_mm', 0):.1f} mm ({best_sys.get('sir_pred', '-')})")
            m2.metric("Best Overall (incl. UTI)", f"{best_all.get('abx_code', '-')}", f"{best_all.get('pred_diam_mm', 0):.1f} mm ({best_all.get('sir_pred', '-')})")
            cnts = summ["counts_by_sir"]
            m3.metric("S / I / R Counts", f"{cnts.get('S', 0)}S / {cnts.get('I', 0)}I / {cnts.get('R', 0)}R")
            m4.metric(
                "Calibrated Scale",
                f"{res['px_per_mm']:.2f} px/mm",
                f"ATU flags: {summ['n_atu_borderline']}" + (" | Auto-cropped" if res.get("auto_cropped") else ""),
            )

            img_c1, img_c2 = st.columns(2)
            with img_c1:
                st.image(res["plate_annotated_rgb"], caption="Predicted Zone Boundaries & S/I/R", width="stretch")
            with img_c2:
                if selected_meas_path and Path(selected_meas_path).exists():
                    st.image(selected_meas_path, caption="Independently Verified SIRscan Reference", width="stretch")

    if img_bgr is not None:
        st.markdown("### Ranked Tested Antibiotics & Breakpoint Reasoning")
        display_cols = [
            "rank", "abx_code", "abx_name", "clinical_scope", "pred_diam_mm", "pred_std_mm",
            "sir_pred", "bp_r_lt", "bp_s_ge", "margin_to_s_mm", "is_atu", "is_intrinsic_r", "reasoning",
        ]
        if selected_gt_df is not None:
            display_cols += ["true_diam_mm", "true_sir"]
        st.dataframe(res["ranked_table"][display_cols], width="stretch", hide_index=True)

        st.markdown("### Disc-Level Explainability (Grad-CAM + Zone Boundary + Breakpoint Logic)")
        abx_choices = res["ranked_table"]["abx_code"].tolist()
        sel_abx = st.selectbox("Inspect Antibiotic Disc XAI", abx_choices, index=0)
        row_xai = res["ranked_table"][res["ranked_table"]["abx_code"] == sel_abx].iloc[0]

        xc1, xc2 = st.columns([1, 1.5])
        with xc1:
            st.image(
                res["disc_xai_overlays"][sel_abx],
                caption=f"{sel_abx}: Grad-CAM + Predicted Boundary (Cyan)" + (
                    " vs Verified SIRscan Boundary (Green)" if pd.notna(row_xai.get("true_diam_mm")) else ""
                ),
                width="stretch",
            )
        with xc2:
            st.markdown(f"**Antibiotic:** {row_xai['abx_name']} (`{sel_abx}`)")
            st.markdown(f"**Predicted Zone Diameter:** `{row_xai['pred_diam_mm']:.1f} mm` (± `{row_xai['pred_std_mm']:.2f} mm` model uncertainty)")
            if pd.notna(row_xai.get("true_diam_mm")):
                st.markdown(f"**SIRscan Verified Diameter:** `{row_xai['true_diam_mm']:.1f} mm` (True S/I/R: `{row_xai['true_sir']}`)")
            st.markdown(f"**Predicted S/I/R:** `{row_xai['sir_pred']}` | **Clinical Scope:** `{row_xai['clinical_scope']}`")
            st.markdown(f"**Breakpoint Reasoning:** {row_xai['reasoning']}")
            if row_xai["is_atu"]:
                st.warning("Borderline / ATU Warning: Predicted diameter lies within ±1 mm of an EUCAST breakpoint.")
            if row_xai["is_intrinsic_r"]:
                st.warning(f"Intrinsic Resistance Alert: {selected_species} commonly exhibits intrinsic resistance to {sel_abx}.")

with tab2:
    st.subheader("Microbe-Only Mode: Empirical AST Ranking with Sample Counts & Limitations")
    sel_sp_only = st.selectbox("Select Microbe Species", species_list, index=0, key="microbe_only_sp")
    mo = get_microbe_ast_summary(sel_sp_only, meas_df)

    k1, k2, k3 = st.columns(3)
    k1.metric("Isolates in Dataset", f"{mo['n_isolates']}")
    if mo["best_systemic_option"]:
        bs = mo["best_systemic_option"]
        k2.metric("Best Systemic Option", bs["abx_code"], f"{bs['pct_S']}% S (n={bs['n_tested']})")
    if mo["best_overall_option"]:
        bo = mo["best_overall_option"]
        k3.metric("Top Ranked Overall", bo["abx_code"], f"{bo['pct_S']}% S (95% CI low={bo['wilson_ci95_low_pct']}%)")

    st.markdown("**Resistance Mechanism Breakdown in Dataset:** " + ", ".join(
        f"`{k}`: {v}" for k, v in mo["resistance_mechanism_distribution"].items()
    ))

    st.dataframe(mo["ranking_table"], width="stretch", hide_index=True)

    st.markdown("#### Limitations & Sample-Size Caveats")
    for lim in mo["limitations"]:
        st.warning(lim)

with tab3:
    st.subheader("Experimental Verification, 5-Fold Benchmark & Quantitative XAI")
    bench = load_json_if_exists(OUTPUTS_DIR / "metrics" / "benchmark_summary.json")
    xai_sum = load_json_if_exists(OUTPUTS_DIR / "metrics" / "xai_error_summary.json")

    if bench:
        st.markdown("### 5-Fold Isolate-Stratified Cross-Validation Benchmark")
        bench_df = pd.DataFrame(bench).T.reset_index().rename(columns={"index": "model"})
        st.dataframe(bench_df, width="stretch", hide_index=True)

    if xai_sum:
        st.markdown("### Quantitative Grad-CAM Agreement & Error-Correlation Analysis")
        xc1, xc2 = st.columns(2)
        with xc1:
            st.json(xai_sum["overall_xai_alignment"])
        with xc2:
            st.json(xai_sum["error_relationship"])

        fig1 = OUTPUTS_DIR / "figures" / "xai_error_analysis.png"
        fig2 = OUTPUTS_DIR / "figures" / "gradcam_zone_montage.png"
        if fig1.exists():
            st.image(str(fig1), caption="XAI Alignment & Uncertainty vs Prediction Error", width="stretch")
        if fig2.exists():
            st.image(str(fig2), caption="Out-of-Fold Grad-CAM + Zone Boundary Montage", width="stretch")

    st.markdown("### Dataset Verification Audit")
    st.json(audit_info)

    st.markdown("### Verified EUCAST Breakpoint Table (`config/breakpoints.json`)")
    st.json(load_breakpoints())
