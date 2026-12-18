"""Ranking tested antibiotics on an individual plate by breakpoint margin & confidence."""

from __future__ import annotations

import pandas as pd

from .microbe_only import UTI_ONLY_ABX

TIER_MAP = {"S": 3, "I": 2, "R": 1, "N. read": 0}


def rank_plate_antibiotics(predictions_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Rank tested antibiotics on a plate and select the best-performing option.

    Expects columns: abx_code, abx_name, pred_diam_mm, pred_std_mm, sir_pred,
    bp_r_lt, bp_s_ge, margin_to_s_mm, is_intrinsic_r, is_atu.
    """
    df = predictions_df.copy()
    df["tier"] = df["sir_pred"].map(lambda x: TIER_MAP.get(x, 0))
    # Confidence-penalized safety margin above Susceptible breakpoint
    df["confidence_adjusted_margin_mm"] = df.apply(
        lambda r: (
            (float(r["margin_to_s_mm"]) - float(r.get("pred_std_mm", 0.0)))
            if pd.notna(r["margin_to_s_mm"])
            else -999.0
        ),
        axis=1,
    )
    df["clinical_scope"] = df["abx_code"].map(
        lambda c: "UTI-only" if c in UTI_ONLY_ABX else "Systemic"
    )

    ranked = df.sort_values(
        by=["tier", "confidence_adjusted_margin_mm", "pred_diam_mm"],
        ascending=[False, False, False],
    ).reset_index(drop=True)
    ranked.insert(0, "rank", range(1, len(ranked) + 1))

    best_overall = ranked.iloc[0].to_dict() if not ranked.empty else {}
    sys_candidates = ranked[ranked["clinical_scope"] == "Systemic"]
    best_systemic = sys_candidates.iloc[0].to_dict() if not sys_candidates.empty else best_overall

    summary = {
        "n_tested": int(len(ranked)),
        "counts_by_sir": ranked["sir_pred"].value_counts().to_dict(),
        "best_overall": best_overall,
        "best_systemic": best_systemic,
        "n_atu_borderline": int(ranked["is_atu"].sum()) if "is_atu" in ranked else 0,
    }
    return ranked, summary
