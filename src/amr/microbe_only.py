"""Microbe-only empirical AST ranking with Wilson 95% CIs, counts, and limitations."""

from __future__ import annotations

import math
import pandas as pd

from .constants import ABX_FULL_NAMES, PROCESSED_DIR

UTI_ONLY_ABX = {"F100", "FF"}


def wilson_ci(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Compute Wilson score 95% confidence interval for a binomial proportion."""
    if total <= 0:
        return (0.0, 0.0)
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def get_microbe_ast_summary(
    species: str,
    measurements_df: pd.DataFrame | None = None,
) -> dict:
    """Rank antibiotics for a given microbe using verified dataset AST results."""
    if measurements_df is None:
        measurements_df = pd.read_csv(PROCESSED_DIR / "measurements.csv")

    sp_df = measurements_df[measurements_df["species"] == species]
    if sp_df.empty:
        raise ValueError(f"Unknown species: {species}")

    n_isolates = int(sp_df["sample_id"].nunique())
    mech_counts = (
        sp_df.drop_duplicates("sample_id")["resistance_mechanism"]
        .fillna("None")
        .value_counts()
        .to_dict()
    )

    valid_df = sp_df[sp_df["is_valid_sir"]].copy()
    rows = []
    for abx_code, grp in valid_df.groupby("abx_code"):
        n_tested = int(len(grp))
        n_s = int((grp["sir_label"] == "S").sum())
        n_i = int((grp["sir_label"] == "I").sum())
        n_r = int((grp["sir_label"] == "R").sum())
        pct_s = 100.0 * n_s / n_tested
        pct_i = 100.0 * n_i / n_tested
        pct_r = 100.0 * n_r / n_tested
        ci_low, ci_high = wilson_ci(n_s, n_tested)

        diams = grp["diam_mm"].dropna()
        med_diam = float(diams.median()) if len(diams) else None
        iqr_diam = float(diams.quantile(0.75) - diams.quantile(0.25)) if len(diams) else None

        if n_tested < 10:
            reliability = "Low (n < 10)"
        elif n_tested < 30:
            reliability = "Moderate (10 <= n < 30)"
        else:
            reliability = "Adequate (n >= 30)"

        note_parts = []
        if abx_code in UTI_ONLY_ABX:
            note_parts.append("UTI-restricted oral/urinary agent")
        if n_tested < 10:
            note_parts.append(f"small sample size (n={n_tested})")

        rows.append(
            {
                "abx_code": abx_code,
                "abx_name": ABX_FULL_NAMES.get(abx_code, abx_code),
                "n_tested": n_tested,
                "n_S": n_s,
                "n_I": n_i,
                "n_R": n_r,
                "pct_S": round(pct_s, 1),
                "pct_I": round(pct_i, 1),
                "pct_R": round(pct_r, 1),
                "wilson_ci95_low_pct": round(ci_low * 100.0, 1),
                "wilson_ci95_high_pct": round(ci_high * 100.0, 1),
                "median_diam_mm": round(med_diam, 1) if med_diam is not None else None,
                "iqr_diam_mm": round(iqr_diam, 1) if iqr_diam is not None else None,
                "sample_reliability": reliability,
                "notes": "; ".join(note_parts) if note_parts else "Systemic/general panel",
            }
        )

    ranking_df = pd.DataFrame(rows).sort_values(
        by=["wilson_ci95_low_pct", "pct_S", "n_tested"],
        ascending=[False, False, False],
    ).reset_index(drop=True)
    ranking_df.insert(0, "rank", range(1, len(ranking_df) + 1))

    # Best systemic option (excluding UTI-only unless everything is UTI-only)
    sys_df = ranking_df[~ranking_df["abx_code"].isin(UTI_ONLY_ABX)]
    best_overall = ranking_df.iloc[0].to_dict() if not ranking_df.empty else None
    best_systemic = sys_df.iloc[0].to_dict() if not sys_df.empty else best_overall

    n_not_read = int((~sp_df["is_valid_sir"]).sum())
    limitations = [
        f"Dataset contains {n_isolates} isolate(s) for {species} from University of Zurich routine diagnostics (2020-2022), enriched for ESBL/AmpC/carbapenemase resistance mechanisms ({mech_counts}). Resistance rates may exceed general community baselines.",
        "Ranking uses the lower bound of the 95% Wilson confidence interval for %Susceptible so tiny-sample antibiotics (n < 10) do not artificially outrank well-sampled agents.",
        "Microbe-only mode reflects historical AST frequencies without patient-specific plate evidence, infection site (e.g., F100/FF are UTI-only), PK/PD, or dosing.",
    ]
    if n_isolates < 10:
        limitations.insert(
            0,
            f"CRITICAL SAMPLE LIMITATION: Only {n_isolates} isolate(s) available for {species} in this dataset; empirical rankings have wide uncertainty intervals.",
        )
    if n_not_read > 0:
        limitations.append(
            f"{n_not_read} disc row(s) marked 'N. read' (no species-specific EUCAST breakpoint) were excluded from %S/%I/%R rates."
        )

    return {
        "species": species,
        "n_isolates": n_isolates,
        "resistance_mechanism_distribution": mech_counts,
        "best_overall_option": best_overall,
        "best_systemic_option": best_systemic,
        "ranking_table": ranking_df,
        "limitations": limitations,
    }
