"""Deterministic EUCAST breakpoint engine for S/I/R classification & reasoning."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from .constants import ABX_CODE_CANON_MAP, CONFIG_DIR, SPECIES_CANON_MAP


@dataclass
class BreakpointResult:
    species: str
    abx_code: str
    diameter_mm: float
    sir: str  # "S", "I", "R", or "N. read"
    bp_r_lt: float | None
    bp_s_ge: float | None
    margin_to_s_mm: float | None
    is_intrinsic_r_alert: bool
    is_atu_borderline: bool
    reasoning: str


@lru_cache(maxsize=1)
def load_breakpoints(path: Path = CONFIG_DIR / "breakpoints.json") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def interpret_zone_diameter(
    species: str,
    abx_code: str,
    diameter_mm: float,
    apply_intrinsic_alert_override: bool = False,
) -> BreakpointResult:
    """Interpret an inhibition zone diameter (mm) using the verified EUCAST table."""
    bp_cfg = load_breakpoints()
    sp = SPECIES_CANON_MAP.get(species.strip(), species.strip())
    abx = ABX_CODE_CANON_MAP.get(abx_code.strip(), abx_code.strip())
    d = float(diameter_mm)

    intrinsic_list = bp_cfg.get("intrinsic_resistance_alerts", {}).get(sp, [])
    is_intrinsic = abx in intrinsic_list

    sp_table = bp_cfg.get("species_specific", {}).get(sp)
    if sp_table is not None:
        rule = sp_table.get(abx)
    else:
        rule = bp_cfg.get("enterobacterales", {}).get(abx)

    if rule is None or rule.get("no_breakpoint"):
        return BreakpointResult(
            species=sp,
            abx_code=abx,
            diameter_mm=d,
            sir="N. read",
            bp_r_lt=None,
            bp_s_ge=None,
            margin_to_s_mm=None,
            is_intrinsic_r_alert=is_intrinsic,
            is_atu_borderline=False,
            reasoning=f"No EUCAST disk-diffusion breakpoint defined for {sp} + {abx} (measured {d:.1f} mm).",
        )

    if rule.get("intrinsic_r"):
        return BreakpointResult(
            species=sp,
            abx_code=abx,
            diameter_mm=d,
            sir="R",
            bp_r_lt=None,
            bp_s_ge=None,
            margin_to_s_mm=-99.0,
            is_intrinsic_r_alert=True,
            is_atu_borderline=False,
            reasoning=f"{sp} has intrinsic/typical resistance to {abx} -> R (measured {d:.1f} mm).",
        )

    r_lt = float(rule["r_lt"])
    s_ge = float(rule["s_ge"])
    margin_to_s = d - s_ge

    if d < r_lt:
        sir = "R"
        rule_txt = f"{d:.1f} mm < R cutoff {r_lt:.0f} mm -> R"
    elif d >= s_ge:
        sir = "S"
        rule_txt = f"{d:.1f} mm >= S cutoff {s_ge:.0f} mm -> S (+{margin_to_s:.1f} mm margin)"
    else:
        sir = "I"
        rule_txt = f"{r_lt:.0f} mm <= {d:.1f} mm < {s_ge:.0f} mm -> I (Susceptible, increased exposure)"

    atu_range = rule.get("atu_range")
    is_atu = False
    if atu_range and atu_range[0] <= d <= atu_range[1]:
        is_atu = True
    elif abs(d - r_lt) <= 1.0 or abs(d - s_ge) <= 1.0:
        is_atu = True

    if is_intrinsic and apply_intrinsic_alert_override and sir != "R":
        sir = "R"
        rule_txt += f" [Overridden to R: EUCAST intrinsic resistance alert for {sp} + {abx}]"
    elif is_intrinsic and sir != "R":
        rule_txt += f" [Clinical Alert: {sp} commonly carries intrinsic resistance to {abx}]"

    if is_atu:
        rule_txt += " [Borderline/ATU zone +/-1 mm]"

    return BreakpointResult(
        species=sp,
        abx_code=abx,
        diameter_mm=d,
        sir=sir,
        bp_r_lt=r_lt,
        bp_s_ge=s_ge,
        margin_to_s_mm=round(margin_to_s, 2),
        is_intrinsic_r_alert=is_intrinsic,
        is_atu_borderline=is_atu,
        reasoning=rule_txt,
    )
