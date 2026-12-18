"""Verification tests for breakpoint engine, microbe-only mode, disc detection, and models."""

from __future__ import annotations

import cv2
import numpy as np
import pandas as pd
import torch

from src.amr.breakpoints import interpret_zone_diameter
from src.amr.constants import NOMINAL_COL_XS, NOMINAL_ROW_YS, RAW_DATASET_DIR
from src.amr.disc_detector import detect_discs_4x4, normalize_plate_image
from src.amr.microbe_only import get_microbe_ast_summary
from src.amr.models import DiscPatchZoneNet, PolarZoneNet
from src.amr.ranking import rank_plate_antibiotics


def test_breakpoint_engine():
    r_s = interpret_zone_diameter("Escherichia coli", "CIP", 26.0)
    assert r_s.sir == "S"
    assert r_s.margin_to_s_mm == 1.0

    r_i = interpret_zone_diameter("Escherichia coli", "CIP", 23.0)
    assert r_i.sir == "I"

    r_r = interpret_zone_diameter("Escherichia coli", "CIP", 18.0)
    assert r_r.sir == "R"

    r_nr = interpret_zone_diameter("Pseudomonas aeruginosa", "AMC", 12.0)
    assert r_nr.sir == "N. read"


def test_microbe_only_summary():
    res = get_microbe_ast_summary("Escherichia coli")
    assert res["n_isolates"] == 132
    assert len(res["ranking_table"]) >= 16
    assert any("132 isolate" in lim for lim in res["limitations"])


def test_ranking_prefers_safe_susceptible():
    df = pd.DataFrame([
        {"abx_code": "AM10", "abx_name": "Ampicillin", "pred_diam_mm": 6.0, "pred_std_mm": 0.4, "sir_pred": "R", "bp_r_lt": 14.0, "bp_s_ge": 14.0, "margin_to_s_mm": -8.0, "is_intrinsic_r": False, "is_atu": False},
        {"abx_code": "MEM", "abx_name": "Meropenem", "pred_diam_mm": 32.0, "pred_std_mm": 0.7, "sir_pred": "S", "bp_r_lt": 16.0, "bp_s_ge": 22.0, "margin_to_s_mm": 10.0, "is_intrinsic_r": False, "is_atu": False},
        {"abx_code": "FF", "abx_name": "Fosfomycin", "pred_diam_mm": 35.0, "pred_std_mm": 0.5, "sir_pred": "S", "bp_r_lt": 24.0, "bp_s_ge": 24.0, "margin_to_s_mm": 11.0, "is_intrinsic_r": False, "is_atu": False},
    ])
    ranked, summary = rank_plate_antibiotics(df)
    assert summary["best_overall"]["abx_code"] == "FF"
    assert summary["best_systemic"]["abx_code"] == "MEM"
    assert list(ranked["abx_code"]) == ["FF", "MEM", "AM10"]


def _make_synthetic_4x4_plate() -> np.ndarray:
    """Create a synthetic 1024x1024 4x4 plate when raw Dryad images are not bundled."""
    img = np.full((1024, 1024), 125, dtype=np.uint8)
    for r_y in NOMINAL_ROW_YS:
        for c_x in NOMINAL_COL_XS:
            center = (int(round(c_x)), int(round(r_y)))
            cv2.circle(img, center, 85, 45, -1)
            cv2.circle(img, center, 26, 245, -1)
    return img


def test_disc_detector_and_model_shapes():
    sample_img = RAW_DATASET_DIR / "images_original" / "1.1.1. original.jpg"
    img = cv2.imread(str(sample_img), cv2.IMREAD_GRAYSCALE) if sample_img.exists() else _make_synthetic_4x4_plate()
    centers, confs, ppm = detect_discs_4x4(img)
    assert centers.shape == (4, 4, 2)
    assert confs.shape == (4, 4)
    assert 8.0 <= ppm <= 9.0

    # Padded border plate should auto-crop cleanly without distorting disc alignment
    padded = cv2.copyMakeBorder(img, 180, 180, 180, 180, cv2.BORDER_CONSTANT, value=200)
    norm_p, was_cropped = normalize_plate_image(padded)
    assert norm_p.shape == (1024, 1024)
    assert was_cropped is True

    sp_net = DiscPatchZoneNet(n_species=13, n_abx=24)
    x_sp = torch.randn(2, 3, 96, 96)
    mu, lstd, mask = sp_net(x_sp, torch.tensor([0, 1]), torch.tensor([2, 3]), torch.tensor([8.5, 8.5]))
    assert mu.shape == (2,)
    assert lstd.shape == (2,)
    assert mask.shape == (2, 1, 12, 12)

    po_net = PolarZoneNet(n_species=13, n_abx=24)
    x_po = torch.randn(2, 3, 64, 128)
    mu_p, lstd_p = po_net(x_po, torch.tensor([0, 1]), torch.tensor([2, 3]))
    assert mu_p.shape == (2,)
    assert lstd_p.shape == (2,)


if __name__ == "__main__":
    test_breakpoint_engine()
    test_microbe_only_summary()
    test_ranking_prefers_safe_susceptible()
    test_disc_detector_and_model_shapes()
    print("All pipeline unit tests passed!")
