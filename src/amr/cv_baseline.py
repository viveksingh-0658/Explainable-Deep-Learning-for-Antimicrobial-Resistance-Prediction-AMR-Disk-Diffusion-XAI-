"""Classical Computer Vision radial-profile baseline for inhibition zone diameter."""

from __future__ import annotations

import cv2
import numpy as np

from .constants import DEFAULT_PX_PER_MM, DISC_DIAMETER_MM
from .disc_detector import extract_disc_patch


def predict_diameter_radial_cv(
    img_gray: np.ndarray,
    cx: float,
    cy: float,
    px_per_mm: float = DEFAULT_PX_PER_MM,
) -> tuple[float, dict]:
    """Estimate inhibition zone diameter (mm) via robust radial intensity gradient.

    Uses the 35th percentile across angles at each radius so localized glare or
    adjacent zone overlaps do not distort the clear-agar vs bacterial-lawn boundary.
    """
    half_px = 224
    patch = extract_disc_patch(img_gray, cx, cy, half_size_px=half_px, out_size_px=half_px * 2)
    if patch.ndim == 3:
        patch = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    patch_f = cv2.GaussianBlur(patch.astype(np.float32), (5, 5), 1.0)

    c = half_px
    yy, xx = np.ogrid[: patch_f.shape[0], : patch_f.shape[1]]
    dist_mm = np.sqrt((xx - c) ** 2 + (yy - c) ** 2) / px_per_mm

    r_grid = np.arange(3.0, 23.5, 0.5)
    profile = np.zeros(len(r_grid), dtype=np.float32)
    spread = np.zeros(len(r_grid), dtype=np.float32)
    for idx, r_mm in enumerate(r_grid):
        ring = patch_f[(dist_mm >= r_mm - 0.35) & (dist_mm < r_mm + 0.35)]
        if len(ring) > 0:
            profile[idx] = float(np.percentile(ring, 40))
            spread[idx] = float(np.percentile(ring, 75) - np.percentile(ring, 25))

    # Clear agar baseline intensity immediately outside the 6mm disc (r in 3.8..5.5 mm)
    inner_vals = profile[(r_grid >= 3.8) & (r_grid <= 5.5)]
    inner_base = float(np.median(inner_vals)) if len(inner_vals) else float(profile[0])

    # Smooth profile and look for strong upward gradient from dark agar to bacterial lawn
    grad = np.gradient(profile)
    grad_smooth = np.convolve(grad, np.ones(3) / 3.0, mode="same")

    # Resistant check: if lawn starts right outside the 6mm disc (high intensity or strong gradient at 3.5..4.8mm)
    outer_ref = float(np.percentile(profile[r_grid >= 6.0], 85))
    if outer_ref - inner_base < 15.0 and inner_base > 95.0:
        pred_diam = DISC_DIAMETER_MM
    else:
        search_mask = r_grid >= 3.5
        best_idx = int(np.argmax(grad_smooth * search_mask))
        # Require a meaningful jump over inner clear zone; otherwise resistant (6mm)
        if grad_smooth[best_idx] < 2.2 or float(profile[best_idx:].max() - inner_base) < 18.0:
            pred_diam = DISC_DIAMETER_MM
        else:
            pred_diam = float(np.clip(2.0 * r_grid[best_idx], DISC_DIAMETER_MM, 44.0))

    return round(pred_diam, 2), {
        "r_grid_mm": r_grid.tolist(),
        "radial_profile": profile.tolist(),
    }
