"""Robust 4x4 antibiotic disc detection, auto plate-framing, and px/mm calibration."""

from __future__ import annotations

import cv2
import numpy as np

from .constants import (
    DEFAULT_PX_PER_MM,
    DISC_DIAMETER_MM,
    NOMINAL_COL_XS,
    NOMINAL_ROW_YS,
    PLATE_SIZE_PX,
)

# Relative 4x4 grid bounds inside a tight 1024x1024 SIRscan plate
_REL_X0 = NOMINAL_COL_XS[0] / PLATE_SIZE_PX        # ~0.1389
_REL_Y0 = NOMINAL_ROW_YS[0] / PLATE_SIZE_PX        # ~0.1449
_REL_SPAN_X = (NOMINAL_COL_XS[-1] - NOMINAL_COL_XS[0]) / PLATE_SIZE_PX  # ~0.7320
_REL_SPAN_Y = (NOMINAL_ROW_YS[-1] - NOMINAL_ROW_YS[0]) / PLATE_SIZE_PX  # ~0.7211


def _build_disc_template(disc_radius_px: int = 25) -> np.ndarray:
    """Create a normalized cross-correlation template for a 6mm white antibiotic disc."""
    r = max(4, int(disc_radius_px))
    pad_out = max(4, int(round(r * 0.44)))
    gap = max(1, int(round(r * 0.12)))
    sz = r * 2 + (pad_out + gap) * 2 + 1
    yy, xx = np.ogrid[:sz, :sz]
    center = sz // 2
    dist = np.sqrt((xx - center) ** 2 + (yy - center) ** 2)
    tmpl = np.zeros((sz, sz), dtype=np.float32)
    tmpl[dist <= r] = 1.0
    tmpl[(dist > r + gap) & (dist <= r + gap + pad_out)] = -0.25
    tmpl -= tmpl.mean()
    return tmpl


_DISC_TEMPLATE = _build_disc_template(25)


def _match_tight_grid(gray_1024: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Run tight 4x4 grid matching assuming gray_1024 is already framed to 1024x1024."""
    img_f = gray_1024.astype(np.float32) / 255.0
    resp = cv2.matchTemplate(img_f, _DISC_TEMPLATE, cv2.TM_CCOEFF_NORMED)
    pad = _DISC_TEMPLATE.shape[0] // 2
    full_resp = np.pad(resp, ((pad, pad), (pad, pad)), mode="constant", constant_values=-1.0)

    raw_xy = np.zeros((4, 4, 2), dtype=np.float32)
    confs = np.zeros((4, 4), dtype=np.float32)

    for r_i, y0 in enumerate(NOMINAL_ROW_YS):
        for c_i, x0 in enumerate(NOMINAL_COL_XS):
            x1 = max(45, int(round(x0 - 65)))
            x2 = min(PLATE_SIZE_PX - 45, int(round(x0 + 65)))
            y1 = max(45, int(round(y0 - 65)))
            y2 = min(PLATE_SIZE_PX - 45, int(round(y0 + 65)))
            sub = full_resp[y1:y2, x1:x2]
            my, mx = np.unravel_index(np.argmax(sub), sub.shape)
            cx = float(x1 + mx)
            cy = float(y1 + my)
            conf = float(sub[my, mx])

            patch = gray_1024[
                max(0, int(cy) - 34) : min(PLATE_SIZE_PX, int(cy) + 35),
                max(0, int(cx) - 34) : min(PLATE_SIZE_PX, int(cx) + 35),
            ]
            if patch.size > 0 and conf > 0.35:
                thr = max(180.0, float(np.percentile(patch, 80)))
                mask = (patch >= thr).astype(np.uint8)
                yy, xx = np.where(mask > 0)
                if 600 <= len(xx) <= 3000:
                    dx = float(xx.mean()) - (patch.shape[1] / 2.0)
                    dy = float(yy.mean()) - (patch.shape[0] / 2.0)
                    if abs(dx) < 8 and abs(dy) < 8:
                        cx += dx
                        cy += dy

            raw_xy[r_i, c_i] = (cx, cy)
            confs[r_i, c_i] = conf

    return raw_xy, confs


def _auto_crop_plate_multiscale(gray_orig: np.ndarray) -> np.ndarray | None:
    """Locate a 4x4 disc plate inside an arbitrarily padded/zoomed image and crop to 1024x1024.

    Uses multi-scale disc template matching summed across all 16 grid offsets so extra
    table borders, off-center framing, or rectangular photo margins are removed cleanly.
    """
    h_orig, w_orig = gray_orig.shape[:2]
    max_side = max(h_orig, w_orig)
    s_down = 512.0 / max_side
    w_s = max(64, int(round(w_orig * s_down)))
    h_s = max(64, int(round(h_orig * s_down)))
    gray_s = cv2.resize(gray_orig, (w_s, h_s), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0

    best_score = -1.0
    best_params = None  # (x0_s, y0_s, step_x_s, step_y_s)

    for r_px in (6, 7, 8, 9, 10, 11, 13, 15, 18, 21):
        tmpl = _build_disc_template(r_px)
        if tmpl.shape[0] >= h_s or tmpl.shape[1] >= w_s:
            continue
        resp = cv2.matchTemplate(gray_s, tmpl, cv2.TM_CCOEFF_NORMED)
        pad = tmpl.shape[0] // 2
        full_r = np.pad(resp, ((pad, pad), (pad, pad)), mode="constant", constant_values=-1.0)

        for mult in (0.90, 0.95, 1.0, 1.05, 1.10):
            step_x = int(round(10.0 * r_px * mult))
            step_y = int(round(9.85 * r_px * mult))
            span_x = 3 * step_x
            span_y = 3 * step_y
            if span_x >= w_s - 2 * r_px or span_y >= h_s - 2 * r_px or step_x < 14:
                continue

            valid_h = h_s - span_y
            valid_w = w_s - span_x
            if valid_h <= 4 or valid_w <= 4:
                continue

            grid_sum = np.zeros((valid_h, valid_w), dtype=np.float32)
            for ri in range(4):
                dy = ri * step_y
                for ci in range(4):
                    dx = ci * step_x
                    grid_sum += full_r[dy : dy + valid_h, dx : dx + valid_w]

            grid_mean = grid_sum / 16.0
            my, mx = np.unravel_index(np.argmax(grid_mean), grid_mean.shape)
            sc = float(grid_mean[my, mx])
            if sc > best_score:
                best_score = sc
                best_params = (float(mx), float(my), float(step_x), float(step_y))

    if best_params is None or best_score < 0.40:
        return None

    x0_s, y0_s, step_x_s, step_y_s = best_params
    x0_full = x0_s / s_down
    y0_full = y0_s / s_down
    span_x_full = (3.0 * step_x_s) / s_down
    span_y_full = (3.0 * step_y_s) / s_down

    plate_w = span_x_full / _REL_SPAN_X
    plate_h = span_y_full / _REL_SPAN_Y
    px0 = x0_full - _REL_X0 * plate_w
    py0 = y0_full - _REL_Y0 * plate_h

    # Affine warp crops [px0..px0+plate_w, py0..py0+plate_h] cleanly into 1024x1024
    M = np.float32([
        [PLATE_SIZE_PX / plate_w, 0.0, -px0 * (PLATE_SIZE_PX / plate_w)],
        [0.0, PLATE_SIZE_PX / plate_h, -py0 * (PLATE_SIZE_PX / plate_h)],
    ])
    cropped_1024 = cv2.warpAffine(
        gray_orig,
        M,
        (PLATE_SIZE_PX, PLATE_SIZE_PX),
        flags=cv2.INTER_AREA if plate_w > PLATE_SIZE_PX else cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return cropped_1024


def normalize_plate_image(img_bgr_or_gray: np.ndarray) -> tuple[np.ndarray, bool]:
    """Normalize any plate image to a tightly framed 1024x1024 grayscale plate.

    Fast-paths standard SIRscan plates; automatically detects and crops the 4x4 plate
    region when extra background padding or zoomed-out framing is present.
    Returns (gray_1024, was_auto_cropped).
    """
    if img_bgr_or_gray.ndim == 3:
        gray_orig = cv2.cvtColor(img_bgr_or_gray, cv2.COLOR_BGR2GRAY)
    else:
        gray_orig = img_bgr_or_gray

    if gray_orig.shape[:2] == (PLATE_SIZE_PX, PLATE_SIZE_PX):
        gray_1024 = gray_orig
    else:
        gray_1024 = cv2.resize(gray_orig, (PLATE_SIZE_PX, PLATE_SIZE_PX), interpolation=cv2.INTER_AREA)

    _, confs = _match_tight_grid(gray_1024)
    is_tight_ok = (
        float(confs.mean()) >= 0.52
        and float(confs.min()) >= 0.25
        and int((confs > 0.35).sum()) >= 14
    )
    if is_tight_ok:
        return gray_1024, False

    cropped = _auto_crop_plate_multiscale(gray_orig)
    if cropped is not None:
        _, confs_crop = _match_tight_grid(cropped)
        if float(confs_crop.mean()) > float(confs.mean()) + 0.05:
            return cropped, True

    return gray_1024, False


def detect_discs_4x4(
    img_bgr_or_gray: np.ndarray,
    already_normalized: bool = False,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Detect the 4x4 grid of 16 antibiotic discs and estimate px_per_mm."""
    if already_normalized and img_bgr_or_gray.ndim == 2 and img_bgr_or_gray.shape == (PLATE_SIZE_PX, PLATE_SIZE_PX):
        gray = img_bgr_or_gray
    else:
        gray, _ = normalize_plate_image(img_bgr_or_gray)

    raw_xy, confs = _match_tight_grid(gray)

    # Regularize low-confidence detections via robust median row/col grid fit
    col_medians = np.array([
        np.median(raw_xy[:, c_i, 0][confs[:, c_i] > 0.35])
        if np.any(confs[:, c_i] > 0.35) else NOMINAL_COL_XS[c_i]
        for c_i in range(4)
    ])
    row_medians = np.array([
        np.median(raw_xy[r_i, :, 1][confs[r_i, :] > 0.35])
        if np.any(confs[r_i, :] > 0.35) else NOMINAL_ROW_YS[r_i]
        for r_i in range(4)
    ])

    refined_xy = raw_xy.copy()
    for r_i in range(4):
        for c_i in range(4):
            if confs[r_i, c_i] < 0.35 or abs(raw_xy[r_i, c_i, 0] - col_medians[c_i]) > 22 or abs(raw_xy[r_i, c_i, 1] - row_medians[r_i]) > 22:
                refined_xy[r_i, c_i] = (col_medians[c_i], row_medians[r_i])

    # Estimate px/mm from high-confidence disc diameters, falling back to 8.533 px/mm
    est_diams = []
    for r_i in range(4):
        for c_i in range(4):
            if confs[r_i, c_i] < 0.55:
                continue
            cx, cy = int(round(refined_xy[r_i, c_i, 0])), int(round(refined_xy[r_i, c_i, 1]))
            sub = gray[
                max(0, cy - 36) : min(PLATE_SIZE_PX, cy + 37),
                max(0, cx - 36) : min(PLATE_SIZE_PX, cx + 37),
            ]
            if sub.shape[0] < 60 or sub.shape[1] < 60:
                continue
            _, bw = cv2.threshold(sub, 200, 255, cv2.THRESH_BINARY)
            area = int((bw > 0).sum())
            if 1500 <= area <= 2600:
                d_px = 2.0 * np.sqrt(area / np.pi)
                est_diams.append(d_px)

    if len(est_diams) >= 4:
        px_per_mm = float(np.clip(np.median(est_diams) / DISC_DIAMETER_MM, 8.1, 8.9))
    else:
        px_per_mm = DEFAULT_PX_PER_MM

    return refined_xy, confs, px_per_mm


def extract_disc_patch(
    img: np.ndarray,
    cx: float,
    cy: float,
    half_size_px: int = 224,
    out_size_px: int = 224,
) -> np.ndarray:
    """Extract a square disc-centered patch with reflect padding at plate borders.

    half_size_px=224 corresponds to a 448x448 px field of view (~52.5 mm diameter),
    covering the largest observed inhibition zones (up to ~40-45 mm) without clipping.
    """
    if img.shape[0] != PLATE_SIZE_PX or img.shape[1] != PLATE_SIZE_PX:
        img = cv2.resize(img, (PLATE_SIZE_PX, PLATE_SIZE_PX), interpolation=cv2.INTER_AREA)

    padded = cv2.copyMakeBorder(
        img,
        half_size_px,
        half_size_px,
        half_size_px,
        half_size_px,
        borderType=cv2.BORDER_REFLECT_101,
    )
    x0 = int(round(cx)) + half_size_px
    y0 = int(round(cy)) + half_size_px
    crop = padded[y0 - half_size_px : y0 + half_size_px, x0 - half_size_px : x0 + half_size_px]
    if crop.shape[0] != out_size_px or crop.shape[1] != out_size_px:
        crop = cv2.resize(crop, (out_size_px, out_size_px), interpolation=cv2.INTER_AREA)
    return crop
