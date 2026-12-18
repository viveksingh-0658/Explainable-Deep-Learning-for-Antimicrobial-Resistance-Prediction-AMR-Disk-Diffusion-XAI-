"""Multimodal Disc-Patch & Polar-Unwrapped deep learning models for AMR prediction."""

from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .constants import DEFAULT_PX_PER_MM
from .disc_detector import extract_disc_patch


def build_spatial_patch_tensor(
    img_gray: np.ndarray,
    cx: float,
    cy: float,
    out_size: int = 160,
    half_size_px: int = 224,
) -> np.ndarray:
    """Build a 3-channel (Raw, CLAHE, LocalGradient) spatial patch centered on a disc.

    Returns float32 array of shape (3, out_size, out_size) in [0, 1].
    """
    crop = extract_disc_patch(img_gray, cx, cy, half_size_px=half_size_px, out_size_px=out_size)
    if crop.ndim == 3:
        crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

    raw = crop.astype(np.float32) / 255.0
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(crop).astype(np.float32) / 255.0

    gx = cv2.Sobel(crop, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(crop, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.sqrt(gx * gx + gy * gy)
    gmag = np.clip(gmag / (np.percentile(gmag, 99) + 1e-5), 0.0, 1.0).astype(np.float32)

    return np.stack([raw, clahe, gmag], axis=0)


def build_polar_patch_tensor(
    img_gray: np.ndarray,
    cx: float,
    cy: float,
    px_per_mm: float = DEFAULT_PX_PER_MM,
    n_angles: int = 64,
    n_radii: int = 128,
    max_radius_mm: float = 25.0,
) -> np.ndarray:
    """Unwrap disc-centered neighborhood into polar coordinates (angle x radius).

    Each column corresponds linearly to radius r in [0, max_radius_mm], turning
    circular inhibition boundaries into straight vertical edges.
    Returns float32 array of shape (3, n_angles, n_radii).
    """
    half_px = int(round(max_radius_mm * px_per_mm)) + 4
    crop = extract_disc_patch(img_gray, cx, cy, half_size_px=half_px, out_size_px=half_px * 2)
    if crop.ndim == 3:
        crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(crop)
    gx = cv2.Sobel(crop, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(crop, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.clip(np.sqrt(gx * gx + gy * gy) / 255.0, 0.0, 1.0)

    stack = np.stack([crop.astype(np.float32) / 255.0, clahe.astype(np.float32) / 255.0, gmag], axis=-1)
    max_r_px = max_radius_mm * px_per_mm
    polar = cv2.warpPolar(
        stack,
        (n_radii, n_angles),
        (half_px, half_px),
        max_r_px,
        cv2.WARP_POLAR_LINEAR + cv2.INTER_LINEAR,
    )
    return np.transpose(polar, (2, 0, 1)).astype(np.float32)


class ResBlock(nn.Module):
    """Lightweight residual block with BatchNorm and SiLU."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.skip = (
            nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False), nn.BatchNorm2d(out_ch))
            if (stride != 1 or in_ch != out_ch)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.silu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.silu(out + self.skip(x))


class DiscPatchZoneNet(nn.Module):
    """Spatial Disc-Patch Multimodal CNN with auxiliary inhibition-zone mask head.

    Takes a 3-channel 96x96 disc patch + species_id + abx_id + px_per_mm scale.
    Predicts (mean_diam_mm, log_std_mm) plus a 12x12 spatial inhibition-zone mask
    to sharpen convolutional attention on the true inhibition boundary for Grad-CAM.
    """

    def __init__(self, n_species: int, n_abx: int):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1, bias=False),  # 48x48
            nn.BatchNorm2d(16),
            nn.SiLU(inplace=True),
        )
        self.layer1 = ResBlock(16, 32, stride=2)   # 24x24
        self.layer2 = ResBlock(32, 48, stride=2)   # 12x12
        self.layer3 = ResBlock(48, 64, stride=1)   # 12x12 (high spatial resolution for Grad-CAM!)
        self.layer4 = ResBlock(64, 96, stride=1)   # 12x12

        self.mask_head = nn.Sequential(
            nn.Conv2d(96, 24, 3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(24, 1, 1),
        )

        self.sp_emb = nn.Embedding(n_species, 16)
        self.abx_emb = nn.Embedding(n_abx, 16)

        self.reg_head = nn.Sequential(
            nn.Linear(96 * 2 + 16 + 16 + 1, 112),
            nn.LayerNorm(112),
            nn.SiLU(inplace=True),
            nn.Dropout(0.15),
            nn.Linear(112, 48),
            nn.SiLU(inplace=True),
            nn.Linear(48, 2),  # [raw_diam, raw_log_std]
        )

    def forward_features(self, img: torch.Tensor) -> torch.Tensor:
        x = self.stem(img)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return x

    def forward(
        self,
        img: torch.Tensor,
        species_idx: torch.Tensor,
        abx_idx: torch.Tensor,
        px_per_mm: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feat = self.forward_features(img)  # (B, 96, 12, 12)
        zone_mask_logits = self.mask_head(feat)  # (B, 1, 12, 12)

        gap = feat.mean(dim=(2, 3))
        gmp = feat.amax(dim=(2, 3))
        sp = self.sp_emb(species_idx)
        abx = self.abx_emb(abx_idx)
        scale = ((px_per_mm - 8.5) / 0.5).unsqueeze(-1)

        fused = torch.cat([gap, gmp, sp, abx, scale], dim=-1)
        out = self.reg_head(fused)
        diam_mm = 6.0 + F.softplus(out[:, 0])
        diam_mm = torch.clamp(diam_mm, max=48.0)
        log_std = torch.clamp(out[:, 1], min=-2.0, max=2.5)
        return diam_mm, log_std, zone_mask_logits


class PolarZoneNet(nn.Module):
    """Polar-Unwrapped Multimodal CNN with circular angle padding."""

    def __init__(self, n_species: int, n_abx: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=(2, 2), padding=1, bias=False),  # 32 x 64
            nn.BatchNorm2d(16),
            nn.SiLU(inplace=True),
            ResBlock(16, 32, stride=2),   # 16 x 32
            ResBlock(32, 48, stride=2),   # 8 x 16
            ResBlock(48, 72, stride=1),   # 8 x 16
        )
        self.sp_emb = nn.Embedding(n_species, 16)
        self.abx_emb = nn.Embedding(n_abx, 16)
        self.radial_proj = nn.Sequential(
            nn.Conv1d(72, 32, 3, padding=1),
            nn.SiLU(inplace=True),
            nn.Flatten(),  # 32 * 16 = 512
        )
        self.head = nn.Sequential(
            nn.Linear(512 + 16 + 16, 112),
            nn.LayerNorm(112),
            nn.SiLU(inplace=True),
            nn.Dropout(0.15),
            nn.Linear(112, 2),
        )

    def forward(
        self,
        polar_img: torch.Tensor,
        species_idx: torch.Tensor,
        abx_idx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.net(polar_img)  # (B, 72, 8, 16)
        radial_feat = feat.mean(dim=2)  # (B, 72, 16)
        r_vec = self.radial_proj(radial_feat)
        fused = torch.cat([r_vec, self.sp_emb(species_idx), self.abx_emb(abx_idx)], dim=-1)
        out = self.head(fused)
        diam_mm = torch.clamp(6.0 + F.softplus(out[:, 0]), max=48.0)
        log_std = torch.clamp(out[:, 1], min=-2.0, max=2.5)
        return diam_mm, log_std
