"""5-fold isolate-stratified CV training, caching, and clinical AST benchmarking."""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Dataset

from .breakpoints import interpret_zone_diameter
from .constants import OUTPUTS_DIR, PROCESSED_DIR, PROJECT_ROOT, RAW_DATASET_DIR
from .cv_baseline import predict_diameter_radial_cv
from .models import (
    DiscPatchZoneNet,
    PolarZoneNet,
    build_polar_patch_tensor,
    build_spatial_patch_tensor,
)


def compute_clinical_ast_metrics(df: pd.DataFrame, pred_col: str = "pred_diam_mm") -> dict:
    """Compute regression (MAE, RMSE, R2) and clinical AST error metrics (CA, VME, ME, mE)."""
    sub = df[df["is_valid_diam"]].copy()
    err = sub[pred_col].values - sub["diam_mm"].values
    abs_err = np.abs(err)
    mae = float(abs_err.mean())
    rmse = float(np.sqrt(np.mean(err ** 2)))
    within_2mm = float((abs_err <= 2.0).mean() * 100.0)
    within_3mm = float((abs_err <= 3.0).mean() * 100.0)

    sir_sub = sub[sub["is_valid_sir"]].copy()
    pred_sirs = [
        interpret_zone_diameter(r["species"], r["abx_code"], r[pred_col]).sir
        for _, r in sir_sub.iterrows()
    ]
    sir_sub["pred_sir"] = pred_sirs
    # Filter rows where breakpoint exists
    eval_sir = sir_sub[sir_sub["pred_sir"].isin(["S", "I", "R"])].copy()
    ca = float((eval_sir["pred_sir"] == eval_sir["sir_label"]).mean() * 100.0)

    # Very Major Error (VME): True R predicted as S (denominator = total true R)
    true_r = eval_sir[eval_sir["sir_label"] == "R"]
    vme = float((true_r["pred_sir"] == "S").mean() * 100.0) if len(true_r) else 0.0

    # Major Error (ME): True S predicted as R (denominator = total true S)
    true_s = eval_sir[eval_sir["sir_label"] == "S"]
    me = float((true_s["pred_sir"] == "R").mean() * 100.0) if len(true_s) else 0.0

    # Minor Error (mE): Involving I vs S or R
    me_minor = float(
        ((eval_sir["pred_sir"] != eval_sir["sir_label"]) &
         ((eval_sir["pred_sir"] == "I") | (eval_sir["sir_label"] == "I"))).mean() * 100.0
    )

    return {
        "n_valid_diam": int(len(sub)),
        "mae_mm": round(mae, 3),
        "rmse_mm": round(rmse, 3),
        "within_2mm_pct": round(within_2mm, 2),
        "within_3mm_pct": round(within_3mm, 2),
        "n_valid_sir": int(len(eval_sir)),
        "categorical_agreement_pct": round(ca, 2),
        "very_major_error_pct": round(vme, 2),
        "major_error_pct": round(me, 2),
        "minor_error_pct": round(me_minor, 2),
    }


def make_zone_target_mask(diam_mm: float, px_per_mm: float, half_size_px: int = 224, mask_size: int = 20) -> np.ndarray:
    """Create a 20x20 ground-truth inhibition-zone binary mask inside the 448x448 patch."""
    coords = np.linspace(-half_size_px, half_size_px, mask_size, dtype=np.float32)
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    dist_mm = np.sqrt(xx ** 2 + yy ** 2) / px_per_mm
    return (dist_mm <= (diam_mm / 2.0)).astype(np.float32)


def build_or_load_cache(meas_df: pd.DataFrame, cache_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pre-extract spatial (N,3,160,160), polar (N,3,64,128), masks (N,20,20), and CV baselines."""
    if cache_path.exists():
        z = np.load(cache_path)
        return z["spatial"], z["polar"], z["masks"], z["cv_pred"]

    n = len(meas_df)
    spatial = np.zeros((n, 3, 160, 160), dtype=np.uint8)
    polar = np.zeros((n, 3, 64, 128), dtype=np.uint8)
    masks = np.zeros((n, 20, 20), dtype=np.float32)
    cv_pred = np.zeros(n, dtype=np.float32)

    img_cache: dict[str, np.ndarray] = {}
    for idx, row in meas_df.iterrows():
        raw_p = Path(row["orig_image_path"])
        p_path = raw_p if raw_p.exists() else (PROJECT_ROOT / raw_p)
        if not p_path.exists():
            p_path = RAW_DATASET_DIR / "images_original" / raw_p.name
        p = str(p_path)
        if p not in img_cache:
            img_cache[p] = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        img = img_cache[p]
        cx, cy, ppm = float(row["disc_cx"]), float(row["disc_cy"]), float(row["px_per_mm"])

        sp_t = build_spatial_patch_tensor(img, cx, cy, out_size=160, half_size_px=224)
        po_t = build_polar_patch_tensor(img, cx, cy, px_per_mm=ppm, n_angles=64, n_radii=128, max_radius_mm=25.0)
        spatial[idx] = np.clip(sp_t * 255.0, 0, 255).astype(np.uint8)
        polar[idx] = np.clip(po_t * 255.0, 0, 255).astype(np.uint8)

        if row["is_valid_diam"]:
            masks[idx] = make_zone_target_mask(float(row["diam_mm"]), ppm)
        d_cv, _ = predict_diameter_radial_cv(img, cx, cy, px_per_mm=ppm)
        cv_pred[idx] = d_cv

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, spatial=spatial, polar=polar, masks=masks, cv_pred=cv_pred)
    return spatial, polar, masks, cv_pred


class SpatialPatchDataset(Dataset):
    def __init__(self, indices, spatial_f32, masks_f32, species_idx, abx_idx, ppm, diams, augment=False):
        self.indices = indices
        self.spatial_f32 = spatial_f32
        self.masks_f32 = masks_f32
        self.species_idx = species_idx
        self.abx_idx = abx_idx
        self.ppm = ppm
        self.diams = diams
        self.augment = augment

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        idx = self.indices[i]
        x = self.spatial_f32[idx].clone()
        m = self.masks_f32[idx].clone()
        if self.augment:
            k = int(torch.randint(0, 4, (1,)).item())
            if k:
                x = torch.rot90(x, k, dims=(1, 2))
                m = torch.rot90(m, k, dims=(0, 1))
            if torch.rand(1).item() < 0.5:
                x = torch.flip(x, dims=(2,))
                m = torch.flip(m, dims=(1,))
            # Mild brightness/contrast jitter on raw/clahe channels
            gain = 0.92 + 0.16 * float(torch.rand(1).item())
            x[:2] = torch.clamp(x[:2] * gain, 0.0, 1.0)
        return (
            x,
            m,
            torch.tensor(self.species_idx[idx], dtype=torch.long),
            torch.tensor(self.abx_idx[idx], dtype=torch.long),
            torch.tensor(self.ppm[idx], dtype=torch.float32),
            torch.tensor(self.diams[idx], dtype=torch.float32),
        )


class PolarPatchDataset(Dataset):
    def __init__(self, indices, polar_u8, species_idx, abx_idx, diams, augment=False):
        self.indices = indices
        self.polar_u8 = polar_u8
        self.species_idx = species_idx
        self.abx_idx = abx_idx
        self.diams = diams
        self.augment = augment

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        idx = self.indices[i]
        x = torch.from_numpy(self.polar_u8[idx].astype(np.float32) / 255.0)
        if self.augment:
            shift = int(torch.randint(0, x.shape[1], (1,)).item())
            x = torch.roll(x, shifts=shift, dims=1)
            if torch.rand(1).item() < 0.5:
                x = torch.flip(x, dims=(1,))
            gain = 0.92 + 0.16 * float(torch.rand(1).item())
            x[:2] = torch.clamp(x[:2] * gain, 0.0, 1.0)
        return (
            x,
            torch.tensor(self.species_idx[idx], dtype=torch.long),
            torch.tensor(self.abx_idx[idx], dtype=torch.long),
            torch.tensor(self.diams[idx], dtype=torch.float32),
        )


def gaussian_nll_plus_huber(pred_mu, pred_log_std, target):
    sigma = torch.exp(pred_log_std)
    nll = 0.5 * ((target - pred_mu) / sigma) ** 2 + pred_log_std
    huber = F.smooth_l1_loss(pred_mu, target, beta=1.5)
    return 0.25 * nll.mean() + huber


def assign_isolate_folds(plates_df: pd.DataFrame, n_splits: int = 5, seed: int = 42) -> dict[str, int]:
    """Stratify 225 plates into 5 isolate-level folds by mechanism."""
    strat_key = plates_df["resistance_mechanism"].fillna("None").astype(str)
    # Merge rare strata (<5 plates) into 'Other'
    vc = strat_key.value_counts().to_dict()
    strat_key = strat_key.map(lambda s: s if vc.get(s, 0) >= n_splits else "Other")
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold_map = {}
    for fold, (_, val_idx) in enumerate(skf.split(plates_df, strat_key)):
        for i in val_idx:
            fold_map[plates_df.iloc[i]["sample_id"]] = fold
    return fold_map


def train_and_evaluate(epochs_spatial: int = 16, epochs_polar: int = 16, batch_size: int = 128) -> dict:
    """Run full 5-fold CV for Classical CV, Spatial DiscPatchZoneNet, and PolarZoneNet."""
    torch.manual_seed(42)
    np.random.seed(42)
    torch.set_num_threads(6)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    plates_df = pd.read_csv(PROCESSED_DIR / "plates.csv")
    meas_df = pd.read_csv(PROCESSED_DIR / "measurements.csv")
    ckpt_dir = OUTPUTS_DIR / "checkpoints"
    metrics_dir = OUTPUTS_DIR / "metrics"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    fold_map = assign_isolate_folds(plates_df, n_splits=5)
    meas_df["fold"] = meas_df["sample_id"].map(fold_map)

    species_vocab = sorted(plates_df["species"].unique().tolist())
    abx_vocab = sorted(meas_df["abx_code"].unique().tolist())
    sp_to_idx = {s: i for i, s in enumerate(species_vocab)}
    abx_to_idx = {a: i for i, a in enumerate(abx_vocab)}
    with open(ckpt_dir / "vocab.json", "w", encoding="utf-8") as f:
        json.dump({"species": species_vocab, "abx": abx_vocab}, f, indent=2)

    t0 = time.time()
    spatial_u8, polar_u8, masks, cv_pred = build_or_load_cache(meas_df, PROCESSED_DIR / "patch_cache.npz")
    # Pre-resize spatial patches (96x96) and masks (12x12) once in RAM for fast training
    spatial_96 = F.interpolate(
        torch.from_numpy(spatial_u8.astype(np.float32) / 255.0),
        size=(96, 96),
        mode="bilinear",
        align_corners=False,
    )
    masks_12 = F.interpolate(
        torch.from_numpy(masks).unsqueeze(1),
        size=(12, 12),
        mode="nearest",
    ).squeeze(1)
    print(f"Cache ready in {time.time() - t0:.1f}s; spatial={tuple(spatial_96.shape)}, device={device}", flush=True)

    meas_df["cv_pred_mm"] = cv_pred
    sp_idx_arr = meas_df["species"].map(sp_to_idx).values
    abx_idx_arr = meas_df["abx_code"].map(abx_to_idx).values
    ppm_arr = meas_df["px_per_mm"].values.astype(np.float32)
    diam_arr = meas_df["diam_mm"].fillna(0.0).values.astype(np.float32)
    valid_mask = meas_df["is_valid_diam"].values

    oof_spatial = np.zeros(len(meas_df), dtype=np.float32)
    oof_spatial_std = np.zeros(len(meas_df), dtype=np.float32)
    oof_polar = np.zeros(len(meas_df), dtype=np.float32)
    oof_polar_std = np.zeros(len(meas_df), dtype=np.float32)

    for fold in range(5):
        f_t0 = time.time()
        tr_idx = np.where((meas_df["fold"].values != fold) & valid_mask)[0]
        va_idx_valid = np.where((meas_df["fold"].values == fold) & valid_mask)[0]
        va_idx_all = np.where(meas_df["fold"].values == fold)[0]

        # 1. Train Spatial DiscPatchZoneNet
        tr_ds = SpatialPatchDataset(tr_idx, spatial_96, masks_12, sp_idx_arr, abx_idx_arr, ppm_arr, diam_arr, augment=True)
        va_ds = SpatialPatchDataset(va_idx_all, spatial_96, masks_12, sp_idx_arr, abx_idx_arr, ppm_arr, diam_arr, augment=False)
        tr_dl = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, num_workers=0)
        va_dl = DataLoader(va_ds, batch_size=batch_size, shuffle=False, num_workers=0)

        model_sp = DiscPatchZoneNet(len(species_vocab), len(abx_vocab)).to(device)
        opt_sp = torch.optim.AdamW(model_sp.parameters(), lr=2.0e-3, weight_decay=1e-4)
        sched_sp = torch.optim.lr_scheduler.OneCycleLR(
            opt_sp, max_lr=2.5e-3, epochs=epochs_spatial, steps_per_epoch=len(tr_dl)
        )

        best_mae = 1e9
        best_state = None
        for ep in range(epochs_spatial):
            model_sp.train()
            for x, m, sp_i, abx_i, ppm_t, y in tr_dl:
                x, m, sp_i, abx_i, ppm_t, y = x.to(device), m.to(device), sp_i.to(device), abx_i.to(device), ppm_t.to(device), y.to(device)
                mu, lstd, m_logits = model_sp(x, sp_i, abx_i, ppm_t)
                loss_reg = gaussian_nll_plus_huber(mu, lstd, y)
                loss_mask = F.binary_cross_entropy_with_logits(m_logits.squeeze(1), m)
                loss = loss_reg + 0.5 * loss_mask
                opt_sp.zero_grad()
                loss.backward()
                opt_sp.step()
                sched_sp.step()

            if ep >= epochs_spatial // 3:
                model_sp.eval()
                preds = []
                with torch.no_grad():
                    for x, _, sp_i, abx_i, ppm_t, _ in va_dl:
                        mu, _, _ = model_sp(x.to(device), sp_i.to(device), abx_i.to(device), ppm_t.to(device))
                        preds.append(mu.cpu().numpy())
                p_all = np.concatenate(preds)
                # evaluate MAE on valid rows in this fold
                val_mask_f = valid_mask[va_idx_all]
                mae_f = float(np.abs(p_all[val_mask_f] - diam_arr[va_idx_all][val_mask_f]).mean())
                if mae_f < best_mae:
                    best_mae = mae_f
                    best_state = {k: v.cpu().clone() for k, v in model_sp.state_dict().items()}

        model_sp.load_state_dict(best_state)
        torch.save(best_state, ckpt_dir / f"spatial_fold{fold}.pt")
        model_sp.eval()
        sp_preds, sp_stds = [], []
        with torch.no_grad():
            for x, _, sp_i, abx_i, ppm_t, _ in va_dl:
                mu, lstd, _ = model_sp(x.to(device), sp_i.to(device), abx_i.to(device), ppm_t.to(device))
                sp_preds.append(mu.cpu().numpy())
                sp_stds.append(torch.exp(lstd).cpu().numpy())
        oof_spatial[va_idx_all] = np.concatenate(sp_preds)
        oof_spatial_std[va_idx_all] = np.concatenate(sp_stds)

        # 2. Train PolarZoneNet
        tr_p_ds = PolarPatchDataset(tr_idx, polar_u8, sp_idx_arr, abx_idx_arr, diam_arr, augment=True)
        va_p_ds = PolarPatchDataset(va_idx_all, polar_u8, sp_idx_arr, abx_idx_arr, diam_arr, augment=False)
        tr_p_dl = DataLoader(tr_p_ds, batch_size=batch_size, shuffle=True, num_workers=0)
        va_p_dl = DataLoader(va_p_ds, batch_size=batch_size, shuffle=False, num_workers=0)

        model_po = PolarZoneNet(len(species_vocab), len(abx_vocab)).to(device)
        opt_po = torch.optim.AdamW(model_po.parameters(), lr=2.0e-3, weight_decay=1e-4)
        sched_po = torch.optim.lr_scheduler.OneCycleLR(
            opt_po, max_lr=2.5e-3, epochs=epochs_polar, steps_per_epoch=len(tr_p_dl)
        )

        best_po_mae = 1e9
        best_po_state = None
        for ep in range(epochs_polar):
            model_po.train()
            for x, sp_i, abx_i, y in tr_p_dl:
                x, sp_i, abx_i, y = x.to(device), sp_i.to(device), abx_i.to(device), y.to(device)
                mu, lstd = model_po(x, sp_i, abx_i)
                loss = gaussian_nll_plus_huber(mu, lstd, y)
                opt_po.zero_grad()
                loss.backward()
                opt_po.step()
                sched_po.step()

            if ep >= epochs_polar // 3:
                model_po.eval()
                preds = []
                with torch.no_grad():
                    for x, sp_i, abx_i, _ in va_p_dl:
                        mu, _ = model_po(x.to(device), sp_i.to(device), abx_i.to(device))
                        preds.append(mu.cpu().numpy())
                p_all = np.concatenate(preds)
                val_mask_f = valid_mask[va_idx_all]
                mae_f = float(np.abs(p_all[val_mask_f] - diam_arr[va_idx_all][val_mask_f]).mean())
                if mae_f < best_po_mae:
                    best_po_mae = mae_f
                    best_po_state = {k: v.cpu().clone() for k, v in model_po.state_dict().items()}

        model_po.load_state_dict(best_po_state)
        torch.save(best_po_state, ckpt_dir / f"polar_fold{fold}.pt")
        model_po.eval()
        po_preds, po_stds = [], []
        with torch.no_grad():
            for x, sp_i, abx_i, _ in va_p_dl:
                mu, lstd = model_po(x.to(device), sp_i.to(device), abx_i.to(device))
                po_preds.append(mu.cpu().numpy())
                po_stds.append(torch.exp(lstd).cpu().numpy())
        oof_polar[va_idx_all] = np.concatenate(po_preds)
        oof_polar_std[va_idx_all] = np.concatenate(po_stds)

        print(f"Fold {fold} finished in {time.time() - f_t0:.1f}s | Spatial MAE={best_mae:.3f}mm | Polar MAE={best_po_mae:.3f}mm", flush=True)

    meas_df["spatial_pred_mm"] = np.round(oof_spatial, 2)
    meas_df["spatial_std_mm"] = np.round(oof_spatial_std, 2)
    meas_df["polar_pred_mm"] = np.round(oof_polar, 2)
    meas_df["polar_std_mm"] = np.round(oof_polar_std, 2)
    meas_df["ensemble_pred_mm"] = np.round(0.5 * oof_spatial + 0.5 * oof_polar, 2)
    meas_df["ensemble_std_mm"] = np.round(0.5 * (oof_spatial_std + oof_polar_std) + 0.5 * np.abs(oof_spatial - oof_polar), 2)

    # Compute predicted S/I/R for ensemble via breakpoint table
    meas_df["ensemble_sir_pred"] = [
        interpret_zone_diameter(r["species"], r["abx_code"], r["ensemble_pred_mm"]).sir
        for _, r in meas_df.iterrows()
    ]
    meas_df.to_csv(metrics_dir / "oof_predictions.csv", index=False)

    benchmark = {
        "classical_radial_cv": compute_clinical_ast_metrics(meas_df, "cv_pred_mm"),
        "spatial_disc_patch_cnn": compute_clinical_ast_metrics(meas_df, "spatial_pred_mm"),
        "polar_unwrapped_cnn": compute_clinical_ast_metrics(meas_df, "polar_pred_mm"),
        "ensemble_spatial_polar": compute_clinical_ast_metrics(meas_df, "ensemble_pred_mm"),
    }
    with open(metrics_dir / "benchmark_summary.json", "w", encoding="utf-8") as f:
        json.dump(benchmark, f, indent=2)
    return benchmark


if __name__ == "__main__":
    summary = train_and_evaluate()
    print("\n=== 5-Fold Isolate-Stratified CV Benchmark ===")
    print(json.dumps(summary, indent=2))
