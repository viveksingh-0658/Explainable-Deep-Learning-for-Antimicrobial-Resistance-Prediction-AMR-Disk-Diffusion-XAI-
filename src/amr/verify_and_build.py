"""Dataset verification, cleaning, disc-localization, and manifest generation."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import cv2
import docx
import openpyxl
import pandas as pd

from .constants import (
    ABX_CODE_CANON_MAP,
    ABX_FULL_NAMES,
    PANEL_LAYOUTS,
    PROCESSED_DIR,
    PROJECT_ROOT,
    RAW_DATASET_DIR,
    SPECIES_CANON_MAP,
    identify_panel_type,
)
from .disc_detector import detect_discs_4x4


def canonical_sample_id(raw: str) -> str:
    """Normalize sample IDs across Excel, docx filenames, and JPEG filenames."""
    s = re.sub(r"\s+", "", raw)
    for token in ("original.jpg", "measured.jpg", "Table", ".docx"):
        s = s.replace(token, "")
    return s.strip(".")


def parse_overview_excel(xlsx_path: Path) -> pd.DataFrame:
    """Load Overview GPT JCM.xlsx and normalize species and mechanism flags."""
    wb = openpyxl.load_workbook(xlsx_path, data_only=True)
    ws = wb.active
    rows = list(ws.iter_rows(values_only=True))
    header = [str(h).strip() for h in rows[0]]
    records = []
    for row in rows[1:]:
        if not row or row[0] is None:
            continue
        raw_id = str(row[0]).strip()
        raw_sp = str(row[1]).strip()
        canon_sp = SPECIES_CANON_MAP.get(raw_sp, raw_sp)
        flags = [str(v).strip().lower() == "yes" for v in row[2:6]]
        mech_list = []
        for name, flag in zip(["ESBL", "AmpC", "Carbapenemase"], flags[1:]):
            if flag:
                mech_list.append(name)
        records.append(
            {
                "sample_id": canonical_sample_id(raw_id),
                "raw_sample_id": raw_id,
                "species": canon_sp,
                "raw_species": raw_sp,
                "mech_none": flags[0],
                "mech_esbl": flags[1],
                "mech_ampc": flags[2],
                "mech_carbapenemase": flags[3],
                "resistance_mechanism": "None" if not mech_list else "+".join(mech_list),
            }
        )
    if len(header) < 6:
        raise ValueError(f"Unexpected overview header: {header}")
    return pd.DataFrame(records)


def parse_docx_table(docx_path: Path) -> list[dict]:
    """Parse one isolate Table *.docx into raw antibiotic measurement dicts."""
    doc = docx.Document(str(docx_path))
    if len(doc.tables) != 1:
        raise ValueError(f"Expected 1 table in {docx_path}, found {len(doc.tables)}")
    tbl = doc.tables[0]
    out = []
    for row in tbl.rows[1:]:
        cells = [c.text.strip().replace("\n", " ") for c in row.cells]
        abbr, abx_name, diam_str, sir_str, r_bp, s_bp = cells
        canon_abbr = ABX_CODE_CANON_MAP.get(abbr, abbr)
        out.append(
            {
                "raw_abx_code": abbr,
                "abx_code": canon_abbr,
                "raw_abx_name": abx_name,
                "abx_name": ABX_FULL_NAMES.get(canon_abbr, abx_name),
                "raw_diam_str": diam_str,
                "sir_label": sir_str,
                "raw_bp_r": r_bp,
                "raw_bp_s": s_bp,
            }
        )
    return out


def build_verified_manifest(raw_dir: Path = RAW_DATASET_DIR, out_dir: Path = PROCESSED_DIR) -> dict:
    """Verify all 225 plates, clean audited quirks, localize 4x4 discs, and save CSVs."""
    out_dir.mkdir(parents=True, exist_ok=True)

    overview_df = parse_overview_excel(raw_dir / "Tables" / "Overview GPT JCM.xlsx")
    orig_map = {canonical_sample_id(p.name): p for p in (raw_dir / "images_original").glob("*.jpg")}
    meas_map = {canonical_sample_id(p.name): p for p in (raw_dir / "images_measured").glob("*.jpg")}
    docx_map = {canonical_sample_id(p.name): p for p in (raw_dir / "Tables").glob("Table *.docx")}

    ids_ov = set(overview_df["sample_id"])
    assert ids_ov == set(orig_map) == set(meas_map) == set(docx_map), "Sample ID mismatch across sources!"

    # Documented data fixes verified against images_measured
    known_typos_fixed = []
    plate_rows = []
    meas_rows = []
    min_disc_confs = []

    for _, ov in overview_df.iterrows():
        sid = ov["sample_id"]
        orig_path = orig_map[sid]
        meas_path = meas_map[sid]
        docx_path = docx_map[sid]

        parsed = parse_docx_table(docx_path)
        abx_set = {r["abx_code"] for r in parsed}
        panel_type = identify_panel_type(abx_set)
        layout = PANEL_LAYOUTS[panel_type]
        pos_lookup = {layout[r_i][c_i]: (r_i, c_i) for r_i in range(4) for c_i in range(4)}

        img = cv2.imread(str(orig_path), cv2.IMREAD_GRAYSCALE)
        centers, confs, px_per_mm = detect_discs_4x4(img)
        min_disc_confs.append((sid, float(confs.min()), float(confs.mean())))

        plate_rows.append(
            {
                **ov.to_dict(),
                "panel_type": panel_type,
                "px_per_mm": round(px_per_mm, 4),
                "min_disc_conf": round(float(confs.min()), 4),
                "mean_disc_conf": round(float(confs.mean()), 4),
                "orig_image_path": orig_path.relative_to(PROJECT_ROOT).as_posix(),
                "meas_image_path": meas_path.relative_to(PROJECT_ROOT).as_posix(),
                "docx_path": docx_path.relative_to(PROJECT_ROOT).as_posix(),
            }
        )

        for r in parsed:
            abbr = r["abx_code"]
            if abbr not in pos_lookup:
                raise KeyError(f"{abbr} not in layout {panel_type} for {sid}")
            grid_r, grid_c = pos_lookup[abbr]
            cx, cy = float(centers[grid_r, grid_c, 0]), float(centers[grid_r, grid_c, 1])
            conf = float(confs[grid_r, grid_c])

            diam_raw = r["raw_diam_str"]
            diam_mm = None
            is_valid_diam = True
            if diam_raw == "N. read":
                is_valid_diam = False
            else:
                val = float(diam_raw)
                # Audited fix: 4.59.1 MEM docx has '365', measured.jpg confirms 'MEM 36'
                if sid == "4.59.1" and abbr == "MEM" and val == 365.0:
                    val = 36.0
                    known_typos_fixed.append(
                        {"sample_id": sid, "abx_code": abbr, "raw": diam_raw, "fixed": 36.0, "evidence": "4.59.1. measured.jpg shows MEM 36"}
                    )
                if not (6.0 <= val <= 55.0):
                    raise ValueError(f"Unverified outlier diameter {val} for {sid} {abbr}")
                diam_mm = val

            meas_rows.append(
                {
                    "sample_id": sid,
                    "species": ov["species"],
                    "resistance_mechanism": ov["resistance_mechanism"],
                    "panel_type": panel_type,
                    "abx_code": abbr,
                    "abx_name": r["abx_name"],
                    "grid_row": grid_r,
                    "grid_col": grid_c,
                    "disc_cx": round(cx, 2),
                    "disc_cy": round(cy, 2),
                    "disc_conf": round(conf, 4),
                    "px_per_mm": round(px_per_mm, 4),
                    "diam_mm": diam_mm,
                    "is_valid_diam": is_valid_diam,
                    "sir_label": r["sir_label"],
                    "is_valid_sir": r["sir_label"] in ("S", "I", "R"),
                    "raw_bp_r": r["raw_bp_r"],
                    "raw_bp_s": r["raw_bp_s"],
                    "orig_image_path": orig_path.relative_to(PROJECT_ROOT).as_posix(),
                    "meas_image_path": meas_path.relative_to(PROJECT_ROOT).as_posix(),
                }
            )

    plates_df = pd.DataFrame(plate_rows)
    meas_df = pd.DataFrame(meas_rows)
    plates_df.to_csv(out_dir / "plates.csv", index=False)
    meas_df.to_csv(out_dir / "measurements.csv", index=False)

    audit = {
        "n_plates": int(len(plates_df)),
        "n_measurements": int(len(meas_df)),
        "n_valid_diam": int(meas_df["is_valid_diam"].sum()),
        "n_valid_sir": int(meas_df["is_valid_sir"].sum()),
        "n_not_read_sir": int((meas_df["sir_label"] == "N. read").sum()),
        "n_unique_species": int(plates_df["species"].nunique()),
        "species_counts": plates_df["species"].value_counts().to_dict(),
        "panel_counts": plates_df["panel_type"].value_counts().to_dict(),
        "sir_counts": Counter(meas_df["sir_label"]),
        "n_unique_antibiotics": int(meas_df["abx_code"].nunique()),
        "px_per_mm_summary": {
            "mean": round(float(plates_df["px_per_mm"].mean()), 4),
            "std": round(float(plates_df["px_per_mm"].std()), 4),
            "min": round(float(plates_df["px_per_mm"].min()), 4),
            "max": round(float(plates_df["px_per_mm"].max()), 4),
        },
        "lowest_disc_conf_plates": sorted(min_disc_confs, key=lambda x: x[1])[:5],
        "known_typos_fixed": known_typos_fixed,
        "readme_discrepancies_observed": [
            "README.md describes measurements.csv and Sample001_*.jpg naming; actual Tables/ holds Overview GPT JCM.xlsx + 225 Table *.docx files, and images use <group>.<id>.1. original/measured.jpg.",
            "Species column in Overview GPT JCM.xlsx mixes abbreviations ('E. coli', 'K. pneumoniae', 'E. cloacae', 'Enterobacter cloacae-Komplex') with full names; canonicalized to 13 species.",
            "4 filename spacing/dot inconsistencies ('3.17.1. measured .jpg', '4.11.1.docx', '7.17.1 original.jpg', '6.19.1') handled via canonical ID normalization.",
            "1 minor antibiotic code typo ('TOP' -> 'TOB' in 7.5.1) normalized.",
            "1 transcription outlier ('4.59.1 MEM = 365') verified against 4.59.1. measured.jpg ('MEM 36') and corrected to 36.0 mm.",
        ],
    }
    with open(out_dir / "dataset_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)
    return audit


if __name__ == "__main__":
    report = build_verified_manifest()
    print(json.dumps(report, indent=2))
