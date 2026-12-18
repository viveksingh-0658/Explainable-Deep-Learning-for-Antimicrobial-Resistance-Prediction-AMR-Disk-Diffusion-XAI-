"""Canonical mappings, panel 4x4 physical layouts, and dataset paths."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATASET_DIR = PROJECT_ROOT / "doi_10_5061_dryad_5dv41nsfj__v20241013"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
CONFIG_DIR = PROJECT_ROOT / "config"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

# Standard SIRscan square plate in this dataset is 1024x1024 px (~120mm x 120mm)
# Verified: 6mm paper disc ~ 51.5 px -> ~8.53 px/mm; CRO 35mm -> r~150px -> 8.57 px/mm
PLATE_SIZE_PX = 1024
DEFAULT_PX_PER_MM = 8.533333  # 1024 / 120.0
DISC_DIAMETER_MM = 6.0

# Canonical microbe species normalization (handles abbreviations & German suffixes in Excel)
SPECIES_CANON_MAP = {
    "E. coli": "Escherichia coli",
    "Escherichia coli": "Escherichia coli",
    "K. pneumoniae": "Klebsiella pneumoniae",
    "Klebsiella pneumoniae": "Klebsiella pneumoniae",
    "Klebsiella oxytoca": "Klebsiella oxytoca",
    "Klebsiella aerogenes": "Klebsiella aerogenes",
    "E. cloacae": "Enterobacter cloacae",
    "Enterobacter cloacae": "Enterobacter cloacae",
    "Enterobacter cloacae-Komplex": "Enterobacter cloacae",
    "Proteus mirabilis": "Proteus mirabilis",
    "Proteus vulgaris": "Proteus vulgaris",
    "Serratia marcescens": "Serratia marcescens",
    "Citrobacter freundii": "Citrobacter freundii",
    "Citrobacter koseri": "Citrobacter koseri",
    "Morganella morganii": "Morganella morganii",
    "Acinetobacter baumannii": "Acinetobacter baumannii",
    "Pseudomonas aeruginosa": "Pseudomonas aeruginosa",
}

ABX_CODE_CANON_MAP = {
    "TOP": "TOB",
}

ABX_FULL_NAMES = {
    "AK": "Amikacin (30 ug)",
    "AM10": "Ampicillin (10 ug)",
    "AMC": "Amoxicillin / Clavulanic acid (30 ug)",
    "ATM": "Aztreonam (30 ug)",
    "CAZ": "Ceftazidime (10 ug)",
    "CIP": "Ciprofloxacin (5 ug)",
    "CN": "Gentamicin (10 ug)",
    "CPD": "Cefpodoxime (10 ug)",
    "CRO": "Ceftriaxone (30 ug)",
    "ETP": "Ertapenem (10 ug)",
    "F100": "Nitrofurantoin (100 ug)",
    "FEP": "Cefepime (30 ug)",
    "FF": "Fosfomycin (200 ug)",
    "FOX": "Cefoxitin (30 ug)",
    "IPM": "Imipenem (10 ug)",
    "LEV": "Levofloxacin (5 ug)",
    "MEM": "Meropenem (10 ug)",
    "MIN": "Minocycline (30 ug)",
    "PEF": "Pefloxacin (5 ug)",
    "SAM": "Ampicillin / Sulbactam (20 ug)",
    "SXT": "Trimethoprim / Sulfamethoxazole (25 ug)",
    "TGC": "Tigecycline (15 ug)",
    "TOB": "Tobramycin (10 ug)",
    "TPZ": "Piperacillin / Tazobactam (36 ug)",
}

# Verified physical 4x4 plate layouts (row 0..3 top-to-bottom, col 0..3 left-to-right)
# Confirmed visually on 1.1.1, 2.1.1, 4.32.1, 4.59.1, 7.5.1, 7.12.1 measured.jpg
PANEL_LAYOUTS = {
    "panel_entero_urine": [
        ["AM10", "FEP", "FOX", "MEM"],
        ["CPD", "AMC", "CRO", "TPZ"],
        ["CAZ", "FF", "F100", "CN"],
        ["ETP", "CIP", "PEF", "SXT"],
    ],
    "panel_entero_systemic": [
        ["AM10", "FEP", "FOX", "MEM"],
        ["CPD", "AMC", "CRO", "TPZ"],
        ["CAZ", "AK", "TOB", "CN"],
        ["ETP", "CIP", "PEF", "SXT"],
    ],
    "panel_nonfermenter": [
        ["AMC", "FEP", "TGC", "IPM"],
        ["CAZ", "TPZ", "SAM", "MEM"],
        ["ATM", "CIP", "LEV", "MIN"],
        ["TOB", "AK", "CN", "SXT"],
    ],
}

# Nominal 4x4 grid coordinates in 1024x1024 original.jpg (mean across 225 plates)
NOMINAL_COL_XS = [142.2, 390.8, 642.2, 891.8]
NOMINAL_ROW_YS = [148.4, 393.8, 639.8, 886.8]


def identify_panel_type(abx_codes: set[str]) -> str:
    """Identify which physical 4x4 panel layout corresponds to the tested antibiotics."""
    if "FF" in abx_codes or "F100" in abx_codes:
        return "panel_entero_urine"
    if "SAM" in abx_codes or "IPM" in abx_codes or "TGC" in abx_codes:
        return "panel_nonfermenter"
    return "panel_entero_systemic"
