# Explainable Antimicrobial Resistance (AMR) Disk-Diffusion System

Deep learning + Explainable AI (Grad-CAM) + deterministic EUCAST breakpoint engine built on the Dryad SIRscan clinical dataset (`doi:10.5061/dryad.5dv41nsfj`).

## Project Modules
1. **Dataset Verification & Manifest Builder (`src/amr/verify_and_build.py`)**:
   - Cross-checks `Overview GPT JCM.xlsx`, 225 `Table *.docx` files, 225 `images_original/*.jpg`, and 225 `images_measured/*.jpg`.
   - Normalizes species variants (13 canonical species), antibiotic codes (`TOP` -> `TOB`, 24 drugs), filename inconsistencies, and verified transcription fixes (`4.59.1 MEM` corrected from `365` to `36`).
   - Detects the 4x4 antibiotic disc grid and calibrates `px/mm` per plate from the 6 mm paper discs.
2. **EUCAST Breakpoint Engine & Ranking (`src/amr/breakpoints.py`, `src/amr/ranking.py`)**:
   - Deterministic `S / I / R` interpretation via verified EUCAST cutoffs (`config/breakpoints.json`) with ATU borderline (`±1 mm`) and intrinsic-resistance alerts.
   - Ranks tested antibiotics by tier (`S > I > R`), confidence-adjusted safety margin above the Susceptible breakpoint, and clinical scope (Systemic vs UTI-only).
3. **Microbe-Only Empirical Mode (`src/amr/microbe_only.py`)**:
   - Ranks drugs per species from historical AST data using Wilson 95% confidence interval lower bounds, exact sample counts, and dataset bias caveats.
4. **Disc-Centric & Polar Hybrid Deep Learning (`src/amr/models.py`, `src/amr/train_eval.py`)**:
   - Custom PyTorch Spatial `DiscPatchZoneNet` (with 12x12 inhibition-zone mask supervision) + Polar-unwrapped `PolarZoneNet` trained with strict 5-fold isolate-level cross-validation.
5. **Explainability & XAI Error Correlation (`src/amr/xai.py`)**:
   - Generates per-disc Grad-CAM heatmaps, predicted vs verified boundary overlays, pointing-game accuracy, mask IoU vs error, and uncertainty calibration (`outputs/metrics/xai_error_summary.json`).
6. **Interactive Dashboard (`app.py`)**:
   - 3-tab Streamlit UI (`Plate Image + Microbe Mode`, `Microbe-Only Mode`, and `Benchmark & Dataset Audit`).

## Quick Start (Any Laptop — Mac / Linux / Windows)

### Option A: One-Command Launch (Auto-creates `.venv` if missing)
- **macOS / Linux:**
  ```bash
  chmod +x run_app.sh && ./run_app.sh
  ```
- **Windows:** Double-click `run_app.bat` (or run `run_app.bat` in Command Prompt).

### Option B: Manual Virtual Environment Setup
```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m tests.test_pipeline    # Run verification tests
streamlit run app.py             # Launch web dashboard
```

### Reproducing Pipeline Scripts (Optional)
```bash
python -m src.amr.verify_and_build   # Audit dataset & build data/processed/
python -m src.amr.train_eval         # 5-fold CV training & benchmark
python -m src.amr.xai                # Out-of-fold Grad-CAM & XAI stats
python -m scripts.generate_paper_figures
```
