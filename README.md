# Karachi Multi-Hazard Building Risk (v33) — local setup

## 1. One-time setup (VS Code terminal, inside this folder)
Python 3.10–3.12 recommended.

    python -m venv .venv
    .venv\Scripts\activate          # Windows   (macOS/Linux: source .venv/bin/activate)
    pip install -r requirements.txt

Then in VS Code: Ctrl+Shift+P → "Python: Select Interpreter" → pick `.venv`.
(On Windows, if `pip install geopandas` fails, use conda: `conda install -c conda-forge geopandas pyogrio`.)

## 2. Run the model
    python karachi_risk_pipeline.py --no-dashboard --mc-runs 300

- Quick test with no internet: add `--offline --mc-runs 20` (demo data only).
- First full run downloads OSM + DEM data (~10–30 min); later runs use `cache_karachi/`.
- Or use Run and Debug (F5) → "Run pipeline" (configs are in `.vscode/launch.json`).

## 3. Results summary
    python summary.py

## 4. Dashboard
    streamlit run app.py
Opens at http://localhost:8501. Outputs are read from `output_karachi/`.

## Optional inputs (drop next to the scripts)
- `google_open_buildings_karachi.csv` / `.parquet` / `.geojson` (strongly recommended)
- `dem/*.tif`, `faults/*.geojson|shp|gpkg`
- `validation/karachi_incidents.xlsx` (already included; edit in Excel), or `fire_incidents.csv` etc.
