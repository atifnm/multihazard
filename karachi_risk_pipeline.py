# ==============================================================================
# KARACHI MULTI-HAZARD BUILDING RISK ASSESSMENT — DATA & MODEL PIPELINE (v33)
# Fire · Urban flood · Earthquake   |   AHP-weighted Hazard × Vulnerability × Exposure
# ==============================================================================
"""
Pipeline stages
  1. Infrastructure & hazard layers   OSM via Overpass (fire/fuel stations, roads,
                                      nullahs, districts) + local fault file
  2. Building footprints              Google Open Buildings export > OSM > demo
  3. Spatial indicators               real DEM (TPI, slope→Vs30), GMPE-based PGA,
                                      footprint adjacency, road access, density
  4. AHP multi-hazard risk index      R_h = (H_h·V_h·E)^(1/3),  MRI = Σ w_h R_h
  5. Robustness & explainability      Monte-Carlo AHP, one-at-a-time sensitivity,
                                      surrogate random forest, incident validation
  6. Dashboard                        Streamlit app.py (separate file)

Every input layer records its provenance (live / cached / local / fallback /
synthetic) in output_karachi/model_metadata.json. The dashboard shows it, so you
can state exactly which inputs were real in the thesis.

GOOGLE OPEN BUILDINGS (recommended — far better coverage than OSM in Karachi)
  In the Earth Engine code editor:
      var b = ee.FeatureCollection('GOOGLE/Research/open-buildings/v3/polygons')
                .filterBounds(ee.Geometry.Rectangle([66.80, 24.75, 67.35, 25.15]))
                .filter('confidence >= 0.75');
      Export.table.toDrive({collection: b, fileFormat: 'CSV',
                            description: 'google_open_buildings_karachi'});
  Save the file next to this script as google_open_buildings_karachi.csv
  (or .parquet / .geojson). OSM tags (levels, use, material) are joined on.

OPTIONAL LOCAL INPUTS
  dem/*.tif                 DEM in EPSG:4326 (e.g. Copernicus GLO-30)  > Open-Meteo
  faults/*.geojson|shp|gpkg Surveyed fault traces (e.g. Geological Survey of Pakistan)
  validation/fire_incidents.csv, flood_incidents.csv, eq_incidents.csv
                            columns: name, lat, lon[, buffer_m]

Usage:   python karachi_risk_pipeline.py [--offline] [--mc-runs 300]
                                          [--no-dashboard] [--tunnel]
"""
from __future__ import annotations

import sys as _sys
for _s in (_sys.stdout, _sys.stderr):          # Windows consoles default to cp1252; log lines use ✓ / ⚠
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import argparse
import gzip
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import warnings
from pathlib import Path

# ------------------------------------------------------------------------------
# Dependencies
# ------------------------------------------------------------------------------
REQUIRED_PACKAGES = {
    "geopandas": "geopandas", "shapely": "shapely", "scipy": "scipy",
    "requests": "requests", "sklearn": "scikit-learn", "joblib": "joblib",
    "pyarrow": "pyarrow", "pyogrio": "pyogrio", "openpyxl": "openpyxl",
    "streamlit": "streamlit", "plotly": "plotly", "pydeck": "pydeck",
}


def install_missing_packages():
    import importlib.util
    missing = [pip for mod, pip in REQUIRED_PACKAGES.items()
               if importlib.util.find_spec(mod) is None]
    if missing:
        print(f"Installing missing packages: {', '.join(missing)} ...")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=True)


install_missing_packages()

import geopandas as gpd  # noqa: E402
import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import requests  # noqa: E402
import shapely  # noqa: E402
from scipy.interpolate import RegularGridInterpolator  # noqa: E402
from scipy.ndimage import distance_transform_edt, uniform_filter  # noqa: E402
from scipy.signal import fftconvolve  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402
from scipy.stats import rankdata  # noqa: E402
from shapely import STRtree  # noqa: E402
from shapely.geometry import (LineString, MultiLineString, MultiPoint,  # noqa: E402
                              MultiPolygon, Point, Polygon, box, shape)
from shapely.ops import polygonize, unary_union  # noqa: E402

if int(shapely.__version__.split(".")[0]) < 2:
    raise RuntimeError("shapely >= 2.0 is required (pip install -U shapely)")

warnings.filterwarnings("ignore")

# ------------------------------------------------------------------------------
# Paths & study area
# ------------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
OUTPUT_DIR = BASE_DIR / "output_karachi"
CACHE_DIR = BASE_DIR / "cache_karachi"
VALIDATION_DIR = BASE_DIR / "validation"
FAULTS_DIR = BASE_DIR / "faults"
DEM_DIR = BASE_DIR / "dem"
APP_PATH = BASE_DIR / "app.py"
for _d in (OUTPUT_DIR, CACHE_DIR, VALIDATION_DIR, FAULTS_DIR, DEM_DIR):
    _d.mkdir(parents=True, exist_ok=True)

SOUTH, WEST, NORTH, EAST = 24.750, 66.800, 25.150, 67.350   # Karachi metro bbox
UTM_EPSG = 32642                                              # WGS 84 / UTM 42N
RNG_SEED = 42
OFFLINE = os.environ.get("KHI_OFFLINE", "0") == "1"
USER_AGENT = "KarachiMultiHazardThesis/33.0 (academic research)"

OVERPASS_ENDPOINTS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
]
OVERPASS_TILE_DEG = 0.10        # building/road queries are tiled to avoid timeouts
DEM_GRID_DEG = 0.003            # ≈330 m sampling of Copernicus GLO-90 via Open-Meteo
GOB_MIN_CONFIDENCE = 0.75       # Google Open Buildings confidence threshold
MIN_FOOTPRINT_M2 = 10.0         # drop slivers / noise
FIRE_SEPARATION_M = 6.0         # gap below which fire can spread between buildings
TPI_WINDOW_M = 1000.0           # neighbourhood for relative elevation (TPI)
SLOPE_SMOOTH_M = 900.0          # ≈30 arc-sec, the scale Wald & Allen (2007) used
VERIFIED_BUFFER_M = 150         # default validation buffer around incidents
FLOOR_HEIGHT_M = 3.2

# ------------------------------------------------------------------------------
# Model configuration (all of this is written to model_metadata.json)
# ------------------------------------------------------------------------------
HAZARDS = ["fire", "flood", "eq"]
HAZARD_NAMES = {"fire": "Fire", "flood": "Flood", "eq": "Earthquake"}

CRITERIA = {
    "fire": ["S_fire_response", "S_fire_fuel", "S_fire_density", "S_fire_access"],
    "flood": ["S_flood_elev", "S_flood_relelev", "S_flood_water", "S_flood_imperv"],
    # order matters: the eq AHP matrix below ranks PGA > liquefaction > fault proximity
    "eq": ["S_eq_pga", "S_eq_liq", "S_eq_fault"],
}

CRITERION_META = {
    "S_fire_response": {"label": "Fire-brigade response time", "raw": "fire_response_min", "unit": "min", "thresh": "fire_time_min"},
    "S_fire_fuel": {"label": "Distance to fuel station", "raw": "dist_fuel_km", "unit": "km", "thresh": "fuel_km"},
    "S_fire_density": {"label": "Adjacent buildings (≤6 m gap)", "raw": "n_adjacent_6m", "unit": "bldgs", "thresh": "fire_neighbors"},
    "S_fire_access": {"label": "Distance to engine-accessible road", "raw": "dist_road_m", "unit": "m", "thresh": "road_access_m"},
    "S_flood_elev": {"label": "Ground elevation", "raw": "elevation_m", "unit": "m", "thresh": "elevation_m"},
    "S_flood_relelev": {"label": "Relative elevation (TPI, 1 km)", "raw": "rel_elev_m", "unit": "m", "thresh": "rel_elev_m"},
    "S_flood_water": {"label": "Distance to nullah / river", "raw": "dist_waterway_km", "unit": "km", "thresh": "waterway_km"},
    "S_flood_imperv": {"label": "Built-up density (100 m)", "raw": "built_density_100m", "unit": "ratio", "thresh": "built_density"},
    "S_eq_pga": {"label": "Scenario PGA (site-amplified)", "raw": "pga_g", "unit": "g", "thresh": "pga_g"},
    "S_eq_liq": {"label": "Liquefaction susceptibility", "raw": "liq_index", "unit": "index", "thresh": None},
    "S_eq_fault": {"label": "Distance to mapped fault", "raw": "dist_fault_km", "unit": "km", "thresh": "fault_km"},
}

# Saaty pairwise matrices (row criterion vs column criterion, same order as CRITERIA)
AHP_MATRICES = {
    "fire": np.array([[1, 2, 2, 3], [1 / 2, 1, 1, 2], [1 / 2, 1, 1, 2], [1 / 3, 1 / 2, 1 / 2, 1]]),
    "flood": np.array([[1, 2, 1, 3], [1 / 2, 1, 1 / 2, 2], [1, 2, 1, 3], [1 / 3, 1 / 2, 1 / 3, 1]]),
    "eq": np.array([[1, 2, 3], [1 / 2, 1, 2], [1 / 3, 1 / 2, 1]]),
    "hazard": np.array([[1, 1.5, 2], [1 / 1.5, 1, 1.5], [1 / 2, 1 / 1.5, 1]]),
}

# (bin edges, scores) — bin_score uses right-closed bins: x <= edge[0] -> scores[0]
THRESH = {
    # Fire — first bins bracket NFPA 1710 (80 s turnout + 240 s travel ≈ 5.3 min)
    "fire_time_min": ([5, 8, 11, 15], [1, 2, 3, 4, 5]),
    "fuel_km": ([0.1, 0.25, 0.5, 1.0], [5, 4, 3, 2, 1]),
    "fire_neighbors": ([0, 2, 4, 7], [1, 2, 3, 4, 5]),
    "road_access_m": ([25, 50, 100, 200], [1, 2, 3, 4, 5]),
    # Flood
    "elevation_m": ([5, 10, 20, 35], [5, 4, 3, 2, 1]),
    "rel_elev_m": ([-3, -1, 0, 2], [5, 4, 3, 2, 1]),
    "waterway_km": ([0.1, 0.25, 0.5, 1.0], [5, 4, 3, 2, 1]),
    "built_density": ([0.2, 0.35, 0.5, 0.65], [1, 2, 3, 4, 5]),
    # Earthquake — PGA edges are MMI VI/VII/VIII/IX boundaries (Wald et al., 1999)
    "pga_g": ([0.092, 0.18, 0.34, 0.65], [1, 2, 3, 4, 5]),
    "fault_km": ([0.5, 1.0, 2.0, 5.0], [5, 4, 3, 2, 1]),
    "vs30_m_s": ([180, 240, 300, 360], [5, 4, 3, 2, 1]),
    "liq_water_km": ([0.25, 0.5, 1.0, 2.0], [5, 4, 3, 2, 1]),
    "liq_elev_m": ([3, 6, 10, 20], [5, 4, 3, 2, 1]),
    # Vulnerability
    "start_year": ([1960, 1980, 2000, 2010], [5, 4, 3, 2, 1]),
    "floors_fire": ([1, 2, 4, 7], [1, 2, 3, 4, 5]),
    "floors_eq": ([2, 4, 6, 9], [1, 2, 3, 4, 5]),
    "floors_flood": ([1, 2, 4, 7], [5, 4, 3, 2, 1]),
}

FIRE_RESPONSE = {"turnout_min": 2.0, "urban_speed_kmh": 20.0, "circuity": 1.35}
EQ_SCENARIO = {
    "Mw": 6.5, "h_km": 7.3, "gmpe": "Joyner & Boore (1981)",
    "site_amp_exponent": 0.35, "vs30_ref": 760.0, "amp_max": 2.5,
}
# Wald & Allen (2007) slope → Vs30 (active tectonic table)
WA_SLOPE = np.array([1.0e-4, 2.2e-3, 6.3e-3, 0.018, 0.050, 0.10, 0.138])
WA_VS30 = np.array([180.0, 240.0, 300.0, 360.0, 490.0, 620.0, 760.0])

OCCUPANCY = {"critical": 1.5, "religious": 1.2, "residential": 1.0, "commercial": 0.8,
             "unknown": 0.8, "industrial": 0.3, "minor": 0.1}

# building:material -> (fire vulnerability, earthquake vulnerability), 1 = best
MATERIAL_SCORES = {
    "wood": (5, 3), "timber": (5, 3), "bamboo": (5, 4), "mud": (3, 5), "adobe": (3, 5),
    "brick": (2, 4), "masonry": (2, 4), "stone": (2, 4), "cement_block": (2, 4),
    "concrete": (1, 2), "reinforced_concrete": (1, 2), "steel": (2, 2),
    "metal": (3, 3), "tin": (4, 3), "glass": (2, 3), "plaster": (2, 3),
}
# Karachi stock is dominated by RC frames with brick infill; industrial sheds are steel/tin
TYPE_DEFAULT_MATERIAL = {"residential": (2, 3), "commercial": (2, 3), "critical": (2, 3),
                         "religious": (2, 4), "industrial": (4, 2), "minor": (4, 4), "unknown": (2, 3)}

CAT_EDGES = [1.8, 2.5, 3.2, 4.0]
CAT_LABELS = ["Very Low", "Low", "Moderate", "High", "Very High"]

KARACHI_DISTRICTS = ["Karachi Central", "Karachi East", "Karachi South", "Karachi West",
                     "Korangi", "Keamari", "Malir"]
DISTRICT_KEYS = {"Karachi Central": ["central"], "Karachi East": ["east"],
                 "Karachi South": ["south"], "Karachi West": ["west"],
                 "Korangi": ["korangi"], "Keamari": ["keamari", "kemari", "kiamari"],
                 "Malir": ["malir"]}
# Approximate district centres — only used if no boundary polygons can be obtained
DISTRICT_SEEDS = {"Karachi South": (24.845, 67.020), "Keamari": (24.900, 66.930),
                  "Karachi West": (24.960, 67.000), "Karachi Central": (24.940, 67.060),
                  "Karachi East": (24.905, 67.100), "Korangi": (24.835, 67.130),
                  "Malir": (24.950, 67.230)}

ENGINE_ROADS = ("motorway|trunk|primary|secondary|tertiary|unclassified|residential|"
                "living_street|service|motorway_link|trunk_link|primary_link|"
                "secondary_link|tertiary_link")
NON_ENGINE_ROADS = {"service", "living_street"}   # often too narrow for an engine

# --- Ground-truth landmarks (used for demo data and label anchoring) ---
REAL_KARACHI_LANDMARKS = [
    {"name": "Habib Bank Plaza (HBL Tower)", "street": "I.I. Chundrigar Road", "lat": 24.84996, "lon": 67.00550, "floors": 23, "type": "commercial"},
    {"name": "MCB Tower", "street": "I.I. Chundrigar Road", "lat": 24.85050, "lon": 67.00880, "floors": 29, "type": "commercial"},
    {"name": "State Bank of Pakistan Main Complex", "street": "I.I. Chundrigar Road", "lat": 24.85130, "lon": 67.00610, "floors": 12, "type": "critical"},
    {"name": "UBL Head Office Tower", "street": "I.I. Chundrigar Road", "lat": 24.84920, "lon": 67.00360, "floors": 23, "type": "commercial"},
    {"name": "Empress Market Heritage Center", "street": "Saddar Area", "lat": 24.85750, "lon": 67.02430, "floors": 2, "type": "commercial"},
    {"name": "Cooperative Market Saddar", "street": "Zaibunnisa Street", "lat": 24.85600, "lon": 67.02100, "floors": 4, "type": "commercial"},
    {"name": "Victoria Market Complex", "street": "Saddar Area", "lat": 24.85480, "lon": 67.02250, "floors": 3, "type": "commercial"},
    {"name": "Sindh Provincial Assembly Building", "street": "Court Road", "lat": 24.85720, "lon": 67.02100, "floors": 4, "type": "critical"},
    {"name": "Supreme Court Karachi Registry", "street": "MR Kiyani Road", "lat": 24.85800, "lon": 67.01880, "floors": 3, "type": "critical"},
    {"name": "Bolton Market Outlets", "street": "M.A. Jinnah Road", "lat": 24.85320, "lon": 67.00600, "floors": 4, "type": "commercial"},
    {"name": "Old Haji Camp Logistics Depot", "street": "Timber Market Road", "lat": 24.86300, "lon": 67.00750, "floors": 3, "type": "industrial"},
]

# --- Fallback layers (used only when OSM/local data are unavailable) ---
FIRE_STATIONS_FALLBACK = [
    {"name": "Saddar Central Fire Station", "lat": 24.8570, "lon": 67.0160},
    {"name": "KMC Head Office Fire Station", "lat": 24.8552, "lon": 67.0095},
    {"name": "I.I. Chundrigar Emergency Post", "lat": 24.8515, "lon": 67.0040},
    {"name": "Lyari Sub-Fire Station", "lat": 24.8610, "lon": 66.9980},
    {"name": "Garden East Fire Station", "lat": 24.8680, "lon": 67.0250},
]
FUEL_STATIONS_FALLBACK = [
    {"name": "PSO Fuel Station Saddar", "lat": 24.8585, "lon": 67.0230},
    {"name": "Shell Filling Station M.A. Jinnah", "lat": 24.8545, "lon": 67.0120},
    {"name": "Total Parco Station Tower", "lat": 24.8505, "lon": 67.0030},
    {"name": "Attock Petroleum Outlet", "lat": 24.8640, "lon": 67.0180},
    {"name": "PSO City Station Plaza", "lat": 24.8510, "lon": 67.0110},
]
FAULT_LINES_FALLBACK = [
    {"name": "Manghopir Fault Line", "coords": [[66.970, 24.955], [67.000, 24.880], [67.020, 24.820]]},
    {"name": "Surjan Fault Line", "coords": [[67.135, 25.010], [67.080, 24.900], [67.050, 24.800]]},
    {"name": "Allahbund Fault Line Extension", "coords": [[67.290, 25.060], [67.200, 24.950], [67.100, 24.850]]},
]
# Approximate courses (the v32 nullah coordinates all sat inside Saddar). Replace with OSM/surveyed data.
WATERWAYS_FALLBACK = [
    {"name": "Lyari River", "type": "river", "coords": [[67.120, 25.030], [67.080, 24.970], [67.050, 24.930], [67.030, 24.900], [67.000, 24.870], [66.980, 24.855]]},
    {"name": "Malir River", "type": "river", "coords": [[67.250, 24.980], [67.200, 24.930], [67.170, 24.880], [67.130, 24.830], [67.100, 24.800]]},
    {"name": "Gujjar Nullah", "type": "drain", "coords": [[67.075, 24.985], [67.060, 24.955], [67.045, 24.925], [67.035, 24.905]]},
    {"name": "Orangi Nullah", "type": "drain", "coords": [[66.985, 24.965], [67.005, 24.940], [67.020, 24.915], [67.030, 24.905]]},
]
DEMO_NEIGHBOURHOODS = [  # (name, lat, lon, spread_deg, dominant use)
    ("Saddar / I.I. Chundrigar", 24.853, 67.015, 0.006, "commercial"),
    ("Clifton", 24.815, 67.030, 0.008, "residential"),
    ("Lyari", 24.865, 66.995, 0.006, "residential"),
    ("Orangi Town", 24.950, 66.995, 0.010, "residential"),
    ("North Nazimabad", 24.940, 67.040, 0.008, "residential"),
    ("Gulshan-e-Iqbal", 24.920, 67.095, 0.010, "residential"),
    ("Korangi Industrial Area", 24.830, 67.125, 0.010, "industrial"),
    ("Malir", 24.895, 67.200, 0.010, "residential"),
    ("SITE Industrial Area", 24.900, 67.005, 0.008, "industrial"),
    ("Baldia Town", 24.935, 66.960, 0.008, "residential"),
]

ATTR_COLS = ["source", "osm_id", "name", "addr_street", "b_tag", "amenity", "shop", "office",
             "levels_raw", "height_raw", "material_raw", "start_date_raw", "gob_confidence"]

# ------------------------------------------------------------------------------
# Logging & provenance
# ------------------------------------------------------------------------------
PROVENANCE: dict = {}


def log(msg):
    print(msg, flush=True)


def banner(title):
    log("\n" + "=" * 72 + f"\n{title}\n" + "=" * 72)


def record(layer, source, status, n=None, note=""):
    PROVENANCE[layer] = {"source": source, "status": status,
                         "count": None if n is None else int(n), "note": note}
    log(f"  • {layer:<16} [{status:^9}] {source}" + (f"  (n={n:,})" if n is not None else ""))


# ------------------------------------------------------------------------------
# Network helpers (Overpass with caching, retries and endpoint rotation)
# ------------------------------------------------------------------------------
_NET_OK = None


def network_available():
    global _NET_OK
    if OFFLINE:
        return False
    if _NET_OK is None:
        _NET_OK = False
        for url in ("https://overpass-api.de/api/status", "https://api.open-meteo.com/v1/elevation?latitude=24.86&longitude=67.01"):
            try:
                r = requests.get(url, timeout=8, headers={"User-Agent": USER_AGENT})
                if r.status_code < 400:
                    _NET_OK = True
                    break
            except Exception:
                pass
        if not _NET_OK:
            log("  ⚠ No internet access detected — using cached/local/fallback data only.")
    return _NET_OK


def overpass(query, label):
    key = hashlib.sha1(query.encode()).hexdigest()[:16]
    cache = CACHE_DIR / f"op_{label}_{key}.json.gz"
    if cache.exists():
        with gzip.open(cache, "rt", encoding="utf-8") as f:
            return json.load(f), "cached"
    if not network_available():
        return None, "offline"
    last = None
    for attempt in range(3):
        for url in OVERPASS_ENDPOINTS:
            try:
                r = requests.post(url, data={"data": query}, timeout=300,
                                  headers={"User-Agent": USER_AGENT})
                if r.status_code in (429, 502, 503, 504):
                    last = f"HTTP {r.status_code}"
                    continue
                r.raise_for_status()
                data = r.json()
                remark = str(data.get("remark", ""))
                if "runtime error" in remark.lower():
                    last = remark[:120]
                    continue
                with gzip.open(cache, "wt", encoding="utf-8") as f:
                    json.dump(data, f)
                return data, "live"
            except Exception as e:  # noqa: BLE001
                last = str(e)[:120]
        time.sleep(8 * (attempt + 1))
    log(f"  ⚠ Overpass failed for '{label}': {last}")
    return None, "failed"


def bbox_tiles(step):
    lats = np.arange(SOUTH, NORTH, step)
    lons = np.arange(WEST, EAST, step)
    for la in lats:
        for lo in lons:
            yield la, lo, min(la + step, NORTH), min(lo + step, EAST)


def overpass_tiled(body, label, step=OVERPASS_TILE_DEG):
    """body contains '{bbox}' placeholders; returns de-duplicated elements."""
    elements, statuses, seen = [], set(), set()
    tiles = list(bbox_tiles(step))
    for i, (s, w, n, e) in enumerate(tiles, 1):
        bb = f"{s:.4f},{w:.4f},{n:.4f},{e:.4f}"
        q = f"[out:json][timeout:240];({body.format(bbox=bb)});out tags geom;"
        data, status = overpass(q, f"{label}_{i}")
        statuses.add(status)
        if status == "offline":
            break
        if data is None:
            continue
        for el in data.get("elements", []):
            k = (el["type"], el["id"])
            if k not in seen:
                seen.add(k)
                elements.append(el)
        if len(tiles) > 1:
            log(f"    {label}: tile {i}/{len(tiles)} → {len(elements):,} elements")
        if status == "live":
            time.sleep(1.0)
    return elements, statuses


def status_from(statuses):
    ok = {"live", "cached"} & statuses
    if "failed" in statuses and ok:
        return "partial"
    if "live" in statuses:
        return "live"
    if "cached" in statuses:
        return "cached"
    return "failed"


# ------------------------------------------------------------------------------
# OSM geometry parsing
# ------------------------------------------------------------------------------
def _coords(geom_list):
    return [(p["lon"], p["lat"]) for p in (geom_list or []) if p and "lon" in p]


def _polygonal(g):
    if g is None or g.is_empty:
        return None
    if isinstance(g, (Polygon, MultiPolygon)):
        return g
    if hasattr(g, "geoms"):
        parts = [p for p in g.geoms if isinstance(p, (Polygon, MultiPolygon))]
        return unary_union(parts) if parts else None
    return None


def element_polygon(el):
    try:
        if el["type"] == "way":
            c = _coords(el.get("geometry"))
            if len(c) < 3:
                return None
            if c[0] != c[-1]:
                c = c + [c[0]]
            if len(c) < 4:
                return None
            g = Polygon(c)
        elif el["type"] == "relation":
            outer, inner = [], []
            for m in el.get("members", []):
                if m.get("type") != "way":
                    continue
                c = _coords(m.get("geometry"))
                if len(c) >= 2:
                    (inner if m.get("role") == "inner" else outer).append(LineString(c))
            if not outer:
                return None
            polys = list(polygonize(unary_union(outer)))
            if not polys:
                return None
            g = unary_union(polys)
            if inner:
                holes = list(polygonize(unary_union(inner)))
                if holes:
                    g = g.difference(unary_union(holes))
        else:
            return None
        if not g.is_valid:
            g = shapely.make_valid(g)
        return _polygonal(g)
    except Exception:  # noqa: BLE001
        return None


def element_lines(el):
    if el["type"] == "way":
        c = _coords(el.get("geometry"))
        return LineString(c) if len(c) >= 2 else None
    if el["type"] == "relation":
        parts = [LineString(_coords(m.get("geometry"))) for m in el.get("members", [])
                 if m.get("type") == "way" and len(_coords(m.get("geometry"))) >= 2]
        return MultiLineString(parts) if parts else None
    return None


def element_point(el):
    if el["type"] == "node" and "lon" in el:
        return Point(el["lon"], el["lat"])
    poly = element_polygon(el)
    if poly is not None:
        return poly.representative_point()
    c = _coords(el.get("geometry"))
    if len(c) >= 2:
        return LineString(c).interpolate(0.5, normalized=True)
    if c:
        return Point(c[0])
    return None


# ------------------------------------------------------------------------------
# STEP 1 — infrastructure & hazard layers
# ------------------------------------------------------------------------------
def fallback_points(rows):
    return gpd.GeoDataFrame({"name": [r["name"] for r in rows]},
                            geometry=[Point(r["lon"], r["lat"]) for r in rows], crs=4326)


def fetch_poi_layer(layer, tag_filter, fallback, kind, min_count=3):
    els, sts = overpass_tiled(f"nwr{tag_filter}({{bbox}});", layer, step=1.0)
    rows = []
    for el in els:
        p = element_point(el)
        if p is None:
            continue
        t = el.get("tags", {})
        rows.append({"name": t.get("name:en") or t.get("name") or f"{kind} (OSM {el['id']})",
                     "geometry": p})
    if len(rows) >= min_count:
        gdf = gpd.GeoDataFrame(rows, crs=4326)
        record(layer, "OpenStreetMap (Overpass)", status_from(sts), len(gdf))
    else:
        gdf = fallback_points(fallback)
        record(layer, "Hard-coded fallback list (central Karachi only)", "fallback", len(gdf),
               note="OSM unavailable — distances outside Saddar are overstated")
    return gdf


def fetch_waterways():
    els, sts = overpass_tiled('way["waterway"~"^(river|canal|drain|stream|ditch)$"]({bbox});', "waterways")
    rows = []
    for el in els:
        g = element_lines(el)
        if g is not None:
            t = el.get("tags", {})
            rows.append({"name": t.get("name:en") or t.get("name") or t.get("waterway", "waterway").title(),
                         "type": t.get("waterway", "drain"), "geometry": g})
    if len(rows) >= 5:
        gdf = gpd.GeoDataFrame(rows, crs=4326)
        record("waterways", "OpenStreetMap waterway=river|canal|drain|stream|ditch", status_from(sts), len(gdf))
    else:
        gdf = gpd.GeoDataFrame([{k: v for k, v in r.items() if k != "coords"} for r in WATERWAYS_FALLBACK],
                               geometry=[LineString(r["coords"]) for r in WATERWAYS_FALLBACK], crs=4326)
        record("waterways", "Approximate hand-digitised courses (Lyari, Malir, Gujjar, Orangi)", "fallback", len(gdf))
    return gdf


def fetch_roads():
    cache = CACHE_DIR / "roads.parquet"
    if cache.exists():
        gdf = gpd.read_parquet(cache)
        record("roads", "OpenStreetMap highway network", "cached", len(gdf))
        return gdf
    els, sts = overpass_tiled(f'way["highway"~"^({ENGINE_ROADS})$"]({{bbox}});', "roads")
    rows = []
    for el in els:
        g = element_lines(el)
        if g is not None:
            rows.append({"highway": el.get("tags", {}).get("highway", ""), "geometry": g})
    if rows:
        gdf = gpd.GeoDataFrame(rows, crs=4326)
        st = status_from(sts)
        if st in ("live", "partial"):
            gdf.to_parquet(cache)
        record("roads", "OpenStreetMap highway network", st, len(gdf))
        return gdf
    record("roads", "Proxy from built-up density (no road data)", "synthetic",
           note="dist_road_m approximated as 10 + 150·(1 − density)")
    return None


def load_fault_lines():
    files = sorted(p for p in FAULTS_DIR.iterdir() if p.suffix.lower() in (".geojson", ".json", ".gpkg", ".shp"))
    for p in files:
        try:
            g = gpd.read_file(p)
            g = g.to_crs(4326) if g.crs else g.set_crs(4326)
            g = g[g.geom_type.isin(["LineString", "MultiLineString"])]
            g = g.clip(box(WEST - 0.5, SOUTH - 0.5, EAST + 0.5, NORTH + 0.5))
            if len(g):
                name_col = next((c for c in g.columns if c.lower() in ("name", "fault", "fault_name")), None)
                g["name"] = g[name_col].astype(str) if name_col else [f"Fault {i + 1}" for i in range(len(g))]
                record("faults", f"Local fault file ({p.name})", "local", len(g))
                return g[["name", "geometry"]].reset_index(drop=True)
        except Exception as e:  # noqa: BLE001
            log(f"  ⚠ Could not read {p.name}: {e}")
    gdf = gpd.GeoDataFrame({"name": [f["name"] for f in FAULT_LINES_FALLBACK]},
                           geometry=[LineString(f["coords"]) for f in FAULT_LINES_FALLBACK], crs=4326)
    record("faults", "Approximate fault traces (hand-digitised)", "fallback", len(gdf),
           note="Replace with Geological Survey of Pakistan traces in faults/")
    return gdf


def fetch_districts():
    local = BASE_DIR / "karachi_districts.geojson"
    if local.exists():
        g = gpd.read_file(local).to_crs(4326)
        col = next((c for c in g.columns if c.lower() in ("district", "name", "adm2_en")), None)
        if col:
            g["district"] = g[col].astype(str)
            record("districts", f"Local boundaries ({local.name})", "local", len(g))
            return g[["district", "geometry"]]
    els, sts = overpass_tiled('relation["boundary"="administrative"]["admin_level"~"^(5|6|7)$"]({bbox});',
                              "districts", step=1.0)
    found = {}
    for el in els:
        t = el.get("tags", {})
        nm = (t.get("name:en") or t.get("name") or "").lower()
        if any(w in nm for w in ("town", "tehsil", "cantonment", "cantt", "subdivision", "taluka")):
            continue
        for d, keys in DISTRICT_KEYS.items():
            if any(k in nm for k in keys) and ("karachi" in nm or d in ("Korangi", "Keamari", "Malir")):
                g = element_polygon(el)
                if g is not None:
                    pri = 0 if t.get("admin_level") == "6" else 1
                    if d not in found or pri < found[d][0]:
                        found[d] = (pri, g)
    if len(found) >= 5:
        gdf = gpd.GeoDataFrame({"district": list(found)}, geometry=[v[1] for v in found.values()], crs=4326)
        record("districts", "OpenStreetMap admin boundaries", status_from(sts), len(gdf),
               note="" if len(found) == 7 else f"missing: {sorted(set(KARACHI_DISTRICTS) - set(found))}")
        return gdf
    # Fallback: Voronoi cells around approximate district centres
    pts = MultiPoint([Point(lon, lat) for lat, lon in DISTRICT_SEEDS.values()])
    frame = box(WEST, SOUTH, EAST, NORTH)
    cells = shapely.voronoi_polygons(pts, extend_to=frame)
    names, geoms = [], []
    for cell in cells.geoms:
        for d, (lat, lon) in DISTRICT_SEEDS.items():
            if cell.contains(Point(lon, lat)):
                names.append(d)
                geoms.append(cell.intersection(frame))
    gdf = gpd.GeoDataFrame({"district": names}, geometry=geoms, crs=4326)
    record("districts", "Voronoi zones around approximate district centres", "fallback", len(gdf),
           note="Add karachi_districts.geojson for exact boundaries")
    return gdf


def step_1_layers():
    banner("STEP 1: Infrastructure & hazard layers")
    layers = {
        "fire_stations": fetch_poi_layer("fire_stations", '["amenity"="fire_station"]', FIRE_STATIONS_FALLBACK, "Fire station"),
        "fuel_stations": fetch_poi_layer("fuel_stations", '["amenity"="fuel"]', FUEL_STATIONS_FALLBACK, "Fuel station"),
        "waterways": fetch_waterways(),
        "faults": load_fault_lines(),
        "districts": fetch_districts(),
        "roads": fetch_roads(),
    }
    return layers


# ------------------------------------------------------------------------------
# STEP 2 — building footprints
# ------------------------------------------------------------------------------
def _gdf_from_table(df):
    if ".geo" in df.columns:                                   # Earth Engine CSV export
        geom = df[".geo"].map(lambda s: shape(json.loads(s)))
        return gpd.GeoDataFrame(df.drop(columns=[".geo"]), geometry=geom, crs=4326)
    if "geometry" in df.columns:
        g0 = df["geometry"].iloc[0]
        geom = shapely.from_wkb(df["geometry"].values) if isinstance(g0, (bytes, bytearray)) \
            else shapely.from_wkt(df["geometry"].astype(str).values)
        return gpd.GeoDataFrame(df.drop(columns=["geometry"]), geometry=geom, crs=4326)
    if {"latitude", "longitude"} <= set(df.columns):            # points only: square of equal area
        side = np.sqrt(df.get("area_in_meters", pd.Series(100.0, index=df.index)).values)
        dlat = side / 111320 / 2
        dlon = dlat / np.cos(np.radians(df["latitude"].values))
        geom = shapely.box(df.longitude - dlon, df.latitude - dlat, df.longitude + dlon, df.latitude + dlat)
        return gpd.GeoDataFrame(df, geometry=geom, crs=4326)
    raise ValueError("no geometry column found")


def load_google_open_buildings():
    names = ["google_open_buildings_karachi.parquet", "google_open_buildings_karachi.csv",
             "google_open_buildings_karachi.csv.gz", "google_open_buildings_karachi.geojson",
             "google_open_buildings_karachi.gpkg", "karachi_buildings_full.parquet",
             "karachi_buildings_full.gpkg"]
    candidates = [BASE_DIR / n for n in names] + [Path("/content") / n for n in names]
    for p in candidates:
        if not p.exists():
            continue
        try:
            log(f"  → Reading building footprints from {p} ...")
            if p.suffix == ".parquet":
                try:
                    g = gpd.read_parquet(p)
                except Exception:  # noqa: BLE001
                    g = _gdf_from_table(pd.read_parquet(p))
            elif p.name.endswith((".csv", ".csv.gz")):
                g = _gdf_from_table(pd.read_csv(p))
            else:
                g = gpd.read_file(p)
            g = g.to_crs(4326) if g.crs else g.set_crs(4326)
            if "confidence" in g.columns:
                g = g[g["confidence"].astype(float) >= GOB_MIN_CONFIDENCE]
            g = g.cx[WEST:EAST, SOUTH:NORTH]
            out = gpd.GeoDataFrame({"source": "Google Open Buildings v3",
                                    "gob_confidence": g["confidence"].values if "confidence" in g else np.nan},
                                   geometry=g.geometry.values, crs=4326)
            return out, p.name
        except Exception as e:  # noqa: BLE001
            log(f"  ⚠ Could not read {p.name}: {e}")
    return None, None


def osm_buildings():
    els, sts = overpass_tiled('way["building"]({bbox});relation["building"]({bbox});', "buildings")
    rows, geoms = [], []
    for el in els:
        g = element_polygon(el)
        if g is None:
            continue
        t = el.get("tags", {})
        rows.append({
            "source": "OpenStreetMap", "osm_id": f"{el['type'][0]}{el['id']}",
            "name": t.get("name:en") or t.get("name") or "", "addr_street": t.get("addr:street", ""),
            "b_tag": t.get("building", "yes"), "amenity": t.get("amenity", ""), "shop": t.get("shop", ""),
            "office": t.get("office", ""), "levels_raw": t.get("building:levels", ""),
            "height_raw": t.get("height") or t.get("building:height") or "",
            "material_raw": t.get("building:material", ""), "start_date_raw": t.get("start_date", ""),
            "gob_confidence": np.nan})
        geoms.append(g)
    if not rows:
        return None, sts
    return gpd.GeoDataFrame(rows, geometry=geoms, crs=4326), sts


def attach_osm_attributes(gob, osm):
    pts = gpd.GeoDataFrame(geometry=gob.geometry.representative_point(), crs=4326)
    cols = [c for c in ATTR_COLS if c not in ("source", "gob_confidence")]
    j = gpd.sjoin(pts, osm[cols + ["geometry"]], how="left", predicate="within")
    j = j[~j.index.duplicated(keep="first")].reindex(gob.index)
    for c in cols:
        gob[c] = j[c].fillna("").astype(str).values
    matched = (gob["osm_id"] != "").mean() * 100
    gob.loc[gob["osm_id"] != "", "source"] = "Google Open Buildings v3 + OSM tags"
    log(f"  → OSM attributes matched to {matched:.1f}% of Google footprints")
    return gob


def generate_demo_buildings(n_total=3000):
    rng = np.random.default_rng(RNG_SEED)
    rows, geoms = [], []

    def rect(lat, lon, w_m, h_m):
        dlat = h_m / 111320 / 2
        dlon = w_m / (111320 * np.cos(np.radians(lat))) / 2
        return box(lon - dlon, lat - dlat, lon + dlon, lat + dlat)

    tag_for = {"critical": "government", "commercial": "commercial", "industrial": "warehouse"}
    for lm in REAL_KARACHI_LANDMARKS:
        side = 45 if lm["floors"] > 10 else 30
        geoms.append(rect(lm["lat"], lm["lon"], side, side))
        rows.append({"name": lm["name"], "addr_street": lm["street"], "levels_raw": str(lm["floors"]),
                     "b_tag": tag_for[lm["type"]]})
    per = (n_total - len(REAL_KARACHI_LANDMARKS)) // len(DEMO_NEIGHBOURHOODS)
    for name, lat0, lon0, spread, kind in DEMO_NEIGHBOURHOODS:
        for _ in range(per):
            lat = float(np.clip(lat0 + rng.normal(0, spread / 2), SOUTH, NORTH))
            lon = float(np.clip(lon0 + rng.normal(0, spread / 2), WEST, EAST))
            if kind == "industrial":
                w, h = rng.uniform(25, 70, 2)
                lv = rng.choice([1, 2, 3], p=[.5, .35, .15])
                tag = rng.choice(["industrial", "warehouse"])
            elif kind == "commercial":
                w, h = rng.uniform(15, 40, 2)
                lv = rng.choice([2, 3, 4, 6, 8, 12, 18], p=[.15, .25, .2, .17, .12, .07, .04])
                tag = rng.choice(["commercial", "retail", "apartments"], p=[.5, .3, .2])
            else:
                w, h = rng.uniform(7, 22, 2)
                lv = rng.choice([1, 2, 3, 4, 6], p=[.2, .35, .3, .1, .05])
                tag = rng.choice(["yes", "house", "apartments", "residential"], p=[.5, .25, .15, .1])
            geoms.append(rect(lat, lon, w, h))
            rows.append({"name": "", "addr_street": name,
                         "levels_raw": str(lv) if rng.random() < 0.6 else "", "b_tag": str(tag)})
    g = gpd.GeoDataFrame(rows, geometry=geoms, crs=4326)
    g["source"] = "SYNTHETIC demo"
    return g


def step_2_buildings():
    banner("STEP 2: Building footprints")
    gob, gob_name = load_google_open_buildings()
    osm, sts = osm_buildings()
    if gob is not None and len(gob):
        b = attach_osm_attributes(gob, osm) if osm is not None else gob
        record("buildings", f"Google Open Buildings v3 ({gob_name})" + (" + OSM tags" if osm is not None else ""),
               "local", len(b))
    elif osm is not None and len(osm):
        b = osm
        record("buildings", "OpenStreetMap footprints (Overpass)", status_from(sts), len(b),
               note="OSM coverage in Karachi is incomplete — Google Open Buildings recommended")
    else:
        b = generate_demo_buildings()
        record("buildings", "SYNTHETIC demo footprints", "synthetic", len(b),
               note="No footprint data — results are illustrative only, not for the thesis")
    for c in ATTR_COLS:
        if c not in b.columns:
            b[c] = np.nan if c == "gob_confidence" else ""
        elif c != "gob_confidence":
            b[c] = b[c].fillna("").astype(str)
    b = b[b.geometry.notna() & ~b.geometry.is_empty]
    b = b.cx[WEST:EAST, SOUTH:NORTH]
    area = b.to_crs(UTM_EPSG).area.values
    b = b[area >= MIN_FOOTPRINT_M2].reset_index(drop=True)
    b["building_id"] = [f"KHI-{i + 1:07d}" for i in range(len(b))]
    log(f"  → {len(b):,} footprints retained (≥ {MIN_FOOTPRINT_M2:.0f} m²)")
    return b


# ------------------------------------------------------------------------------
# STEP 3 — indicators
# ------------------------------------------------------------------------------
def bin_score(x, edges, scores):
    x = np.asarray(x, dtype=float)
    out = np.full(x.shape, np.nan)
    ok = ~np.isnan(x)
    out[ok] = np.asarray(scores, float)[np.digitize(x[ok], edges, right=True)]
    return out


def nearest_dist_m(src_geoms, target_geoms):
    if target_geoms is None or len(target_geoms) == 0:
        return np.full(len(src_geoms), np.nan)
    tree = STRtree(target_geoms)
    idx, dist = tree.query_nearest(src_geoms, return_distance=True, all_matches=False)
    out = np.full(len(src_geoms), np.nan)
    out[idx[0]] = dist
    return out


def fire_response_minutes(dist_km, cfg=FIRE_RESPONSE):
    return cfg["turnout_min"] + dist_km * cfg["circuity"] / cfg["urban_speed_kmh"] * 60.0


def adjacency_counts(geoms, gap_m):
    tree = STRtree(geoms)
    left, right = tree.query(shapely.buffer(geoms, gap_m, quad_segs=2), predicate="intersects")
    keep = left != right
    return np.bincount(left[keep], minlength=len(geoms))


def built_density(xy, area, radius=100.0, cell=20.0):
    x0, y0 = xy.min(0) - 2 * radius
    ix = ((xy[:, 0] - x0) // cell).astype(int)
    iy = ((xy[:, 1] - y0) // cell).astype(int)
    pad = int(2 * radius / cell) + 2
    grid = np.zeros((iy.max() + pad, ix.max() + pad))
    np.add.at(grid, (iy, ix), area)
    r = int(np.ceil(radius / cell))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    kern = (((xx * cell) ** 2 + (yy * cell) ** 2) <= radius ** 2).astype(float)
    conv = fftconvolve(grid, kern, mode="same")
    return np.clip(conv[iy, ix] / (kern.sum() * cell * cell), 0, 1)


# --- DEM ---
def fill_nan_nearest(z):
    m = np.isnan(z)
    if not m.any():
        return z
    if m.all():
        return np.zeros_like(z)
    idx = distance_transform_edt(m, return_distances=False, return_indices=True)
    return z[tuple(idx)]


def dem_from_local():
    tifs = sorted(DEM_DIR.glob("*.tif"))
    if not tifs:
        return None
    try:
        import rasterio
        from rasterio.windows import from_bounds
    except ImportError:
        log("  ⚠ DEM .tif found but rasterio is not installed (pip install rasterio) — skipping.")
        return None
    for p in tifs:
        try:
            with rasterio.open(p) as src:
                if src.crs is None or src.crs.to_epsg() != 4326:
                    log(f"  ⚠ {p.name} is not EPSG:4326 — reproject it first.")
                    continue
                win = from_bounds(WEST, SOUTH, EAST, NORTH, src.transform)
                z = src.read(1, window=win, boundless=True, fill_value=np.nan).astype(float)
                if src.nodata is not None:
                    z[z == src.nodata] = np.nan
                t = src.window_transform(win)
                lons = t.c + t.a * (np.arange(z.shape[1]) + 0.5)
                lats = t.f + t.e * (np.arange(z.shape[0]) + 0.5)
                if lats[0] > lats[-1]:
                    lats, z = lats[::-1], z[::-1]
                return lats, lons, z, f"Local DEM ({p.name})", "local"
        except Exception as e:  # noqa: BLE001
            log(f"  ⚠ Could not read {p.name}: {e}")
    return None


def dem_from_open_meteo(ext):
    s, w, n, e = ext
    step = DEM_GRID_DEG
    lats = np.round(np.arange(s, n + step / 2, step), 5)
    lons = np.round(np.arange(w, e + step / 2, step), 5)
    cache = CACHE_DIR / f"dem_om_{s:.3f}_{w:.3f}_{n:.3f}_{e:.3f}_{step}.npz"
    src = "Copernicus GLO-90 DEM via Open-Meteo elevation API"
    if cache.exists():
        d = np.load(cache)
        return d["lats"], d["lons"], d["z"], src, "cached"
    if not network_available():
        return None
    la, lo = np.meshgrid(lats, lons, indexing="ij")
    fla, flo = la.ravel(), lo.ravel()
    z = np.full(fla.size, np.nan)
    nreq = int(np.ceil(fla.size / 100))
    log(f"  → Sampling DEM on a {len(lats)}×{len(lons)} grid ({nreq} requests) ...")
    for k, i in enumerate(range(0, fla.size, 100), 1):
        sl = slice(i, i + 100)
        for attempt in range(4):
            try:
                r = requests.get("https://api.open-meteo.com/v1/elevation", timeout=30,
                                 headers={"User-Agent": USER_AGENT},
                                 params={"latitude": ",".join(f"{v:.5f}" for v in fla[sl]),
                                         "longitude": ",".join(f"{v:.5f}" for v in flo[sl])})
                if r.status_code == 429:
                    time.sleep(20 * (attempt + 1))
                    continue
                r.raise_for_status()
                z[sl] = r.json()["elevation"]
                break
            except Exception:  # noqa: BLE001
                time.sleep(3 * (attempt + 1))
        if k % 50 == 0:
            log(f"    DEM: {k}/{nreq} requests")
        time.sleep(0.12)
    if np.isnan(z).mean() > 0.2:
        log("  ⚠ DEM download incomplete.")
        return None
    z = z.reshape(la.shape)
    np.savez_compressed(cache, lats=lats, lons=lons, z=z)
    return lats, lons, z, src, "live"


def dem_synthetic(ext):
    s, w, n, e = ext
    lats = np.arange(s, n + DEM_GRID_DEG, DEM_GRID_DEG)
    lons = np.arange(w, e + DEM_GRID_DEG, DEM_GRID_DEG)
    la, _ = np.meshgrid(lats, lons, indexing="ij")
    z = np.clip(12.0 + (la - 24.852) * 400.0, 5.0, 45.0)      # v32 north-south proxy
    return lats, lons, z, "SYNTHETIC elevation proxy (latitude gradient)", "synthetic"


def dem_derivatives(lats, lons, z):
    z = fill_nan_nearest(z.astype(float))
    dy = abs(lats[1] - lats[0]) * 111320.0
    dx = abs(lons[1] - lons[0]) * 111320.0 * np.cos(np.radians(lats.mean()))
    cell = min(dx, dy)
    k_tpi = max(3, int(round(TPI_WINDOW_M / cell)) | 1)
    local_mean = uniform_filter(z, size=k_tpi, mode="nearest")
    k_s = max(1, int(round(SLOPE_SMOOTH_M / cell)) | 1)
    zs = uniform_filter(z, size=k_s, mode="nearest") if k_s > 1 else z
    gy, gx = np.gradient(zs, dy, dx)
    return z, np.hypot(gx, gy), local_mean


def sample_dem(b):
    pad = 0.012
    ext = (max(SOUTH - pad, b.centroid_lat.min() - pad), max(WEST - pad, b.centroid_lon.min() - pad),
           min(NORTH + pad, b.centroid_lat.max() + pad), min(EAST + pad, b.centroid_lon.max() + pad))
    res = dem_from_local() or dem_from_open_meteo(ext) or dem_synthetic(ext)
    lats, lons, z, src, status = res
    record("elevation", src, status, note="" if status != "synthetic" else
           "Flood elevation criteria and Vs30 are NOT data-driven in this run")
    zf, slope, local_mean = dem_derivatives(lats, lons, z)
    pts = np.column_stack([b.centroid_lat.values, b.centroid_lon.values])

    def interp(a):
        return RegularGridInterpolator((lats, lons), a, bounds_error=False, fill_value=None)(pts)

    elev = interp(zf)
    return elev, elev - interp(local_mean), np.clip(interp(slope), 0, None)


def vs30_from_slope(slope):
    s = np.clip(np.asarray(slope, float), 1e-6, 1.0)
    return np.interp(np.log10(s), np.log10(WA_SLOPE), WA_VS30)


def scenario_pga(dist_km, vs30, cfg=EQ_SCENARIO):
    """Joyner & Boore (1981): log10 PGA = -1.02 + 0.249 M - log10 r - 0.00255 r,
    r = sqrt(d² + h²); simple Vs30 amplification (760/Vs30)^b, capped."""
    r = np.hypot(np.asarray(dist_km, float), cfg["h_km"])
    rock = 10.0 ** (-1.02 + 0.249 * cfg["Mw"] - np.log10(r) - 0.00255 * r)
    amp = np.clip((cfg["vs30_ref"] / np.asarray(vs30, float)) ** cfg["site_amp_exponent"], 1.0, cfg["amp_max"])
    return rock * amp, rock


def liquefaction_index(vs30, dist_water_km, elev_m):
    parts = np.vstack([bin_score(vs30, *THRESH["vs30_m_s"]),
                       bin_score(dist_water_km, *THRESH["liq_water_km"]),
                       bin_score(elev_m, *THRESH["liq_elev_m"])])
    return np.nanmean(parts, axis=0)


# --- building attributes ---
CRITICAL_TAGS = {"hospital", "school", "university", "college", "kindergarten", "government",
                 "fire_station", "police", "civic", "public", "train_station", "transportation"}
CRITICAL_AMENITY = {"hospital", "clinic", "school", "university", "college", "kindergarten",
                    "fire_station", "police", "townhall", "courthouse", "doctors"}
RELIGIOUS_TAGS = {"mosque", "church", "temple", "religious", "shrine", "cathedral", "chapel",
                  "synagogue", "gurdwara"}
RESIDENTIAL_TAGS = {"residential", "house", "apartments", "detached", "terrace", "dormitory",
                    "semidetached_house", "bungalow", "hut"}
COMMERCIAL_TAGS = {"commercial", "retail", "office", "hotel", "supermarket", "kiosk", "mall"}
INDUSTRIAL_TAGS = {"industrial", "warehouse", "factory", "manufacture", "hangar", "storage_tank"}
MINOR_TAGS = {"garage", "garages", "shed", "roof", "carport", "toilets", "container"}


def classify_type(b_tag, amenity, shop, office, area):
    bt, am = (b_tag or "").lower(), (amenity or "").lower()
    if bt in CRITICAL_TAGS or am in CRITICAL_AMENITY:
        return "critical", False
    if bt in RELIGIOUS_TAGS or am == "place_of_worship":
        return "religious", False
    if bt in INDUSTRIAL_TAGS:
        return "industrial", False
    if bt in COMMERCIAL_TAGS or shop or office:
        return "commercial", False
    if bt in RESIDENTIAL_TAGS:
        return "residential", False
    if bt in MINOR_TAGS:
        return "minor", False
    if area < 15:
        return "minor", True
    return ("residential" if area < 1500 else "unknown"), True   # Karachi stock is mostly residential


def parse_levels(v):
    s = str(v or "").strip().upper()
    if not s:
        return np.nan
    m = re.match(r"^G\s*\+\s*(\d+)", s)
    if m:
        return int(m.group(1)) + 1
    m = re.search(r"\d+(\.\d+)?", s)
    if m:
        val = float(m.group())
        return int(round(val)) if 0 < val < 150 else np.nan
    return np.nan


def parse_height_floors(v):
    m = re.search(r"\d+(\.\d+)?", str(v or ""))
    if not m:
        return np.nan
    h = float(m.group())
    return max(1, int(round(h / FLOOR_HEIGHT_M))) if 2 < h < 500 else np.nan


def impute_floors(use, area):
    if use == "industrial":
        return 1 if area < 2000 else 2
    if use == "minor":
        return 1
    if area < 60:
        return 1
    if area < 150:
        return 2
    if area < 400:
        return 3
    if area < 1000:
        return 5
    return 7


def parse_year(v):
    m = re.search(r"(18\d\d|19\d\d|20[0-2]\d)", str(v or ""))
    return float(m.group()) if m else np.nan


def make_label(name, street, use, district, bid):
    if name:
        return f"{name} · {bid}"
    return f"{use.title()} building, {street or district} · {bid}"


def step_3_indicators(b, L):
    banner("STEP 3: Spatial indicators")
    bp = b.to_crs(UTM_EPSG)
    geoms = bp.geometry.values
    cent = bp.geometry.centroid
    b["x_utm"], b["y_utm"] = cent.x.values, cent.y.values
    cll = cent.to_crs(4326)
    b["centroid_lat"], b["centroid_lon"] = cll.y.values, cll.x.values
    b["area_m2"] = bp.area.values
    xy = np.column_stack([b.x_utm.values, b.y_utm.values])

    # Districts (point-in-polygon, nearest polygon for points outside)
    log("  → District assignment")
    dist = L["districts"]
    pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy(b.centroid_lon, b.centroid_lat), crs=4326)
    j = gpd.sjoin(pts, dist[["district", "geometry"]], how="left", predicate="within")
    j = j[~j.index.duplicated()]["district"].reindex(pts.index)
    miss = j.isna()
    if miss.any():
        nn = gpd.sjoin_nearest(pts[miss].to_crs(UTM_EPSG), dist[["district", "geometry"]].to_crs(UTM_EPSG), how="left")
        nn = nn[~nn.index.duplicated()]["district"]
        j.loc[miss] = nn.reindex(pts[miss].index).values
    b["district"] = j.fillna("Unassigned").values

    # Fire
    log("  → Fire indicators")
    fs = L["fire_stations"].to_crs(UTM_EPSG)
    d, _ = cKDTree(np.column_stack([fs.geometry.x, fs.geometry.y])).query(xy)
    b["dist_fire_station_km"] = d / 1000.0
    b["fire_response_min"] = fire_response_minutes(b["dist_fire_station_km"].values)
    fu = L["fuel_stations"].to_crs(UTM_EPSG)
    d, _ = cKDTree(np.column_stack([fu.geometry.x, fu.geometry.y])).query(xy)
    b["dist_fuel_km"] = d / 1000.0
    b["n_adjacent_6m"] = adjacency_counts(geoms, FIRE_SEPARATION_M)
    b["built_density_100m"] = built_density(xy, b.area_m2.values, 100.0)
    roads = L["roads"]
    if roads is not None and len(roads):
        r = roads[~roads["highway"].isin(NON_ENGINE_ROADS)].to_crs(UTM_EPSG)
        b["dist_road_m"] = nearest_dist_m(geoms, r.geometry.values)
    else:
        b["dist_road_m"] = np.clip(10.0 + 150.0 * (1.0 - b["built_density_100m"]), 5, 200)

    # Flood & seismic distances
    log("  → Waterway & fault distances")
    ww = L["waterways"].to_crs(UTM_EPSG)
    b["dist_waterway_km"] = np.nan_to_num(nearest_dist_m(geoms, ww.geometry.values), nan=5000.0) / 1000.0
    fl = L["faults"].to_crs(UTM_EPSG)
    b["dist_fault_km"] = nearest_dist_m(geoms, fl.geometry.values) / 1000.0

    # Terrain
    log("  → Terrain (DEM, TPI, slope → Vs30)")
    elev, tpi, slope = sample_dem(b)
    b["elevation_m"], b["rel_elev_m"], b["slope_m_per_m"] = elev, tpi, slope
    b["vs30_m_s"] = vs30_from_slope(slope)
    pga, rock = scenario_pga(b["dist_fault_km"].values, b["vs30_m_s"].values)
    b["pga_g"], b["pga_rock_g"] = pga, rock
    b["liq_index"] = liquefaction_index(b.vs30_m_s.values, b.dist_waterway_km.values, b.elevation_m.values)

    # Building attributes
    log("  → Building attributes (use, floors, age, material)")
    types = [classify_type(*a) for a in zip(b.b_tag, b.amenity, b.shop, b.office, b.area_m2)]
    b["type_group"] = [t[0] for t in types]
    b["type_imputed"] = [t[1] for t in types]
    lv = np.array([parse_levels(v) for v in b.levels_raw])
    hv = np.array([parse_height_floors(v) for v in b.height_raw])
    lv = np.where(np.isnan(lv), hv, lv)
    imp = np.isnan(lv)
    lv[imp] = [impute_floors(u, a) for u, a in zip(b.type_group[imp], b.area_m2[imp])]
    b["floors"] = lv.astype(int)
    b["floors_imputed"] = imp
    b["start_year"] = [parse_year(v) for v in b.start_date_raw]
    mats = []
    for m, u, a, n in zip(b.material_raw, b.type_group, b.area_m2, b.n_adjacent_6m):
        m = (m or "").lower()
        if m in MATERIAL_SCORES:
            mats.append((*MATERIAL_SCORES[m], "OSM tag"))
        elif u in ("residential", "unknown") and a < 80 and n >= 4:
            mats.append((3, 4, "informal-settlement proxy"))
        else:
            mats.append((*TYPE_DEFAULT_MATERIAL[u], "type default"))
    b["mat_fire_score"] = [m[0] for m in mats]
    b["mat_eq_score"] = [m[1] for m in mats]
    b["material_basis"] = [m[2] for m in mats]

    # Landmarks keep their surveyed coordinates for display
    for lm in REAL_KARACHI_LANDMARKS:
        mask = b["name"] == lm["name"]
        if mask.any():
            b.loc[mask, ["centroid_lat", "centroid_lon"]] = lm["lat"], lm["lon"]
    b["display_label"] = [make_label(n, s, u, d, i) for n, s, u, d, i in
                          zip(b.name, b.addr_street, b.type_group, b.district, b.building_id)]
    return b


# ------------------------------------------------------------------------------
# STEP 4 — AHP multi-hazard risk index
# ------------------------------------------------------------------------------
RI_TABLE = {1: 0.0, 2: 0.0, 3: 0.58, 4: 0.90, 5: 1.12, 6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45}


def ahp_weights(m):
    a = np.asarray(m, float)
    vals, vecs = np.linalg.eig(a)
    i = int(np.argmax(vals.real))
    w = np.abs(vecs[:, i].real)
    w /= w.sum()
    n = a.shape[0]
    ri = RI_TABLE.get(n, 1.45)
    cr = 0.0 if n <= 2 or ri == 0 else ((vals.real[i] - n) / (n - 1)) / ri
    return w, float(max(cr, 0.0))


def nan_weighted(s, w):
    m = (~np.isnan(s)).astype(float)
    num = np.where(m > 0, s, 0.0) @ w
    den = m @ w
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


def risk_core(S, V, E, wc, wh):
    H = {h: nan_weighted(S[h], wc[h]) for h in HAZARDS}
    R = np.column_stack([np.cbrt(H[h] * V[h] * E) for h in HAZARDS])
    m = (~np.isnan(R)).astype(float)
    den = m @ wh
    with np.errstate(invalid="ignore", divide="ignore"):
        mri = np.where(den > 0, (np.where(m > 0, R, 0.0) @ wh) / den, np.nan)
    return H, R, mri


def categorize(x):
    x = np.asarray(x, float)
    out = np.array(CAT_LABELS, dtype=object)[np.digitize(np.nan_to_num(x, nan=0), CAT_EDGES)]
    out[np.isnan(x)] = "Unknown"
    return out


def fetch_live_weather(lat=24.8607, lon=67.0011):
    base = {"current_precipitation_mm": 0.0, "max_expected_precipitation_mm": 0.0,
            "flood_risk_level": "Normal / dry baseline", "risk_multiplier": 1.0,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "status": "offline"}
    if not network_available():
        return base
    try:
        r = requests.get("https://api.open-meteo.com/v1/forecast", timeout=10, params={
            "latitude": lat, "longitude": lon, "current": "precipitation,rain,weather_code",
            "hourly": "precipitation", "forecast_days": 1, "timezone": "Asia/Karachi"})
        r.raise_for_status()
        data = r.json()
        cur = float(data.get("current", {}).get("precipitation", 0.0) or 0.0)
        mx = float(max(data.get("hourly", {}).get("precipitation", [0.0]) or [0.0]))
        if mx > 30 or cur > 20:
            lvl, mult = "Severe monsoon cloudburst", 3.0
        elif mx > 10 or cur > 5:
            lvl, mult = "Moderate urban inundation alert", 2.0
        elif mx > 1:
            lvl, mult = "Minor monsoon advisory", 1.3
        else:
            lvl, mult = "Normal / dry baseline", 1.0
        return {**base, "current_precipitation_mm": cur, "max_expected_precipitation_mm": mx,
                "flood_risk_level": lvl, "risk_multiplier": mult, "status": "live"}
    except Exception:  # noqa: BLE001
        return {**base, "status": "failed"}


def dynamic_hazard_matrix(base, mult):
    m = base.copy()
    m[1, 0] = min(base[1, 0] * mult, 9.0)
    m[0, 1] = 1.0 / m[1, 0]
    m[1, 2] = min(base[1, 2] * mult, 9.0)
    m[2, 1] = 1.0 / m[1, 2]
    return m


def build_inputs(b):
    S = {h: b[CRITERIA[h]].values.astype(float) for h in HAZARDS}
    V = {"fire": b["V_fire"].values, "flood": b["V_flood"].values, "eq": b["V_eq"].values}
    return S, V, b["Exposure_E"].values


def step_4_risk(b):
    banner("STEP 4: AHP multi-hazard risk index")
    T = THRESH
    b["S_fire_response"] = bin_score(b.fire_response_min, *T["fire_time_min"])
    b["S_fire_fuel"] = bin_score(b.dist_fuel_km, *T["fuel_km"])
    b["S_fire_density"] = bin_score(b.n_adjacent_6m, *T["fire_neighbors"])
    b["S_fire_access"] = bin_score(b.dist_road_m, *T["road_access_m"])
    b["S_flood_elev"] = bin_score(b.elevation_m, *T["elevation_m"])
    b["S_flood_relelev"] = bin_score(b.rel_elev_m, *T["rel_elev_m"])
    b["S_flood_water"] = bin_score(b.dist_waterway_km, *T["waterway_km"])
    b["S_flood_imperv"] = bin_score(b.built_density_100m, *T["built_density"])
    b["S_eq_pga"] = bin_score(b.pga_g, *T["pga_g"])
    b["S_eq_liq"] = b["liq_index"].values
    b["S_eq_fault"] = bin_score(b.dist_fault_km, *T["fault_km"])

    fl = b["floors"].values.astype(float)
    b["score_floors_fire"] = bin_score(fl, *T["floors_fire"])
    b["score_floors_eq"] = bin_score(fl, *T["floors_eq"])
    b["score_floors_flood"] = bin_score(fl, *T["floors_flood"])
    b["score_age"] = bin_score(b.start_year, *T["start_year"])          # NaN when unknown
    b["V_fire"] = np.nanmean(np.vstack([b.score_floors_fire, b.mat_fire_score, b.score_age]), axis=0)
    b["V_eq"] = np.nanmean(np.vstack([b.score_floors_eq, b.mat_eq_score, b.score_age]), axis=0)
    b["V_flood"] = b["score_floors_flood"].values

    occ = b["type_group"].map(OCCUPANCY).fillna(OCCUPANCY["unknown"]).values
    b["exposure_raw"] = b.area_m2.values * fl * occ
    ranks = rankdata(b["exposure_raw"].values, method="average")
    b["Exposure_E"] = 1.0 + 4.0 * (ranks - 1.0) / max(len(b) - 1, 1)

    ahp = {}
    for k, m in AHP_MATRICES.items():
        w, cr = ahp_weights(m)
        ahp[k] = {"weights": w, "CR": cr}
        flag = "✓" if cr < 0.10 else "✗ inconsistent (CR ≥ 0.10)"
        log(f"  AHP {k:<7} w={np.round(w, 3)}  CR={cr:.3f} {flag}")
    wc = {h: ahp[h]["weights"] for h in HAZARDS}
    wh = ahp["hazard"]["weights"]
    S, V, E = build_inputs(b)
    H, R, mri = risk_core(S, V, E, wc, wh)
    for j, h in enumerate(HAZARDS):
        b[f"H_{h}"], b[f"Risk_{h}"] = H[h], R[:, j]
        with np.errstate(invalid="ignore", divide="ignore"):
            b[f"Contrib_{h}"] = wh[j] * R[:, j] / (np.nan_to_num(R) @ wh)
    b["MRI_Score"] = mri
    b["MRI_percentile"] = rankdata(mri) / len(mri) * 100.0
    b["Risk_Category"] = categorize(mri)
    b["Dominant_Hazard"] = np.array([HAZARD_NAMES[h] for h in HAZARDS])[np.nanargmax(np.nan_to_num(R, nan=-1), axis=1)]

    weather = fetch_live_weather()
    record("weather", "Open-Meteo forecast (Karachi)", weather["status"],
           note=f"{weather['flood_risk_level']} — multiplier {weather['risk_multiplier']}")
    wh_live = ahp_weights(dynamic_hazard_matrix(AHP_MATRICES["hazard"], weather["risk_multiplier"]))[0]
    _, _, mri_live = risk_core(S, V, E, wc, wh_live)
    b["MRI_live"] = mri_live
    b["Risk_Category_live"] = categorize(mri_live)

    counts = pd.Series(b["Risk_Category"]).value_counts().reindex(CAT_LABELS, fill_value=0)
    log("  Category distribution: " + ", ".join(f"{k}: {v:,}" for k, v in counts.items()))
    return b, ahp, wh_live, weather


# ------------------------------------------------------------------------------
# STEP 5 — robustness, explainability & validation
# ------------------------------------------------------------------------------
def perturb_matrix(m, rng, sigma):
    p = np.array(m, float)
    n = len(p)
    for i in range(n):
        for j in range(i + 1, n):
            p[i, j] = np.clip(m[i, j] * np.exp(rng.normal(0.0, sigma)), 1 / 9, 9)
            p[j, i] = 1.0 / p[i, j]
    return p


def monte_carlo_ahp(b, ahp, n_runs=300, sigma=0.25):
    S, V, E = build_inputs(b)
    base = b["MRI_Score"].values
    base_cat = np.digitize(np.nan_to_num(base), CAT_EDGES)
    n = len(base)
    rng = np.random.default_rng(RNG_SEED)
    sample = rng.choice(n, size=min(n, 50000), replace=False)
    base_rank = rankdata(base[sample])
    s1, s2, hi, same = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    rhos = []
    for _ in range(n_runs):
        wc = {h: ahp_weights(perturb_matrix(AHP_MATRICES[h], rng, sigma))[0] for h in HAZARDS}
        wh = ahp_weights(perturb_matrix(AHP_MATRICES["hazard"], rng, sigma))[0]
        _, _, m = risk_core(S, V, E, wc, wh)
        m = np.nan_to_num(m, nan=np.nanmean(m))
        s1 += m
        s2 += m * m
        hi += m >= CAT_EDGES[2]
        same += np.digitize(m, CAT_EDGES) == base_cat
        rhos.append(float(np.corrcoef(base_rank, rankdata(m[sample]))[0, 1]))
    mean = s1 / n_runs
    b["MRI_mc_mean"] = mean
    b["MRI_mc_std"] = np.sqrt(np.clip(s2 / n_runs - mean ** 2, 0, None))
    b["P_high_or_above"] = hi / n_runs
    b["category_stability"] = same / n_runs
    rh = np.array(rhos)
    summary = {"runs": n_runs, "sigma_log_judgement": sigma, "spearman_mean": float(rh.mean()),
               "spearman_p05": float(np.percentile(rh, 5)), "spearman_min": float(rh.min()),
               "pct_buildings_category_stable_90": float((b["category_stability"] >= 0.9).mean() * 100),
               "mean_mri_std": float(b["MRI_mc_std"].mean()), "spearman_runs": [round(x, 4) for x in rhos]}
    log(f"  Monte-Carlo AHP ({n_runs} runs, σ={sigma}): Spearman ρ mean {rh.mean():.3f}, "
        f"5th pct {np.percentile(rh, 5):.3f}; {summary['pct_buildings_category_stable_90']:.1f}% of buildings "
        f"keep their category in ≥90% of runs")
    return summary


def one_at_a_time(b, ahp, delta=0.2):
    S, V, E = build_inputs(b)
    base = b["MRI_Score"].values
    base_cat = np.digitize(np.nan_to_num(base), CAT_EDGES)
    wc0 = {h: ahp[h]["weights"].copy() for h in HAZARDS}
    wh0 = ahp["hazard"]["weights"].copy()
    rows = []

    def run(wc, wh, factor, group, f):
        _, _, m = risk_core(S, V, E, wc, wh)
        rows.append({"factor": factor, "group": group, "change": f"{(f - 1) * 100:+.0f}%",
                     "mean_abs_dMRI": float(np.nanmean(np.abs(m - base))),
                     "pct_category_changed": float((np.digitize(np.nan_to_num(m), CAT_EDGES) != base_cat).mean() * 100)})

    for h in HAZARDS:
        for j, c in enumerate(CRITERIA[h]):
            for f in (1 - delta, 1 + delta):
                wc = {k: v.copy() for k, v in wc0.items()}
                wc[h][j] *= f
                wc[h] /= wc[h].sum()
                run(wc, wh0, CRITERION_META[c]["label"], HAZARD_NAMES[h], f)
    for j, h in enumerate(HAZARDS):
        for f in (1 - delta, 1 + delta):
            wh = wh0.copy()
            wh[j] *= f
            wh /= wh.sum()
            run(wc0, wh, f"{HAZARD_NAMES[h]} hazard weight", "Hazard", f)
    return rows


SURROGATE_FEATURES = {
    "area_m2": "Footprint area", "floors": "Floors", "elevation_m": "Elevation",
    "rel_elev_m": "Relative elevation", "built_density_100m": "Built density",
    "fire_response_min": "Fire response time", "dist_fuel_km": "Distance to fuel",
    "n_adjacent_6m": "Adjacent buildings", "dist_road_m": "Distance to road",
    "dist_waterway_km": "Distance to waterway", "dist_fault_km": "Distance to fault",
    "vs30_m_s": "Vs30", "type_code": "Occupancy type",
}


def surrogate_explainer(b):
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.inspection import permutation_importance
    from sklearn.model_selection import GroupKFold

    df = b.copy()
    df["type_code"] = df["type_group"].map({k: i for i, k in enumerate(OCCUPANCY)}).fillna(0)
    feats = list(SURROGATE_FEATURES)
    rng = np.random.default_rng(RNG_SEED)
    idx = rng.choice(len(df), size=min(len(df), 40000), replace=False)
    X = df.iloc[idx][feats].fillna(0).values
    y = df.iloc[idx]["MRI_Score"].fillna(df["MRI_Score"].mean()).values
    groups = ((df.iloc[idx]["x_utm"] // 1000).astype(int) * 100000 + (df.iloc[idx]["y_utm"] // 1000).astype(int)).values
    n_groups = len(np.unique(groups))
    out = {"note": "Random-forest surrogate of the AHP index (explainability only — not an independent "
                   "prediction model). CV uses 1 km spatial blocks to limit spatial leakage.",
           "n_train": int(len(idx)), "n_spatial_blocks": int(n_groups)}
    model = RandomForestRegressor(n_estimators=150, max_depth=14, min_samples_leaf=5,
                                  n_jobs=-1, random_state=RNG_SEED)
    if n_groups >= 3:
        scores, imps = [], []
        for k, (tr, te) in enumerate(GroupKFold(n_splits=min(5, n_groups)).split(X, y, groups)):
            model.fit(X[tr], y[tr])
            scores.append(model.score(X[te], y[te]))
            if k == 0:
                pi = permutation_importance(model, X[te], y[te], n_repeats=5, random_state=RNG_SEED, n_jobs=-1)
                imps = pi.importances_mean
        out["cv_r2_mean"], out["cv_r2_std"] = float(np.mean(scores)), float(np.std(scores))
        out["importance"] = sorted(({"feature": SURROGATE_FEATURES[f], "importance": float(v)}
                                    for f, v in zip(feats, imps)), key=lambda d: -d["importance"])
        log(f"  Surrogate RF spatial-block CV R² = {out['cv_r2_mean']:.3f} ± {out['cv_r2_std']:.3f}")
    model.fit(X, y)
    joblib.dump({"model": model, "features": feats}, OUTPUT_DIR / "rf_surrogate_mri.joblib")
    return out


INCIDENT_WORKBOOK_NAMES = ("karachi_incidents.xlsx", "karachi_hazard_events_catalogue.xlsx")
INCIDENT_SHEETS = {"fire": ("Fire", "Fire events"), "flood": ("Flood", "Flood events"),
                   "eq": ("Earthquake", "Earthquake events")}


def load_incidents():
    """Incidents per hazard: the combined Excel workbook if present, else validation/<hazard>_incidents.csv."""
    wb = next((d / n for n in INCIDENT_WORKBOOK_NAMES for d in (VALIDATION_DIR, BASE_DIR, Path("/content"))
               if (d / n).exists()), None)
    out = {}
    if wb is not None:
        sheets = pd.read_excel(wb, sheet_name=None)
        for h, names in INCIDENT_SHEETS.items():
            df = next((sheets[s] for s in names if s in sheets), None)
            if df is None or df.empty:
                continue
            if "use_for_validation" in df.columns:
                df = df[df["use_for_validation"].astype(str).str.strip().str.lower().str.startswith("yes")]
            df = df.dropna(subset=["lat", "lon"])
            if "date" in df.columns:
                df = df.assign(name=df["name"].astype(str) + " · " + df["location"].astype(str) + " (" + df["date"].astype(str) + ")"
                               if "location" in df.columns else df["name"])
            df = df.drop_duplicates(subset=["lat", "lon"])          # one point per location (e.g. repeat floods)
            if len(df):
                out[h] = df
        log(f"  → Incidents read from workbook {wb.name}: " + ", ".join(f"{h} {len(d)}" for h, d in out.items()))
        return out, wb.name
    seed = VALIDATION_DIR / "fire_incidents.csv"
    if not seed.exists():
        pd.DataFrame([{"name": "Gul Plaza Fire", "lat": 24.8651, "lon": 67.0241, "buffer_m": VERIFIED_BUFFER_M},
                      {"name": "Bolton Market Fire", "lat": 24.8532, "lon": 67.0060, "buffer_m": VERIFIED_BUFFER_M}]
                     ).to_csv(seed, index=False)
    for h in HAZARDS:
        p = VALIDATION_DIR / f"{h}_incidents.csv"
        if p.exists():
            out[h] = pd.read_csv(p)
    return out, "validation/*.csv"


def validate_incidents(b):
    from sklearn.metrics import roc_auc_score
    results = {}
    tree = cKDTree(np.column_stack([b.x_utm, b.y_utm]))
    incidents, src = load_incidents()
    for h in HAZARDS:
        if h not in incidents:
            continue
        inc = incidents[h].reset_index(drop=True)
        if "name" not in inc.columns:
            inc["name"] = inc.get("Incident", pd.Series([f"Incident {i + 1}" for i in range(len(inc))]))
        if "buffer_m" not in inc.columns:
            inc["buffer_m"] = VERIFIED_BUFFER_M
        inc["buffer_m"] = pd.to_numeric(inc["buffer_m"], errors="coerce").fillna(VERIFIED_BUFFER_M)
        ip =gpd.GeoSeries(gpd.points_from_xy(inc.lon, inc.lat), crs=4326).to_crs(UTM_EPSG)
        risk = b[f"Risk_{h}"].values
        pct = rankdata(risk) / len(risk) * 100
        pos = np.zeros(len(b), bool)
        rows = []
        for (_, r), pt in zip(inc.iterrows(), ip):
            hits = tree.query_ball_point([pt.x, pt.y], r=float(r.buffer_m))
            pos[hits] = True
            rows.append({"name": str(r["name"]), "lat": float(r.lat), "lon": float(r.lon),
                         "n_buildings": len(hits),
                         "median_percentile": float(np.median(pct[hits])) if hits else None})
        valid = [r for r in rows if r["median_percentile"] is not None]
        res = {"n_incidents": len(rows), "incidents": rows, "source": src,
               "mean_percentile": float(np.mean([r["median_percentile"] for r in valid])) if valid else None,
               "hit_rate_top30": float(np.mean([r["median_percentile"] >= 70 for r in valid])) if valid else None}
        if 0 < pos.sum() < len(pos):
            res["auc"] = float(roc_auc_score(pos, risk))
        results[h] = res
        log(f"  Validation [{h}]: {len(rows)} incidents, AUC={res.get('auc', float('nan')):.3f}, "
            f"mean percentile={res['mean_percentile'] if res['mean_percentile'] is not None else float('nan'):.1f}")
    if results and all(r["n_incidents"] < 10 for r in results.values()):
        log("  ⚠ Fewer than 10 incidents per hazard — validation is indicative only. Add rows to karachi_incidents.xlsx.")
    return results


def step_5_robustness(b, ahp, mc_runs):
    banner("STEP 5: Robustness, explainability & validation")
    sens = monte_carlo_ahp(b, ahp, n_runs=mc_runs)
    oat = one_at_a_time(b, ahp)
    sur = surrogate_explainer(b)
    val = validate_incidents(b)
    return sens, oat, sur, val


# ------------------------------------------------------------------------------
# Outputs
# ------------------------------------------------------------------------------
def district_summary(b):
    g = b.groupby("district")
    out = pd.DataFrame({
        "buildings": g.size(),
        "mean_MRI": g["MRI_Score"].mean(),
        "pct_high_or_above": g["Risk_Category"].apply(lambda c: c.isin(["High", "Very High"]).mean() * 100),
        "mean_fire_risk": g["Risk_fire"].mean(), "mean_flood_risk": g["Risk_flood"].mean(),
        "mean_eq_risk": g["Risk_eq"].mean(),
        "floor_area_m2": g.apply(lambda d: float((d.area_m2 * d.floors).sum())),
        "dominant_hazard": g["Dominant_Hazard"].agg(lambda s: s.mode().iat[0]),
    }).round(3)
    return out.sort_values("mean_MRI", ascending=False)


def save_outputs(b, L, ahp, wh_live, weather, sens, oat, sur, val):
    banner("Saving outputs")
    for c in b.columns:
        if c != "geometry" and b[c].dtype == object:
            b[c] = b[c].astype(str)
    b.to_parquet(OUTPUT_DIR / "karachi_buildings_multirisk.parquet")
    try:
        b.to_file(OUTPUT_DIR / "karachi_buildings_multirisk.gpkg", driver="GPKG")
    except Exception as e:  # noqa: BLE001
        log(f"  ⚠ GeoPackage export skipped: {e}")
    for k in ("fire_stations", "fuel_stations", "waterways", "faults", "districts"):
        L[k].to_file(OUTPUT_DIR / f"{k}.geojson", driver="GeoJSON")
    ds = district_summary(b)
    ds.to_csv(OUTPUT_DIR / "district_summary.csv")
    with pd.ExcelWriter(OUTPUT_DIR / "karachi_risk_summary.xlsx") as xw:
        ds.to_excel(xw, sheet_name="District summary")
        b.nlargest(200, "MRI_Score")[["building_id", "display_label", "district", "type_group", "floors",
                                      "MRI_Score", "Risk_Category", "Dominant_Hazard", "Risk_fire",
                                      "Risk_flood", "Risk_eq", "MRI_mc_std", "P_high_or_above"]
                                     ].to_excel(xw, sheet_name="Top 200 buildings", index=False)
        pd.DataFrame([{"group": k, "criterion": (CRITERION_META[c]["label"] if k in CRITERIA else HAZARD_NAMES[c]),
                       "weight": float(w), "CR": v["CR"]}
                      for k, v in ahp.items() for c, w in zip(CRITERIA.get(k, HAZARDS), v["weights"])]
                     ).to_excel(xw, sheet_name="AHP weights", index=False)
        pd.DataFrame(oat).to_excel(xw, sheet_name="OAT sensitivity", index=False)
        pd.DataFrame([{"layer": k, **v} for k, v in PROVENANCE.items()]).to_excel(xw, sheet_name="Data provenance", index=False)

    meta = {
        "version": "33.0", "run_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
        "bbox": [SOUTH, WEST, NORTH, EAST], "crs_metric": UTM_EPSG, "n_buildings": int(len(b)),
        "provenance": PROVENANCE, "hazards": HAZARDS, "hazard_names": HAZARD_NAMES,
        "criteria": CRITERIA, "criterion_meta": CRITERION_META,
        "thresholds": {k: [list(map(float, e)), list(map(float, s))] for k, (e, s) in THRESH.items()},
        "ahp": {k: {"matrix": np.asarray(AHP_MATRICES[k]).round(4).tolist(),
                    "weights": [float(x) for x in v["weights"]], "CR": round(v["CR"], 4)} for k, v in ahp.items()},
        "hazard_weights_live": [float(x) for x in wh_live],
        "occupancy": OCCUPANCY, "fire_response": FIRE_RESPONSE, "eq_scenario": EQ_SCENARIO,
        "category_edges": CAT_EDGES, "category_labels": CAT_LABELS,
        "exposure_raw_quantiles": np.quantile(b["exposure_raw"].values, np.linspace(0, 1, 1001)).tolist(),
        "weather_status": weather, "sensitivity": sens, "oat": oat, "surrogate": sur, "validation": val,
        "data_quality": {
            "floors_imputed_pct": float(b["floors_imputed"].mean() * 100),
            "type_imputed_pct": float(b["type_imputed"].mean() * 100),
            "material_from_tag_pct": float((b["material_basis"] == "OSM tag").mean() * 100),
            "age_known_pct": float(b["start_year"].notna().mean() * 100),
        },
    }
    with open(OUTPUT_DIR / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    log(f"  → {OUTPUT_DIR}/karachi_buildings_multirisk.parquet (+ .gpkg for QGIS)")
    log(f"  → {OUTPUT_DIR}/karachi_risk_summary.xlsx, district_summary.csv, model_metadata.json")


# ------------------------------------------------------------------------------
# STEP 6 — dashboard
# ------------------------------------------------------------------------------
THEME_TOML = """[theme]
base = "light"
primaryColor = "#0B5394"
backgroundColor = "#F5F7FB"
secondaryBackgroundColor = "#FFFFFF"
textColor = "#0F172A"
font = "sans serif"

[server]
headless = true
"""


def step_6_launch_dashboard(tunnel=False):
    banner("STEP 6: Launching Streamlit dashboard")
    if not APP_PATH.exists():
        log(f"  ⚠ {APP_PATH.name} not found next to this script — copy it there, then run: streamlit run app.py")
        return
    cfg = BASE_DIR / ".streamlit" / "config.toml"
    cfg.parent.mkdir(exist_ok=True)
    if not cfg.exists():
        cfg.write_text(THEME_TOML, encoding="utf-8")
    subprocess.Popen([sys.executable, "-m", "streamlit", "run", str(APP_PATH), "--server.port", "8501",
                      "--server.headless", "true"], cwd=BASE_DIR,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(6)
    log("  Local dashboard: http://localhost:8501")
    if not tunnel:
        return
    if not sys.platform.startswith("linux"):
        log("  (public tunnel is only set up for Linux/Colab; use the local URL above)")
        return
    cf = BASE_DIR / "cloudflared"
    if not cf.exists():
        url = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
        with requests.get(url, stream=True, timeout=120) as r:
            r.raise_for_status()
            with open(cf, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
        cf.chmod(0o755)
    logf = BASE_DIR / "cloudflared.log"
    subprocess.Popen([str(cf), "tunnel", "--url", "http://localhost:8501"],
                     stdout=open(logf, "w"), stderr=subprocess.STDOUT)
    for _ in range(40):
        time.sleep(1)
        m = re.search(r"https://[-a-z0-9]+\.trycloudflare\.com", logf.read_text(errors="ignore") if logf.exists() else "")
        if m:
            log("\n" + "=" * 60 + f"\nPUBLIC DASHBOARD URL: {m.group()}\n" + "=" * 60)
            return
    log("  ⚠ Tunnel URL not found — see cloudflared.log")


# ------------------------------------------------------------------------------
def main(argv=None):
    global OFFLINE
    ap = argparse.ArgumentParser(description="Karachi multi-hazard building risk pipeline")
    ap.add_argument("--offline", action="store_true", help="never call web APIs")
    ap.add_argument("--mc-runs", type=int, default=300, help="Monte-Carlo AHP runs")
    ap.add_argument("--no-dashboard", action="store_true")
    ap.add_argument("--tunnel", action="store_true", help="public Cloudflare link (Linux/Colab only)")
    args, _ = ap.parse_known_args(argv)
    OFFLINE = OFFLINE or args.offline
    t0 = time.time()
    layers = step_1_layers()
    b = step_2_buildings()
    b = step_3_indicators(b, layers)
    b, ahp, wh_live, weather = step_4_risk(b)
    sens, oat, sur, val = step_5_robustness(b, ahp, args.mc_runs)
    save_outputs(b, layers, ahp, wh_live, weather, sens, oat, sur, val)
    bad = {k: v["status"] for k, v in PROVENANCE.items() if v["status"] in ("fallback", "synthetic", "partial", "failed")}
    if bad:
        log("\n⚠ Layers NOT from real data in this run: " + ", ".join(f"{k} ({v})" for k, v in bad.items()))
    log(f"\nPipeline finished in {time.time() - t0:.0f} s for {len(b):,} buildings.")
    if not args.no_dashboard:
        step_6_launch_dashboard(tunnel=args.tunnel or "google.colab" in sys.modules)


if __name__ == "__main__":
    main()
