# ==============================================================================
# KARACHI MULTI-HAZARD BUILDING RISK PORTAL — Streamlit dashboard (v33)
# Run after karachi_risk_pipeline.py:   streamlit run app.py
# ==============================================================================
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import pydeck as pdk
import streamlit as st

OUT = Path(__file__).resolve().parent / "output_karachi"
DATA = OUT / "karachi_buildings_multirisk.parquet"

st.set_page_config(page_title="Karachi Multi-Hazard Building Risk Portal", page_icon="🏙️",
                   layout="wide", initial_sidebar_state="expanded")

ST_VER = tuple(int(x) for x in st.__version__.split(".")[:2])
CAT_ORDER = ["Very Low", "Low", "Moderate", "High", "Very High"]
CAT_COLORS = {"Very Low": "#1A9850", "Low": "#91CF60", "Moderate": "#FEE08B",
              "High": "#FC8D59", "Very High": "#D73027", "Unknown": "#9CA3AF"}
CAT_TEXT = {"Moderate": "#3F3A12", "Low": "#14361A"}
HAZ_COLORS = {"Fire": "#E4572E", "Flood": "#2E86AB", "Earthquake": "#B07D2B"}
HZ = {"fire": "Fire", "flood": "Flood", "eq": "Earthquake"}
RAMP = np.array([[26, 152, 80], [145, 207, 96], [254, 224, 139], [252, 141, 89], [215, 48, 39]], float)
CARTO_LIGHT = "https://basemaps.cartocdn.com/gl/positron-gl-style/style.json"
PLOT_FONT = dict(family="Inter, system-ui, sans-serif", size=12, color="#0F172A")

# ------------------------------------------------------------------------------
# Styling
# ------------------------------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stMarkdown, button, input, textarea { font-family: 'Inter', system-ui, sans-serif; }
.block-container { padding-top: 3.2rem; padding-bottom: 2.5rem; max-width: 1560px; }
[data-testid="stSidebar"] { background: #0B1F3A; }
[data-testid="stSidebar"] * { color: #E2E8F0; }
[data-testid="stSidebar"] [data-baseweb="select"] *, [data-testid="stSidebar"] input { color: #0F172A !important; }
[data-testid="stSidebar"] [data-baseweb="tag"] { background: #1C7ED6 !important; }
[data-testid="stSidebar"] [data-baseweb="tag"] * { color: #fff !important; }
[data-testid="stSidebar"] hr { border-color: rgba(255,255,255,.12); }
.side-brand { font-size: 1.15rem; font-weight: 800; letter-spacing: .02em; margin: 4px 0 2px; }
.side-brand span { display:block; font-size:.74rem; font-weight:500; opacity:.7; letter-spacing:.04em; }
.side-h { font-size:.7rem; font-weight:700; letter-spacing:.14em; text-transform:uppercase; opacity:.6; margin:14px 0 4px; }
.hero { background: linear-gradient(118deg,#0B1F3A 0%,#0B5394 58%,#1C7ED6 100%); color:#fff; border-radius:18px;
        padding:22px 28px; display:flex; justify-content:space-between; align-items:flex-end; gap:16px; flex-wrap:wrap;
        box-shadow:0 12px 32px rgba(11,31,58,.18); margin-bottom:14px; }
.hero-kicker { font-size:.72rem; letter-spacing:.16em; text-transform:uppercase; opacity:.78; font-weight:600; }
.hero-title { font-size:1.95rem; font-weight:800; line-height:1.12; margin-top:4px; }
.hero-sub { font-size:.95rem; opacity:.86; margin-top:5px; }
.badge { display:inline-block; background:rgba(255,255,255,.14); border:1px solid rgba(255,255,255,.26);
         padding:4px 11px; border-radius:999px; font-size:.75rem; margin:3px 0 3px 6px; white-space:nowrap; }
.kpi { background:#fff; border:1px solid #E5EAF2; border-radius:14px; padding:14px 16px 12px;
       box-shadow:0 1px 2px rgba(15,23,42,.04); height:100%; }
.kpi .t { font-size:.7rem; color:#64748B; text-transform:uppercase; letter-spacing:.08em; font-weight:700; }
.kpi .v { font-size:1.6rem; font-weight:800; color:#0F172A; margin-top:3px; line-height:1.1; }
.kpi .s { font-size:.76rem; color:#64748B; margin-top:4px; }
.kpi.red { border-top:4px solid #D73027; } .kpi.blue { border-top:4px solid #0B5394; }
.kpi.amber { border-top:4px solid #F59E0B; } .kpi.green { border-top:4px solid #1A9850; } .kpi.slate { border-top:4px solid #475569; }
.card { background:#fff; border:1px solid #E5EAF2; border-radius:14px; padding:16px 18px; margin-bottom:12px; }
.bld-title { font-size:1.35rem; font-weight:800; color:#0F172A; }
.chip { display:inline-block; padding:3px 10px; border-radius:999px; font-size:.75rem; font-weight:600;
        margin:7px 6px 0 0; background:#EEF2F7; color:#334155; }
.chip.warn { background:#FEF3C7; color:#92400E; }
.pill { display:inline-block; padding:7px 16px; border-radius:999px; font-weight:800; font-size:1.05rem; }
.sec { font-weight:700; font-size:1.02rem; color:#0F172A; margin:6px 0 8px; }
.explain { background:#F8FAFC; border-left:4px solid #0B5394; padding:12px 16px; border-radius:8px;
           color:#1E293B; font-size:.93rem; line-height:1.55; }
.legend { display:flex; gap:14px; flex-wrap:wrap; font-size:.8rem; color:#334155; margin:6px 0 2px; }
.legend i { display:inline-block; width:12px; height:12px; border-radius:3px; margin-right:5px; vertical-align:-1px; }
.small { font-size:.8rem; color:#64748B; }
.ok { color:#15803D; font-weight:700; } .bad { color:#B91C1C; font-weight:700; }
div[data-testid="stTabs"] button p { font-weight:600; }
</style>""", unsafe_allow_html=True)


# ------------------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------------------
def show_plot(fig, height=None, margin=None):
    fig.update_layout(font=PLOT_FONT, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      margin=margin or dict(l=10, r=10, t=40, b=10))
    if height:
        fig.update_layout(height=height)
    if ST_VER >= (1, 46):
        st.plotly_chart(fig, width="stretch", config={"displaylogo": False})
    else:
        st.plotly_chart(fig, use_container_width=True, config={"displaylogo": False})


def show_table(df, **kw):
    if ST_VER >= (1, 46):
        st.dataframe(df, width="stretch", hide_index=True, **kw)
    else:
        st.dataframe(df, use_container_width=True, hide_index=True, **kw)


def show_deck(deck, height=560, key=None, select=False):
    kwargs = {"height": height}
    if select and ST_VER >= (1, 39):
        kwargs.update(on_select="rerun", selection_mode="single-object", key=key)
    if ST_VER >= (1, 46):
        kwargs["width"] = "stretch"
    else:
        kwargs["use_container_width"] = True
    try:
        return st.pydeck_chart(deck, **kwargs)
    except TypeError:
        return st.pydeck_chart(deck)


def hex_rgb(h, a=220):
    h = h.lstrip("#")
    return [int(h[i:i + 2], 16) for i in (0, 2, 4)] + [a]


def ramp_colors(vals, lo, hi, alpha=215):
    t = np.clip((np.asarray(vals, float) - lo) / (hi - lo + 1e-9), 0, 1) * 4
    i = np.clip(np.floor(t).astype(int), 0, 3)
    f = (t - i)[:, None]
    c = RAMP[i] * (1 - f) + RAMP[i + 1] * f
    return np.column_stack([c, np.full(len(c), alpha)]).astype(int).tolist()


def categorize(x, edges):
    if x is None or np.isnan(x):
        return "Unknown"
    return CAT_ORDER[int(np.digitize(x, edges))]


def bs(x, edges, scores):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return np.nan
    return float(np.asarray(scores, float)[np.digitize([float(x)], edges, right=True)][0])


def fmt(x, d=2):
    try:
        return "—" if x is None or np.isnan(float(x)) else f"{float(x):,.{d}f}"
    except (TypeError, ValueError):
        return str(x)


def kpi(col, title, value, sub="", tone="blue"):
    col.markdown(f'<div class="kpi {tone}"><div class="t">{title}</div><div class="v">{value}</div>'
                 f'<div class="s">{sub}</div></div>', unsafe_allow_html=True)


def cat_pill(cat):
    return (f'<span class="pill" style="background:{CAT_COLORS.get(cat, "#9CA3AF")};'
            f'color:{CAT_TEXT.get(cat, "#fff")}">{cat}</span>')


def lines_from_geojson(gj, label_prefix):
    out = []
    for f in (gj or {}).get("features", []):
        g, p = f.get("geometry") or {}, f.get("properties") or {}
        parts = [g["coordinates"]] if g.get("type") == "LineString" else \
            g.get("coordinates", []) if g.get("type") == "MultiLineString" else []
        for c in parts:
            out.append({"path": c, "label": p.get("name") or label_prefix,
                        "info": f"{label_prefix}{(' · ' + p['type']) if p.get('type') else ''}"})
    return out


def points_from_geojson(gj, kind):
    out = []
    for f in (gj or {}).get("features", []):
        g, p = f.get("geometry") or {}, f.get("properties") or {}
        if g.get("type") == "Point":
            out.append({"lon": g["coordinates"][0], "lat": g["coordinates"][1],
                        "label": p.get("name", kind), "info": kind})
    return out


def polygons_of(geom):
    if geom is None or geom.is_empty:
        return []
    polys = [geom] if geom.geom_type == "Polygon" else list(getattr(geom, "geoms", []))
    return [[list(map(list, p.exterior.coords))] for p in polys if p.geom_type == "Polygon"]


# ------------------------------------------------------------------------------
# Data
# ------------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading building risk model…")
def load_buildings():
    if not DATA.exists():
        return None, None
    g = gpd.read_parquet(DATA)
    for c in ("floors_imputed", "type_imputed"):
        if c in g and g[c].dtype == object:
            g[c] = g[c].astype(str).str.lower().eq("true")
    pos = pd.Series(np.arange(len(g)), index=g["building_id"].values)
    return g, pos


@st.cache_data
def load_geojson(name):
    p = OUT / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


@st.cache_data
def load_meta():
    p = OUT / "model_metadata.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


gdf, ID_POS = load_buildings()
if gdf is None:
    st.error("No model outputs found. Run `python karachi_risk_pipeline.py` first — it writes "
             "`output_karachi/karachi_buildings_multirisk.parquet`.")
    st.stop()

meta = load_meta()
PROV = meta.get("provenance", {})
WEATHER = meta.get("weather_status", {})
EDGES = meta.get("category_edges", [1.8, 2.5, 3.2, 4.0])
CRIT = meta.get("criteria", {})
CMETA = meta.get("criterion_meta", {})
TH = {k: (v[0], v[1]) for k, v in meta.get("thresholds", {}).items()}
AHP = meta.get("ahp", {})
LAYERS = {k: load_geojson(f"{k}.geojson") for k in ("fire_stations", "fuel_stations", "waterways", "faults", "districts")}

# ------------------------------------------------------------------------------
# Sidebar
# ------------------------------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="side-brand">🏙️ KHI · RISK<span>Multi-hazard building portal</span></div>',
                unsafe_allow_html=True)
    st.markdown('<div class="side-h">Scenario</div>', unsafe_allow_html=True)
    live_ok = "MRI_live" in gdf.columns
    scen = st.radio("Scenario", ["Baseline (static)", "Live weather-adjusted"] if live_ok else ["Baseline (static)"],
                    label_visibility="collapsed",
                    help="Live mode shifts the hazard weights towards flood using today's Open-Meteo rainfall forecast.")
    LIVE = scen.startswith("Live")
    SCORE = "MRI_live" if LIVE else "MRI_Score"
    CATC = "Risk_Category_live" if LIVE else "Risk_Category"
    METRICS = {"Multi-Risk Index (MRI)": SCORE, "Fire risk": "Risk_fire", "Flood risk": "Risk_flood",
               "Earthquake risk": "Risk_eq", "Fire hazard (H)": "H_fire", "Flood hazard (H)": "H_flood",
               "Seismic hazard (H)": "H_eq", "MRI uncertainty (σ)": "MRI_mc_std"}
    METRICS = {k: v for k, v in METRICS.items() if v in gdf.columns}
    metric_label = st.selectbox("Map colour metric", list(METRICS))
    MCOL = METRICS[metric_label]

    st.markdown('<div class="side-h">Filters</div>', unsafe_allow_html=True)
    districts = sorted(gdf["district"].unique())
    sel_d = st.multiselect("Districts", districts, default=districts)
    cats_present = [c for c in CAT_ORDER if c in set(gdf[CATC])]
    sel_c = st.multiselect("Risk categories", cats_present, default=cats_present)
    hz_present = [h for h in ("Fire", "Flood", "Earthquake") if h in set(gdf["Dominant_Hazard"])]
    sel_h = st.multiselect("Dominant hazard", hz_present, default=hz_present)
    types = sorted(gdf["type_group"].unique())
    sel_t = st.multiselect("Building use", types, default=types)
    mri_rng = st.slider("MRI range", 1.0, 5.0, (1.0, 5.0), 0.05)

    st.markdown('<div class="side-h">Map</div>', unsafe_allow_html=True)
    map_mode = st.radio("Map style", ["Buildings", "Hotspots (hex)", "3-D extrusion"], horizontal=False)
    c1, c2 = st.columns(2)
    show_ww = c1.checkbox("Nullahs", True)
    show_flt = c2.checkbox("Faults", True)
    show_fs = c1.checkbox("Fire stns", True)
    show_fu = c2.checkbox("Fuel stns", False)
    show_dist = st.checkbox("District boundaries", True)
    max_pts = st.select_slider("Max buildings drawn", [5000, 10000, 25000, 50000, 100000, 200000], value=25000)

mask = (gdf["district"].isin(sel_d) & gdf[CATC].isin(sel_c) & gdf["Dominant_Hazard"].isin(sel_h)
        & gdf["type_group"].isin(sel_t) & gdf[SCORE].between(*mri_rng))
view = gdf.loc[mask]

# ------------------------------------------------------------------------------
# Header
# ------------------------------------------------------------------------------
src_b = PROV.get("buildings", {}).get("source", "unknown source")
w_lvl = WEATHER.get("flood_risk_level", "n/a")
st.markdown(f"""
<div class="hero"><div>
  <div class="hero-kicker">Karachi Metropolitan Region · Building-level assessment</div>
  <div class="hero-title">Multi-Hazard Building Risk Portal</div>
  <div class="hero-sub">Fire · Urban flood · Earthquake — AHP-weighted Hazard × Vulnerability × Exposure</div>
</div><div style="text-align:right">
  <span class="badge">🏢 {len(gdf):,} buildings</span><span class="badge">🗂 {src_b}</span><br>
  <span class="badge">🌧 {w_lvl}</span><span class="badge">🕒 Model run {meta.get('run_utc', '—')} UTC</span>
  <span class="badge">{'⚡ Live scenario' if LIVE else '📐 Baseline scenario'}</span>
</div></div>""", unsafe_allow_html=True)

weak = {k: v for k, v in PROV.items() if v.get("status") in ("fallback", "synthetic", "partial", "failed")}
if weak:
    synth = [k for k, v in weak.items() if v["status"] == "synthetic"]
    with st.expander(f"{'⛔' if synth else '⚠️'} Data quality: {len(weak)} input layer(s) are not from real data in this run "
                     f"— results for those components are illustrative", expanded=False):
        show_table(pd.DataFrame([{"Layer": k, "Status": v["status"], "Source": v["source"], "Note": v.get("note", "")}
                                 for k, v in weak.items()]))

if view.empty:
    st.warning("No buildings match the current filters.")
    st.stop()

# ------------------------------------------------------------------------------
# KPIs
# ------------------------------------------------------------------------------
n_view = len(view)
hi_mask = view[CATC].isin(["High", "Very High"])
fa = view["area_m2"] * view["floors"]
dom = view["Dominant_Hazard"].value_counts(normalize=True)
rho = meta.get("sensitivity", {}).get("spearman_p05")
k = st.columns(5)
kpi(k[0], "Buildings in view", f"{n_view:,}", f"{n_view / len(gdf) * 100:.1f}% of portfolio", "blue")
kpi(k[1], "Mean MRI", f"{view[SCORE].mean():.2f}", f"city mean {gdf[SCORE].mean():.2f} · max {view[SCORE].max():.2f}", "slate")
kpi(k[2], "High + Very High", f"{hi_mask.sum():,}", f"{hi_mask.mean() * 100:.1f}% of buildings in view", "red")
kpi(k[3], "Floor area at high risk", f"{fa[hi_mask].sum() / 1e6:,.2f} M m²", f"{fa[hi_mask].sum() / max(fa.sum(), 1) * 100:.1f}% of floor area", "amber")
kpi(k[4], "Dominant hazard", dom.index[0], f"{dom.iloc[0] * 100:.0f}% of buildings · rank ρ₅ {fmt(rho, 3)}", "green")
st.write("")

# ------------------------------------------------------------------------------
# Building selection (sidebar, after filters)
# ------------------------------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="side-h">Inspect a building</div>', unsafe_allow_html=True)
    q = st.text_input("Search name / ID / street", "", placeholder="e.g. Bolton, KHI-0000123")
    cand = view
    if q:
        hit = view[view["display_label"].str.contains(q, case=False, na=False, regex=False)]
        cand = hit if len(hit) else view
        if not len(hit):
            st.caption("No match — showing highest-risk buildings.")
    cand = cand.nlargest(300, SCORE)
    ids = cand["building_id"].tolist()
    clicked = st.session_state.get("clicked_id")
    if clicked and clicked in ID_POS.index and clicked not in ids and clicked in set(view["building_id"]):
        ids = [clicked] + ids
    idx = ids.index(clicked) if clicked in ids else 0
    labels = dict(zip(gdf["building_id"].iloc[ID_POS[ids].values], gdf["display_label"].iloc[ID_POS[ids].values]))
    sel_id = st.selectbox("Building (top 300 by risk)", ids, index=idx, format_func=lambda i: labels.get(i, i))
    st.caption("Tip: click a building on the map to inspect it.")

SEL = gdf.iloc[int(ID_POS[sel_id])]

tabs = st.tabs(["🗺️ Risk map", "🔬 Building inspector", "⚙️ Scenario simulator",
                "📊 District analytics", "🧪 Methodology & validation", "⬇️ Export"])

# ==============================================================================
# TAB 1 — MAP
# ==============================================================================
with tabs[0]:
    left, right = st.columns([2.35, 1])
    with left:
        pts = view.nlargest(max_pts, MCOL) if n_view > max_pts else view
        d = pd.DataFrame({
            "lon": pts["centroid_lon"].values, "lat": pts["centroid_lat"].values,
            "id": pts["building_id"].values, "label": pts["display_label"].values,
            "val": pts[MCOL].values.astype(float),
            "radius": np.clip(np.sqrt(pts["area_m2"].values / np.pi), 4, 40),
            "height": pts["floors"].values * 3.2,
        })
        if MCOL == SCORE:
            d["color"] = [hex_rgb(CAT_COLORS.get(c, "#9CA3AF")) for c in pts[CATC].values]
            lo, hi = 1.0, 5.0
        else:
            lo, hi = float(np.nanpercentile(view[MCOL], 2)), float(np.nanpercentile(view[MCOL], 98))
            d["color"] = ramp_colors(d["val"].values, lo, hi)
        d["info"] = (pts["district"].values + " · " + pts["type_group"].values + " · " +
                     pts["floors"].astype(str).values + " fl<br/>MRI " + pts[SCORE].round(2).astype(str).values +
                     " (" + pts[CATC].values + ") · dominant " + pts["Dominant_Hazard"].values +
                     "<br/>" + metric_label + ": " + np.round(d["val"].values, 3).astype(str))

        layers = []
        if show_dist and LAYERS["districts"]:
            dpoly = []
            for f in LAYERS["districts"]["features"]:
                from shapely.geometry import shape as _shape
                for ring in polygons_of(_shape(f["geometry"])):
                    dpoly.append({"polygon": ring[0], "label": f["properties"].get("district", ""), "info": "District"})
            layers.append(pdk.Layer("PolygonLayer", dpoly, get_polygon="polygon", filled=False, stroked=True,
                                    get_line_color=[51, 65, 85, 170], line_width_min_pixels=1.4, pickable=False))
        if map_mode == "Hotspots (hex)":
            layers.append(pdk.Layer("HexagonLayer", d[["lon", "lat", "val"]], get_position="[lon, lat]",
                                    radius=300, extruded=True, elevation_scale=4, coverage=0.92,
                                    get_color_weight="val", color_aggregation="MEAN",
                                    get_elevation_weight=1, elevation_aggregation="SUM",
                                    color_range=[r[:3] for r in RAMP.astype(int).tolist()] + [[165, 0, 38]],
                                    pickable=True, auto_highlight=True))
            tooltip = {"html": "<b>Hotspot cell (≈300 m)</b><br/>Mean " + metric_label +
                               ": {colorValue}<br/>Buildings: {elevationValue}"}
        elif map_mode == "3-D extrusion":
            layers.append(pdk.Layer("ColumnLayer", d, get_position="[lon, lat]", get_elevation="height",
                                    elevation_scale=1, radius=7, extruded=True, get_fill_color="color",
                                    pickable=True, auto_highlight=True, id="buildings"))
            tooltip = {"html": "<b>{label}</b><br/>{info}"}
        else:
            layers.append(pdk.Layer("ScatterplotLayer", d, get_position="[lon, lat]", get_fill_color="color",
                                    get_radius="radius", radius_units="meters", radius_min_pixels=1.8,
                                    radius_max_pixels=14, pickable=True, auto_highlight=True, opacity=0.9,
                                    id="buildings"))
            tooltip = {"html": "<b>{label}</b><br/>{info}"}
        overlay_pick = map_mode != "Hotspots (hex)"
        if show_ww:
            layers.append(pdk.Layer("PathLayer", lines_from_geojson(LAYERS["waterways"], "Nullah / river"),
                                    get_path="path", get_color=[2, 132, 199, 220], get_width=28,
                                    width_min_pixels=2.5, pickable=overlay_pick))
        if show_flt:
            layers.append(pdk.Layer("PathLayer", lines_from_geojson(LAYERS["faults"], "Mapped fault"),
                                    get_path="path", get_color=[190, 18, 60, 230], get_width=40,
                                    width_min_pixels=3, pickable=overlay_pick))
        if show_fs:
            layers.append(pdk.Layer("ScatterplotLayer", points_from_geojson(LAYERS["fire_stations"], "Fire station"),
                                    get_position="[lon, lat]", get_fill_color=[220, 38, 38, 255],
                                    get_line_color=[255, 255, 255], stroked=True, line_width_min_pixels=2,
                                    get_radius=70, radius_min_pixels=6, pickable=overlay_pick))
        if show_fu:
            layers.append(pdk.Layer("ScatterplotLayer", points_from_geojson(LAYERS["fuel_stations"], "Fuel station"),
                                    get_position="[lon, lat]", get_fill_color=[245, 158, 11, 255],
                                    get_line_color=[255, 255, 255], stroked=True, line_width_min_pixels=1.5,
                                    get_radius=45, radius_min_pixels=4, pickable=overlay_pick))
        layers.append(pdk.Layer("ScatterplotLayer", [{"lon": float(SEL.centroid_lon), "lat": float(SEL.centroid_lat),
                                                     "label": SEL.display_label, "info": "Selected building"}],
                                get_position="[lon, lat]", get_radius=35, radius_min_pixels=9, filled=False,
                                stroked=True, get_line_color=[15, 23, 42], line_width_min_pixels=3))
        three_d = map_mode != "Buildings"
        vs = pdk.ViewState(latitude=float(view["centroid_lat"].median()), longitude=float(view["centroid_lon"].median()),
                           zoom=11.2 if n_view > 500 else 13, pitch=48 if three_d else 0, bearing=-12 if three_d else 0)
        deck = pdk.Deck(layers=layers, initial_view_state=vs, map_provider="carto", map_style=CARTO_LIGHT,
                        tooltip={**tooltip, "style": {"backgroundColor": "#0F172A", "color": "#F8FAFC",
                                                      "fontSize": "12px", "borderRadius": "8px", "padding": "8px 10px"}})
        ev = show_deck(deck, height=600, key="main_map", select=(map_mode == "Buildings"))
        try:
            objs = (ev.selection.get("objects") or {}).get("buildings") or []
            if objs and objs[0].get("id") and objs[0]["id"] != st.session_state.get("clicked_id"):
                st.session_state["clicked_id"] = objs[0]["id"]
                st.rerun()
        except AttributeError:
            pass
        if MCOL == SCORE:
            leg = "".join(f'<span><i style="background:{CAT_COLORS[c]}"></i>{c}</span>' for c in CAT_ORDER)
        else:
            stops = np.linspace(lo, hi, 5)
            leg = "".join(f'<span><i style="background:rgb({int(r[0])},{int(r[1])},{int(r[2])})"></i>{s:.2f}</span>'
                          for r, s in zip(RAMP, stops))
        leg += ('<span><i style="background:#0284C7"></i>Nullah / river</span>'
                '<span><i style="background:#BE123C"></i>Fault</span><span><i style="background:#DC2626;border-radius:50%"></i>Fire station</span>')
        st.markdown(f'<div class="legend">{leg}</div>', unsafe_allow_html=True)
        st.caption(f"Showing {len(d):,} of {n_view:,} buildings ({'highest ' + metric_label if n_view > max_pts else 'all'}). "
                   "Basemap © OpenStreetMap contributors © CARTO.")

    with right:
        st.markdown('<div class="sec">Risk category distribution</div>', unsafe_allow_html=True)
        cc = view[CATC].value_counts().reindex(CAT_ORDER, fill_value=0)
        fig = go.Figure(go.Bar(x=cc.values, y=cc.index, orientation="h", marker_color=[CAT_COLORS[c] for c in cc.index],
                               text=[f"{v:,}  ({v / n_view * 100:.0f}%)" for v in cc.values], textposition="outside",
                               cliponaxis=False))
        fig.update_layout(xaxis=dict(visible=False, range=[0, cc.max() * 1.45 + 1]), yaxis=dict(autorange="reversed"),
                          showlegend=False)
        show_plot(fig, height=230)
        st.markdown('<div class="sec">Highest-risk buildings</div>', unsafe_allow_html=True)
        top = view.nlargest(12, SCORE)[["display_label", "district", "Dominant_Hazard", SCORE]]
        top.columns = ["Building", "District", "Driver", "MRI"]
        show_table(top, column_config={"MRI": st.column_config.ProgressColumn("MRI", min_value=1.0, max_value=5.0, format="%.2f"),
                                       "Building": st.column_config.TextColumn(width="medium")}, height=420)

# ==============================================================================
# Risk model (identical to the pipeline; weights & thresholds from metadata)
# ==============================================================================
def compute_model(inp, live=False):
    fr, eq = meta["fire_response"], meta["eq_scenario"]
    resp = fr["turnout_min"] + inp["dist_fire_station_km"] * fr["circuity"] / fr["urban_speed_kmh"] * 60.0
    r = float(np.hypot(inp["dist_fault_km"], eq["h_km"]))
    rock = 10 ** (-1.02 + 0.249 * eq["Mw"] - np.log10(r) - 0.00255 * r)
    amp = float(np.clip((eq["vs30_ref"] / inp["vs30_m_s"]) ** eq["site_amp_exponent"], 1.0, eq["amp_max"]))
    pga = rock * amp
    liq = float(np.nanmean([bs(inp["vs30_m_s"], *TH["vs30_m_s"]), bs(inp["dist_waterway_km"], *TH["liq_water_km"]),
                            bs(inp["elevation_m"], *TH["liq_elev_m"])]))
    raw = {"fire_response_min": resp, "dist_fuel_km": inp["dist_fuel_km"], "n_adjacent_6m": inp["n_adjacent_6m"],
           "dist_road_m": inp["dist_road_m"], "elevation_m": inp["elevation_m"], "rel_elev_m": inp["rel_elev_m"],
           "dist_waterway_km": inp["dist_waterway_km"], "built_density_100m": inp["built_density_100m"],
           "pga_g": pga, "liq_index": liq, "dist_fault_km": inp["dist_fault_km"]}
    S = {}
    for c, m in CMETA.items():
        S[c] = liq if m["thresh"] is None else bs(raw[m["raw"]], *TH[m["thresh"]])
    fl = inp["floors"]
    age = inp.get("age_score", np.nan)
    V = {"fire": float(np.nanmean([bs(fl, *TH["floors_fire"]), inp["mat_fire_score"], age])),
         "eq": float(np.nanmean([bs(fl, *TH["floors_eq"]), inp["mat_eq_score"], age])),
         "flood": bs(fl, *TH["floors_flood"])}
    E = inp["E"]
    wh = np.array(meta["hazard_weights_live"] if live else AHP["hazard"]["weights"])
    H, R = {}, {}
    for h in meta["hazards"]:
        s = np.array([S[c] for c in CRIT[h]], float)
        w = np.array(AHP[h]["weights"])
        ok = ~np.isnan(s)
        H[h] = float((s[ok] * w[ok]).sum() / w[ok].sum()) if ok.any() else np.nan
        R[h] = float(np.cbrt(H[h] * V[h] * E))
    rv = np.array([R[h] for h in meta["hazards"]])
    ok = ~np.isnan(rv)
    mri = float((rv[ok] * wh[ok]).sum() / wh[ok].sum())
    return {"S": S, "raw": raw, "V": V, "E": E, "H": H, "R": R, "MRI": mri, "wh": wh}


def row_inputs(row):
    keys = ["dist_fire_station_km", "dist_fuel_km", "n_adjacent_6m", "dist_road_m", "elevation_m", "rel_elev_m",
            "dist_waterway_km", "built_density_100m", "dist_fault_km", "vs30_m_s", "floors", "mat_fire_score",
            "mat_eq_score", "score_age", "Exposure_E", "area_m2"]
    v = {k: float(row[k]) for k in keys}
    v["age_score"] = v.pop("score_age")
    v["E"] = v.pop("Exposure_E")
    v["type_group"] = row["type_group"]
    return v


def exposure_from_raw(raw):
    q = np.asarray(meta["exposure_raw_quantiles"])
    return 1.0 + 4.0 * float(np.interp(raw, q, np.linspace(0, 1, len(q))))


BASE = compute_model(row_inputs(SEL), live=LIVE)
PARITY = abs(BASE["MRI"] - float(SEL[SCORE])) < 1e-6

# ==============================================================================
# TAB 2 — BUILDING INSPECTOR
# ==============================================================================
with tabs[1]:
    sel_cat = SEL[CATC]
    flags = []
    if bool(SEL.get("floors_imputed", False)):
        flags.append('<span class="chip warn">floors estimated</span>')
    if bool(SEL.get("type_imputed", False)):
        flags.append('<span class="chip warn">use estimated</span>')
    if SEL.get("material_basis") != "OSM tag":
        flags.append(f'<span class="chip warn">material: {SEL.get("material_basis")}</span>')
    st.markdown(f"""<div class="card"><div class="bld-title">🏢 {SEL.display_label}</div>
      <span class="chip">📍 {SEL.district}</span><span class="chip">🏷 {SEL.type_group}</span>
      <span class="chip">🧱 {int(SEL.floors)} floors</span><span class="chip">📐 {SEL.area_m2:,.0f} m² footprint</span>
      <span class="chip">🗂 {SEL.source}</span>{''.join(flags)}</div>""", unsafe_allow_html=True)

    g1, g2, g3 = st.columns([1.15, 1, 1.25])
    with g1:
        steps = [{"range": [a, b], "color": CAT_COLORS[c]} for a, b, c in
                 zip([1] + EDGES, EDGES + [5], CAT_ORDER)]
        fig = go.Figure(go.Indicator(mode="gauge+number", value=float(SEL[SCORE]),
                                     number={"valueformat": ".2f", "font": {"size": 44}},
                                     title={"text": "Multi-Risk Index", "font": {"size": 14}},
                                     gauge={"axis": {"range": [1, 5], "tickwidth": 1}, "steps": steps,
                                            "bar": {"color": "#0F172A", "thickness": 0.22},
                                            "threshold": {"line": {"color": "#0F172A", "width": 3}, "value": float(SEL[SCORE])}}))
        show_plot(fig, height=250)
    with g2:
        pct_city = float((gdf[SCORE] < SEL[SCORE]).mean() * 100)
        dist_mean = float(gdf.loc[gdf["district"] == SEL.district, SCORE].mean())
        st.markdown(f"""<div class="card" style="height:250px">
          <div class="small">Risk category</div><div style="margin:4px 0 12px">{cat_pill(sel_cat)}</div>
          <div class="small">Dominant hazard</div>
          <div style="font-weight:800;font-size:1.2rem;color:{HAZ_COLORS.get(SEL.Dominant_Hazard)}">{SEL.Dominant_Hazard}</div>
          <div class="small" style="margin-top:10px">Riskier than</div>
          <div style="font-weight:800;font-size:1.2rem">{pct_city:.0f}% of buildings</div>
          <div class="small">District mean {dist_mean:.2f} · Exposure E {SEL.Exposure_E:.2f}</div></div>""",
                    unsafe_allow_html=True)
    with g3:
        std = SEL.get("MRI_mc_std", np.nan)
        ph = SEL.get("P_high_or_above", np.nan)
        stab = SEL.get("category_stability", np.nan)
        st.markdown(f"""<div class="card" style="height:250px">
          <div class="small">Weight-uncertainty (Monte-Carlo AHP)</div>
          <div style="font-weight:800;font-size:1.25rem;margin-top:2px">{SEL[SCORE]:.2f} ± {fmt(std, 2)}</div>
          <div class="small" style="margin-top:10px">Probability of High or Very High</div>
          <div style="font-weight:800;font-size:1.25rem">{fmt(ph * 100 if ph == ph else np.nan, 0)}%</div>
          <div class="small" style="margin-top:10px">Category stability across runs</div>
          <div style="font-weight:800;font-size:1.25rem">{fmt(stab * 100 if stab == stab else np.nan, 0)}%</div>
          <div class="small" style="margin-top:8px">Model parity check: <span class="{'ok' if PARITY else 'bad'}">
          {'✓ dashboard = pipeline' if PARITY else '✗ mismatch'}</span></div></div>""", unsafe_allow_html=True)

    # narrative explanation
    hz_key = {"Fire": "fire", "Flood": "flood", "Earthquake": "eq"}[SEL.Dominant_Hazard]
    w_dom = dict(zip(CRIT[hz_key], AHP[hz_key]["weights"]))
    drivers = sorted(CRIT[hz_key], key=lambda c: -(BASE["S"][c] if BASE["S"][c] == BASE["S"][c] else 0) * w_dom[c])[:2]

    def describe(c):
        m = CMETA[c]
        return f"<b>{m['label'].lower()}</b> ({fmt(BASE['raw'][m['raw']], 2)} {m['unit']}, score {fmt(BASE['S'][c], 1)}/5)"

    rel = "above" if SEL[SCORE] > dist_mean else "below"
    st.markdown(f"""<div class="explain">This {SEL.type_group} building scores <b>{SEL[SCORE]:.2f}</b>
      (<b>{sel_cat}</b>), {abs(SEL[SCORE] - dist_mean):.2f} {rel} the {SEL.district} average.
      Its largest risk component is <b>{SEL.Dominant_Hazard.lower()}</b>, driven mainly by {describe(drivers[0])}
      and {describe(drivers[1])}. Vulnerability for this hazard is {BASE['V'][hz_key]:.2f}/5
      ({int(SEL.floors)} floors{', estimated' if bool(SEL.floors_imputed) else ''}) and its exposure index is
      {SEL.Exposure_E:.2f}/5, reflecting floor area × occupancy relative to the rest of the city.</div>""",
                unsafe_allow_html=True)
    st.write("")

    a1, a2 = st.columns([1.2, 1])
    with a1:
        st.markdown('<div class="sec">Risk decomposition — R = ∛(H × V × E)</div>', unsafe_allow_html=True)
        names = [HZ[h] for h in meta["hazards"]]
        fig = go.Figure()
        for lab, vals, col in [("Hazard H", [BASE["H"][h] for h in meta["hazards"]], "#94A3B8"),
                               ("Vulnerability V", [BASE["V"][h] for h in meta["hazards"]], "#475569"),
                               ("Risk R", [BASE["R"][h] for h in meta["hazards"]], None)]:
            fig.add_bar(name=lab, x=names, y=vals, marker_color=col or [HAZ_COLORS[n] for n in names],
                        text=[f"{v:.2f}" for v in vals], textposition="outside")
        fig.add_hline(y=BASE["E"], line_dash="dot", line_color="#0B5394",
                      annotation_text=f"Exposure E = {BASE['E']:.2f}", annotation_position="top left")
        fig.update_layout(barmode="group", yaxis=dict(range=[0, 5.6], title="score (1–5)"),
                          legend=dict(orientation="h", y=1.12))
        show_plot(fig, height=340)
    with a2:
        st.markdown('<div class="sec">Weighted contribution to MRI (w<sub>h</sub>·R<sub>h</sub>)</div>', unsafe_allow_html=True)
        contrib = [BASE["wh"][i] * BASE["R"][h] for i, h in enumerate(meta["hazards"])]
        fig = go.Figure(go.Pie(labels=names, values=contrib, hole=0.62, marker_colors=[HAZ_COLORS[n] for n in names],
                               textinfo="label+percent", sort=False))
        fig.update_layout(showlegend=False, annotations=[dict(text=f"<b>{SEL[SCORE]:.2f}</b><br>MRI", showarrow=False,
                                                              font=dict(size=18))])
        show_plot(fig, height=340)

    b1, b2 = st.columns([1, 1.25])
    with b1:
        st.markdown('<div class="sec">Criterion profile (1 = safe, 5 = severe)</div>', unsafe_allow_html=True)
        order = [c for h in meta["hazards"] for c in CRIT[h]]
        labs = [CMETA[c]["label"] for c in order]
        vals = [BASE["S"][c] for c in order]
        fig = go.Figure(go.Scatterpolar(r=vals + vals[:1], theta=labs + labs[:1], fill="toself",
                                        line_color="#0B5394", fillcolor="rgba(11,83,148,.18)",
                                        marker=dict(size=8, color=[HAZ_COLORS[HZ[h]] for h in meta["hazards"]
                                                                   for _ in CRIT[h]] + [HAZ_COLORS["Fire"]])))
        fig.update_layout(polar=dict(radialaxis=dict(range=[0, 5], tickvals=[1, 2, 3, 4, 5]),
                                     angularaxis=dict(tickfont=dict(size=9))), showlegend=False)
        show_plot(fig, height=420, margin=dict(l=95, r=95, t=30, b=30))
    with b2:
        st.markdown('<div class="sec">Why this score — every criterion, value, bin and weight</div>', unsafe_allow_html=True)
        rows = []
        for h in meta["hazards"]:
            for c, w in zip(CRIT[h], AHP[h]["weights"]):
                m = CMETA[c]
                rows.append({"Hazard": HZ[h], "Criterion": m["label"],
                             "Value": f"{fmt(BASE['raw'][m['raw']], 2)} {m['unit']}",
                             "Score": BASE["S"][c], "AHP weight": w, "Weighted": BASE["S"][c] * w})
        show_table(pd.DataFrame(rows), height=420, column_config={
            "Score": st.column_config.ProgressColumn("Score", min_value=0, max_value=5, format="%.1f"),
            "AHP weight": st.column_config.NumberColumn(format="%.3f"),
            "Weighted": st.column_config.NumberColumn(format="%.2f")})

    st.markdown('<div class="sec">Footprint & surroundings</div>', unsafe_allow_html=True)
    lat0, lon0 = float(SEL.centroid_lat), float(SEL.centroid_lon)
    near = gdf[(gdf.centroid_lat.between(lat0 - 0.003, lat0 + 0.003)) & (gdf.centroid_lon.between(lon0 - 0.003, lon0 + 0.003))]
    near = near.head(3000)
    polys = []
    for _, r in near.iterrows():
        is_sel = r.building_id == sel_id
        for ring in polygons_of(r.geometry):
            polys.append({"polygon": ring[0], "fill": hex_rgb(CAT_COLORS.get(r[CATC], "#9CA3AF"), 235 if is_sel else 170),
                          "line": [15, 23, 42, 255] if is_sel else [255, 255, 255, 160], "lw": 3 if is_sel else 0.6,
                          "label": r.display_label, "info": f"MRI {r[SCORE]:.2f} ({r[CATC]})", "h": float(r.floors) * 3.2})
    mini = pdk.Deck(layers=[pdk.Layer("PolygonLayer", polys, get_polygon="polygon", get_fill_color="fill",
                                      get_line_color="line", get_line_width="lw", line_width_units="pixels",
                                      extruded=True, get_elevation="h", pickable=True, auto_highlight=True)],
                    initial_view_state=pdk.ViewState(latitude=lat0, longitude=lon0, zoom=16.6, pitch=45, bearing=-15),
                    map_provider="carto", map_style=CARTO_LIGHT,
                    tooltip={"html": "<b>{label}</b><br/>{info}", "style": {"backgroundColor": "#0F172A", "color": "#fff"}})
    show_deck(mini, height=380)

# ==============================================================================
# TAB 3 — SCENARIO SIMULATOR
# ==============================================================================
with tabs[2]:
    st.markdown(f'<div class="sec">What-if analysis for <b>{SEL.display_label}</b></div>', unsafe_allow_html=True)
    st.caption("Uses exactly the same scoring rules, AHP weights and GMPE as the pipeline (read from model_metadata.json).")
    base_in = row_inputs(SEL)
    K = f"sim_{sel_id}_"
    c_b, c_f, c_w, c_e = st.columns(4)
    with c_b:
        st.markdown("**🏢 Building**")
        floors = st.number_input("Floors", 1, 120, int(base_in["floors"]), key=K + "fl")
        area = st.number_input("Footprint (m²)", 10.0, 100000.0, float(round(base_in["area_m2"], 1)), key=K + "ar")
        occ_opts = list(meta["occupancy"])
        use = st.selectbox("Use", occ_opts, index=occ_opts.index(base_in["type_group"]) if base_in["type_group"] in occ_opts else 0, key=K + "use")
    with c_f:
        st.markdown("**🔥 Fire**")
        dfs = st.number_input("Nearest fire station (km)", 0.0, 60.0, float(round(base_in["dist_fire_station_km"], 2)), 0.1, key=K + "fs")
        dfu = st.number_input("Nearest fuel station (km)", 0.0, 30.0, float(round(base_in["dist_fuel_km"], 2)), 0.05, key=K + "fu")
        nadj = st.number_input("Buildings within 6 m", 0, 50, int(base_in["n_adjacent_6m"]), key=K + "adj")
        drd = st.number_input("Engine-accessible road (m)", 0.0, 3000.0, float(round(base_in["dist_road_m"], 1)), 5.0, key=K + "rd")
    with c_w:
        st.markdown("**🌊 Flood**")
        el = st.number_input("Ground elevation (m)", -5.0, 300.0, float(round(base_in["elevation_m"], 2)), 0.5, key=K + "el")
        tpi = st.number_input("Relative elevation (m)", -50.0, 50.0, float(round(base_in["rel_elev_m"], 2)), 0.25, key=K + "tpi")
        dww = st.number_input("Nearest nullah/river (km)", 0.0, 30.0, float(round(base_in["dist_waterway_km"], 3)), 0.05, key=K + "ww")
        dens = st.slider("Built-up density", 0.0, 1.0, float(round(base_in["built_density_100m"], 3)), 0.01, key=K + "den")
    with c_e:
        st.markdown("**🌍 Earthquake**")
        dft = st.number_input("Nearest fault (km)", 0.0, 200.0, float(round(base_in["dist_fault_km"], 2)), 0.25, key=K + "ft")
        vs = st.number_input("Vs30 (m/s)", 100.0, 1500.0, float(round(base_in["vs30_m_s"], 0)), 10.0, key=K + "vs")
        st.markdown("**🛠 Mitigation**")
        m_fs = st.checkbox("New fire post ≤ 1 km", key=K + "m1")
        m_sp = st.checkbox("Sprinklers / compartmentation", key=K + "m2")
        m_pl = st.checkbox("Raise plinth +1 m", key=K + "m3")
        m_rt = st.checkbox("Seismic retrofit", key=K + "m4")

    def keep(new, key, nd):  # untouched widgets keep the exact (unrounded) model value
        return base_in[key] if round(base_in[key], nd) == round(float(new), nd) else float(new)

    dfs, dfu, drd = keep(dfs, "dist_fire_station_km", 2), keep(dfu, "dist_fuel_km", 2), keep(drd, "dist_road_m", 1)
    el, tpi, dww = keep(el, "elevation_m", 2), keep(tpi, "rel_elev_m", 2), keep(dww, "dist_waterway_km", 3)
    dens, dft, vs = keep(dens, "built_density_100m", 3), keep(dft, "dist_fault_km", 2), keep(vs, "vs30_m_s", 0)
    area = keep(area, "area_m2", 1)
    sim = dict(base_in)
    sim.update({"floors": floors, "area_m2": area, "type_group": use, "dist_fire_station_km": min(dfs, 1.0) if m_fs else dfs,
                "dist_fuel_km": dfu, "n_adjacent_6m": nadj, "dist_road_m": drd,
                "elevation_m": el + (1.0 if m_pl else 0.0), "rel_elev_m": tpi + (1.0 if m_pl else 0.0),
                "dist_waterway_km": dww, "built_density_100m": dens, "dist_fault_km": dft, "vs30_m_s": vs})
    if m_sp:
        sim["mat_fire_score"] = 1.0
    if m_rt:
        sim["mat_eq_score"] = min(sim["mat_eq_score"], 1.0)
    if (floors, round(area, 1), use) != (int(base_in["floors"]), round(base_in["area_m2"], 1), base_in["type_group"]):
        sim["E"] = exposure_from_raw(area * floors * meta["occupancy"].get(use, 0.8))
    S_RES = compute_model(sim, live=LIVE)

    st.divider()
    r1, r2, r3, r4 = st.columns(4)
    d_mri = S_RES["MRI"] - BASE["MRI"]
    def dlt(v, f):
        return None if abs(v) < 0.005 else f.format(v)

    r1.metric("Simulated MRI", f"{S_RES['MRI']:.2f}", dlt(d_mri, "{:+.2f}"), delta_color="inverse")
    r2.metric("Category", categorize(S_RES["MRI"], EDGES),
              None if categorize(S_RES["MRI"], EDGES) == categorize(BASE["MRI"], EDGES) else f"was {categorize(BASE['MRI'], EDGES)}",
              delta_color="off")
    r3.metric("Fire response", f"{S_RES['raw']['fire_response_min']:.1f} min",
              dlt(S_RES['raw']['fire_response_min'] - BASE['raw']['fire_response_min'], "{:+.1f} min"), delta_color="inverse")
    r4.metric("Scenario PGA", f"{S_RES['raw']['pga_g']:.2f} g", dlt(S_RES['raw']['pga_g'] - BASE['raw']['pga_g'], "{:+.2f} g"), delta_color="inverse")

    s1, s2 = st.columns([1.2, 1])
    with s1:
        fig = go.Figure()
        names = [HZ[h] for h in meta["hazards"]]
        fig.add_bar(name="Current", x=names, y=[BASE["R"][h] for h in meta["hazards"]], marker_color="#CBD5E1",
                    text=[f"{BASE['R'][h]:.2f}" for h in meta["hazards"]], textposition="outside")
        fig.add_bar(name="Simulated", x=names, y=[S_RES["R"][h] for h in meta["hazards"]],
                    marker_color=[HAZ_COLORS[n] for n in names],
                    text=[f"{S_RES['R'][h]:.2f}" for h in meta["hazards"]], textposition="outside")
        fig.update_layout(barmode="group", title="Hazard-specific risk", yaxis=dict(range=[0, 5.6]),
                          legend=dict(orientation="h", y=-0.12, x=0.5, xanchor="center"))
        show_plot(fig, height=340)
    with s2:
        ch = [{"Criterion": CMETA[c]["label"], "Current": BASE["S"][c], "Simulated": S_RES["S"][c]}
              for c in CMETA if abs((S_RES["S"][c] or 0) - (BASE["S"][c] or 0)) > 1e-9]
        ch += [{"Criterion": f"Vulnerability · {HZ[h]}", "Current": BASE["V"][h], "Simulated": S_RES["V"][h]}
               for h in meta["hazards"] if abs(S_RES["V"][h] - BASE["V"][h]) > 1e-9]
        if abs(S_RES["E"] - BASE["E"]) > 1e-9:
            ch.append({"Criterion": "Exposure E", "Current": BASE["E"], "Simulated": S_RES["E"]})
        st.markdown('<div class="sec">Changed scores</div>', unsafe_allow_html=True)
        if ch:
            show_table(pd.DataFrame(ch), column_config={"Current": st.column_config.NumberColumn(format="%.2f"),
                                                        "Simulated": st.column_config.NumberColumn(format="%.2f")})
        else:
            st.info("Adjust any input or tick a mitigation measure to see its effect.")

# ==============================================================================
# TAB 4 — DISTRICT ANALYTICS
# ==============================================================================
with tabs[3]:
    grp = view.groupby("district")
    ds = pd.DataFrame({
        "Buildings": grp.size(), "Mean MRI": grp[SCORE].mean(),
        "% High+": grp[CATC].apply(lambda c: c.isin(["High", "Very High"]).mean() * 100),
        "Fire": grp["Risk_fire"].mean(), "Flood": grp["Risk_flood"].mean(), "Earthquake": grp["Risk_eq"].mean(),
        "Floor area (M m²)": grp.apply(lambda d: (d.area_m2 * d.floors).sum() / 1e6),
        "Main driver": grp["Dominant_Hazard"].agg(lambda s: s.mode().iat[0]),
    }).sort_values("Mean MRI", ascending=False).reset_index().rename(columns={"district": "District"})

    t1, t2 = st.columns([1.05, 1])
    with t1:
        st.markdown('<div class="sec">District risk map (mean MRI of buildings in view)</div>', unsafe_allow_html=True)
        lut = ds.set_index("District")
        dpoly = []
        from shapely.geometry import shape as _shape
        for f in (LAYERS["districts"] or {}).get("features", []):
            nm = f["properties"].get("district", "")
            if nm not in lut.index:
                continue
            r = lut.loc[nm]
            col = ramp_colors([r["Mean MRI"]], ds["Mean MRI"].min(), ds["Mean MRI"].max(), 175)[0]
            for ring in polygons_of(_shape(f["geometry"])):
                dpoly.append({"polygon": ring[0], "fill": col, "label": nm,
                              "info": f"Mean MRI {r['Mean MRI']:.2f} · {r['% High+']:.0f}% High+ · {int(r['Buildings']):,} bldgs"})
        ch_deck = pdk.Deck(layers=[pdk.Layer("PolygonLayer", dpoly, get_polygon="polygon", get_fill_color="fill",
                                             get_line_color=[255, 255, 255], line_width_min_pixels=1.5,
                                             pickable=True, auto_highlight=True)],
                           initial_view_state=pdk.ViewState(latitude=24.93, longitude=67.08, zoom=9.6),
                           map_provider="carto", map_style=CARTO_LIGHT,
                           tooltip={"html": "<b>{label}</b><br/>{info}", "style": {"backgroundColor": "#0F172A", "color": "#fff"}})
        show_deck(ch_deck, height=420)
        if PROV.get("districts", {}).get("status") == "fallback":
            st.caption("⚠️ District zones are approximate (Voronoi fallback) in this run.")
    with t2:
        st.markdown('<div class="sec">District summary</div>', unsafe_allow_html=True)
        show_table(ds, height=420, column_config={
            "Mean MRI": st.column_config.ProgressColumn(min_value=1, max_value=5, format="%.2f"),
            "% High+": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.0f%%"),
            "Fire": st.column_config.NumberColumn(format="%.2f"), "Flood": st.column_config.NumberColumn(format="%.2f"),
            "Earthquake": st.column_config.NumberColumn(format="%.2f"),
            "Floor area (M m²)": st.column_config.NumberColumn(format="%.2f")})

    u1, u2 = st.columns(2)
    with u1:
        sc = (view.groupby(["district", CATC]).size().reset_index(name="n"))
        sc["share"] = sc["n"] / sc.groupby("district")["n"].transform("sum") * 100
        fig = px.bar(sc, y="district", x="share", color=CATC, orientation="h", color_discrete_map=CAT_COLORS,
                     category_orders={CATC: CAT_ORDER, "district": ds["District"].tolist()},
                     labels={"share": "% of buildings", "district": "", CATC: ""}, title="Risk category mix by district")
        fig.update_layout(legend=dict(orientation="h", y=-0.15))
        show_plot(fig, height=400)
    with u2:
        hm = ds.set_index("District")[["Fire", "Flood", "Earthquake"]]
        fig = go.Figure(go.Heatmap(z=hm.values, x=hm.columns, y=hm.index, colorscale="YlOrRd", zmin=1, zmax=5,
                                   text=np.round(hm.values, 2), texttemplate="%{text}", colorbar=dict(title="mean R")))
        fig.update_layout(title="Hazard profile by district (mean risk)", yaxis=dict(autorange="reversed"))
        show_plot(fig, height=400)

    v1, v2 = st.columns(2)
    with v1:
        samp = view.sample(min(len(view), 20000), random_state=1)
        fig = px.box(samp, x="district", y=SCORE, color="district", points=False,
                     category_orders={"district": ds["District"].tolist()},
                     labels={SCORE: "MRI", "district": ""}, title="MRI distribution by district",
                     color_discrete_sequence=px.colors.qualitative.Prism)
        fig.update_layout(showlegend=False)
        for a, b, c in zip([1] + EDGES, EDGES + [5], CAT_ORDER):
            fig.add_hrect(y0=a, y1=b, fillcolor=CAT_COLORS[c], opacity=0.08, line_width=0)
        show_plot(fig, height=380)
    with v2:
        fig = px.histogram(view, x=SCORE, nbins=60, title="MRI histogram with category bands",
                           labels={SCORE: "MRI"}, color_discrete_sequence=["#0B5394"])
        for a, b, c in zip([1] + EDGES, EDGES + [5], CAT_ORDER):
            fig.add_vrect(x0=a, x1=b, fillcolor=CAT_COLORS[c], opacity=0.15, line_width=0,
                          annotation_text=c, annotation_position="top left", annotation_font_size=10)
        fig.update_layout(bargap=0.05, yaxis_title="buildings")
        show_plot(fig, height=380)

# ==============================================================================
# TAB 5 — METHODOLOGY & VALIDATION
# ==============================================================================
with tabs[4]:
    st.markdown('<div class="sec">Index formulation</div>', unsafe_allow_html=True)
    st.latex(r"H_h=\frac{\sum_c w_{h,c}\,S_{h,c}}{\sum_c w_{h,c}}\qquad R_h=\sqrt[3]{H_h\cdot V_h\cdot E}"
             r"\qquad \mathrm{MRI}=\sum_h w_h\,R_h")
    st.caption("S = criterion score (1–5, threshold bins) · V = vulnerability (floors, material, age) · "
               "E = exposure (rank-normalised floor area × occupancy) · w = AHP principal-eigenvector weights.")

    cols = st.columns(4)
    for col, key in zip(cols, ["fire", "flood", "eq", "hazard"]):
        a = AHP.get(key, {})
        labels_ = [CMETA[c]["label"] for c in CRIT[key]] if key in CRIT else [HZ[h] for h in meta["hazards"]]
        fig = go.Figure(go.Bar(x=a.get("weights", []), y=labels_, orientation="h",
                               marker_color=HAZ_COLORS.get(HZ.get(key, ""), "#0B5394"),
                               text=[f"{w:.3f}" for w in a.get("weights", [])], textposition="outside",
                               cliponaxis=False))
        cr = a.get("CR", np.nan)
        fig.update_layout(title=f"{HZ.get(key, 'Hazard').title() if key != 'hazard' else 'Between hazards'} · "
                                f"CR {cr:.3f} {'✓' if cr < 0.1 else '✗'}", xaxis=dict(range=[0, 0.8]),
                          yaxis=dict(autorange="reversed", tickfont=dict(size=10)))
        with col:
            show_plot(fig, height=260)
    if LIVE:
        st.caption("Live scenario hazard weights: " + ", ".join(f"{HZ[h]} {w:.3f}" for h, w in
                                                                zip(meta["hazards"], meta["hazard_weights_live"])))

    with st.expander("Scoring thresholds (bin edges → scores)"):
        show_table(pd.DataFrame([{"Key": k_, "Bin edges": ", ".join(f"{x:g}" for x in e),
                                  "Scores": " → ".join(f"{x:g}" for x in s)} for k_, (e, s) in TH.items()]))
        st.caption(f"Fire response = {meta['fire_response']['turnout_min']} min turnout + distance × "
                   f"{meta['fire_response']['circuity']} circuity ÷ {meta['fire_response']['urban_speed_kmh']} km/h. "
                   f"Scenario: Mw {meta['eq_scenario']['Mw']} on nearest mapped fault, {meta['eq_scenario']['gmpe']}, "
                   f"Vs30 amplification (760/Vs30)^{meta['eq_scenario']['site_amp_exponent']}. "
                   "PGA bins follow MMI VI–IX (Wald et al., 1999); Vs30 from slope (Wald & Allen, 2007).")

    st.markdown('<div class="sec">Robustness — Monte-Carlo perturbation of every AHP judgement</div>', unsafe_allow_html=True)
    sens = meta.get("sensitivity", {})
    if sens:
        m1, m2, m3, m4 = st.columns(4)
        kpi(m1, "Runs", f"{sens['runs']}", f"log-normal σ = {sens['sigma_log_judgement']}", "slate")
        kpi(m2, "Rank correlation ρ", f"{sens['spearman_mean']:.3f}", f"5th percentile {sens['spearman_p05']:.3f}", "green")
        kpi(m3, "Category-stable buildings", f"{sens['pct_buildings_category_stable_90']:.1f}%", "same category in ≥ 90% of runs", "blue")
        kpi(m4, "Mean MRI σ", f"{sens['mean_mri_std']:.3f}", "spread from weight uncertainty", "amber")
        st.write("")
    o1, o2 = st.columns([1, 1.2])
    with o1:
        if sens.get("spearman_runs"):
            fig = px.histogram(x=sens["spearman_runs"], nbins=30, title="Spearman ρ vs baseline ranking",
                               color_discrete_sequence=["#0B5394"], labels={"x": "ρ"})
            fig.update_layout(yaxis_title="runs", bargap=0.05, xaxis=dict(tickformat=".4f"))
            show_plot(fig, height=330)
    with o2:
        oat = pd.DataFrame(meta.get("oat", []))
        if len(oat):
            agg = oat.groupby(["factor", "group"])["pct_category_changed"].max().reset_index().sort_values("pct_category_changed")
            fig = px.bar(agg, x="pct_category_changed", y="factor", color="group", orientation="h",
                         color_discrete_map={**HAZ_COLORS, "Hazard": "#0B5394"},
                         labels={"pct_category_changed": "% buildings changing category", "factor": "", "group": ""},
                         title="One-at-a-time ±20% weight change (worst case)")
            show_plot(fig, height=330)

    st.markdown('<div class="sec">Explainability — random-forest surrogate of the index</div>', unsafe_allow_html=True)
    sur = meta.get("surrogate", {})
    e1, e2 = st.columns([1, 1.6])
    with e1:
        if "cv_r2_mean" in sur:
            kpi(st, "Spatial-block CV R²", f"{sur['cv_r2_mean']:.3f}", f"± {sur['cv_r2_std']:.3f} · {sur['n_spatial_blocks']} blocks of 1 km", "green")
        st.caption(sur.get("note", ""))
    with e2:
        if sur.get("importance"):
            imp = pd.DataFrame(sur["importance"]).sort_values("importance")
            fig = px.bar(imp, x="importance", y="feature", orientation="h", color_discrete_sequence=["#1C7ED6"],
                         labels={"importance": "permutation importance (ΔR²)", "feature": ""},
                         title="Which raw inputs drive the MRI?")
            show_plot(fig, height=360)

    st.markdown('<div class="sec">Validation against recorded incidents</div>', unsafe_allow_html=True)
    val = meta.get("validation", {})
    if val:
        vc = st.columns(max(len(val), 1))
        for col, (h, r) in zip(vc, val.items()):
            kpi(col, f"{HZ[h]} incidents", f"AUC {fmt(r.get('auc'), 3)}",
                f"{r['n_incidents']} incidents · mean percentile {fmt(r.get('mean_percentile'), 1)} · "
                f"top-30% hit rate {fmt((r.get('hit_rate_top30') or 0) * 100, 0)}%", "red" if h == "fire" else "blue")
        st.write("")
        inc = [{"Hazard": HZ[h], **i} for h, r in val.items() for i in r["incidents"]]
        show_table(pd.DataFrame(inc), column_config={
            "median_percentile": st.column_config.ProgressColumn("Median risk percentile in buffer", min_value=0, max_value=100, format="%.0f")})
        if all(r["n_incidents"] < 10 for r in val.values()):
            st.warning("Fewer than 10 incidents per hazard — treat AUC as indicative. Add documented incidents "
                       "(name, lat, lon, buffer_m, use_for_validation = Yes) to the Fire / Flood sheets of `karachi_incidents.xlsx`.")
    else:
        st.info("No incident data found — add `karachi_incidents.xlsx` (or `validation/*_incidents.csv`).")

    st.markdown('<div class="sec">Data provenance</div>', unsafe_allow_html=True)
    icon = {"live": "🟢", "cached": "🟢", "local": "🟢", "partial": "🟡", "fallback": "🟠", "synthetic": "🔴",
            "failed": "🔴", "offline": "⚪"}
    show_table(pd.DataFrame([{"": icon.get(v["status"], "⚪"), "Layer": k_, "Status": v["status"], "Source": v["source"],
                              "Features": v.get("count"), "Note": v.get("note", "")} for k_, v in PROV.items()]))
    dq = meta.get("data_quality", {})
    if dq:
        st.caption(f"Attribute completeness — floors estimated for {dq['floors_imputed_pct']:.0f}% of buildings, "
                   f"use estimated for {dq['type_imputed_pct']:.0f}%, material from tags for {dq['material_from_tag_pct']:.0f}%, "
                   f"construction year known for {dq['age_known_pct']:.0f}%.")
    with st.expander("Limitations (state these in the thesis)"):
        st.markdown("""
- **Relative screening index**, not a loss or engineering assessment; scores compare buildings within Karachi.
- **Fire response** uses straight-line distance × circuity, not routed travel time on the road network.
- **Earthquake** is a single deterministic scenario with a classic GMPE (Joyner & Boore, 1981); a PSHA-based PGA
  (e.g. OpenQuake with Boore et al., 2014) and surveyed fault traces would be stronger.
- **Vs30** is a topographic-slope proxy (Wald & Allen, 2007); site-specific geotechnical data would replace it.
- **Vulnerability** relies on OSM tags where present and documented defaults elsewhere (see completeness above).
- **Validation** needs a larger, independent incident inventory before AUC values are meaningful.""")

# ==============================================================================
# TAB 6 — EXPORT
# ==============================================================================
with tabs[5]:
    st.markdown('<div class="sec">Download results</div>', unsafe_allow_html=True)
    keep = ["building_id", "display_label", "district", "type_group", "floors", "area_m2", "centroid_lat", "centroid_lon",
            "MRI_Score", "Risk_Category", "MRI_live", "Dominant_Hazard", "Risk_fire", "Risk_flood", "Risk_eq",
            "H_fire", "H_flood", "H_eq", "V_fire", "V_flood", "V_eq", "Exposure_E", "MRI_mc_std", "P_high_or_above",
            "fire_response_min", "dist_road_m", "elevation_m", "dist_waterway_km", "pga_g", "vs30_m_s"]
    keep = [c for c in keep if c in view.columns]
    x1, x2, x3 = st.columns(3)
    x1.download_button(f"Filtered buildings (CSV · {n_view:,} rows)",
                       pd.DataFrame(view[keep]).to_csv(index=False).encode(), "karachi_buildings_filtered.csv",
                       "text/csv", type="primary")
    x2.download_button("District summary (CSV)", ds.to_csv(index=False).encode(), "district_summary_filtered.csv", "text/csv")
    x3.download_button("Model metadata (JSON)", json.dumps(meta, indent=1).encode(), "model_metadata.json", "application/json")
    st.caption("Full outputs (GeoParquet, GeoPackage for QGIS, Excel workbook) are in the `output_karachi/` folder.")

st.markdown('<div class="small" style="text-align:center;margin-top:28px">Karachi Multi-Hazard Building Risk Portal · '
            'research prototype · scores are relative screening indicators, not engineering assessments.</div>',
            unsafe_allow_html=True)
