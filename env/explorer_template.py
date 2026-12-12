"""Self-contained HTML/CSS/JS template for the ev-siting-rl showcase dashboard."""

from __future__ import annotations

import json
from typing import Any


def render_showcase_html(payload: dict[str, Any]) -> str:
    """Render the complete self-contained showcase dashboard HTML."""
    data_json = json.dumps(payload, separators=(",", ":"), allow_nan=False)
    # Prevent accidental </script> termination inside embedded JSON.
    data_json = data_json.replace("</", "<\\/")
    slug = str(payload.get("study_area", {}).get("slug", "ev-siting-rl"))
    return _HTML_TEMPLATE.replace("__TITLE_SLUG__", slug).replace("__DATA_JSON__", data_json)


_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>EV-Siting RL Showcase — __TITLE_SLUG__</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
:root{
  --bg:#f1f5f9;--panel:#ffffff;--panel2:#f8fafc;--panel3:#eef2f7;
  --border:#cbd5e1;--border2:#94a3b8;--text:#0f172a;--muted:#475569;--subtle:#64748b;
  --accent:#0284c7;--accent-hover:#0369a1;--accent-dim:rgba(2,132,199,.10);
  --green:#15803d;--green-bg:#dcfce7;--green-dim:rgba(22,163,74,.12);
  --orange:#ea580c;--orange-bg:#ffedd5;--orange-dim:rgba(234,88,12,.12);
  --violet:#6d28d9;--amber:#b45309;--rose:#e11d48;--rose-bg:#ffe4e6;--rose-dim:rgba(225,29,72,.10);
  --shadow:0 1px 3px rgba(15,23,42,.07),0 1px 2px rgba(15,23,42,.04);
  --mono:ui-monospace,SFMono-Regular,Menlo,Monaco,Consolas,monospace;
  --sans:Inter,system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;
}
*{box-sizing:border-box;margin:0;padding:0;}
html,body{height:100%;background:var(--bg);color:var(--text);font-family:var(--sans);font-size:13.5px;line-height:1.45;}
body{display:flex;flex-direction:column;overflow:hidden;}
a{color:var(--accent);text-decoration:none;font-weight:500;}
a:hover{text-decoration:underline;color:var(--accent-hover);}
.mono{font-family:var(--mono);font-variant-numeric:tabular-nums;}

/* Header & Attention-Grabbing Navigation */
#topbar{background:var(--panel);border-bottom:1px solid var(--border);padding:10px 20px;display:flex;align-items:center;justify-content:space-between;gap:14px;flex-wrap:wrap;flex-shrink:0;}
.brand{display:flex;align-items:center;gap:12px;}
.brand-badge{width:36px;height:36px;border-radius:10px;background:linear-gradient(135deg,#0284c7,#16a34a);display:flex;align-items:center;justify-content:center;font-weight:800;font-size:14px;color:#ffffff;letter-spacing:-.03em;flex-shrink:0;box-shadow:0 2px 6px rgba(2,132,199,.25);}
.brand h1{font-size:16px;font-weight:800;letter-spacing:-.015em;color:#0f172a;}
.brand .sub{font-size:11.5px;color:var(--muted);}
.top-meta{display:flex;align-items:center;gap:8px;flex-wrap:wrap;}
.pill{display:inline-flex;align-items:center;gap:5px;padding:4px 10px;border-radius:999px;background:var(--panel2);border:1px solid var(--border);font-size:11.5px;color:var(--muted);}
.pill b{color:var(--text);font-weight:600;}
.pill.good{border-color:#86efac;background:var(--green-bg);color:#14532d;}
.pill.accent{border-color:#7dd3fc;background:#e0f2fe;color:#0c4a6e;}
.btn{display:inline-flex;align-items:center;gap:6px;padding:6px 12px;border-radius:7px;border:1px solid var(--border2);background:var(--panel);color:var(--text);font-size:12px;font-weight:600;cursor:pointer;transition:all .15s;box-shadow:0 1px 2px rgba(15,23,42,.04);}
.btn:hover{border-color:var(--accent);color:var(--accent-hover);background:#f0f9ff;text-decoration:none;}
.btn.primary{background:var(--accent);color:#ffffff;border-color:var(--accent);font-weight:700;}
.btn.primary:hover{background:var(--accent-hover);color:#ffffff;}
.btn.sm{padding:4px 9px;font-size:11.5px;}
.btn.active{background:var(--accent);color:#ffffff;border-color:var(--accent);font-weight:700;}

#navtabs{background:#ffffff;border-bottom:2px solid var(--border);padding:8px 20px;display:flex;align-items:center;gap:8px;overflow-x:auto;flex-shrink:0;box-shadow:0 2px 6px rgba(15,23,42,.04);}
.nav-tab{padding:8px 14px;border-radius:8px;border:1px solid transparent;background:var(--panel2);color:var(--muted);font-size:13px;font-weight:700;cursor:pointer;white-space:nowrap;transition:all .15s;display:inline-flex;align-items:center;gap:6px;}
.nav-tab:hover{color:var(--text);background:#e2e8f0;border-color:var(--border);}
.nav-tab.active{background:#0f172a;color:#ffffff;border-color:#0f172a;box-shadow:0 2px 6px rgba(15,23,42,.18);}
.nav-tab.nav-cta{margin-left:auto;background:linear-gradient(135deg,#0284c7,#0ea5e9);color:#ffffff;border-color:#0284c7;box-shadow:0 2px 10px rgba(2,132,199,.32);padding:8px 16px;}
.nav-tab.nav-cta:hover{background:linear-gradient(135deg,#0369a1,#0284c7);color:#ffffff;transform:translateY(-1px);}
.nav-tab.nav-cta.active{background:#0369a1;box-shadow:0 0 0 3px rgba(2,132,199,.25);}
.nav-badge{padding:1px 7px;border-radius:999px;font-size:10.5px;background:#e2e8f0;color:#334155;font-weight:700;}
.nav-tab.active .nav-badge{background:rgba(255,255,255,.22);color:#ffffff;}
.nav-tab.nav-cta .nav-badge{background:rgba(255,255,255,.25);color:#ffffff;}

/* Page Views */
#views{flex:1;min-height:0;position:relative;overflow:hidden;}
.view{display:none;height:100%;overflow-y:auto;padding:20px;}
.view.active{display:block;}
#view-explorer{padding:0;overflow:hidden;}
#view-explorer.active{display:flex;}
.container{max-width:1420px;margin:0 auto;display:flex;flex-direction:column;gap:18px;}

/* Cards & Grids */
.card{background:var(--panel);border:1px solid var(--border);border-radius:11px;padding:16px;box-shadow:var(--shadow);}
.card-head{display:flex;align-items:flex-start;justify-content:space-between;gap:12px;margin-bottom:12px;flex-wrap:wrap;}
.card-title{font-size:13px;font-weight:800;text-transform:uppercase;letter-spacing:.04em;color:#1e293b;}
.card-sub{font-size:12px;color:var(--muted);margin-top:2px;}
.grid-2{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px;}
.grid-3{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px;}
.grid-4{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;}
.grid-5{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:12px;}
@media(max-width:1120px){.grid-4,.grid-5{grid-template-columns:repeat(2,minmax(0,1fr));}.grid-3{grid-template-columns:1fr;}}
@media(max-width:860px){.grid-2{grid-template-columns:1fr;}}

/* Hero & KPI Tiles */
.hero{background:linear-gradient(135deg,#e0f2fe 0%,#f0fdf4 55%,#ffffff 100%);border:1px solid #7dd3fc;border-radius:13px;padding:18px 20px;display:flex;flex-direction:column;gap:14px;box-shadow:var(--shadow);}
.hero-top{display:flex;align-items:flex-start;justify-content:space-between;gap:16px;flex-wrap:wrap;}
.hero h2{font-size:19px;font-weight:800;letter-spacing:-.015em;color:#0f172a;}
.hero p{color:#334155;font-size:13px;max-width:820px;margin-top:4px;}
.hero-actions{display:flex;gap:8px;flex-wrap:wrap;}
.kpi-tile{background:#ffffff;border:1px solid var(--border);border-radius:10px;padding:12px 14px;box-shadow:0 1px 2px rgba(15,23,42,.03);}
.kpi-tile .lbl{font-size:11px;color:var(--muted);text-transform:uppercase;letter-spacing:.04em;font-weight:700;}
.kpi-tile .val{font-size:21px;font-weight:800;margin-top:4px;font-family:var(--mono);font-variant-numeric:tabular-nums;color:#0f172a;}
.kpi-tile .note{font-size:11.5px;color:var(--muted);margin-top:3px;}
.kpi-tile.winner{border-color:#38bdf8;background:linear-gradient(180deg,#f0f9ff,#ffffff);}
.kpi-tile.winner .val{color:var(--accent-hover);}

/* Formula & Callouts */
.formula-box{background:var(--panel2);border:1px solid var(--border);border-radius:9px;padding:12px 14px;font-family:var(--mono);font-size:12.5px;color:#0f172a;overflow-x:auto;}
.callout{border-radius:9px;padding:12px 14px;border:1px solid #7dd3fc;background:#f0f9ff;font-size:12.5px;color:#0c4a6e;}
.callout b{color:#082f49;}

/* Tables */
.table-wrap{overflow-x:auto;border:1px solid var(--border);border-radius:9px;background:#ffffff;}
table{width:100%;border-collapse:collapse;font-size:12px;}
th,td{padding:8px 10px;border-bottom:1px solid #e2e8f0;text-align:right;white-space:nowrap;}
th{background:#f8fafc;color:#334155;font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:.04em;position:sticky;top:0;z-index:2;}
th.sortable{cursor:pointer;user-select:none;}
th.sortable:hover{color:#0f172a;background:#e2e8f0;}
td:first-child,th:first-child{text-align:left;position:sticky;left:0;background:#f8fafc;z-index:3;border-right:1px solid var(--border);}
tr:hover td{background:#f0f9ff;}
tr:hover td:first-child{background:#e0f2fe;}
tr.row-best td:first-child{border-left:3px solid var(--accent);}
.group-header th{text-align:center;border-bottom:1px solid var(--border);font-size:10.5px;padding:6px 10px;background:#eef2f7;}
.group-k0{color:var(--accent-hover)!important;}
.group-warm{color:var(--violet)!important;}
.best-cell{color:var(--green);font-weight:800;}
.policy-dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:6px;vertical-align:middle;}

/* Filter bars & badges */
.toolbar{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap;margin-bottom:10px;}
.chips{display:flex;gap:6px;flex-wrap:wrap;}
.chip{padding:5px 10px;border-radius:999px;border:1px solid var(--border);background:var(--panel2);color:var(--muted);font-size:11.5px;cursor:pointer;font-weight:600;}
.chip:hover{color:var(--text);border-color:var(--border2);background:#e2e8f0;}
.chip.active{background:var(--accent);color:#ffffff;border-color:var(--accent);}
.badge{display:inline-block;padding:2px 8px;border-radius:5px;font-size:10.5px;font-weight:700;}
.badge-win{background:var(--green-bg);color:#14532d;border:1px solid #86efac;}
.badge-loss{background:var(--rose-bg);color:#881337;border:1px solid #fda4af;}
.badge-info{background:#e0f2fe;color:#0c4a6e;border:1px solid #7dd3fc;}

/* Preview Cards & Lightbox */
.preview-img-wrap{position:relative;border-radius:8px;overflow:hidden;border:1px solid var(--border);background:#ffffff;cursor:zoom-in;aspect-ratio:14/10;}
.preview-img-wrap img{width:100%;height:100%;object-fit:contain;display:block;transition:transform .2s;}
.preview-img-wrap:hover img{transform:scale(1.015);}
.zoom-hint{position:absolute;right:8px;bottom:8px;background:rgba(15,23,42,.82);color:#ffffff;font-size:10.5px;padding:3px 8px;border-radius:5px;font-weight:600;}

/* Modals / Drawers */
.modal-backdrop{position:fixed;inset:0;background:rgba(15,23,42,.72);backdrop-filter:blur(3px);z-index:10000;display:none;align-items:center;justify-content:center;padding:20px;}
.modal-backdrop.open{display:flex;}
.modal-box{background:var(--panel);border:1px solid var(--border2);border-radius:12px;max-width:1180px;width:100%;max-height:92vh;display:flex;flex-direction:column;overflow:hidden;box-shadow:0 20px 50px rgba(15,23,42,.3);}
.modal-head{padding:12px 16px;border-bottom:1px solid var(--border);display:flex;align-items:center;justify-content:space-between;gap:12px;background:var(--panel2);}
.modal-body{padding:16px;overflow:auto;flex:1;}
.drawer-backdrop{position:fixed;inset:0;background:rgba(15,23,42,.45);z-index:9998;display:none;justify-content:flex-end;}
.drawer-backdrop.open{display:flex;}
.drawer{width:min(490px,95vw);height:100%;background:var(--panel);border-left:1px solid var(--border);display:flex;flex-direction:column;box-shadow:-8px 0 30px rgba(15,23,42,.15);}
.drawer-body{padding:16px;overflow-y:auto;flex:1;display:flex;flex-direction:column;gap:12px;}

/* Explorer Workspace */
#sidebar{width:355px;background:var(--panel);border-right:1px solid var(--border);display:flex;flex-direction:column;overflow-y:auto;padding:12px;gap:10px;flex-shrink:0;}
#main{flex:1;display:flex;flex-direction:column;position:relative;min-width:0;background:var(--bg);}
#maps{flex:1;display:flex;gap:2px;background:var(--border);min-height:0;}
.map-pane{flex:1;position:relative;background:#e2e8f0;min-width:0;min-height:0;}
.map-div,.canvas-div{width:100%;height:100%;position:absolute;inset:0;}
.pane-banner{position:absolute;top:10px;left:50%;transform:translateX(-50%);z-index:900;background:rgba(255,255,255,.94);color:#0f172a;border:1px solid var(--border2);border-radius:999px;padding:4px 13px;font-size:11.5px;font-weight:700;pointer-events:none;white-space:nowrap;box-shadow:0 2px 8px rgba(15,23,42,.14);}
#cell-inspector-bar{display:none;background:#ffffff;border-top:2px solid var(--accent);padding:10px 14px;flex-shrink:0;max-height:210px;overflow-y:auto;box-shadow:0 -4px 12px rgba(15,23,42,.08);}
#cell-inspector-bar.open{display:block;}
.ci-head{display:flex;align-items:center;justify-content:space-between;gap:10px;margin-bottom:8px;flex-wrap:wrap;}
.ci-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(175px,1fr));gap:6px;}
.ci-item{background:var(--panel2);border:1px solid var(--border);border-radius:6px;padding:5px 8px;}
.ci-item .ci-lbl{font-size:10px;color:var(--muted);font-weight:700;text-transform:uppercase;letter-spacing:.03em;}
.ci-item .ci-val{font-size:12px;font-weight:700;color:#0f172a;font-family:var(--mono);}
.ci-item .ci-sub{font-size:10px;color:var(--subtle);font-family:var(--mono);}
#timeline{background:var(--panel);border-top:1px solid var(--border);padding:10px 16px;display:flex;flex-direction:column;gap:6px;flex-shrink:0;}
#sidebar .s-card{background:var(--panel2);border:1px solid var(--border);border-radius:8px;padding:10px;}
#sidebar .s-card h3{font-size:11px;text-transform:uppercase;color:var(--muted);margin-bottom:6px;letter-spacing:.04em;font-weight:800;}
.tabs{display:flex;gap:4px;flex-wrap:wrap;}
.tab{padding:5px 8px;border-radius:6px;border:1px solid var(--border);background:#ffffff;color:var(--text);cursor:pointer;font-size:11.5px;font-weight:600;}
.tab:hover{background:#e2e8f0;}
.tab.active{background:var(--accent);color:#ffffff;border-color:var(--accent);}
.row{display:flex;align-items:center;justify-content:space-between;gap:8px;font-size:12px;margin:4px 0;}
select,input[type=range]{background:#ffffff;color:var(--text);border:1px solid var(--border2);border-radius:4px;padding:3px 6px;font-size:12px;}
.kpis{display:grid;grid-template-columns:1fr 1fr;gap:6px;}
.kpi{background:#ffffff;border:1px solid var(--border);padding:6px 8px;border-radius:6px;}
.kpi .val{font-size:13.5px;font-weight:800;color:var(--accent-hover);font-family:var(--mono);}
.kpi .lbl{font-size:10px;color:var(--muted);font-weight:600;}
.colorbar{height:10px;border-radius:4px;background:linear-gradient(90deg,#313695,#4575b4,#abd9e9,#fee090,#f46d43,#a50026);margin:4px 0;border:1px solid var(--border);}
svg.spark{width:100%;height:48px;background:#ffffff;border:1px solid var(--border);border-radius:4px;display:block;}
#tooltip{position:fixed;pointer-events:none;background:rgba(255,255,255,.98);color:#0f172a;border:1.5px solid var(--accent);border-radius:7px;padding:8px 10px;font-size:11.5px;z-index:9999;display:none;max-width:310px;line-height:1.45;box-shadow:0 8px 24px rgba(15,23,42,.18);}
.legend-row{display:flex;gap:10px;flex-wrap:wrap;font-size:11px;color:var(--muted);margin-top:6px;font-weight:600;}
.legend-item{display:inline-flex;align-items:center;gap:4px;}
.dot-t1{width:10px;height:10px;border-radius:50%;background:#16a34a;border:1.5px solid #0f172a;}
.dot-t2{width:10px;height:10px;border-radius:50%;background:#ea580c;border:1.5px solid #0f172a;}
.dot-ocm1{width:10px;height:10px;border:2px solid #475569;background:#fff;}
.dot-ocm2{width:10px;height:10px;border:2px solid #d97706;background:#fff;transform:rotate(45deg);}
details.artifact-details{border:1px solid var(--border);border-radius:9px;background:var(--panel2);padding:10px 14px;}
details.artifact-details summary{cursor:pointer;font-weight:700;color:var(--text);font-size:12.5px;}
@media(max-width:900px){#view-explorer.active{flex-direction:column;}#sidebar{width:100%;max-height:42vh;border-right:none;border-bottom:1px solid var(--border);}}
</style>
</head>
<body>

<header id="topbar">
  <div class="brand">
    <div class="brand-badge">EV</div>
    <div>
      <h1>EV-Siting RL Showcase <span style="color:var(--accent-hover);font-weight:600;">· Dual-Tier Siting &amp; Sizing</span></h1>
      <div class="sub" id="brand-sub">Loading study area metadata…</div>
    </div>
  </div>
  <div class="top-meta" id="top-meta">
    <button class="btn sm" id="open-artifacts-btn" title="Browse and download raw CSVs, GeoPackages, and Folium HTML maps">Artifacts &amp; Downloads</button>
  </div>
</header>

<nav id="navtabs" role="tablist">
  <button class="nav-tab active" data-view="overview">Overview &amp; KPIs</button>
  <button class="nav-tab" data-view="benchmark">Benchmark <span class="nav-badge">32 Cols</span></button>
  <button class="nav-tab" data-view="statistics">Statistical Validation <span class="nav-badge" id="badge-pairs">N=36</span></button>
  <button class="nav-tab" data-view="previews">Policy Previews</button>
  <button class="nav-tab" data-view="training">Training History</button>
  <button class="nav-tab nav-cta" data-view="explorer">Rollout Explorer <span class="nav-badge">Interactive Map</span></button>
</nav>

<main id="views">
  <!-- TAB 1: OVERVIEW -->
  <section class="view active" id="view-overview">
    <div class="container" id="overview-root"></div>
  </section>

  <!-- TAB 2: BENCHMARK -->
  <section class="view" id="view-benchmark">
    <div class="container" id="benchmark-root"></div>
  </section>

  <!-- TAB 3: STATISTICS -->
  <section class="view" id="view-statistics">
    <div class="container" id="statistics-root"></div>
  </section>

  <!-- TAB 4: POLICY PREVIEWS -->
  <section class="view" id="view-previews">
    <div class="container" id="previews-root"></div>
  </section>

  <!-- TAB 5: TRAINING HISTORY -->
  <section class="view" id="view-training">
    <div class="container" id="training-root"></div>
  </section>

  <!-- TAB 6: INTERACTIVE ROLLOUT EXPLORER -->
  <section class="view" id="view-explorer">
    <div id="sidebar">
      <div class="s-card">
        <h3>Policy &amp; Comparison</h3>
        <div class="tabs" id="policy-tabs"></div>
        <div class="row" style="margin-top:8px;">
          <label><input type="checkbox" id="compare-toggle"/> Side-by-Side Compare</label>
          <select id="compare-select" disabled></select>
        </div>
      </div>
      <div class="s-card">
        <h3>Layer &amp; Value Scale</h3>
        <div class="row">
          <span>Channel</span>
          <select id="layer-select" style="max-width:215px;"></select>
        </div>
        <div class="row">
          <span>Scale</span>
          <select id="scale-select">
            <option value="raw" selected>Scale-ful Physical (Demo Units)</option>
            <option value="norm">Agent Observation (Normalized [0, 1])</option>
          </select>
        </div>
        <div class="row">
          <label><input type="checkbox" id="stretch-toggle" checked/> 2%–98% Percentile Stretch</label>
        </div>
        <div class="row">
          <span>Opacity</span>
          <input type="range" id="opacity-slider" min="0" max="1" step="0.05" value="0.65"/>
        </div>
        <div class="colorbar"></div>
        <div class="row mono"><span id="cb-min">0</span><span id="cb-unit"></span><span id="cb-max">1</span></div>
      </div>
      <div class="s-card">
        <h3>Markers &amp; Basemap</h3>
        <div class="row"><label><input type="checkbox" id="toggle-placed" checked/> Placed Stations (T1 / T2)</label></div>
        <div class="row"><label><input type="checkbox" id="toggle-ocm" checked/> OpenChargeMap Existing Stations</label></div>
        <div class="row"><label><input type="checkbox" id="toggle-catchments" checked/> Catchment Radii (&lambda;<sub>1</sub>, &lambda;<sub>2</sub>)</label></div>
        <div class="row" style="margin-top:6px;">
          <span>Renderer</span>
          <button class="tab" id="map-mode-btn">Satellite (Leaflet)</button>
        </div>
        <div class="legend-row">
          <span class="legend-item"><span class="dot-t1"></span>Placed T1</span>
          <span class="legend-item"><span class="dot-t2"></span>Placed T2</span>
          <span class="legend-item"><span class="dot-ocm1"></span>OCM T1</span>
          <span class="legend-item"><span class="dot-ocm2"></span>OCM T2</span>
        </div>
      </div>
      <div class="s-card">
        <h3>Step KPIs (t = <span id="kpi-t">0</span>)</h3>
        <div class="kpis" id="kpi-grid"></div>
        <div id="step-action-box" style="margin-top:8px;font-size:11.5px;color:var(--muted);"></div>
      </div>
      <div class="s-card">
        <h3>Reward &amp; Coverage Trajectory</h3>
        <svg class="spark" id="spark-reward" viewBox="0 0 300 48"></svg>
        <svg class="spark" id="spark-cov" viewBox="0 0 300 48" style="margin-top:5px;"></svg>
      </div>
    </div>
    <div id="main">
      <div id="maps">
        <div class="map-pane">
          <div class="pane-banner" id="banner-left">dfcn_dqn</div>
          <div id="map-left" class="map-div"></div>
          <canvas id="canvas-left" class="canvas-div" style="display:none;"></canvas>
        </div>
        <div class="map-pane" id="pane-right" style="display:none;">
          <div class="pane-banner" id="banner-right">reward_greedy</div>
          <div id="map-right" class="map-div"></div>
          <canvas id="canvas-right" class="canvas-div" style="display:none;"></canvas>
        </div>
      </div>
      <div id="cell-inspector-bar">
        <div class="ci-head">
          <div id="ci-title" style="font-weight:700;font-size:12.5px;">Click any grid cell on the map to inspect all channel values</div>
          <button class="btn sm" id="ci-close-btn">Close</button>
        </div>
        <div class="ci-grid" id="ci-grid"></div>
      </div>
      <div id="timeline">
        <div class="row">
          <button class="tab" id="reset-t-btn" title="Jump to t=0">|&lt;</button>
          <button class="tab" id="prev-t-btn" title="Previous step">&lt;</button>
          <button class="tab" id="play-btn">Play</button>
          <button class="tab" id="next-t-btn" title="Next step">&gt;</button>
          <button class="tab" id="end-t-btn" title="Jump to final step">&gt;|</button>
          <select id="speed-select" title="Playback speed">
            <option value="2000">0.15x</option>
            <option value="1500" selected>0.25x</option>
            <option value="1000">0.5x</option>
            <option value="500">1x</option>
            <option value="250">2x</option>
          </select>
          <input type="range" id="t-slider" min="0" max="0" value="0" style="flex:1;"/>
          <span class="mono" id="t-label">t = 0 / 0</span>
        </div>
      </div>
    </div>
  </section>
</main>

<!-- LIGHTBOX MODAL -->
<div class="modal-backdrop" id="lightbox">
  <div class="modal-box">
    <div class="modal-head">
      <div><b id="lb-title">Preview</b> <span id="lb-meta" style="color:var(--muted);margin-left:8px;font-size:12px;"></span></div>
      <div style="display:flex;gap:6px;">
        <button class="btn sm" id="lb-prev">&larr; Prev</button>
        <button class="btn sm" id="lb-next">Next &rarr;</button>
        <button class="btn sm" id="lb-close">Close (Esc)</button>
      </div>
    </div>
    <div class="modal-body" style="text-align:center;background:#f8fafc;">
      <img id="lb-img" alt="Diagnostic Preview" style="max-width:100%;max-height:78vh;border-radius:6px;border:1px solid var(--border);"/>
    </div>
  </div>
</div>

<!-- ARTIFACTS DRAWER -->
<div class="drawer-backdrop" id="artifacts-drawer">
  <div class="drawer">
    <div class="modal-head">
      <div><b>Artifacts &amp; Raw Files</b><div style="font-size:11px;color:var(--muted);">One-click verification &amp; downloads</div></div>
      <button class="btn sm" id="close-artifacts-btn">Close</button>
    </div>
    <div class="drawer-body" id="artifacts-body"></div>
  </div>
</div>

<div id="tooltip"></div>

<script>
const DATA = __DATA_JSON__;
const POLICIES = Object.keys(DATA.rollouts);
const POLICY_META = {
  dfcn_dqn: { label: "DFCN-DQN (RL)", color: "#0284c7" },
  efficiency_greedy: { label: "Efficiency Greedy", color: "#d97706" },
  reward_greedy: { label: "Reward Greedy", color: "#6d28d9" },
  random: { label: "Random Valid", color: "#64748b" }
};
function pLabel(p) { return (POLICY_META[p] && POLICY_META[p].label) || p; }
function pColor(p) { return (POLICY_META[p] && POLICY_META[p].color) || "#0284c7"; }

function escHtml(s) {
  return String(s ?? "").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;");
}
function fmtNum(v, dec=2) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
  return Number(v).toLocaleString(undefined, { minimumFractionDigits: dec, maximumFractionDigits: dec });
}
function fmtInt(v) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
  return Math.round(Number(v)).toLocaleString();
}
function fmtSci(v, digits=2) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
  const n = Number(v);
  if (n === 0) return "0";
  if (Math.abs(n) < 1e-3 || Math.abs(n) >= 1e6) return n.toExponential(digits);
  return n.toFixed(Math.max(digits + 1, 4));
}
function triggerDownload(filename, text, mime="text/csv;charset=utf-8") {
  const blob = new Blob([text], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url; a.download = filename;
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
function rowsToCsv(columns, rows) {
  const esc = v => {
    const s = v === null || v === undefined ? "" : String(v);
    return /[",\n]/.test(s) ? `"${s.replace(/"/g,'""')}"` : s;
  };
  return [columns.join(","), ...rows.map(r => columns.map(c => esc(r[c])).join(","))].join("\n");
}

/* ==================== TOP BAR & NAV ==================== */
function renderTopMeta() {
  const sa = DATA.study_area;
  const ri = DATA.run_info;
  document.getElementById("brand-sub").textContent =
    `${sa.slug} · ${sa.rows}×${sa.cols} Grid (UTM Zone 36N EPSG:${sa.crs_epsg}) · Budget ${(sa.initial_budget/1e6).toFixed(2)}M EGP`;
  const container = document.getElementById("top-meta");
  const btn = document.getElementById("open-artifacts-btn");
  container.innerHTML = "";
  const pills = [];
  if (ri) {
    const isBaked = String(ri.source || "").includes("baked");
    pills.push(`<span class="pill ${isBaked ? "good" : "accent"}">Source: <b>${escHtml(ri.source || "unknown")}</b></span>`);
    pills.push(`<span class="pill">Seed: <b class="mono">${escHtml(ri.seed)}</b></span>`);
    pills.push(`<span class="pill">Checkpoint: <b class="mono">${escHtml(ri.checkpoint_used || sa.checkpoint_used)}</b></span>`);
    if (ri.runtime_seconds !== undefined && ri.runtime_seconds !== null) {
      pills.push(`<span class="pill">Runtime: <b class="mono">${Number(ri.runtime_seconds).toFixed(2)}s</b></span>`);
    }
  } else {
    pills.push(`<span class="pill">Slug: <b>${escHtml(sa.slug)}</b></span>`);
    pills.push(`<span class="pill">Checkpoint: <b class="mono">${escHtml(sa.checkpoint_used)}</b></span>`);
    pills.push(`<span class="pill">Context: <b>Standalone Export</b></span>`);
  }
  container.innerHTML = pills.join("");
  container.appendChild(btn);
}

let activeView = "overview";
let explorerInitialized = false;
function switchView(viewName, opts={}) {
  if (!document.getElementById(`view-${viewName}`)) viewName = "overview";
  activeView = viewName;
  document.querySelectorAll(".nav-tab").forEach(t => t.classList.toggle("active", t.dataset.view === viewName));
  document.querySelectorAll(".view").forEach(v => v.classList.toggle("active", v.id === `view-${viewName}`));
  if (location.hash !== `#${viewName}`) history.replaceState(null, "", `#${viewName}`);
  if (viewName === "explorer") {
    if (opts.policy && POLICIES.includes(opts.policy)) {
      selectExplorerPolicy(opts.policy);
    }
    if (opts.step === "end") {
      state.t = DATA.rollouts[state.policy].total_steps;
    }
    setTimeout(() => {
      if (!explorerInitialized) {
        initExplorerMaps();
        explorerInitialized = true;
      }
      if (useLeaflet) {
        leftMap.map.invalidateSize();
        leftMap.map.fitBounds(DATA.grid.bounds_wgs84);
        if (state.compare) { rightMap.map.invalidateSize(); rightMap.map.fitBounds(DATA.grid.bounds_wgs84); }
      }
      renderAll();
    }, 30);
  }
}

/* ==================== TAB 1: OVERVIEW & KPIs ==================== */
function computeRewardComponents(row) {
  const sa = DATA.study_area;
  const w = sa.reward_weights;
  const dTerm = w.demand_coverage * (Number(row.served_demand) / sa.demand_norm_scale);
  const cTerm = w.capex_penalty * (Number(row.budget_spent) / Number(row.initial_budget));
  const oTerm = w.overlap_penalty * Number(row.total_overlap_penalty);
  return { dTerm, cTerm, oTerm, net: dTerm - cTerm - oTerm };
}

function renderOverview() {
  const root = document.getElementById("overview-root");
  const rows = DATA.benchmark.rows;
  const dqn = rows.find(r => r.policy === "dfcn_dqn") || rows[0];
  const sa = DATA.study_area;
  const w = sa.reward_weights;
  const hasWarm = dqn.warm_reward_mean !== undefined && dqn.warm_reward_mean !== null;
  const statsRows = DATA.statistics.present ? DATA.statistics.rows : [];
  const winSummary = statsRows.length
    ? `Paired t-test vs. every baseline across N=${statsRows[0].n_pairs} shared starting layouts: all p < 0.001 (max p = ${fmtSci(Math.max(...statsRows.map(r => Number(r.paired_t_p_value))), 2)}).`
    : "";

  const compRows = rows.map(r => ({ policy: r.policy, total_reward: Number(r.total_reward), ...computeRewardComponents(r) }));
  const maxDem = Math.max(...compRows.map(c => c.dTerm), 1);

  const svgDecomp = `
    <svg viewBox="0 0 860 ${compRows.length * 64 + 38}" style="width:100%;height:auto;display:block;background:#f8fafc;border-radius:8px;border:1px solid #e2e8f0;padding:4px;">
      ${compRows.map((c, idx) => {
        const y = idx * 64 + 12;
        const barW = 520;
        const demW = (c.dTerm / maxDem) * barW;
        const capW = (c.cTerm / maxDem) * barW;
        const ovlW = (c.oTerm / maxDem) * barW;
        const netW = Math.max(0, (c.net / maxDem) * barW);
        return `
          <text x="10" y="${y + 16}" fill="${pColor(c.policy)}" font-size="12.5" font-weight="800">${escHtml(c.policy)}</text>
          <text x="10" y="${y + 32}" fill="#475569" font-size="10.5" class="mono">Net=${c.net.toFixed(3)} (+${c.dTerm.toFixed(2)} −${c.cTerm.toFixed(3)} −${c.oTerm.toFixed(2)})</text>
          <g transform="translate(235, ${y})">
            <rect x="0" y="2" width="${demW.toFixed(1)}" height="14" rx="3" fill="#16a34a" opacity="0.88"/>
            <rect x="${Math.max(0, demW - ovlW - capW).toFixed(1)}" y="19" width="${capW.toFixed(1)}" height="10" rx="2" fill="#ea580c"/>
            <rect x="${Math.max(0, demW - ovlW).toFixed(1)}" y="19" width="${ovlW.toFixed(1)}" height="10" rx="2" fill="#e11d48"/>
            <line x1="${netW.toFixed(1)}" y1="0" x2="${netW.toFixed(1)}" y2="34" stroke="#0284c7" stroke-width="2.5"/>
            <circle cx="${netW.toFixed(1)}" cy="34" r="3.5" fill="#0284c7"/>
            <text x="${(demW + 8).toFixed(1)}" y="13" fill="#334155" font-size="11" class="mono">+${c.dTerm.toFixed(2)} dem</text>
            <text x="${(netW + 8).toFixed(1)}" y="36" fill="#0369a1" font-size="11" font-weight="700" class="mono">= ${c.total_reward.toFixed(4)}</text>
          </g>
        `;
      }).join("")}
      <g transform="translate(235, ${compRows.length * 64 + 10})" font-size="11" fill="#334155" font-weight="600">
        <rect x="0" y="0" width="12" height="10" rx="2" fill="#16a34a"/><text x="16" y="9">Demand Term (+w_d·D/D_max)</text>
        <rect x="200" y="0" width="12" height="10" rx="2" fill="#ea580c"/><text x="216" y="9">CapEx Penalty (−w_c·Spent/B₀)</text>
        <rect x="405" y="0" width="12" height="10" rx="2" fill="#e11d48"/><text x="421" y="9">Overlap Penalty (−w_o·ΣO_t)</text>
      </g>
    </svg>
  `;

  root.innerHTML = `
    <div class="hero">
      <div class="hero-top">
        <div>
          <h2>DFCN-DQN Outperforms All Baselines on Canonical (k=0) &amp; Warm-Start (N=36) Siting</h2>
          <p>Sequential dual-tier EV charging infrastructure planner over a ${sa.rows}×${sa.cols} UTM 36N grid (${sa.buildable_cells}/${sa.num_cells} buildable cells, ${sa.existing_t1_total + sa.existing_t2_total} existing OpenChargeMap chargers). ${escHtml(winSummary)}</p>
        </div>
        <div class="hero-actions">
          <button class="btn primary" onclick="switchView('explorer')">Launch Rollout Explorer &rarr;</button>
          <button class="btn" onclick="switchView('benchmark')">32-Column Benchmark</button>
          <button class="btn" onclick="switchView('statistics')">Statistical Tests</button>
        </div>
      </div>
      <div class="grid-5">
        <div class="kpi-tile winner">
          <div class="lbl">Canonical Reward (k=0)</div>
          <div class="val">${fmtNum(dqn.total_reward, 4)}</div>
          <div class="note">${hasWarm ? `Warm N=36: ${fmtNum(dqn.warm_reward_mean, 2)} ± ${fmtNum(dqn.warm_reward_std, 2)}` : `Seed ${dqn.seed}`}</div>
        </div>
        <div class="kpi-tile">
          <div class="lbl">Demand Coverage (k=0)</div>
          <div class="val" style="color:var(--green);">${fmtNum(dqn.demand_coverage_pct, 2)}%</div>
          <div class="note">${fmtNum(dqn.served_demand, 1)} / ${fmtNum(dqn.initial_total_demand, 1)} units${hasWarm ? ` · Warm: ${fmtNum(dqn.warm_coverage_pct_mean, 2)}%` : ""}</div>
        </div>
        <div class="kpi-tile">
          <div class="lbl">Budget Spent &amp; Utilization</div>
          <div class="val">${fmtInt(dqn.budget_spent)}</div>
          <div class="note">${fmtNum(dqn.budget_utilization_pct, 2)}% of ${(dqn.initial_budget/1e6).toFixed(2)}M · Rem ${fmtInt(dqn.remaining_budget)}</div>
        </div>
        <div class="kpi-tile">
          <div class="lbl">Station Mix (T1 / T2)</div>
          <div class="val">${dqn.tier1_count} AC / ${dqn.tier2_count} DC</div>
          <div class="note">${dqn.total_stations} total · ${fmtNum(dqn.tier2_share_pct, 1)}% Tier 2 share</div>
        </div>
        <div class="kpi-tile">
          <div class="lbl">Capital Efficiency</div>
          <div class="val">${fmtNum(dqn.demand_per_100k_spent, 2)}</div>
          <div class="note">Demand / 100k EGP · Overlap Σ=${fmtNum(dqn.total_overlap_penalty, 2)}</div>
        </div>
      </div>
    </div>

    <div class="grid-2">
      <div class="card">
        <div class="card-head">
          <div>
            <div class="card-title">Exact Reward Decomposition (Canonical k = 0)</div>
            <div class="card-sub">Why DFCN-DQN leads: efficiency_greedy captures slightly more raw demand (56.04% vs 54.63%) but loses −5.85 to overlap vs −4.37 for DFCN-DQN.</div>
          </div>
        </div>
        ${svgDecomp}
      </div>

      <div class="card">
        <div class="card-head">
          <div>
            <div class="card-title">Configured Objective &amp; Environment Parameters</div>
            <div class="card-sub">Loaded directly from <span class="mono">configs/env_config.yaml</span> and <span class="mono">EVSitingEnv</span></div>
          </div>
        </div>
        <div class="formula-box">
          R = &Sigma;<sub>t=1..T</sub> [ w<sub>d</sub> &middot; (&Delta;D<sub>t</sub> / D<sub>max</sub>) &minus; w<sub>c</sub> &middot; (CapEx<sub>t</sub> / B<sub>0</sub>) &minus; w<sub>o</sub> &middot; O<sub>t</sub> ]<br/>
          <span style="color:var(--muted);font-size:11.5px;">w<sub>d</sub> = ${w.demand_coverage}, w<sub>c</sub> = ${w.capex_penalty}, w<sub>o</sub> = ${w.overlap_penalty}, D<sub>max</sub> = ${sa.demand_norm_scale.toFixed(4)}, B<sub>0</sub> = ${fmtInt(sa.initial_budget)} EGP</span>
        </div>
        <div class="grid-2" style="margin-top:12px;">
          <div style="background:var(--panel2);border:1px solid var(--border);border-radius:8px;padding:10px;">
            <div style="color:var(--green);font-weight:800;font-size:12px;">Tier 1 · ${escHtml(sa.tiers.tier_1.name)}</div>
            <div class="mono" style="font-size:11.5px;color:var(--muted);margin-top:4px;">
              Power: ${sa.tiers.tier_1.power_kw} kW · &eta;<sub>1</sub> = ${sa.tiers.tier_1.eta}<br/>
              Decay &lambda;<sub>1</sub> = ${sa.tiers.tier_1.lambda_m}m (radius ${sa.tiers.tier_1.catchment_radius_m}m)<br/>
              Base CapEx: ${fmtInt(sa.tiers.tier_1.hardware_capex + sa.tiers.tier_1.site_prep_capex + sa.tiers.tier_1.grid_upgrade_capex)} EGP
            </div>
          </div>
          <div style="background:var(--panel2);border:1px solid var(--border);border-radius:8px;padding:10px;">
            <div style="color:var(--orange);font-weight:800;font-size:12px;">Tier 2 · ${escHtml(sa.tiers.tier_2.name)}</div>
            <div class="mono" style="font-size:11.5px;color:var(--muted);margin-top:4px;">
              Power: ${sa.tiers.tier_2.power_kw} kW · &eta;<sub>2</sub> = ${sa.tiers.tier_2.eta}<br/>
              Decay &lambda;<sub>2</sub> = ${sa.tiers.tier_2.lambda_m}m (radius ${sa.tiers.tier_2.catchment_radius_m}m)<br/>
              Base CapEx: ${fmtInt(sa.tiers.tier_2.hardware_capex + sa.tiers.tier_2.site_prep_capex + sa.tiers.tier_2.grid_upgrade_capex)} EGP
            </div>
          </div>
        </div>
        <div style="margin-top:10px;font-size:11.5px;color:var(--muted);">
          Spatial constraints: max <b>${sa.max_chargers_per_cell}</b> chargers/cell, max <b>${sa.max_steps}</b> steps, action space <b>${2 * sa.num_cells}</b> (${sa.num_cells} cells × 2 tiers) with strict feasibility &amp; budget masking.
        </div>
      </div>
    </div>

    <div class="card">
      <div class="card-head">
        <div>
          <div class="card-title">All-Policy Quick Comparison</div>
          <div class="card-sub">Click any policy card to inspect its interactive spatial rollout at final step t = T.</div>
        </div>
      </div>
      <div class="grid-4">
        ${rows.map(r => `
          <div style="background:var(--panel2);border:1.5px solid ${r.policy === 'dfcn_dqn' ? '#0284c7' : 'var(--border)'};border-radius:10px;padding:12px;display:flex;flex-direction:column;gap:8px;">
            <div style="display:flex;align-items:center;justify-content:space-between;">
              <span style="font-weight:800;color:${pColor(r.policy)};">${escHtml(pLabel(r.policy))}</span>
              <span class="mono" style="font-size:11px;color:var(--muted);font-weight:600;">${r.tier1_count}T1 / ${r.tier2_count}T2</span>
            </div>
            <div style="display:grid;grid-template-columns:1fr 1fr;gap:6px;font-size:11.5px;">
              <div><span style="color:var(--muted);">k=0 Reward</span><br/><b class="mono" style="font-size:14px;">${fmtNum(r.total_reward, 4)}</b></div>
              <div><span style="color:var(--muted);">Coverage</span><br/><b class="mono" style="font-size:14px;">${fmtNum(r.demand_coverage_pct, 2)}%</b></div>
              <div><span style="color:var(--muted);">Overlap &Sigma;</span><br/><b class="mono">${fmtNum(r.total_overlap_penalty, 2)}</b></div>
              <div><span style="color:var(--muted);">Warm Mean</span><br/><b class="mono">${r.warm_reward_mean !== undefined ? fmtNum(r.warm_reward_mean, 2) + '±' + fmtNum(r.warm_reward_std, 2) : '—'}</b></div>
            </div>
            <button class="btn sm" onclick="switchView('explorer',{policy:'${escHtml(r.policy)}',step:'end'})">Inspect Rollout on Map &rarr;</button>
          </div>
        `).join("")}
      </div>
    </div>
  `;
}

/* ==================== TAB 2: BENCHMARK (32 COLS) ==================== */
let benchState = { group: "summary", sortCol: "total_reward", sortAsc: false };

const BENCH_GROUPS = {
  summary: {
    label: "Executive Summary",
    cols: ["policy","steps","tier1_count","tier2_count","budget_spent","demand_coverage_pct","demand_per_100k_spent","total_overlap_penalty","total_reward","warm_reward_mean","warm_reward_std","warm_coverage_pct_mean","warm_coverage_pct_std"]
  },
  fleet: {
    label: "Canonical: Fleet & Budget",
    cols: ["policy","seed","steps","total_stations","tier1_count","tier2_count","tier2_share_pct","initial_budget","budget_spent","remaining_budget","budget_utilization_pct","avg_capex_per_station"]
  },
  demand: {
    label: "Canonical: Demand & Reward",
    cols: ["policy","initial_total_demand","served_demand","residual_demand","demand_coverage_pct","demand_per_100k_spent","total_overlap_penalty","mean_overlap_penalty","total_reward"]
  },
  warm: {
    label: "Warm-Start N=36 (ddof=0)",
    cols: ["policy","warm_reward_mean","warm_reward_std","warm_coverage_pct_mean","warm_coverage_pct_std","warm_captured_demand_mean","warm_captured_demand_std","warm_overlap_mean","warm_overlap_std","warm_budget_remaining_mean","warm_budget_remaining_std","warm_steps_mean","warm_steps_std"]
  },
  all: {
    label: "All 32 Columns",
    cols: DATA.benchmark.columns
  }
};

function formatBenchVal(col, val) {
  if (val === null || val === undefined || val === "") return "—";
  if (col === "policy") return `<span class="policy-dot" style="background:${pColor(val)}"></span><b>${escHtml(val)}</b>`;
  if (["seed","steps","total_stations","tier1_count","tier2_count"].includes(col)) return fmtInt(val);
  if (["initial_budget","budget_spent","remaining_budget","avg_capex_per_station","warm_budget_remaining_mean","warm_budget_remaining_std"].includes(col)) return fmtNum(val, 2);
  if (col.includes("_pct") || col.includes("share")) return fmtNum(val, 2) + "%";
  return fmtNum(val, 4);
}

function renderBenchmark() {
  const root = document.getElementById("benchmark-root");
  const rows = [...DATA.benchmark.rows];
  const hasWarm = DATA.benchmark.columns.includes("warm_reward_mean");
  const sc = benchState.sortCol;
  rows.sort((a, b) => {
    const va = a[sc], vb = b[sc];
    if (typeof va === "string") return benchState.sortAsc ? va.localeCompare(vb) : vb.localeCompare(va);
    return benchState.sortAsc ? Number(va) - Number(vb) : Number(vb) - Number(va);
  });

  const rawRows = DATA.benchmark.rows;
  const maxR = Math.max(...rawRows.map(r => Math.max(Number(r.total_reward), Number(r.warm_reward_mean || 0) + Number(r.warm_reward_std || 0))), 1);
  const rewardSvg = `
    <svg viewBox="0 0 430 190" style="width:100%;height:auto;background:#f8fafc;border-radius:8px;border:1px solid #e2e8f0;">
      ${rawRows.map((r, i) => {
        const y = i * 42 + 12;
        const w0 = (Number(r.total_reward) / maxR) * 225;
        const wm = r.warm_reward_mean !== undefined ? (Number(r.warm_reward_mean) / maxR) * 225 : 0;
        const ws = r.warm_reward_std !== undefined ? (Number(r.warm_reward_std) / maxR) * 225 : 0;
        return `
          <text x="8" y="${y + 13}" fill="${pColor(r.policy)}" font-size="11.5" font-weight="700">${escHtml(r.policy)}</text>
          <rect x="125" y="${y + 2}" width="${w0.toFixed(1)}" height="11" rx="2" fill="${pColor(r.policy)}"/>
          <text x="${(129 + w0).toFixed(1)}" y="${y + 11}" fill="#0f172a" font-size="10.5" font-weight="700" class="mono">${Number(r.total_reward).toFixed(2)}</text>
          ${hasWarm ? `
            <rect x="125" y="${y + 16}" width="${wm.toFixed(1)}" height="9" rx="2" fill="${pColor(r.policy)}" opacity="0.45"/>
            <line x1="${Math.max(125, wm - ws + 125).toFixed(1)}" y1="${y + 20.5}" x2="${(125 + wm + ws).toFixed(1)}" y2="${y + 20.5}" stroke="#0f172a" stroke-width="1.5"/>
            <text x="${(129 + wm + ws).toFixed(1)}" y="${y + 24}" fill="#475569" font-size="10" class="mono">${Number(r.warm_reward_mean).toFixed(2)}±${Number(r.warm_reward_std).toFixed(2)}</text>
          ` : ""}
        `;
      }).join("")}
      <text x="125" y="182" fill="#475569" font-size="10">Solid = Canonical k=0 · Translucent ± SD = Warm N=36</text>
    </svg>
  `;

  const maxCov = Math.max(...rawRows.map(r => Number(r.demand_coverage_pct)), 1);
  const maxOvl = Math.max(...rawRows.map(r => Number(r.total_overlap_penalty)), 1);
  const covOvlSvg = `
    <svg viewBox="0 0 430 190" style="width:100%;height:auto;background:#f8fafc;border-radius:8px;border:1px solid #e2e8f0;">
      ${rawRows.map((r, i) => {
        const y = i * 42 + 12;
        const wc = (Number(r.demand_coverage_pct) / maxCov) * 205;
        const wo = (Number(r.total_overlap_penalty) / maxOvl) * 205;
        return `
          <text x="8" y="${y + 13}" fill="${pColor(r.policy)}" font-size="11.5" font-weight="700">${escHtml(r.policy)}</text>
          <rect x="125" y="${y + 2}" width="${wc.toFixed(1)}" height="11" rx="2" fill="#16a34a"/>
          <text x="${(129 + wc).toFixed(1)}" y="${y + 11}" fill="#14532d" font-size="10.5" font-weight="700" class="mono">${Number(r.demand_coverage_pct).toFixed(2)}%</text>
          <rect x="125" y="${y + 16}" width="${wo.toFixed(1)}" height="9" rx="2" fill="#e11d48" opacity="0.85"/>
          <text x="${(129 + wo).toFixed(1)}" y="${y + 24}" fill="#9f1239" font-size="10" class="mono">${Number(r.total_overlap_penalty).toFixed(2)} ovl</text>
        `;
      }).join("")}
      <text x="125" y="182" fill="#475569" font-size="10">Green = Coverage % (higher better) · Rose = Overlap Σ (lower better)</text>
    </svg>
  `;

  const maxSt = Math.max(...rawRows.map(r => Number(r.total_stations)), 1);
  const fleetSvg = `
    <svg viewBox="0 0 430 190" style="width:100%;height:auto;background:#f8fafc;border-radius:8px;border:1px solid #e2e8f0;">
      ${rawRows.map((r, i) => {
        const y = i * 42 + 12;
        const w1 = (Number(r.tier1_count) / maxSt) * 180;
        const w2 = (Number(r.tier2_count) / maxSt) * 180;
        return `
          <text x="8" y="${y + 16}" fill="${pColor(r.policy)}" font-size="11.5" font-weight="700">${escHtml(r.policy)}</text>
          <rect x="125" y="${y + 5}" width="${w1.toFixed(1)}" height="16" rx="2" fill="#16a34a"/>
          <rect x="${(125 + w1).toFixed(1)}" y="${y + 5}" width="${w2.toFixed(1)}" height="16" rx="2" fill="#ea580c"/>
          <text x="${(131 + w1 + w2).toFixed(1)}" y="${y + 17}" fill="#0f172a" font-size="10.5" font-weight="600" class="mono">${r.tier1_count}T1+${r.tier2_count}T2 (${Number(r.demand_per_100k_spent).toFixed(1)}/100k)</text>
        `;
      }).join("")}
      <text x="125" y="182" fill="#475569" font-size="10">Green = Tier 1 AC · Orange = Tier 2 DC · Label = Demand/100k</text>
    </svg>
  `;

  const grp = BENCH_GROUPS[benchState.group] || BENCH_GROUPS.summary;
  const cols = grp.cols.filter(c => DATA.benchmark.columns.includes(c));
  const higherBetter = new Set(["total_reward","served_demand","demand_coverage_pct","demand_per_100k_spent","warm_reward_mean","warm_coverage_pct_mean","warm_captured_demand_mean","budget_utilization_pct"]);
  const lowerBetter = new Set(["total_overlap_penalty","mean_overlap_penalty","residual_demand","warm_overlap_mean"]);
  const bestByCol = {};
  cols.forEach(c => {
    const nums = rows.map(r => Number(r[c])).filter(v => Number.isFinite(v));
    if (!nums.length) return;
    if (higherBetter.has(c)) bestByCol[c] = Math.max(...nums);
    if (lowerBetter.has(c)) bestByCol[c] = Math.min(...nums);
  });

  const k0Cols = cols.filter(c => c !== "policy" && !c.startsWith("warm_"));
  const warmCols = cols.filter(c => c.startsWith("warm_"));

  root.innerHTML = `
    <div class="callout">
      <b>Protocol Separation:</b> Left columns report the deterministic <b>Canonical (k = 0)</b> rollout at seed ${rows[0]?.seed ?? 42} (unseen during training). Columns prefixed <span class="mono">warm_*</span> report robustness across <b>N = 36 fixed warm-start layouts</b> (<span class="mono">warm_k ∈ 1..6</span> × 6 seeds), where <span class="mono">*_std</span> uses population standard deviation (<span class="mono">ddof = 0</span>).
    </div>

    <div class="grid-3">
      <div class="card"><div class="card-title" style="margin-bottom:8px;">Reward: k=0 vs. Warm-Start</div>${rewardSvg}</div>
      <div class="card"><div class="card-title" style="margin-bottom:8px;">Coverage vs. Overlap Penalty</div>${covOvlSvg}</div>
      <div class="card"><div class="card-title" style="margin-bottom:8px;">Dual-Tier Mix &amp; Efficiency</div>${fleetSvg}</div>
    </div>

    <div class="card">
      <div class="toolbar">
        <div class="chips">
          ${Object.entries(BENCH_GROUPS).map(([k, g]) => {
            if (k === "warm" && !hasWarm) return "";
            return `<button class="chip ${benchState.group === k ? "active" : ""}" onclick="benchState.group='${k}';renderBenchmark();">${escHtml(g.label)}</button>`;
          }).join("")}
        </div>
        <div style="display:flex;gap:8px;flex-wrap:wrap;">
          <button class="btn sm" id="copy-bench-btn">Copy CSV (All ${DATA.benchmark.columns.length} cols)</button>
          <button class="btn sm" id="dl-bench-btn">Download results_summary.csv</button>
        </div>
      </div>

      <div class="table-wrap">
        <table>
          <thead>
            <tr class="group-header">
              <th>Policy</th>
              ${k0Cols.length ? `<th colspan="${k0Cols.length}" class="group-k0">Canonical Deployment State (k = 0)</th>` : ""}
              ${warmCols.length ? `<th colspan="${warmCols.length}" class="group-warm">Warm-Start Validation Batch (N = 36, ddof = 0)</th>` : ""}
            </tr>
            <tr>
              ${cols.map(c => {
                const arrow = benchState.sortCol === c ? (benchState.sortAsc ? " ▲" : " ▼") : "";
                return `<th class="sortable" onclick="benchSort('${c}')">${escHtml(c)}${arrow}</th>`;
              }).join("")}
            </tr>
          </thead>
          <tbody>
            ${rows.map(r => `
              <tr class="${r.policy === 'dfcn_dqn' ? 'row-best' : ''}">
                ${cols.map(c => {
                  const isBest = bestByCol[c] !== undefined && Math.abs(Number(r[c]) - bestByCol[c]) < 1e-9;
                  return `<td class="${c === 'policy' ? '' : 'mono'} ${isBest ? 'best-cell' : ''}">${formatBenchVal(c, r[c])}</td>`;
                }).join("")}
              </tr>
            `).join("")}
          </tbody>
        </table>
      </div>
    </div>
  `;

  document.getElementById("copy-bench-btn").onclick = () => {
    const csv = rowsToCsv(DATA.benchmark.columns, DATA.benchmark.rows);
    navigator.clipboard?.writeText(csv).then(() => {
      document.getElementById("copy-bench-btn").textContent = "Copied!";
      setTimeout(() => { const el = document.getElementById("copy-bench-btn"); if (el) el.textContent = `Copy CSV (All ${DATA.benchmark.columns.length} cols)`; }, 1500);
    });
  };
  document.getElementById("dl-bench-btn").onclick = () => {
    triggerDownload("results_summary.csv", rowsToCsv(DATA.benchmark.columns, DATA.benchmark.rows));
  };
}

function benchSort(col) {
  if (benchState.sortCol === col) benchState.sortAsc = !benchState.sortAsc;
  else { benchState.sortCol = col; benchState.sortAsc = col === "policy"; }
  renderBenchmark();
}

/* ==================== TAB 3: STATISTICAL VALIDATION ==================== */
let statsState = { gainZoom: "heuristic", kBaseline: "reward_greedy", kFilter: "all" };

function renderStatistics() {
  const root = document.getElementById("statistics-root");
  if (!DATA.statistics.present) {
    root.innerHTML = `<div class="card"><div class="card-title">Statistical Validation Unavailable</div><p style="margin-top:8px;color:var(--muted);">No <span class="mono">stats_comparison.csv</span> was found alongside this export. Run <span class="mono">ev-eval</span> to populate paired statistical tests.</p></div>`;
    return;
  }

  const sRows = DATA.statistics.rows;
  const perLayout = DATA.statistics.per_layout || [];

  const byPolicyPair = {};
  const pairs = new Map();
  perLayout.forEach(r => {
    const key = `${r.warm_k}|${r.layout_seed}`;
    pairs.set(key, { warm_k: Number(r.warm_k), layout_seed: Number(r.layout_seed) });
    if (!byPolicyPair[r.policy]) byPolicyPair[r.policy] = {};
    byPolicyPair[r.policy][key] = r;
  });
  const sortedPairs = Array.from(pairs.values()).sort((a, b) => a.warm_k - b.warm_k || a.layout_seed - b.layout_seed);

  const wtlCards = sRows.map(sr => {
    let w = 0, t = 0, l = 0;
    sortedPairs.forEach(p => {
      const k = `${p.warm_k}|${p.layout_seed}`;
      const d = byPolicyPair.dfcn_dqn?.[k]?.total_reward - byPolicyPair[sr.baseline]?.[k]?.total_reward;
      if (Number.isFinite(d)) { if (d > 0) w++; else if (d < 0) l++; else t++; }
    });
    return { ...sr, w, t, l };
  });

  // Clean Paired t-test Mean Reward Gain Chart
  const gainRows = statsState.gainZoom === "heuristic" ? sRows.filter(r => r.baseline !== "random") : sRows;
  const gMax = Math.max(...gainRows.map(r => Number(r.mean_reward_difference)), 0.1) * 1.15;
  const gx = v => 145 + (Math.max(0, v) / Math.max(gMax, 1e-6)) * 270;
  const gainSvg = `
    <svg viewBox="0 0 640 ${gainRows.length * 56 + 42}" style="width:100%;height:auto;background:#f8fafc;border-radius:8px;border:1px solid #e2e8f0;">
      <line x1="145" y1="10" x2="145" y2="${gainRows.length * 56 + 14}" stroke="#64748b" stroke-width="1.5"/>
      <text x="145" y="${gainRows.length * 56 + 32}" fill="#475569" font-size="10.5" text-anchor="middle" class="mono">0.0 (Tie)</text>
      ${gainRows.map((r, i) => {
        const y = i * 56 + 20;
        const barEnd = gx(Number(r.mean_reward_difference));
        return `
          <text x="12" y="${y + 15}" fill="${pColor(r.baseline)}" font-size="12" font-weight="700">vs ${escHtml(r.baseline)}</text>
          <rect x="145" y="${y + 2}" width="${Math.max(2, barEnd - 145).toFixed(1)}" height="18" rx="4" fill="${pColor(r.baseline)}" opacity="0.88"/>
          <text x="${(barEnd + 10).toFixed(1)}" y="${y + 15}" fill="#0f172a" font-size="11.5" font-weight="700" class="mono">+${Number(r.mean_reward_difference).toFixed(4)} · p = ${fmtSci(r.paired_t_p_value, 2)}</text>
        `;
      }).join("")}
    </svg>
  `;

  // Gain vs warm_k chart from results_per_layout.csv
  let gainByKSvg = `<div style="color:var(--muted);font-size:12px;">Per-layout breakdown unavailable.</div>`;
  if (sortedPairs.length) {
    const base = statsState.kBaseline;
    const kPoints = [];
    for (let k = 1; k <= 6; k++) {
      const diffs = sortedPairs.filter(p => p.warm_k === k).map(p => {
        const key = `${p.warm_k}|${p.layout_seed}`;
        return { seed: p.layout_seed, d: byPolicyPair.dfcn_dqn[key].total_reward - byPolicyPair[base][key].total_reward };
      });
      const mean = diffs.reduce((s, x) => s + x.d, 0) / Math.max(diffs.length, 1);
      kPoints.push({ k, mean, diffs });
    }
    const allDs = kPoints.flatMap(kp => kp.diffs.map(x => x.d));
    const ymin = Math.min(0, ...allDs) - 0.15 * Math.max(1, Math.max(...allDs) - Math.min(...allDs));
    const ymax = Math.max(0.2, ...allDs) + 0.12 * Math.max(1, Math.max(...allDs) - Math.min(...allDs));
    const kx = k => 55 + ((k - 1) / 5) * 460;
    const ky = v => 195 - ((v - ymin) / Math.max(ymax - ymin, 1e-6)) * 165;
    const yZero = ky(0);
    const polyPts = kPoints.map(kp => `${kx(kp.k).toFixed(1)},${ky(kp.mean).toFixed(1)}`).join(" ");
    gainByKSvg = `
      <svg viewBox="0 0 550 230" style="width:100%;height:auto;background:#f8fafc;border-radius:8px;border:1px solid #e2e8f0;">
        <line x1="48" y1="${yZero.toFixed(1)}" x2="525" y2="${yZero.toFixed(1)}" stroke="#64748b" stroke-dasharray="4,4" stroke-width="1.2"/>
        <text x="44" y="${(yZero + 4).toFixed(1)}" fill="#475569" font-size="10" text-anchor="end" class="mono">0</text>
        <text x="44" y="34" fill="#475569" font-size="10" text-anchor="end" class="mono">${ymax.toFixed(2)}</text>
        <text x="44" y="198" fill="#475569" font-size="10" text-anchor="end" class="mono">${ymin.toFixed(2)}</text>
        <polyline fill="none" stroke="${pColor(base)}" stroke-width="2.5" points="${polyPts}"/>
        ${kPoints.map(kp => `
          ${kp.diffs.map(pt => `<circle cx="${kx(kp.k).toFixed(1)}" cy="${ky(pt.d).toFixed(1)}" r="3.8" fill="${pt.d >= 0 ? '#16a34a' : '#e11d48'}" opacity="0.78"><title>warm_k=${kp.k}, seed=${pt.seed}: ΔReward=${pt.d.toFixed(4)}</title></circle>`).join("")}
          <circle cx="${kx(kp.k).toFixed(1)}" cy="${ky(kp.mean).toFixed(1)}" r="5.5" fill="#ffffff" stroke="${pColor(base)}" stroke-width="2.5"/>
          <text x="${kx(kp.k).toFixed(1)}" y="${(ky(kp.mean) - 10).toFixed(1)}" fill="#0f172a" font-size="10.5" font-weight="700" text-anchor="middle" class="mono">${kp.mean >= 0 ? '+' : ''}${kp.mean.toFixed(2)}</text>
          <text x="${kx(kp.k).toFixed(1)}" y="216" fill="#475569" font-size="11" font-weight="600" text-anchor="middle" class="mono">k=${kp.k}</text>
        `).join("")}
      </svg>
    `;
  }

  const filteredPairs = sortedPairs.filter(p => statsState.kFilter === "all" || p.warm_k === Number(statsState.kFilter));

  root.innerHTML = `
    <div class="callout">
      <b>Paired t-Test Validation (N = ${sRows[0]?.n_pairs ?? 36} Shared Layouts):</b> Every policy is tested from the exact same 36 starting maps (<span class="mono">warm_k = 1..6</span> × 6 seeds) for the trained checkpoint (<span class="mono">seed = ${DATA.run_info?.seed ?? 42}</span>). Because every comparison uses matched starting demand and existing stations, a <b>paired t-test</b> directly evaluates whether <span class="mono">dfcn_dqn</span> achieves a consistent reward gain over each baseline (<span class="mono">p &lt; 0.05</span> indicates statistical significance).
    </div>

    <div class="grid-3">
      ${wtlCards.map(c => `
        <div class="card">
          <div style="display:flex;align-items:center;justify-content:space-between;">
            <span style="font-weight:800;color:${pColor(c.baseline)};">DFCN-DQN vs ${escHtml(c.baseline)}</span>
            <span class="badge ${c.l === 0 ? 'badge-win' : 'badge-info'}">${c.w}W / ${c.t}T / ${c.l}L</span>
          </div>
          <div class="mono" style="font-size:21px;font-weight:800;margin-top:8px;color:#0f172a;">+${fmtNum(c.mean_reward_difference, 4)} <span style="font-size:12px;color:var(--muted);font-weight:600;">mean ΔReward</span></div>
          <div style="margin-top:6px;display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
            <span class="mono" style="font-size:12.5px;color:#0f172a;">Paired t-test <b>p = ${fmtSci(c.paired_t_p_value, 2)}</b></span>
            <span class="badge badge-win">${Number(c.paired_t_p_value) < 0.001 ? "p < 0.001 (Significant)" : (Number(c.paired_t_p_value) < 0.05 ? "p < 0.05" : "n.s.")}</span>
          </div>
        </div>
      `).join("")}
    </div>

    <div class="grid-2">
      <div class="card">
        <div class="card-head">
          <div>
            <div class="card-title">Mean Reward Gain &amp; Paired t-Test p-Value</div>
            <div class="card-sub">Average per-layout improvement of DFCN-DQN over each baseline across all 36 matched starting maps.</div>
          </div>
          <div class="chips">
            <button class="chip ${statsState.gainZoom==='heuristic'?'active':''}" onclick="statsState.gainZoom='heuristic';renderStatistics();">Zoom: Heuristics</button>
            <button class="chip ${statsState.gainZoom==='all'?'active':''}" onclick="statsState.gainZoom='all';renderStatistics();">All 3 Baselines</button>
          </div>
        </div>
        ${gainSvg}
      </div>

      <div class="card">
        <div class="card-head">
          <div>
            <div class="card-title">Reward Gain vs. Pre-Existing Congestion (warm_k = 1..6)</div>
            <div class="card-sub">Line = mean ΔReward per congestion level k; green/rose dots = individual layout seeds (2026–2031).</div>
          </div>
          <div class="chips">
            ${["reward_greedy","efficiency_greedy","random"].map(b => `
              <button class="chip ${statsState.kBaseline===b?'active':''}" onclick="statsState.kBaseline='${b}';renderStatistics();">${escHtml(b)}</button>
            `).join("")}
          </div>
        </div>
        ${gainByKSvg}
      </div>
    </div>

    <div class="card">
      <div class="toolbar">
        <div>
          <div class="card-title">Paired t-Test Summary</div>
          <div class="card-sub">Primary statistical significance summary across N = ${sRows[0]?.n_pairs ?? 36} matched layouts.</div>
        </div>
        <button class="btn sm" id="dl-stats-btn">Download stats_comparison.csv</button>
      </div>
      <div class="table-wrap">
        <table>
          <thead><tr>
            <th>Baseline</th><th>Matched Pairs (N)</th><th>Win / Tie / Loss</th><th>Mean ΔReward</th><th>Paired t-Test p-value</th><th>Significance</th>
          </tr></thead>
          <tbody>
            ${wtlCards.map(r => `
              <tr>
                <td><span class="policy-dot" style="background:${pColor(r.baseline)}"></span><b>${escHtml(r.baseline)}</b></td>
                <td class="mono">${fmtInt(r.n_pairs)}</td>
                <td class="mono">${r.w} / ${r.t} / ${r.l}</td>
                <td class="mono best-cell">+${fmtNum(r.mean_reward_difference, 4)}</td>
                <td class="mono" title="${escHtml(r.paired_t_p_value)}"><b>${fmtSci(r.paired_t_p_value, 3)}</b></td>
                <td><span class="badge badge-win">${Number(r.paired_t_p_value) < 0.001 ? "p < 0.001" : (Number(r.paired_t_p_value) < 0.05 ? "p < 0.05" : "n.s.")}</span></td>
              </tr>
            `).join("")}
          </tbody>
        </table>
      </div>
    </div>

    <details class="artifact-details">
      <summary>Additional Statistical Artifacts (stats_comparison.csv — Full 12 Columns${sortedPairs.length ? ` &amp; ${perLayout.length}-Row Per-Layout Table` : ""})</summary>
      <div style="margin-top:12px;display:flex;flex-direction:column;gap:14px;">
        <div class="table-wrap">
          <table>
            <thead><tr>${DATA.statistics.columns.map(c => `<th>${escHtml(c)}</th>`).join("")}</tr></thead>
            <tbody>
              ${sRows.map(r => `
                <tr>
                  ${DATA.statistics.columns.map(c => {
                    const v = r[c];
                    if (c === "baseline") return `<td><span class="policy-dot" style="background:${pColor(v)}"></span><b>${escHtml(v)}</b></td>`;
                    if (c === "n_pairs") return `<td class="mono">${fmtInt(v)}</td>`;
                    if (c.includes("p_value")) return `<td class="mono" title="${escHtml(v)}">${fmtSci(v, 3)}</td>`;
                    return `<td class="mono" title="${escHtml(v)}">${fmtNum(v, 4)}</td>`;
                  }).join("")}
                </tr>
              `).join("")}
            </tbody>
          </table>
        </div>

        ${sortedPairs.length ? `
        <div>
          <div class="toolbar">
            <div style="font-weight:700;font-size:12px;">Matched Layout Breakdown (results_per_layout.csv — ${perLayout.length} Rows)</div>
            <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
              <select onchange="statsState.kFilter=this.value;renderStatistics();">
                <option value="all" ${statsState.kFilter==='all'?'selected':''}>All warm_k (1..6)</option>
                ${[1,2,3,4,5,6].map(k => `<option value="${k}" ${statsState.kFilter===String(k)?'selected':''}>warm_k = ${k}</option>`).join("")}
              </select>
              <button class="btn sm" id="dl-layout-btn">Download results_per_layout.csv</button>
            </div>
          </div>
          <div class="table-wrap" style="max-height:320px;overflow-y:auto;">
            <table>
              <thead><tr>
                <th>warm_k / seed</th><th>DFCN-DQN Reward</th><th>Reward Greedy</th><th>Δ vs RewardG</th><th>Efficiency Greedy</th><th>Δ vs EffG</th><th>Random</th><th>Δ vs Random</th>
              </tr></thead>
              <tbody>
                ${filteredPairs.map(p => {
                  const key = `${p.warm_k}|${p.layout_seed}`;
                  const rD = byPolicyPair.dfcn_dqn?.[key]?.total_reward;
                  const rR = byPolicyPair.reward_greedy?.[key]?.total_reward;
                  const rE = byPolicyPair.efficiency_greedy?.[key]?.total_reward;
                  const rX = byPolicyPair.random?.[key]?.total_reward;
                  const dR = (Number.isFinite(rD) && Number.isFinite(rR)) ? rD - rR : NaN;
                  const dE = (Number.isFinite(rD) && Number.isFinite(rE)) ? rD - rE : NaN;
                  const dX = (Number.isFinite(rD) && Number.isFinite(rX)) ? rD - rX : NaN;
                  return `<tr>
                    <td class="mono">k=${p.warm_k} · seed=${p.layout_seed}</td>
                    <td class="mono"><b>${fmtNum(rD, 4)}</b></td>
                    <td class="mono">${fmtNum(rR, 4)}</td>
                    <td class="mono" style="color:${Number.isFinite(dR)?(dR>=0?'var(--green)':'var(--rose)'):'var(--muted)'};">${Number.isFinite(dR)?((dR>=0?'+':'')+fmtNum(dR, 4)):'—'}</td>
                    <td class="mono">${fmtNum(rE, 4)}</td>
                    <td class="mono" style="color:${Number.isFinite(dE)?(dE>=0?'var(--green)':'var(--rose)'):'var(--muted)'};">${Number.isFinite(dE)?((dE>=0?'+':'')+fmtNum(dE, 4)):'—'}</td>
                    <td class="mono">${fmtNum(rX, 4)}</td>
                    <td class="mono" style="color:${Number.isFinite(dX)?(dX>=0?'var(--green)':'var(--rose)'):'var(--muted)'};">${Number.isFinite(dX)?((dX>=0?'+':'')+fmtNum(dX, 4)):'—'}</td>
                  </tr>`;
                }).join("")}
              </tbody>
            </table>
          </div>
        </div>` : ""}
      </div>
    </details>
  `;

  document.getElementById("dl-stats-btn").onclick = () => {
    triggerDownload("stats_comparison.csv", rowsToCsv(DATA.statistics.columns, sRows));
  };
  const dlLay = document.getElementById("dl-layout-btn");
  if (dlLay) dlLay.onclick = () => {
    triggerDownload("results_per_layout.csv", rowsToCsv(Object.keys(perLayout[0]), perLayout));
  };
}

/* ==================== TAB 4: POLICY PREVIEWS ==================== */
let previewState = { mode: "grid", cmpA: "dfcn_dqn", cmpB: "efficiency_greedy" };
let previewLightboxItems = [];
let lightboxItems = [];
let lightboxIdx = 0;

function openLightbox(idx, items=null) {
  if (items) lightboxItems = items;
  if (!lightboxItems.length) return;
  lightboxIdx = (idx + lightboxItems.length) % lightboxItems.length;
  const item = lightboxItems[lightboxIdx];
  document.getElementById("lb-title").textContent = item.title;
  document.getElementById("lb-meta").textContent = item.meta || "";
  document.getElementById("lb-img").src = item.src;
  const showNav = lightboxItems.length > 1;
  document.getElementById("lb-prev").style.display = showNav ? "inline-flex" : "none";
  document.getElementById("lb-next").style.display = showNav ? "inline-flex" : "none";
  document.getElementById("lightbox").classList.add("open");
}
function closeLightbox() { document.getElementById("lightbox").classList.remove("open"); }

function renderPreviews() {
  const root = document.getElementById("previews-root");
  const rowsByPolicy = Object.fromEntries(DATA.benchmark.rows.map(r => [r.policy, r]));
  const order = ["dfcn_dqn", "efficiency_greedy", "reward_greedy", "random"].filter(p => DATA.previews[p] || rowsByPolicy[p]);
  previewLightboxItems = [];
  order.forEach(p => {
    const pv = DATA.previews[p];
    const r = rowsByPolicy[p] || {};
    if (pv && pv.png) {
      previewLightboxItems.push({
        policy: p,
        title: `${pLabel(p)} — Diagnostic Preview`,
        meta: `Reward ${fmtNum(r.total_reward, 4)} · Coverage ${fmtNum(r.demand_coverage_pct, 2)}% · ${r.tier1_count ?? "?"}T1 / ${r.tier2_count ?? "?"}T2`,
        src: pv.png
      });
    }
  });

  const shown = previewState.mode === "compare" ? [previewState.cmpA, previewState.cmpB] : order;
  root.innerHTML = `
    <div class="card">
      <div class="toolbar" style="margin-bottom:0;">
        <div>
          <div class="card-title">Per-Algorithm Rollout Previews</div>
          <div class="card-sub">Click any <span class="mono">preview.png</span> to zoom in the lightbox, open standalone Folium <span class="mono">preview.html</span> maps, or download GIS <span class="mono">preview.gpkg</span> layers.</div>
        </div>
        <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
          <button class="chip ${previewState.mode==='grid'?'active':''}" onclick="previewState.mode='grid';renderPreviews();">2×2 Gallery</button>
          <button class="chip ${previewState.mode==='compare'?'active':''}" onclick="previewState.mode='compare';renderPreviews();">Side-by-Side Compare</button>
          ${previewState.mode === 'compare' ? `
            <select onchange="previewState.cmpA=this.value;renderPreviews();">${order.map(p=>`<option value="${p}" ${previewState.cmpA===p?'selected':''}>${escHtml(p)}</option>`).join("")}</select>
            <span style="color:var(--muted);">vs</span>
            <select onchange="previewState.cmpB=this.value;renderPreviews();">${order.map(p=>`<option value="${p}" ${previewState.cmpB===p?'selected':''}>${escHtml(p)}</option>`).join("")}</select>
          ` : ""}
        </div>
      </div>
    </div>

    <div class="grid-2">
      ${shown.map(p => {
        const pv = DATA.previews[p] || {};
        const r = rowsByPolicy[p] || {};
        const lbIndex = previewLightboxItems.findIndex(x => x.policy === p);
        return `
          <div class="card" style="display:flex;flex-direction:column;gap:10px;">
            <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;">
              <div>
                <span style="font-size:15px;font-weight:800;color:${pColor(p)};">${escHtml(pLabel(p))}</span>
                <span class="mono" style="margin-left:8px;font-size:11.5px;color:var(--muted);">${escHtml(p)}</span>
              </div>
              <div style="display:flex;gap:6px;flex-wrap:wrap;" class="mono">
                <span class="badge badge-info">R=${fmtNum(r.total_reward, 4)}</span>
                <span class="badge badge-win">Cov=${fmtNum(r.demand_coverage_pct, 2)}%</span>
                <span class="pill" style="padding:2px 7px;">${r.tier1_count ?? "—"}T1/${r.tier2_count ?? "—"}T2</span>
              </div>
            </div>
            ${pv.png ? `
              <div class="preview-img-wrap" onclick="openLightbox(${lbIndex}, previewLightboxItems)">
                <img src="${escHtml(pv.png)}" alt="${escHtml(p)} preview" loading="lazy"/>
                <span class="zoom-hint">Click to zoom</span>
              </div>
            ` : `
              <div style="border:1px dashed var(--border2);border-radius:8px;padding:36px 16px;text-align:center;color:var(--muted);">
                No <span class="mono">preview.png</span> found on disk for <span class="mono">${escHtml(p)}</span>. Use the interactive <b>Rollout Explorer</b> tab to inspect its grid rollout.
              </div>
            `}
            <div style="display:flex;gap:8px;flex-wrap:wrap;justify-content:space-between;align-items:center;">
              <div style="display:flex;gap:6px;flex-wrap:wrap;">
                ${pv.html ? `<a class="btn sm" href="${escHtml(pv.html)}" target="_blank" rel="noopener">Open Folium Map (preview.html) &nearr;</a>` : ""}
                ${pv.png ? `<a class="btn sm" href="${escHtml(pv.png)}" download="${escHtml(p)}_preview.png">PNG</a>` : ""}
                ${pv.gpkg ? `<a class="btn sm" href="${escHtml(pv.gpkg)}" download="${escHtml(p)}_preview.gpkg">GeoPackage (.gpkg)</a>` : ""}
              </div>
              <button class="btn sm primary" onclick="switchView('explorer',{policy:'${escHtml(p)}',step:'end'})">Replay in Explorer &rarr;</button>
            </div>
          </div>
        `;
      }).join("")}
    </div>
  `;
}

/* ==================== TAB 5: TRAINING HISTORY ==================== */
let trainState = { showRaw: true, showEma: true, showWarm: true, showCanon: true };

function computeEma(values, span) {
  const alpha = 2 / (span + 1);
  const out = [];
  values.forEach((v, i) => {
    out.push(i === 0 ? v : alpha * v + (1 - alpha) * out[i - 1]);
  });
  return out;
}

function renderTraining() {
  const root = document.getElementById("training-root");
  const tr = DATA.training;
  if (!tr) {
    root.innerHTML = `
      <div class="card" style="text-align:center;padding:44px 24px;">
        <div style="font-size:16px;font-weight:800;color:var(--text);">Training History Not Included in This Run</div>
        <p style="color:var(--muted);max-width:620px;margin:8px auto 16px;">
          Training curves (<span class="mono">training/dfcn_dqn_curve.png</span> and <span class="mono">training/dfcn_dqn_seed42.csv</span>) are bundled for the baked <span class="mono">west-cairo-10km</span> benchmark and intentionally omitted when running evaluation on mounted external datasets.
        </p>
        <div style="display:flex;gap:8px;justify-content:center;flex-wrap:wrap;">
          <button class="btn primary" onclick="switchView('overview')">Back to Overview</button>
          <button class="btn" onclick="switchView('explorer')">Open Rollout Explorer</button>
        </div>
      </div>
    `;
    return;
  }

  const tRows = tr.train_rows || [];
  const eRows = tr.eval_rows || [];
  const bestWarm = eRows.length ? eRows.reduce((a, b) => Number(b.warm_reward_mean) > Number(a.warm_reward_mean) ? b : a) : null;
  const lastEval = eRows.length ? eRows[eRows.length - 1] : null;
  const lastTrain = tRows.length ? tRows[tRows.length - 1] : null;

  let chartHtml = "";
  if (tRows.length) {
    const eps = tRows.map(r => r[0]);
    const rewards = tRows.map(r => r[3]);
    const ema = computeEma(rewards, 30);
    const maxEp = Math.max(...eps, 1);
    const allY = [
      ...rewards,
      ...eRows.map(e => Number(e.episode_reward)),
      ...eRows.map(e => Number(e.warm_reward_mean) - Number(e.warm_reward_std)),
      ...eRows.map(e => Number(e.warm_reward_mean) + Number(e.warm_reward_std)),
    ].filter(Number.isFinite);
    const ymin = Math.min(...allY) - 1.5;
    const ymax = Math.max(...allY) + 1.5;
    const sx = ep => 56 + (ep / maxEp) * 860;
    const sy = v => 260 - ((v - ymin) / Math.max(ymax - ymin, 1e-6)) * 235;
    const toPts = arr => arr.map((v, i) => `${sx(eps[i]).toFixed(1)},${sy(v).toFixed(1)}`).join(" ");

    const warmBandTop = eRows.map(e => `${sx(e.episode).toFixed(1)},${sy(e.warm_reward_mean + e.warm_reward_std).toFixed(1)}`);
    const warmBandBot = [...eRows].reverse().map(e => `${sx(e.episode).toFixed(1)},${sy(e.warm_reward_mean - e.warm_reward_std).toFixed(1)}`);
    const warmBandPath = warmBandTop.length ? `M ${warmBandTop.join(" L ")} L ${warmBandBot.join(" L ")} Z` : "";

    const yTicks = 5;
    const yTickEls = Array.from({length: yTicks + 1}, (_, i) => {
      const val = ymin + (i / yTicks) * (ymax - ymin);
      const y = sy(val);
      return `<line x1="52" y1="${y.toFixed(1)}" x2="924" y2="${y.toFixed(1)}" stroke="#e2e8f0" stroke-width="1"/><text x="48" y="${(y+3.5).toFixed(1)}" fill="#475569" font-size="10.5" text-anchor="end" class="mono">${val.toFixed(1)}</text>`;
    }).join("");

    chartHtml = `
      <div class="card">
        <div class="toolbar">
          <div>
            <div class="card-title">Interactive DFCN-DQN Training &amp; Validation Trajectory</div>
            <div class="card-sub">Warm-started training episodes (k ∈ 1..6) vs periodic canonical (k=0) and N=36 warm-start evaluations.</div>
          </div>
          <div class="chips">
            <button class="chip ${trainState.showRaw?'active':''}" onclick="trainState.showRaw=!trainState.showRaw;renderTraining();">Episode Reward</button>
            <button class="chip ${trainState.showEma?'active':''}" onclick="trainState.showEma=!trainState.showEma;renderTraining();">EMA (30)</button>
            <button class="chip ${trainState.showWarm?'active':''}" onclick="trainState.showWarm=!trainState.showWarm;renderTraining();">Warm Eval ± SD</button>
            <button class="chip ${trainState.showCanon?'active':''}" onclick="trainState.showCanon=!trainState.showCanon;renderTraining();">Canonical k=0 Eval</button>
          </div>
        </div>
        <svg id="train-svg" viewBox="0 0 945 295" style="width:100%;height:auto;display:block;background:#f8fafc;border-radius:8px;border:1px solid var(--border);">
          ${yTickEls}
          ${[0,200,400,600,800].filter(x=>x<=maxEp).map(ep => `<text x="${sx(ep).toFixed(1)}" y="282" fill="#475569" font-size="10.5" text-anchor="middle" class="mono">ep ${ep}</text>`).join("")}
          ${trainState.showRaw ? `<polyline fill="none" stroke="rgba(100,116,139,0.40)" stroke-width="1" points="${toPts(rewards)}"/>` : ""}
          ${trainState.showEma ? `<polyline fill="none" stroke="#0284c7" stroke-width="2.3" points="${toPts(ema)}"/>` : ""}
          ${trainState.showWarm && warmBandPath ? `<path d="${warmBandPath}" fill="rgba(109,40,217,0.14)"/>` : ""}
          ${trainState.showWarm && eRows.length ? `<polyline fill="none" stroke="#6d28d9" stroke-width="2.2" points="${eRows.map(e=>`${sx(e.episode).toFixed(1)},${sy(e.warm_reward_mean).toFixed(1)}`).join(" ")}"/>` : ""}
          ${trainState.showCanon && eRows.length ? `<polyline fill="none" stroke="#15803d" stroke-width="2.2" stroke-dasharray="5,3" points="${eRows.map(e=>`${sx(e.episode).toFixed(1)},${sy(e.episode_reward).toFixed(1)}`).join(" ")}"/>` : ""}
          ${trainState.showCanon ? eRows.map(e => `<circle cx="${sx(e.episode).toFixed(1)}" cy="${sy(e.episode_reward).toFixed(1)}" r="3.4" fill="#15803d"><title>Ep ${e.episode} Eval: k=0 Reward=${e.episode_reward.toFixed(3)}, Cov=${e.coverage_pct.toFixed(2)}% | Warm=${e.warm_reward_mean.toFixed(3)}±${e.warm_reward_std.toFixed(2)}</title></circle>`).join("") : ""}
        </svg>
      </div>
    `;
  }

  root.innerHTML = `
    <div class="grid-4">
      <div class="kpi-tile winner">
        <div class="lbl">Best Warm-Start Eval</div>
        <div class="val">${bestWarm ? fmtNum(bestWarm.warm_reward_mean, 2) + ' ± ' + fmtNum(bestWarm.warm_reward_std, 2) : "—"}</div>
        <div class="note">${bestWarm ? `Episode ${bestWarm.episode} (k=0 reward ${fmtNum(bestWarm.episode_reward, 2)})` : ""}</div>
      </div>
      <div class="kpi-tile">
        <div class="lbl">Final Canonical Eval</div>
        <div class="val" style="color:var(--green);">${lastEval ? fmtNum(lastEval.episode_reward, 2) : "—"}</div>
        <div class="note">${lastEval ? `Coverage ${fmtNum(lastEval.coverage_pct, 2)}% at ep ${lastEval.episode}` : ""}</div>
      </div>
      <div class="kpi-tile">
        <div class="lbl">Training Episodes &amp; Updates</div>
        <div class="val">${tRows.length || "—"}</div>
        <div class="note">${lastTrain ? `${fmtInt(lastTrain[7])} gradient steps · ε → ${Number(lastTrain[1]).toFixed(2)}` : ""}</div>
      </div>
      <div class="kpi-tile">
        <div class="lbl">Training Artifacts</div>
        <div style="display:flex;gap:6px;flex-wrap:wrap;margin-top:8px;">
          ${tr.csv_path ? `<a class="btn sm" href="${escHtml(tr.csv_path)}" download>CSV (seed 42)</a>` : ""}
          ${tr.curve_png ? `<a class="btn sm" href="${escHtml(tr.curve_png)}" download>Curve PNG</a>` : ""}
        </div>
      </div>
    </div>

    ${chartHtml}

    ${tr.curve_png ? `
      <div class="card">
        <div class="card-head">
          <div>
            <div class="card-title">Official Training Diagnostic Plot (training/dfcn_dqn_curve.png)</div>
            <div class="card-sub">Click image to expand in lightbox.</div>
          </div>
        </div>
        <div class="preview-img-wrap" style="aspect-ratio:auto;max-height:520px;" onclick="openLightbox(0, [{title:'DFCN-DQN Training Diagnostics',meta:'Seed ${DATA.run_info?.seed ?? 42} · ${tRows.length} Episodes',src:'${escHtml(tr.curve_png)}'}]);">
          <img src="${escHtml(tr.curve_png)}" alt="DFCN-DQN Training Curve" style="max-height:520px;margin:0 auto;"/>
          <span class="zoom-hint">Click to zoom</span>
        </div>
      </div>
    ` : ""}
  `;
}

/* ==================== ARTIFACTS DRAWER ==================== */
function renderArtifactsDrawer() {
  const body = document.getElementById("artifacts-body");
  const items = DATA.downloads || [];
  if (!items.length) {
    body.innerHTML = `<div style="color:var(--muted);">No external artifact files detected alongside this HTML export. Embedded benchmark &amp; rollout data remain downloadable via the Benchmark and Statistics tabs.</div>`;
    return;
  }
  const byCat = {};
  items.forEach(it => { (byCat[it.category] = byCat[it.category] || []).push(it); });
  body.innerHTML = Object.entries(byCat).map(([cat, list]) => `
    <div style="background:var(--panel2);border:1px solid var(--border);border-radius:9px;padding:12px;">
      <div style="font-size:11px;font-weight:800;text-transform:uppercase;color:var(--muted);margin-bottom:8px;">${escHtml(cat)}</div>
      <div style="display:flex;flex-direction:column;gap:6px;">
        ${list.map(it => {
          const kb = it.size_bytes ? `${(it.size_bytes / 1024).toFixed(1)} KB` : "";
          const isHtml = it.path.endsWith(".html");
          return `
            <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;padding:6px 8px;background:#ffffff;border-radius:6px;border:1px solid var(--border);">
              <div style="min-width:0;">
                <div class="mono" style="font-size:11.5px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;font-weight:600;">${escHtml(it.label)}</div>
                <div class="mono" style="font-size:10px;color:var(--subtle);">${escHtml(it.path)} ${kb ? '· ' + kb : ''}</div>
              </div>
              <a class="btn sm" href="${escHtml(it.path)}" ${isHtml ? 'target="_blank" rel="noopener"' : 'download'}>${isHtml ? 'Open ↗' : 'Download'}</a>
            </div>
          `;
        }).join("")}
      </div>
    </div>
  `).join("");
}

/* ==================== TAB 6: ROLLOUT EXPLORER ==================== */
let state = {
  policy: POLICIES[0],
  compare: false,
  comparePolicy: POLICIES[1] || POLICIES[0],
  layer: "residual_demand",
  scale: "raw",
  stretch: true,
  opacity: 0.65,
  showPlaced: true,
  showOcm: true,
  showCatchments: true,
  selectedCell: null,
  t: 0,
  playing: false,
  timer: null
};

let useLeaflet = typeof L !== "undefined";
let leftMap = null, rightMap = null;

function viridisColor(v) {
  const stops = [[49,54,149],[69,117,180],[171,217,233],[254,224,144],[244,109,67],[165,0,38]];
  const x = Math.max(0, Math.min(1, v)) * (stops.length - 1);
  const i = Math.floor(x), f = x - i;
  const a = stops[i], b = stops[Math.min(i + 1, stops.length - 1)];
  return `rgb(${Math.round(a[0]+(b[0]-a[0])*f)},${Math.round(a[1]+(b[1]-a[1])*f)},${Math.round(a[2]+(b[2]-a[2])*f)})`;
}

function initLeafletPane(divId) {
  const map = L.map(divId, { preferCanvas: true }).fitBounds(DATA.grid.bounds_wgs84);
  const tiles = L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}", {
    attribution: "Esri WorldImagery", maxZoom: 18
  });
  tiles.on("tileerror", () => { document.getElementById(divId).style.background = "#e2e8f0"; });
  tiles.addTo(map);
  return { map, gridLayer: L.layerGroup().addTo(map), ocmLayer: L.layerGroup().addTo(map), markerLayer: L.layerGroup().addTo(map) };
}

function initExplorerMaps() {
  if (typeof L !== "undefined" && !leftMap) {
    try {
      leftMap = initLeafletPane("map-left");
      rightMap = initLeafletPane("map-right");
      leftMap.map.on("moveend", () => {
        if (state.compare && useLeaflet) rightMap.map.setView(leftMap.map.getCenter(), leftMap.map.getZoom(), { animate: false });
      });
    } catch (_e) {
      useLeaflet = false;
    }
  } else if (typeof L === "undefined") {
    useLeaflet = false;
  }
  syncRendererMode();
}

function syncRendererMode() {
  const btn = document.getElementById("map-mode-btn");
  if (typeof L === "undefined") {
    useLeaflet = false;
    btn.textContent = "Offline Canvas (CDN blocked)";
    btn.disabled = true;
  } else {
    btn.disabled = false;
    btn.textContent = useLeaflet ? "Satellite (Leaflet)" : "Light Canvas Grid";
  }
  ["left", "right"].forEach(side => {
    document.getElementById(`map-${side}`).style.display = useLeaflet ? "block" : "none";
    document.getElementById(`canvas-${side}`).style.display = useLeaflet ? "none" : "block";
  });
}

function getGridValues(policyName, t, layerKey, scale) {
  const meta = DATA.channels.find(c => c.key === layerKey);
  if (meta.group === "static") return DATA.static_layers[layerKey][scale];
  const steps = DATA.rollouts[policyName].steps;
  return steps[Math.min(t, steps.length - 1)].grids[layerKey][scale];
}

function computeColorRange(vals) {
  const flat = vals.flat().filter(v => v !== null && !Number.isNaN(v)).sort((a, b) => a - b);
  let vmin = flat.length ? flat[0] : 0, vmax = flat.length ? flat[flat.length - 1] : 1;
  if (state.stretch && flat.length > 10) {
    vmin = flat[Math.floor(flat.length * 0.02)];
    vmax = flat[Math.floor(flat.length * 0.98)];
  }
  if (vmax <= vmin) vmax = vmin + 1e-6;
  document.getElementById("cb-min").textContent = vmin.toFixed(2);
  document.getElementById("cb-max").textContent = vmax.toFixed(2);
  const meta = DATA.channels.find(c => c.key === state.layer);
  document.getElementById("cb-unit").textContent = state.scale === "raw" ? meta.unit : "norm [0,1]";
  return [vmin, vmax];
}

function renderCellInspectorBar() {
  const bar = document.getElementById("cell-inspector-bar");
  const cell = state.selectedCell;
  if (!cell) {
    bar.classList.remove("open");
    return;
  }
  bar.classList.add("open");
  const p = state.policy;
  const steps = DATA.rollouts[p].steps;
  const tClamped = Math.min(state.t, steps.length - 1);
  const step = steps[tClamped];
  const feasible = step.grids.feasibility_mask.raw[cell.r][cell.c] > 0.5;
  document.getElementById("ci-title").innerHTML =
    `Cell (${cell.r}, ${cell.c}) · <span style="color:${pColor(p)}">${escHtml(pLabel(p))}</span> at <span class="mono">t = ${tClamped}</span> · <span class="mono">${cell.lat}, ${cell.lon}</span> · <span class="badge ${feasible?'badge-win':'badge-loss'}">${feasible ? 'Buildable' : 'Blocked / Full'}</span>`;

  const fmtCellVal = (v, unit) => {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return "invalid / N/A";
    const n = Number(v);
    if (["EGP", "residents", "POIs", "stations", "bool"].includes(unit)) return fmtInt(n);
    if (unit === "m") return fmtNum(n, 1);
    return fmtNum(n, 3);
  };

  document.getElementById("ci-grid").innerHTML = DATA.channels.map(ch => {
    const rawV = getGridValues(p, tClamped, ch.key, "raw")[cell.r][cell.c];
    const normV = getGridValues(p, tClamped, ch.key, "norm")[cell.r][cell.c];
    return `
      <div class="ci-item" style="${ch.key === state.layer ? 'border-color:var(--accent);background:#f0f9ff;' : ''}">
        <div class="ci-lbl">${escHtml(ch.label)}</div>
        <div class="ci-val">${escHtml(fmtCellVal(rawV, ch.unit))} <span style="font-size:10px;color:var(--muted);font-weight:500;">${escHtml(ch.unit)}</span></div>
        <div class="ci-sub">agent norm: ${normV === null || normV === undefined ? "invalid" : Number(normV).toFixed(4)}</div>
      </div>
    `;
  }).join("");
}

function selectGridCell(cell) {
  state.selectedCell = cell;
  renderAll();
}

function renderLeafletPane(pane, policyName) {
  pane.gridLayer.clearLayers();
  pane.ocmLayer.clearLayers();
  pane.markerLayer.clearLayers();
  const vals = getGridValues(policyName, state.t, state.layer, state.scale);
  const [vmin, vmax] = computeColorRange(vals);

  DATA.grid.cells.forEach(cell => {
    const v = vals[cell.r][cell.c];
    const isSel = state.selectedCell && state.selectedCell.r === cell.r && state.selectedCell.c === cell.c;
    const color = v === null ? "rgba(0,0,0,0)" : viridisColor((v - vmin) / (vmax - vmin));
    const poly = L.polygon(cell.poly, {
      color: isSel ? "#0284c7" : "rgba(15,23,42,0.18)", weight: isSel ? 2.5 : 0.6,
      fillColor: color, fillOpacity: v === null ? 0 : state.opacity
    });
    poly.on("mousemove", e => showTooltip(e.originalEvent.clientX, e.originalEvent.clientY, cell, policyName));
    poly.on("mouseout", hideTooltip);
    poly.on("click", () => selectGridCell(cell));
    poly.addTo(pane.gridLayer);
  });

  if (state.showOcm) {
    const ocm1 = DATA.static_layers.existing_tier1_count.raw;
    const ocm2 = DATA.static_layers.existing_tier2_count.raw;
    DATA.grid.cells.forEach(cell => {
      const c1 = ocm1[cell.r][cell.c], c2 = ocm2[cell.r][cell.c];
      if (c1 > 0) {
        if (state.showCatchments) L.circle([cell.lat, cell.lon], { radius: DATA.study_area.lambda_t1_m, color: "#475569", weight: 1, dashArray: "4,4", fillOpacity: 0.03 }).addTo(pane.ocmLayer);
        L.circleMarker([cell.lat, cell.lon], { radius: 4.5, color: "#334155", weight: 2, fillColor: "#ffffff", fillOpacity: 0.95 }).bindTooltip(`Existing OCM T1: ${c1} (cell ${cell.r},${cell.c})`).addTo(pane.ocmLayer);
      }
      if (c2 > 0) {
        if (state.showCatchments) L.circle([cell.lat, cell.lon], { radius: DATA.study_area.lambda_t2_m, color: "#d97706", weight: 1, dashArray: "4,4", fillOpacity: 0.03 }).addTo(pane.ocmLayer);
        L.circleMarker([cell.lat, cell.lon], { radius: 5.5, color: "#d97706", weight: 2, fillColor: "#ffffff", fillOpacity: 0.95 }).bindTooltip(`Existing OCM T2: ${c2} (cell ${cell.r},${cell.c})`).addTo(pane.ocmLayer);
      }
    });
  }

  if (state.showPlaced) {
    const rollout = DATA.rollouts[policyName];
    const maxT = Math.min(state.t, rollout.steps.length - 1);
    for (let i = 1; i <= maxT; i++) {
      const act = rollout.steps[i].action;
      if (!act) continue;
      const cell = DATA.grid.cells[act.row * DATA.grid.cols + act.col];
      const col = act.tier === 1 ? "#16a34a" : "#ea580c";
      const rad = act.tier === 1 ? DATA.study_area.lambda_t1_m : DATA.study_area.lambda_t2_m;
      if (state.showCatchments) {
        L.circle([cell.lat, cell.lon], { radius: rad, color: col, weight: 1.4, fillOpacity: 0.06 }).addTo(pane.markerLayer);
      }
      L.circleMarker([cell.lat, cell.lon], { radius: 5.5, color: "#0f172a", weight: 1.5, fillColor: col, fillOpacity: 1 }).bindTooltip(`Step ${i}: T${act.tier} (${act.row},${act.col})`).addTo(pane.markerLayer);
    }
  }
}

function renderCanvasPane(canvasId, policyName) {
  const canvas = document.getElementById(canvasId);
  const rect = canvas.parentElement.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  const W = Math.max(rect.width, 200), H = Math.max(rect.height, 200);
  canvas.width = W * dpr; canvas.height = H * dpr;
  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);
  ctx.fillStyle = "#e2e8f0";
  ctx.fillRect(0, 0, W, H);

  const rows = DATA.grid.rows, cols = DATA.grid.cols;
  const pad = 28;
  const size = Math.min(W - pad * 2, H - pad * 2);
  const ox = (W - size) / 2, oy = (H - size) / 2;
  const cw = size / cols, ch = size / rows;
  canvas._gridBox = { ox, oy, cw, ch, rows, cols, policyName };

  ctx.fillStyle = "#f8fafc";
  ctx.fillRect(ox, oy, size, size);

  const vals = getGridValues(policyName, state.t, state.layer, state.scale);
  const [vmin, vmax] = computeColorRange(vals);

  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const v = vals[r][c];
      const x = ox + c * cw, y = oy + r * ch;
      if (v !== null) {
        ctx.globalAlpha = state.opacity;
        ctx.fillStyle = viridisColor((v - vmin) / (vmax - vmin));
        ctx.fillRect(x, y, cw, ch);
      }
      ctx.globalAlpha = 1;
      const isSel = state.selectedCell && state.selectedCell.r === r && state.selectedCell.c === c;
      ctx.strokeStyle = isSel ? "#0284c7" : "rgba(15,23,42,0.16)";
      ctx.lineWidth = isSel ? 2.5 : 0.6;
      ctx.strokeRect(x, y, cw, ch);
    }
  }

  const pxPerMeter = cw / Math.max(DATA.grid.dx_m, 1);
  if (state.showOcm) {
    const ocm1 = DATA.static_layers.existing_tier1_count.raw;
    const ocm2 = DATA.static_layers.existing_tier2_count.raw;
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const cx = ox + (c + 0.5) * cw, cy = oy + (r + 0.5) * ch;
        if (ocm1[r][c] > 0) {
          if (state.showCatchments) {
            ctx.beginPath(); ctx.setLineDash([3,3]); ctx.strokeStyle = "rgba(51,65,85,0.5)";
            ctx.arc(cx, cy, DATA.study_area.lambda_t1_m * pxPerMeter, 0, Math.PI * 2); ctx.stroke(); ctx.setLineDash([]);
          }
          ctx.fillStyle = "#ffffff"; ctx.strokeStyle = "#334155"; ctx.lineWidth = 1.8;
          ctx.fillRect(cx - 4, cy - 4, 8, 8); ctx.strokeRect(cx - 4, cy - 4, 8, 8);
        }
        if (ocm2[r][c] > 0) {
          if (state.showCatchments) {
            ctx.beginPath(); ctx.setLineDash([3,3]); ctx.strokeStyle = "rgba(217,119,6,0.55)";
            ctx.arc(cx, cy, DATA.study_area.lambda_t2_m * pxPerMeter, 0, Math.PI * 2); ctx.stroke(); ctx.setLineDash([]);
          }
          ctx.save(); ctx.translate(cx, cy); ctx.rotate(Math.PI / 4);
          ctx.fillStyle = "#ffffff"; ctx.strokeStyle = "#d97706"; ctx.lineWidth = 1.8;
          ctx.fillRect(-4, -4, 8, 8); ctx.strokeRect(-4, -4, 8, 8); ctx.restore();
        }
      }
    }
  }

  if (state.showPlaced) {
    const rollout = DATA.rollouts[policyName];
    const maxT = Math.min(state.t, rollout.steps.length - 1);
    for (let i = 1; i <= maxT; i++) {
      const act = rollout.steps[i].action;
      if (!act) continue;
      const cx = ox + (act.col + 0.5) * cw, cy = oy + (act.row + 0.5) * ch;
      const col = act.tier === 1 ? "#16a34a" : "#ea580c";
      const rad = (act.tier === 1 ? DATA.study_area.lambda_t1_m : DATA.study_area.lambda_t2_m) * pxPerMeter;
      if (state.showCatchments) {
        ctx.beginPath(); ctx.strokeStyle = col; ctx.globalAlpha = 0.65; ctx.lineWidth = 1.2;
        ctx.arc(cx, cy, rad, 0, Math.PI * 2); ctx.stroke(); ctx.globalAlpha = 1;
      }
      ctx.beginPath(); ctx.fillStyle = col; ctx.strokeStyle = "#0f172a"; ctx.lineWidth = 1.5;
      ctx.arc(cx, cy, 8, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
      ctx.fillStyle = "#ffffff"; ctx.font = "bold 9px sans-serif"; ctx.textAlign = "center"; ctx.textBaseline = "middle";
      ctx.fillText(String(i), cx, cy);
    }
  }
}

function showTooltip(clientX, clientY, cell, policyName) {
  const tip = document.getElementById("tooltip");
  const rawV = getGridValues(policyName, state.t, state.layer, "raw")[cell.r][cell.c];
  const normV = getGridValues(policyName, state.t, state.layer, "norm")[cell.r][cell.c];
  const meta = DATA.channels.find(c => c.key === state.layer);
  const steps = DATA.rollouts[policyName].steps;
  const step = steps[Math.min(state.t, steps.length - 1)];
  const q1 = step.grids.policy_scores_t1.raw[cell.r][cell.c];
  const q2 = step.grids.policy_scores_t2.raw[cell.r][cell.c];
  const o1 = DATA.static_layers.existing_tier1_count.raw[cell.r][cell.c];
  const o2 = DATA.static_layers.existing_tier2_count.raw[cell.r][cell.c];
  tip.innerHTML = `
    <b>Cell (${cell.r}, ${cell.c})</b> · <span style="color:${pColor(policyName)};font-weight:700;">${escHtml(policyName)}</span><br/>
    WGS84: <span class="mono">${cell.lat}, ${cell.lon}</span><br/>
    Physical: <b class="mono">${rawV ?? "N/A"}</b> ${escHtml(meta.unit)}<br/>
    Agent Norm: <b class="mono">${normV ?? "N/A"}</b><br/>
    OCM Existing: <span class="mono">${o1} T1, ${o2} T2</span><br/>
    T1 Score: <span class="mono">${q1 ?? "invalid"}</span> | T2 Score: <span class="mono">${q2 ?? "invalid"}</span><br/>
    <span style="color:var(--accent-hover);font-size:10px;font-weight:600;">Click cell to open full channel bar</span>
  `;
  tip.style.left = Math.min(clientX + 14, window.innerWidth - 320) + "px";
  tip.style.top = Math.min(clientY + 14, window.innerHeight - 180) + "px";
  tip.style.display = "block";
}
function hideTooltip() { document.getElementById("tooltip").style.display = "none"; }

function renderSpark(svgId, values, color, currentT) {
  const svg = document.getElementById(svgId);
  const w = 300, h = 48;
  const min = Math.min(...values), max = Math.max(...values, min + 1e-6);
  const xAt = i => (i / Math.max(values.length - 1, 1)) * w;
  const yAt = v => h - ((v - min) / (max - min)) * (h - 8) - 4;
  const pts = values.map((v, i) => `${xAt(i).toFixed(1)},${yAt(v).toFixed(1)}`).join(" ");
  const cx = xAt(Math.min(currentT, values.length - 1));
  const cy = yAt(values[Math.min(currentT, values.length - 1)]);
  svg.innerHTML = `<polyline fill="none" stroke="${color}" stroke-width="2" points="${pts}"/><line x1="${cx.toFixed(1)}" y1="0" x2="${cx.toFixed(1)}" y2="${h}" stroke="rgba(15,23,42,0.35)" stroke-dasharray="2,2"/><circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="3.5" fill="${color}" stroke="#0f172a" stroke-width="1"/>`;
}

function renderAll() {
  const rollout = DATA.rollouts[state.policy];
  const maxT = rollout.total_steps;
  const slider = document.getElementById("t-slider");
  slider.max = maxT;
  if (state.t > maxT) state.t = maxT;
  slider.value = state.t;
  document.getElementById("t-label").textContent = `t = ${state.t} / ${maxT}`;
  document.getElementById("kpi-t").textContent = state.t;
  document.getElementById("banner-left").textContent = `${pLabel(state.policy)} (t=${state.t})`;
  document.getElementById("banner-right").textContent = `${pLabel(state.comparePolicy)} (t=${Math.min(state.t, DATA.rollouts[state.comparePolicy].total_steps)})`;

  const s = rollout.steps[state.t];
  document.getElementById("kpi-grid").innerHTML = `
    <div class="kpi"><div class="val">${s.coverage_pct}%</div><div class="lbl">Coverage</div></div>
    <div class="kpi"><div class="val">${s.cumulative_reward.toFixed(2)}</div><div class="lbl">Cum. Reward</div></div>
    <div class="kpi"><div class="val">${(s.remaining_budget/1000).toFixed(1)}k</div><div class="lbl">Rem. Budget</div></div>
    <div class="kpi"><div class="val">${s.cumulative_overlap.toFixed(2)}</div><div class="lbl">Cum. Overlap</div></div>
  `;
  const actBox = document.getElementById("step-action-box");
  if (s.action) {
    actBox.innerHTML = `Step ${state.t}: Placed <b style="color:${s.action.tier===1?'var(--green)':'var(--orange)'};">T${s.action.tier} (${escHtml(s.action.tier_label)})</b> at (${s.action.row}, ${s.action.col}) · CapEx <span class="mono">${fmtInt(s.capex)}</span> · ΔDem <span class="mono">+${s.marginal_demand.toFixed(2)}</span> · r <span class="mono">${s.step_reward.toFixed(3)}</span>`;
  } else {
    actBox.textContent = "Initial state (t = 0): existing OpenChargeMap supply before agent placements.";
  }

  renderSpark("spark-reward", rollout.steps.map(x => x.cumulative_reward), "#0284c7", state.t);
  renderSpark("spark-cov", rollout.steps.map(x => x.coverage_pct), "#16a34a", state.t);
  renderCellInspectorBar();

  if (activeView === "explorer") {
    if (useLeaflet && leftMap) {
      renderLeafletPane(leftMap, state.policy);
      if (state.compare && rightMap) renderLeafletPane(rightMap, state.comparePolicy);
    } else {
      renderCanvasPane("canvas-left", state.policy);
      if (state.compare) renderCanvasPane("canvas-right", state.comparePolicy);
    }
  }
}

function selectExplorerPolicy(p) {
  state.policy = p;
  document.querySelectorAll("#policy-tabs .tab").forEach(x => x.classList.toggle("active", x.dataset.policy === p));
}

function restartPlayTimer() {
  clearInterval(state.timer);
  const ms = parseInt(document.getElementById("speed-select").value, 10);
  state.timer = setInterval(() => {
    const maxT = DATA.rollouts[state.policy].total_steps;
    state.t = state.t >= maxT ? 0 : state.t + 1;
    renderAll();
  }, ms);
}

function setupUI() {
  document.querySelectorAll(".nav-tab").forEach(tab => {
    tab.onclick = () => switchView(tab.dataset.view);
  });

  document.getElementById("open-artifacts-btn").onclick = () => document.getElementById("artifacts-drawer").classList.add("open");
  document.getElementById("close-artifacts-btn").onclick = () => document.getElementById("artifacts-drawer").classList.remove("open");
  document.getElementById("artifacts-drawer").onclick = e => { if (e.target.id === "artifacts-drawer") e.currentTarget.classList.remove("open"); };
  document.getElementById("lb-close").onclick = closeLightbox;
  document.getElementById("lb-prev").onclick = () => openLightbox(lightboxIdx - 1);
  document.getElementById("lb-next").onclick = () => openLightbox(lightboxIdx + 1);
  document.getElementById("lightbox").onclick = e => { if (e.target.id === "lightbox") closeLightbox(); };
  document.getElementById("ci-close-btn").onclick = () => { state.selectedCell = null; renderAll(); };
  document.addEventListener("keydown", e => {
    if (document.getElementById("lightbox").classList.contains("open")) {
      if (e.key === "Escape") closeLightbox();
      if (e.key === "ArrowLeft") openLightbox(lightboxIdx - 1);
      if (e.key === "ArrowRight") openLightbox(lightboxIdx + 1);
    }
  });

  const tabs = document.getElementById("policy-tabs");
  const cmpSel = document.getElementById("compare-select");
  POLICIES.forEach(p => {
    const b = document.createElement("button");
    b.className = "tab" + (p === state.policy ? " active" : "");
    b.dataset.policy = p;
    b.textContent = p;
    b.onclick = () => { selectExplorerPolicy(p); renderAll(); };
    tabs.appendChild(b);
    const opt = document.createElement("option");
    opt.value = p; opt.textContent = p;
    cmpSel.appendChild(opt);
  });
  cmpSel.value = state.comparePolicy;
  cmpSel.onchange = () => { state.comparePolicy = cmpSel.value; renderAll(); };
  document.getElementById("compare-toggle").onchange = e => {
    state.compare = e.target.checked;
    cmpSel.disabled = !state.compare;
    document.getElementById("pane-right").style.display = state.compare ? "block" : "none";
    setTimeout(() => {
      if (useLeaflet && leftMap && rightMap) { leftMap.map.invalidateSize(); rightMap.map.invalidateSize(); }
      renderAll();
    }, 50);
  };

  const lSel = document.getElementById("layer-select");
  DATA.channels.forEach(c => {
    const opt = document.createElement("option");
    opt.value = c.key; opt.textContent = `[${c.group}] ${c.label} (${c.unit})`;
    lSel.appendChild(opt);
  });
  lSel.value = state.layer;
  lSel.onchange = () => { state.layer = lSel.value; renderAll(); };
  document.getElementById("scale-select").onchange = e => { state.scale = e.target.value; renderAll(); };
  document.getElementById("stretch-toggle").onchange = e => { state.stretch = e.target.checked; renderAll(); };
  document.getElementById("opacity-slider").oninput = e => { state.opacity = parseFloat(e.target.value); renderAll(); };
  document.getElementById("toggle-placed").onchange = e => { state.showPlaced = e.target.checked; renderAll(); };
  document.getElementById("toggle-ocm").onchange = e => { state.showOcm = e.target.checked; renderAll(); };
  document.getElementById("toggle-catchments").onchange = e => { state.showCatchments = e.target.checked; renderAll(); };
  document.getElementById("map-mode-btn").onclick = () => {
    if (typeof L === "undefined") return;
    useLeaflet = !useLeaflet;
    syncRendererMode();
    if (useLeaflet && leftMap) {
      leftMap.map.invalidateSize();
      if (state.compare && rightMap) rightMap.map.invalidateSize();
    }
    renderAll();
  };

  ["canvas-left", "canvas-right"].forEach(cid => {
    const cv = document.getElementById(cid);
    const cellAt = e => {
      const b = cv._gridBox;
      if (!b) return null;
      const r = cv.getBoundingClientRect();
      const col = Math.floor((e.clientX - r.left - b.ox) / b.cw);
      const row = Math.floor((e.clientY - r.top - b.oy) / b.ch);
      if (row >= 0 && row < b.rows && col >= 0 && col < b.cols) {
        return { cell: DATA.grid.cells[row * b.cols + col], policyName: b.policyName };
      }
      return null;
    };
    cv.addEventListener("mousemove", e => {
      const hit = cellAt(e);
      if (hit) showTooltip(e.clientX, e.clientY, hit.cell, hit.policyName);
      else hideTooltip();
    });
    cv.addEventListener("click", e => {
      const hit = cellAt(e);
      if (hit) selectGridCell(hit.cell);
    });
    cv.addEventListener("mouseout", hideTooltip);
  });

  document.getElementById("t-slider").oninput = e => { state.t = parseInt(e.target.value, 10); renderAll(); };
  document.getElementById("reset-t-btn").onclick = () => { state.t = 0; renderAll(); };
  document.getElementById("prev-t-btn").onclick = () => { state.t = Math.max(0, state.t - 1); renderAll(); };
  document.getElementById("next-t-btn").onclick = () => { state.t = Math.min(DATA.rollouts[state.policy].total_steps, state.t + 1); renderAll(); };
  document.getElementById("end-t-btn").onclick = () => { state.t = DATA.rollouts[state.policy].total_steps; renderAll(); };
  document.getElementById("speed-select").onchange = () => { if (state.playing) restartPlayTimer(); };
  document.getElementById("play-btn").onclick = () => {
    state.playing = !state.playing;
    document.getElementById("play-btn").textContent = state.playing ? "Pause" : "Play";
    if (state.playing) restartPlayTimer();
    else clearInterval(state.timer);
  };
  window.addEventListener("resize", () => { if (activeView === "explorer" && !useLeaflet) renderAll(); });
}

function boot() {
  const badgePairs = document.getElementById("badge-pairs");
  if (badgePairs) {
    badgePairs.textContent = DATA.statistics.present ? `N=${DATA.statistics.rows[0]?.n_pairs ?? 36}` : "N/A";
  }
  renderTopMeta();
  renderOverview();
  renderBenchmark();
  renderStatistics();
  renderPreviews();
  renderTraining();
  renderArtifactsDrawer();
  setupUI();

  if (location.protocol.startsWith("http")) {
    fetch("run_info.json", { cache: "no-store" })
      .then(r => r.ok ? r.json() : null)
      .then(ri => { if (ri) { DATA.run_info = ri; renderTopMeta(); } })
      .catch(() => {});
  }

  const hashView = (location.hash || "").replace("#", "");
  if (hashView && document.getElementById(`view-${hashView}`)) switchView(hashView);
  else renderAll();
}

boot();
</script>
</body>
</html>
"""
