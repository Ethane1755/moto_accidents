"""高風險路段地圖 – grid hotspots with Getis-Ord Gi*.

Accidents are binned to a 250 m × 250 m grid. Gi* (3×3 queen window incl. the
cell itself) tests whether a neighbourhood has more accidents than the study
area average; one-sided p-values get a Benjamini–Hochberg FDR correction.
Gi* finds places with many accidents, which are mostly places with a lot of
road and traffic. A second ranking adjusts for road supply: each cell's
expected count μ comes from its OSM road length by class × the county's
accidents per km for that class (build_roads.py), and an Empirical Bayes
(Poisson–gamma) estimate EB = w·μ + (1−w)·y with w = 1/(1 + α μ) shrinks noisy
cells toward μ. Cells are ranked by the excess EB − μ: accidents beyond what
a road of that length and class would normally have. Traffic volumes are not
available, so busy roads still rank high; the excess ranking only removes
the effect of how much road a cell contains.
"""
from __future__ import annotations

import json
import re
from collections import Counter

import numpy as np
import pandas as pd
import shapefile
from scipy import stats

from config import OUT_MAPS, OUT_TABLES, PROCESSED, RAW

CELL_M = 250
LAT0 = 24.80
M_PER_DEG_LAT = 110_574.0
M_PER_DEG_LON = 111_320.0 * np.cos(np.radians(LAT0))

# ------------------------------------------------------------------ boundaries
def hsinchu_towns_geojson() -> dict:
    dest = PROCESSED / "hsinchu_towns.geojson"
    if dest.exists():
        return json.loads(dest.read_text())
    shp = sorted((RAW / "boundaries" / "towns").glob("TOWN_MOI_*.shp"))[-1]
    r = shapefile.Reader(str(shp), encoding="utf-8")
    feats = []
    for sr in r.iterShapeRecords():
        rec = sr.record.as_dict()
        if rec["COUNTYNAME"] not in ("新竹縣", "新竹市"):
            continue
        pts, parts = sr.shape.points, list(sr.shape.parts) + [len(sr.shape.points)]
        rings = []
        for a, b in zip(parts[:-1], parts[1:]):
            ring = [[round(x, 5), round(y, 5)] for x, y in pts[a:b]]
            ring = ring[::2] + [ring[-1]] if len(ring) > 200 else ring
            rings.append(ring)
        feats.append({"type": "Feature",
                      "properties": {"county": rec["COUNTYNAME"], "town": rec["TOWNNAME"]},
                      "geometry": {"type": "MultiPolygon", "coordinates": [[r_] for r_ in rings]}})
    gj = {"type": "FeatureCollection", "features": feats}
    dest.write_text(json.dumps(gj, ensure_ascii=False))
    return gj


# ------------------------------------------------------------------ road names
_CN = dict(zip("一二三四五六七八九十", "1234567891"))
_PREFIX = re.compile(r"^(新竹市|新竹縣)(東區|北區|香山區|[^\s/]{1,2}[鄉鎮市])?")
_VILLAGE = re.compile(r"^[一-鿿]{1,3}[里村](?=[一-鿿\d])")
_ROAD = re.compile(r"((?:台|臺)\d+(?:甲|乙)?線|縣道\d+|竹\d+(?:-\d+)?(?:線|鄉道)?|"
                   r"[一-鿿][一-鿿\d]{0,6}?(?:大道|公路|路|街|陸橋|大橋|橋)"
                   r"(?:[一二三四五六七八九十\d]段)?)")
_SPLIT = re.compile(r"[\d\-之]+[鄰巷弄號]|與|及|、|，|,|交叉|交岔|\s")


def road_names(location: str) -> list[str]:
    out = []
    for part in str(location).split("/"):
        s = _PREFIX.sub("", part.strip())
        s = _VILLAGE.sub("", s)
        chunks = [c for c in _SPLIT.split(s) if c]
        for m in (m for c in chunks for m in _ROAD.findall(c)):
            m = re.sub(r"([一二三四五六七八九])段", lambda x: _CN[x.group(1)] + "段", m)
            m = m.replace("臺", "台")
            if m not in out and len(m) >= 2:
                out.append(m)
    return out


# ------------------------------------------------------------------ Gi*
def getis_ord_gi_star(grid: np.ndarray, active: np.ndarray) -> np.ndarray:
    """Gi* over the `active` cells only (cells with ≥1 accident ≈ the road
    network). Using every grid cell would compare the city against empty
    mountains and flag nearly all urban cells; restricting the universe asks
    "is this neighbourhood busier than a typical road cell?"."""
    x = np.where(active, grid, 0.0).astype(float)
    a = active.astype(float)
    n = a.sum()
    xbar = x[active].mean()
    s = x[active].std()

    def window_sum(m):
        pad = np.pad(m, 1)
        return sum(pad[1 + di: 1 + di + m.shape[0], 1 + dj: 1 + dj + m.shape[1]]
                   for di in (-1, 0, 1) for dj in (-1, 0, 1))

    wsum_x, wi = window_sum(x), window_sum(a)
    num = wsum_x - xbar * wi
    den = s * np.sqrt((n * wi - wi ** 2) / (n - 1))       # binary weights: Σw² = Σw
    z = np.full(x.shape, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):  # inactive cells: 0/0
        z[active] = (num / den)[active]
    return z


def bh_fdr(p: np.ndarray, q: float = 0.05) -> np.ndarray:
    order = np.argsort(p)
    ranked = p[order] * len(p) / (np.arange(len(p)) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(ranked)
    out[order] = ranked
    return out <= q


# ------------------------------------------------------------------ main
MIN_ROAD_KM = 0.02           # cells with accidents but no mapped road: a 20 m stub


def eb_excess(agg: pd.DataFrame) -> pd.DataFrame:
    """Empirical Bayes excess accidents given road length and class."""
    roads = pd.read_csv(PROCESSED / "grid_road_length.csv")
    rates = pd.read_csv(OUT_TABLES / "road_rates_per_km.csv")
    rates = rates[rates["network"].str.startswith("主要") & (rates["county"] != "合計")]
    classes = [c for c in rates["osm_class"].unique() if c in roads.columns]
    r = rates.pivot(index="county", columns="osm_class", values="per_km_year")
    roads["mu_raw"] = sum(roads[c] * roads["county"].map(r[c]) for c in classes) * 3
    roads["road_km"] = roads[classes].sum(axis=1)
    cell = roads.groupby(["gy", "gx"]).agg(
        mu_raw=("mu_raw", "sum"), road_km=("road_km", "sum"),
        km_provincial=("省道/快速道路", "sum"), km_county=("縣鄉道", "sum")).reset_index()
    cell = cell.merge(agg[["gy", "gx", "n"]], on=["gy", "gx"], how="outer")
    cell["n"] = cell["n"].fillna(0)
    cell["road_km"] = cell["road_km"].fillna(0)
    cell[["km_provincial", "km_county"]] = cell[["km_provincial", "km_county"]].fillna(0)
    stub = cell["road_km"] < MIN_ROAD_KM
    base_rate = (cell["mu_raw"].sum() / cell["road_km"].sum())
    cell.loc[stub, "mu_raw"] = cell.loc[stub, "mu_raw"].fillna(0) + \
        (MIN_ROAD_KM - cell.loc[stub, "road_km"]) * base_rate
    cell["mu"] = cell["mu_raw"] * cell["n"].sum() / cell["mu_raw"].sum()   # calibrate total
    y, mu = cell["n"].to_numpy(), cell["mu"].to_numpy()
    alpha = max(float((((y - mu) ** 2 - y).sum()) / (mu ** 2).sum()), 1e-6)
    w = 1 / (1 + alpha * mu)
    cell["eb"] = w * mu + (1 - w) * y
    cell["excess"] = cell["eb"] - mu
    cell["eb_ratio"] = cell["eb"] / mu
    cell = cell.sort_values("excess", ascending=False).reset_index(drop=True)
    cell["eb_rank"] = np.arange(1, len(cell) + 1)
    cell.attrs["alpha"] = alpha
    print(f"EB: {len(cell):,} cells, α = {alpha:.3f}, "
          f"{int(stub.sum())} cells padded to a {MIN_ROAD_KM * 1000:.0f} m stub")
    return cell


def build_hotspots() -> tuple[pd.DataFrame, pd.DataFrame]:
    acc = pd.read_parquet(PROCESSED / "accidents_classified.parquet")
    acc = acc[~acc["coord_imputed"]].copy()
    acc["gx"] = np.floor((acc["lon"] - 120.85) * M_PER_DEG_LON / CELL_M).astype(int)
    acc["gy"] = np.floor((acc["lat"] - 24.40) * M_PER_DEG_LAT / CELL_M).astype(int)
    nx, ny = acc["gx"].max() + 2, acc["gy"].max() + 2
    grid = np.zeros((ny, nx))
    np.add.at(grid, (acc["gy"].to_numpy(), acc["gx"].to_numpy()), 1)
    active = grid > 0
    z = getis_ord_gi_star(grid, active)
    sig = np.zeros(z.shape, dtype=bool)
    sig[active] = bh_fdr(stats.norm.sf(z[active]), q=0.05) & (z[active] > 0)

    osm = pd.read_parquet(PROCESSED / "accidents_osm.parquet")
    acc = acc.join(osm[["osm_class"]])
    acc["is_provincial"] = acc["osm_class"].eq("省道/快速道路")
    acc["roads"] = acc["location"].map(road_names)
    acc["is_intersection"] = acc["road_form"].eq("交岔路口")
    acc["is_rain"] = acc["weather"].eq("雨")
    acc["is_night"] = acc["light"].eq("夜間")
    agg = acc.groupby(["gy", "gx"]).agg(
        n=("severity", "size"), a1=("severity", lambda s: (s == "A1").sum()),
        deaths=("deaths", "sum"), pct_intersection=("is_intersection", "mean"),
        pct_rain=("is_rain", "mean"), pct_night=("is_night", "mean"),
        pct_provincial=("is_provincial", "mean"),
        main_class=("osm_class", lambda s: s.mode().iat[0] if s.notna().any() else "未配對"),
        town=("township", lambda s: s.mode().iat[0] if s.notna().any() else ""),
        county=("county", lambda s: s.mode().iat[0]),
        roads=("roads", lambda s: Counter(r for lst in s for r in lst)),
    ).reset_index()
    agg["label"] = agg["roads"].map(lambda c: " / ".join(r for r, _ in c.most_common(2)))
    agg["gi_z"] = z[agg["gy"], agg["gx"]]
    agg["hotspot_fdr05"] = sig[agg["gy"], agg["gx"]]
    agg["lon_min"] = 120.85 + agg["gx"] * CELL_M / M_PER_DEG_LON
    agg["lat_min"] = 24.40 + agg["gy"] * CELL_M / M_PER_DEG_LAT
    agg["lon_c"] = agg["lon_min"] + CELL_M / M_PER_DEG_LON / 2
    agg["lat_c"] = agg["lat_min"] + CELL_M / M_PER_DEG_LAT / 2
    agg = agg.drop(columns="roads").sort_values("n", ascending=False).reset_index(drop=True)
    agg["rank"] = np.arange(1, len(agg) + 1)

    eb = eb_excess(agg)
    agg = agg.merge(eb[["gy", "gx", "mu", "eb", "excess", "eb_ratio", "eb_rank", "road_km",
                        "km_provincial"]], on=["gy", "gx"], how="left")
    top = agg.head(20)[["rank", "county", "town", "label", "n", "a1", "deaths",
                        "pct_intersection", "pct_rain", "pct_night", "main_class",
                        "pct_provincial", "road_km", "mu", "excess", "eb_rank", "gi_z",
                        "hotspot_fdr05", "lat_c", "lon_c"]]
    top.to_csv(OUT_TABLES / "hotspots_top20.csv", index=False, encoding="utf-8-sig")
    top_eb = (agg.sort_values("eb_rank").head(20)
                 [["eb_rank", "county", "town", "label", "n", "mu", "eb", "excess", "eb_ratio",
                   "road_km", "main_class", "pct_intersection", "a1", "rank", "gi_z",
                   "hotspot_fdr05", "lat_c", "lon_c"]])
    top_eb.to_csv(OUT_TABLES / "hotspots_eb_top20.csv", index=False, encoding="utf-8-sig")
    (OUT_TABLES / "hotspots_eb_meta.json").write_text(json.dumps(
        {"alpha": eb.attrs["alpha"], "n_cells": len(eb),
         "overlap_top20": int(len(set(top["rank"]) & set(top_eb["rank"])))}, indent=2))
    agg.to_csv(PROCESSED / "grid_cells.csv", index=False, encoding="utf-8-sig")
    print(f"cells with ≥1 accident: {len(agg):,}; FDR hotspot cells: {agg['hotspot_fdr05'].sum():,}"
          f" holding {agg.loc[agg['hotspot_fdr05'], 'n'].sum() / agg['n'].sum():.1%} of accidents")
    return agg, top


LEAFLET_TEMPLATE = """<!doctype html>
<html lang="zh-Hant"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>新竹機車事故熱點</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
  :root { --surface:#fcfcfb; --ink:#0b0b0b; --ink2:#52514e; --line:#c3c2b7; }
  @media (prefers-color-scheme: dark) {
    :root:not([data-theme="light"]) { --surface:#1a1a19; --ink:#f0efec; --ink2:#c3c2b7; --line:#383835; }
  }
  :root[data-theme="dark"] { --surface:#1a1a19; --ink:#f0efec; --ink2:#c3c2b7; --line:#383835; }
  html,body { margin:0; height:100%; background:var(--surface); color:var(--ink);
    font-family: system-ui, -apple-system, "PingFang TC", "Noto Sans CJK TC", sans-serif; }
  #map { position:absolute; inset:0; }
  .panel { position:absolute; z-index:1000; top:12px; left:12px; max-width:min(360px, calc(100% - 56px));
    background:var(--surface); color:var(--ink); border:1px solid var(--line); border-radius:8px;
    padding:10px 12px; font-size:13px; line-height:1.45; }
  .panel h1 { font-size:15px; margin:0 0 4px; }
  .panel p { margin:0; color:var(--ink2); }
  .key { display:flex; gap:10px; margin-top:6px; align-items:center; flex-wrap:wrap; }
  .sw { display:inline-block; width:12px; height:12px; border-radius:2px; margin-right:4px; vertical-align:-2px; }
</style></head><body>
<div id="map"></div>
<div class="panel"><h1>新竹縣市機車事故熱點（2023–2025）</h1>
<p>250 m 網格；顏色 = 事故件數；紅框 = Getis-Ord Gi* 顯著熱點（FDR 5%）。黑色數字 = 件數排名；橘色數字 = 依道路長度調整後的超額事故排名（右上角可切換）。點擊網格看細節。</p>
<div class="key"><span><span class="sw" style="background:#cde2fb"></span>少</span>
<span><span class="sw" style="background:#3987e5"></span></span>
<span><span class="sw" style="background:#0d366b"></span>多</span>
<span><span class="sw" style="border:2px solid #d03b3b"></span>熱點</span></div></div>
<script>
const CELLS = __CELLS__;
const TOWNS = __TOWNS__;
const RAMP = ["#cde2fb","#9ec5f4","#6da7ec","#3987e5","#256abf","#184f95","#0d366b"];
const map = L.map('map', {preferCanvas:true}).setView([24.80, 121.01], 12);
L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
  maxZoom: 18, attribution: '&copy; OpenStreetMap contributors'}).addTo(map);
L.geoJSON(TOWNS, {style:{color:'#52514e', weight:1, fill:false}}).addTo(map);
const maxN = Math.max(...CELLS.map(c => c.n));
function color(n){ const t = Math.log(n)/Math.log(maxN); return RAMP[Math.min(RAMP.length-1, Math.floor(t*RAMP.length))]; }
const dLon = __DLON__, dLat = __DLAT__;
const countLayer = L.layerGroup().addTo(map), ebLayer = L.layerGroup();
for (const c of CELLS) {
  const r = L.rectangle([[c.lat_min, c.lon_min],[c.lat_min+dLat, c.lon_min+dLon]], {
    weight: c.hot ? 1.5 : 0, color: c.hot ? '#d03b3b' : color(c.n),
    fillColor: color(c.n), fillOpacity: 0.75});
  r.bindPopup(`<b>${c.label || '（無路名）'}</b><br>${c.county}${c.town}<br>`+
    `事故 ${c.n} 件（A1 ${c.a1}）<br>路口 ${(100*c.pi).toFixed(0)}%・雨天 ${(100*c.pr).toFixed(0)}%・夜間 ${(100*c.pn).toFixed(0)}%<br>`+
    `道路 ${c.km.toFixed(2)} km（${c.cls}）・預期 ${c.mu.toFixed(1)} 件・超額 ${c.ex >= 0 ? '+' : ''}${c.ex.toFixed(1)} 件<br>`+
    `Gi* z = ${c.z.toFixed(1)}${c.rank<=20 ? '<br>件數排名 #' + c.rank : ''}${c.er<=20 ? '<br>超額排名 #' + c.er : ''}`);
  r.addTo(map);
  const pos = [c.lat_min+dLat/2, c.lon_min+dLon/2];
  if (c.rank <= 20) {
    L.marker(pos, {icon: L.divIcon({className:'',
      html:`<div style="font:600 11px system-ui;color:#fff;background:#0b0b0b;border-radius:9px;padding:1px 5px;transform:translate(-50%,-50%);white-space:nowrap">${c.rank}</div>`})}).addTo(countLayer);
  }
  if (c.er <= 20) {
    L.marker(pos, {icon: L.divIcon({className:'',
      html:`<div style="font:600 11px system-ui;color:#fff;background:#c4501f;border-radius:9px;padding:1px 5px;transform:translate(-50%,-50%);white-space:nowrap">${c.er}</div>`})}).addTo(ebLayer);
  }
}
L.control.layers(null, {'件數排名前 20': countLayer, '超額事故排名前 20（依道路長度調整）': ebLayer},
  {collapsed: false}).addTo(map);
</script></body></html>
"""


def write_leaflet(agg: pd.DataFrame, towns: dict) -> None:
    keep = agg[(agg["n"] >= 3) | (agg["eb_rank"] <= 20)]
    cells = [{"lat_min": round(r.lat_min, 6), "lon_min": round(r.lon_min, 6), "n": int(r.n),
              "a1": int(r.a1), "pi": round(r.pct_intersection, 3), "pr": round(r.pct_rain, 3),
              "pn": round(r.pct_night, 3), "z": round(float(r.gi_z), 2), "hot": bool(r.hotspot_fdr05),
              "label": r.label, "county": r.county, "town": r.town, "rank": int(r["rank"]),
              "km": round(float(r.road_km), 3), "cls": r.main_class, "mu": round(float(r.mu), 2),
              "ex": round(float(r.excess), 2), "er": int(r.eb_rank)}
             for _, r in keep.iterrows()]
    html = (LEAFLET_TEMPLATE
            .replace("__CELLS__", json.dumps(cells, ensure_ascii=False))
            .replace("__TOWNS__", json.dumps(towns, ensure_ascii=False))
            .replace("__DLON__", f"{CELL_M / M_PER_DEG_LON:.7f}")
            .replace("__DLAT__", f"{CELL_M / M_PER_DEG_LAT:.7f}"))
    (OUT_MAPS / "hotspot_map.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    towns = hsinchu_towns_geojson()
    agg, top = build_hotspots()
    write_leaflet(agg, towns)
    print(top.to_string(index=False))
