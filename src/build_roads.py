"""Road exposure from OpenStreetMap: length by road class, intersections, and
road length per 250 m grid cell.

Classification (OSM `ref` / `fclass`)
  * 國道／快速公路 – fclass motorway* and trunk* (台68, elevated 台61);
    motorcycles are banned on these, so they are excluded
  * 省道/快速道路 – other roads with numeric ref < 100 (台1, 台3, surface 台61 …)
  * 縣鄉道 – numeric ref 100–199 (縣道) or ref 竹xx (鄉道)
  * 一般道路 – everything else (city streets, village roads, alleys)

Numerator and denominator must use the same classification. The police code
many urban stretches of provincial roads as 市區道路, so every accident is
snapped to the nearest OSM road (≤ 50 m) and counted in that road's OSM
class; the police class is kept only for a cross-tabulation.

Intersections are vertices where ≥ 3 road ends meet; vertices within 25 m
are merged into one intersection (dual carriageways, slip lanes). The main
network excludes fclass "service" (parking aisles, driveways and alleys are
not distinguishable in the extract); a version including it is reported as a
sensitivity check.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
import shapefile
from matplotlib.path import Path as MplPath
from scipy import stats
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from config import BBOX, COUNTY_ORDER, OUT_TABLES, PROCESSED, RAW
from hotspots import CELL_M, M_PER_DEG_LAT, M_PER_DEG_LON, hsinchu_towns_geojson

ROAD_FCLASS = {"motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link",
               "secondary", "secondary_link", "tertiary", "tertiary_link", "unclassified",
               "residential", "living_street", "service"}
OSM_CLASS_ORDER = ["一般道路", "省道/快速道路", "縣鄉道"]
POLICE_TO_GROUP = {"市區道路": "一般道路", "村里道路": "一般道路", "其他": "一般道路",
                   "省道/快速道路": "省道/快速道路", "縣鄉道": "縣鄉道"}
SNAP_M = 50.0
JUNCTION_MERGE_M = 25.0
DENSIFY_M = 20.0
YEARS = 3


def osm_class(fclass: str, ref: str) -> str:
    if fclass.startswith(("motorway", "trunk")):
        return "國道"                       # 國道 and 快速公路: no motorcycles
    best = "一般道路"
    for r in re.split(r"[;,/ ]+", ref or ""):
        if not r:
            continue
        m = re.match(r"^(?:台|臺)?(\d+)", r)
        if m:
            n = int(m.group(1))
            if n < 100:
                return "省道/快速道路"
            if n < 200:
                best = "縣鄉道"
        elif r.startswith("竹"):
            best = "縣鄉道"
    return best


def xy(lon, lat):
    """Local metric coordinates (same projection as the hotspot grid)."""
    return ((np.asarray(lon) - BBOX["lon_min"]) * M_PER_DEG_LON,
            (np.asarray(lat) - BBOX["lat_min"]) * M_PER_DEG_LAT)


def read_segments() -> pd.DataFrame:
    r = shapefile.Reader(str(RAW / "osm" / "gis_osm_roads_free_1.shp"), encoding="utf-8")
    fields = [f[0] for f in r.fields[1:]]
    i_f, i_r = fields.index("fclass"), fields.index("ref")
    bbox = [BBOX["lon_min"], BBOX["lat_min"], BBOX["lon_max"], BBOX["lat_max"]]
    rows = []
    for way, sr in enumerate(r.iterShapeRecords(bbox=bbox)):
        fc = sr.record[i_f]
        if fc not in ROAD_FCLASS:
            continue
        cls = osm_class(fc, sr.record[i_r])
        pts = np.asarray(sr.shape.points)
        parts = list(sr.shape.parts) + [len(pts)]
        for a, b in zip(parts[:-1], parts[1:]):
            p = pts[a:b]
            if len(p) < 2:
                continue
            rows.append(pd.DataFrame({"way": way, "fclass": fc, "osm_class": cls,
                                      "lon1": p[:-1, 0], "lat1": p[:-1, 1],
                                      "lon2": p[1:, 0], "lat2": p[1:, 1],
                                      "end1": np.r_[True, np.zeros(len(p) - 2, bool)],
                                      "end2": np.r_[np.zeros(len(p) - 2, bool), True]}))
    seg = pd.concat(rows, ignore_index=True)
    x1, y1 = xy(seg["lon1"], seg["lat1"])
    x2, y2 = xy(seg["lon2"], seg["lat2"])
    seg["x1"], seg["y1"], seg["x2"], seg["y2"] = x1, y1, x2, y2
    seg["len_m"] = np.hypot(x2 - x1, y2 - y1)
    return seg


def assign_county(lon, lat) -> np.ndarray:
    towns = hsinchu_towns_geojson()
    out = np.full(len(lon), None, dtype=object)
    pts = np.column_stack([lon, lat])
    for f in towns["features"]:
        for poly in f["geometry"]["coordinates"]:
            ring = np.asarray(poly[0])
            lo, hi = ring.min(0), ring.max(0)
            cand = np.where((pts[:, 0] >= lo[0]) & (pts[:, 0] <= hi[0]) &
                            (pts[:, 1] >= lo[1]) & (pts[:, 1] <= hi[1]) & (out == None))[0]  # noqa: E711
            if len(cand):
                inside = MplPath(ring).contains_points(pts[cand])
                out[cand[inside]] = f["properties"]["county"]
    return out


def junctions(seg: pd.DataFrame) -> pd.DataFrame:
    """Merged intersections (≥ 3 road ends at a vertex) with their county."""
    k1 = list(zip(seg["lon1"].round(7), seg["lat1"].round(7)))
    k2 = list(zip(seg["lon2"].round(7), seg["lat2"].round(7)))
    deg = pd.Series(k1 + k2).value_counts()
    nodes = np.array([k for k, d in deg.items() if d >= 3])
    if len(nodes) == 0:
        return pd.DataFrame(columns=["lon", "lat"])
    x, y = xy(nodes[:, 0], nodes[:, 1])
    pairs = cKDTree(np.column_stack([x, y])).query_pairs(JUNCTION_MERGE_M, output_type="ndarray")
    n = len(nodes)
    g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    _, lab = connected_components(g, directed=False)
    j = pd.DataFrame({"lon": nodes[:, 0], "lat": nodes[:, 1], "c": lab}).groupby("c").mean()
    return j.reset_index(drop=True)


def poisson_ci(k, scale):
    lo = np.where(k > 0, stats.chi2.ppf(0.025, 2 * k) / 2, 0.0)
    hi = stats.chi2.ppf(0.975, 2 * (k + 1)) / 2
    return lo / scale, hi / scale


def snap_accidents(acc: pd.DataFrame, seg: pd.DataFrame) -> pd.DataFrame:
    """Nearest road (densified to ≤ 20 m pieces) for every accident."""
    n_piece = np.maximum(1, np.ceil(seg["len_m"] / DENSIFY_M).astype(int)).to_numpy()
    idx = np.repeat(np.arange(len(seg)), n_piece)
    t = (np.concatenate([np.arange(k) for k in n_piece]) + 0.5) / np.repeat(n_piece, n_piece)
    px = seg["x1"].to_numpy()[idx] + t * (seg["x2"].to_numpy()[idx] - seg["x1"].to_numpy()[idx])
    py = seg["y1"].to_numpy()[idx] + t * (seg["y2"].to_numpy()[idx] - seg["y1"].to_numpy()[idx])
    ax, ay = xy(acc["lon"], acc["lat"])
    d, j = cKDTree(np.column_stack([px, py])).query(np.column_stack([ax, ay]))
    out = pd.DataFrame({"snap_m": d, "osm_class": seg["osm_class"].to_numpy()[idx[j]],
                        "osm_fclass": seg["fclass"].to_numpy()[idx[j]]}, index=acc.index)
    out.loc[out["snap_m"] > SNAP_M, ["osm_class", "osm_fclass"]] = None
    return out


def main() -> None:
    seg = read_segments()
    seg["county"] = assign_county(((seg["lon1"] + seg["lon2"]) / 2).to_numpy(),
                                  ((seg["lat1"] + seg["lat2"]) / 2).to_numpy())
    seg = seg[seg["county"].notna() & (seg["osm_class"] != "國道")].reset_index(drop=True)
    print(f"OSM: {len(seg):,} segments, {seg['len_m'].sum() / 1000:,.0f} km of road "
          f"({seg.loc[seg.fclass != 'service', 'len_m'].sum() / 1000:,.0f} km excl. service)")

    acc = pd.read_parquet(PROCESSED / "accidents_classified.parquet")
    acc = acc[~acc["coord_imputed"]].copy()

    networks = {"主要（不含 service）": seg[seg["fclass"] != "service"], "含 service": seg}
    length_rows, rate_rows, eq_rows = [], [], []
    for net_label, s in networks.items():
        snap = snap_accidents(acc, s)
        a = acc.join(snap)
        jn = junctions(s)
        jn["county"] = assign_county(jn["lon"].to_numpy(), jn["lat"].to_numpy())
        for county in COUNTY_ORDER + ["合計"]:
            sc = s if county == "合計" else s[s["county"] == county]
            ac = a if county == "合計" else a[a["county"] == county]
            jc = jn if county == "合計" else jn[jn["county"] == county]
            km = sc.groupby("osm_class")["len_m"].sum() / 1000
            for cls in OSM_CLASS_ORDER:
                k = int((ac["osm_class"] == cls).sum())
                lo, hi = poisson_ci(k, km.get(cls, np.nan) * YEARS)
                length_rows.append({"network": net_label, "county": county, "osm_class": cls,
                                    "km": km.get(cls, 0.0)})
                rate_rows.append({"network": net_label, "county": county, "osm_class": cls,
                                  "km": km.get(cls, 0.0), "accidents": k,
                                  "per_km_year": k / (km.get(cls, np.nan) * YEARS),
                                  "CI_low": lo, "CI_high": hi})
            # intersections vs road segments (police road form, all classes)
            n_int = len(jc)
            k_int = int((ac["road_form"] == "交岔路口").sum())
            k_seg = int(ac["road_form"].isin(["直路", "彎道"]).sum())
            km_all = sc["len_m"].sum() / 1000
            per_int = k_int / (n_int * YEARS)
            per_km = k_seg / (km_all * YEARS)
            eq_rows.append({"network": net_label, "county": county, "intersections": n_int,
                            "accidents_at_intersections": k_int, "per_intersection_year": per_int,
                            "km_road": km_all, "accidents_on_segments": k_seg,
                            "per_km_year_segment": per_km,
                            "equivalent_segment_m": 1000 * per_int / per_km})
        if net_label.startswith("主要"):
            main_snap, main_junctions = snap, jn
    rates = pd.DataFrame(rate_rows)
    base = rates[rates["osm_class"] == "一般道路"].set_index(["network", "county"])["per_km_year"]
    rates["RR_vs_一般道路"] = rates["per_km_year"] / rates.set_index(
        ["network", "county"]).index.map(base)
    rates.to_csv(OUT_TABLES / "road_rates_per_km.csv", index=False, encoding="utf-8-sig")
    eq = pd.DataFrame(eq_rows)
    eq.to_csv(OUT_TABLES / "intersection_equivalence.csv", index=False, encoding="utf-8-sig")
    print(rates.round(3).to_string(index=False))
    print(eq.round(3).to_string(index=False))

    # police class vs OSM class of the snapped road
    a = acc.join(main_snap)
    a["police_group"] = a["road_class"].map(POLICE_TO_GROUP)
    xt = pd.crosstab(a["police_group"], a["osm_class"].fillna("未配對（> 50 m）"))
    xt.to_csv(OUT_TABLES / "road_class_police_vs_osm.csv", encoding="utf-8-sig")
    print(xt)
    main_snap.to_parquet(PROCESSED / "accidents_osm.parquet")
    main_junctions.to_csv(PROCESSED / "osm_junctions.csv", index=False)

    # road length per 250 m hotspot cell (main network), split by OSM class
    s = networks["主要（不含 service）"]
    n_piece = np.maximum(1, np.ceil(s["len_m"] / DENSIFY_M).astype(int)).to_numpy()
    idx = np.repeat(np.arange(len(s)), n_piece)
    t = (np.concatenate([np.arange(k) for k in n_piece]) + 0.5) / np.repeat(n_piece, n_piece)
    lon = s["lon1"].to_numpy()[idx] + t * (s["lon2"].to_numpy()[idx] - s["lon1"].to_numpy()[idx])
    lat = s["lat1"].to_numpy()[idx] + t * (s["lat2"].to_numpy()[idx] - s["lat1"].to_numpy()[idx])
    piece = pd.DataFrame({
        "gx": np.floor((lon - 120.85) * M_PER_DEG_LON / CELL_M).astype(int),
        "gy": np.floor((lat - 24.40) * M_PER_DEG_LAT / CELL_M).astype(int),
        "county": s["county"].to_numpy()[idx], "osm_class": s["osm_class"].to_numpy()[idx],
        "km": (s["len_m"].to_numpy() / n_piece)[idx] / 1000})
    grid = piece.pivot_table(index=["gy", "gx", "county"], columns="osm_class", values="km",
                             aggfunc="sum", fill_value=0.0).reset_index()
    grid.columns.name = None
    grid.to_csv(PROCESSED / "grid_road_length.csv", index=False, encoding="utf-8-sig")
    print(f"grid cells with road: {len(grid):,}")


if __name__ == "__main__":
    main()
