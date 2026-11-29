"""Vector graphics for the slide deck (outputs/slides/*.svg).

Same data as make_figures.py, drawn for slides: no titles or footnotes (the
slide carries them), large type, the deck's palette, transparent background,
and text converted to paths so the SVGs render identically anywhere.
Each figure's size in inches × 100 equals its box on the slide in px, so
17.5 pt type shows at about 24 px.
"""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shapefile
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.patches import Circle, Polygon, Rectangle
from matplotlib.path import Path as MplPath
from pathlib import Path
from scipy.spatial import Voronoi, cKDTree

from config import OUT_TABLES, PROCESSED, RAW, ROOT
from hotspots import CELL_M, M_PER_DEG_LAT, M_PER_DEG_LON

OUT = ROOT / "outputs" / "slides"
INK, BODY, MUTED, LINE = "#16202E", "#46505E", "#6B6A66", "#D9DEE6"
BLUE, BLUE_T, ORANGE, ORANGE_T, AQUA = "#2A78D6", "#1F5FAF", "#EB6834", "#B5481B", "#1BAF7A"
LAND, BORDER, ROAD, ROAD2 = "#EEF1F4", "#AEB5BF", "#C9CED6", "#9AA3AF"
SEQ = ["#DCE9FA", "#B5D0F3", "#86B2EA", "#4F8FDD", "#2A6FC2", "#184F95", "#0D366B"]
SEQ_CMAP = LinearSegmentedColormap.from_list("seq", SEQ)
COS = np.cos(np.radians(24.8))

plt.rcParams.update({
    "font.family": ["Noto Sans CJK TC", "PingFang TC", "Heiti TC", "sans-serif"],
    "font.size": 18, "axes.unicode_minus": False, "svg.fonttype": "path",
    "figure.facecolor": "none", "axes.facecolor": "none", "savefig.transparent": True,
    "axes.edgecolor": LINE, "axes.labelcolor": BODY, "xtick.color": MUTED,
    "ytick.color": BODY, "axes.spines.top": False, "axes.spines.right": False,
    "grid.color": LINE, "grid.linewidth": 1.0, "legend.frameon": False,
    "xtick.labelsize": 17.5, "ytick.labelsize": 18, "axes.labelsize": 18,
})


def fig_px(w, h):
    return plt.figure(figsize=(w / 100, h / 100))


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, format="svg")
    if os.environ.get("SLIDE_PREVIEW"):             # PNG copies for checking layout
        prev = Path(os.environ["SLIDE_PREVIEW"])
        prev.mkdir(parents=True, exist_ok=True)
        fig.patch.set_facecolor("#FCFCFB")
        fig.savefig(prev / name.replace(".svg", ".png"), format="png", dpi=100,
                    facecolor="#FCFCFB", transparent=False)
    plt.close(fig)
    print("saved", name)


def towns():
    return json.loads((PROCESSED / "hsinchu_towns.geojson").read_text())["features"]


def label_point(ring, n=80):
    """Point inside the polygon farthest from its edge (its visual centre)."""
    xy = ring * [COS, 1]
    seg = np.concatenate([np.linspace(a, b, 8, endpoint=False) for a, b in zip(xy[:-1], xy[1:])])
    (x0, y0), (x1, y1) = xy.min(0), xy.max(0)
    gx, gy = np.meshgrid(np.linspace(x0, x1, n), np.linspace(y0, y1, n))
    cand = np.column_stack([gx.ravel(), gy.ravel()])
    cand = cand[MplPath(xy).contains_points(cand)]
    d, _ = cKDTree(seg).query(cand)
    bx, by = cand[d.argmax()]
    return bx / COS, by


def draw_towns(ax, fill=LAND, lw=0.8, colors=None):
    for f in towns():
        c = fill if colors is None else colors.get(f["properties"]["town"], fill)
        for poly in f["geometry"]["coordinates"]:
            ax.add_patch(Polygon(np.array(poly[0]), closed=True, fc=c, ec=BORDER, lw=lw, zorder=0))


def map_axes(ax, x0, x1, y0, y1):
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect(1 / COS)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def osm_roads(bbox, classes=None):
    """[(fclass, name, Nx2 lon/lat array)] inside bbox (lon0, lat0, lon1, lat1)."""
    r = shapefile.Reader(str(RAW / "osm" / "gis_osm_roads_free_1.shp"), encoding="utf-8")
    out = []
    for sr in r.iterShapeRecords(bbox=list(bbox), fields=["fclass", "name"]):
        fc = sr.record["fclass"]
        if classes is not None and fc not in classes:
            continue
        pts = np.asarray(sr.shape.points)
        parts = list(sr.shape.parts) + [len(pts)]
        for a, b in zip(parts[:-1], parts[1:]):
            out.append((fc, sr.record["name"] or "", pts[a:b]))
    return out


MAIN = {"primary", "primary_link", "secondary", "secondary_link", "trunk", "trunk_link"}
MINOR = {"tertiary", "tertiary_link", "unclassified", "residential", "living_street"}


def draw_roads(ax, roads, main_lw=2.2, minor_lw=1.0):
    for fc, _, p in roads:
        if fc in MAIN:
            ax.plot(p[:, 0], p[:, 1], color=ROAD2, lw=main_lw, solid_capstyle="round", zorder=1)
        elif fc in MINOR:
            ax.plot(p[:, 0], p[:, 1], color=ROAD, lw=minor_lw, solid_capstyle="round", zorder=1)


# ------------------------------------------------------------------ township map
def township_map():
    """Full-height map for the opening slide (1080 × 1000 px, legend inset)."""
    acc = pd.read_parquet(PROCESSED / "accidents_classified.parquet")
    per_year = acc.groupby("township").size() / 3
    bins = [0, 100, 500, 1000, 2000, 4000, 1e9]
    labels = ["< 100", "100–500", "500–1,000", "1,000–2,000", "2,000–4,000", "≥ 4,000"]
    ramp = ["#6E9FDD", "#A8C7EE", "#DCE8F7", "#F8D3BF", "#EE8A5C", "#C4501F"]   # low → high
    idx = np.digitize(per_year, bins[1:-1])
    colors = {t: ramp[i] for t, i in zip(per_year.index, idx)}
    fig = fig_px(1080, 1000)
    ax = fig.add_axes([0, 0, 1, 1])
    draw_towns(ax, colors=colors, lw=1.2)
    map_axes(ax, 120.80, 121.42, 24.46, 24.99)
    # 北區 is too small for its label: put it outside on a level leader line
    offsets = {"北區": (-0.05, 0.0)}
    for f in towns():
        t = f["properties"]["town"]
        ring = np.array(max((p[0] for p in f["geometry"]["coordinates"]), key=len))
        # 竹東鎮 is a long thin strip whose widest spot is at its edge
        x, y = ring.mean(0) if t == "竹東鎮" else label_point(ring)
        dx, dy = offsets.get(t, (0, 0))
        v = per_year.get(t, 0)
        col = "#FCFCFB" if v >= 4000 and t not in offsets else INK
        if t in offsets:
            ax.plot([x, x + dx * 0.72], [y, y + dy], color=MUTED, lw=1, zorder=3)
        ax.text(x + dx, y + dy, t, ha="center", va="center", fontsize=20, color=col, zorder=3)
    lax = fig.add_axes([0.02, 0.03, 0.3, 0.36])
    lax.axis("off")
    lax.set_xlim(0, 1)
    lax.set_ylim(0, len(labels) + 1.6)
    lax.text(0, len(labels) + 0.9, "每年事故（件）", fontsize=20, color=BODY, va="center")
    for i, (lab, c) in enumerate(zip(labels[::-1], ramp[::-1])):
        y = len(labels) - i - 0.2
        lax.add_patch(Rectangle((0, y - 0.34), 0.16, 0.68, fc=c, ec="none"))
        lax.text(0.24, y, lab, fontsize=19, color=BODY, va="center")
    save(fig, "township_map.svg")


# ------------------------------------------------------------------ matching infographic
def matching():
    st = pd.read_csv(PROCESSED / "stations.csv", index_col=0)
    st = st[st["pct_missing_raw"] < 50]
    acc = pd.read_parquet(PROCESSED / "accidents_classified.parquet")
    fig = fig_px(1664, 540)
    # (a) stations and nearest-station cells
    ax = fig.add_axes([0.0, 0.02, 0.5, 0.96])
    draw_towns(ax)
    pts = np.column_stack([st["lon"] * COS, st["lat"]])
    far = np.array([[100, 0], [140, 0], [100, 40], [140, 40]]) * [COS, 1]
    vor = Voronoi(np.vstack([pts, far]))
    clip = MplPath.make_compound_path(*[MplPath(np.array(p[0])) for f in towns()
                                        for p in f["geometry"]["coordinates"]])
    for i in range(len(pts)):
        reg = vor.regions[vor.point_region[i]]
        if -1 in reg or not reg:
            continue
        poly = vor.vertices[reg] / [COS, 1]
        patch = Polygon(poly, closed=True, fill=False, ec=BLUE, lw=1.2, alpha=0.7, zorder=2)
        ax.add_patch(patch)
        patch.set_clip_path(clip, ax.transData)
    ax.plot(st["lon"], st["lat"], "^", color=INK, ms=11, mec="#FCFCFB", mew=1.5, zorder=4)
    # an example accident in 竹北 at about the median distance
    ex = acc[(acc["township"] == "竹北市") & acc["station_km"].between(2.1, 2.4)].iloc[0]
    s = st.loc[ex["station_id"]]
    ax.plot([ex["lon"], s["lon"]], [ex["lat"], s["lat"]], color=ORANGE, lw=2.5, zorder=5)
    ax.plot(ex["lon"], ex["lat"], "o", color=ORANGE, ms=13, mec="#FCFCFB", mew=2, zorder=6)
    r_deg = 2.24 / 111.32 / COS
    ax.add_patch(Circle((s["lon"], s["lat"]), r_deg, fill=False, ec=ORANGE, lw=1.8, ls="--",
                        zorder=5, transform=ax.transData))
    ax.text(ex["lon"] - 0.012, ex["lat"] - 0.004, "事故", fontsize=20, color=ORANGE_T,
            ha="right", va="top")
    ax.text(s["lon"] + 0.01, s["lat"] + 0.012, "最近測站", fontsize=20, color=INK, ha="left",
            va="bottom", bbox=dict(boxstyle="round,pad=0.15", fc="#FCFCFB", ec="none", alpha=0.9))
    map_axes(ax, 120.90, 121.30, 24.62, 24.96)
    # (b) snap to the nearest road within 50 m
    ax2 = fig.add_axes([0.53, 0.02, 0.47, 0.96])
    osm = pd.read_parquet(PROCESSED / "accidents_osm.parquet")
    cand = acc.join(osm)
    cand = cand[(cand["township"] == "東區") & cand["snap_m"].between(18, 26)
                & cand["road_form"].eq("直路")].iloc[3]
    lon0, lat0 = cand["lon"], cand["lat"]
    half = 160 / M_PER_DEG_LAT
    bbox = (lon0 - half * 1.6 / COS, lat0 - half, lon0 + half * 1.6 / COS, lat0 + half)
    roads = osm_roads(bbox, MAIN | MINOR)
    draw_roads(ax2, roads, main_lw=9, minor_lw=6)
    # nearest point on the roads
    best = (1e9, None)
    for _, _, p in roads:
        x = (p[:, 0] - lon0) * M_PER_DEG_LON
        y = (p[:, 1] - lat0) * M_PER_DEG_LAT
        for k in range(len(p) - 1):
            ax_, ay_, bx, by = x[k], y[k], x[k + 1], y[k + 1]
            dx, dy = bx - ax_, by - ay_
            t = np.clip(-(ax_ * dx + ay_ * dy) / max(dx * dx + dy * dy, 1e-9), 0, 1)
            d = np.hypot(ax_ + t * dx, ay_ + t * dy)
            if d < best[0]:
                best = (d, (lon0 + (ax_ + t * dx) / M_PER_DEG_LON, lat0 + (ay_ + t * dy) / M_PER_DEG_LAT))
    sx, sy = best[1]
    r50 = 50 / M_PER_DEG_LAT
    ax2.add_patch(Circle((lon0, lat0), r50, fill=True, fc=ORANGE, alpha=0.08, ec="none", zorder=2))
    ax2.add_patch(Circle((lon0, lat0), r50, fill=False, ec=ORANGE, lw=2, ls="--", zorder=3))
    ax2.plot([lon0, sx], [lat0, sy], color=INK, lw=2, zorder=4)
    ax2.plot(sx, sy, "o", color=BLUE, ms=13, mec="#FCFCFB", mew=2, zorder=5)
    ax2.plot(lon0, lat0, "o", color=ORANGE, ms=15, mec="#FCFCFB", mew=2, zorder=6)
    ax2.text(lon0 + 0.00022, lat0 + 0.00012, "事故座標", fontsize=20, color=ORANGE_T, va="bottom")
    ax2.text(sx - 0.00022, sy - 0.00012, "最近的道路", fontsize=20, color=BLUE_T, ha="right", va="top",
             bbox=dict(boxstyle="round,pad=0.15", fc="#FCFCFB", ec="none", alpha=0.9))
    ax2.text(lon0 + r50 / COS * 0.75, lat0 - r50 * 1.05, "50 m", fontsize=18, color=ORANGE_T)
    map_axes(ax2, bbox[0], bbox[2], bbox[1], bbox[3])
    save(fig, "matching.svg")


# ------------------------------------------------------------------ rain ratio by hour
def rain_by_hour():
    rw = pd.read_csv(OUT_TABLES / "rate_hour_weather.csv")
    r = rw.pivot(index="hour", columns="weather", values="rate_per_h")
    ratio = (r["雨"] / r["無雨"]).to_numpy()
    fig = fig_px(1664, 520)
    ax = fig.add_axes([0.07, 0.16, 0.92, 0.8])
    for h0, h1 in ((-0.5, 5.5), (17.5, 23.5)):
        ax.axvspan(h0, h1, color="#E7ECF3", zorder=0, lw=0)
    for h, v in enumerate(ratio):
        c = ORANGE if v > 1 else "#86B2EA"
        ax.bar(h, np.log2(v), bottom=0, width=0.7, color=c, zorder=2)
    ax.axhline(0, color=INK, lw=1.2, zorder=3)
    ticks = [0.6, 0.8, 1, 1.25, 1.5, 2]
    ax.set_yticks(np.log2(ticks), [f"{t:g}" for t in ticks])
    ax.set_ylim(np.log2(0.55), np.log2(2.1))
    ax.set_xticks(range(0, 24, 2), [f"{h:02d}" for h in range(0, 24, 2)])
    ax.set_xlim(-0.6, 23.6)
    ax.yaxis.grid(True, zorder=0)
    ax.tick_params(length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("時刻")
    ax.set_ylabel("下雨 ÷ 無雨（每小時事故）")
    ax.text(2.5, np.log2(1.95), "天黑", fontsize=18, color=BODY, ha="center")
    ax.text(20.5, np.log2(1.95), "天黑", fontsize=18, color=BODY, ha="center")
    ax.text(11.5, np.log2(1.95), "白天", fontsize=18, color=BODY, ha="center")
    ax.text(7.6, np.log2(1.55), "↑ 下雨時事故較多", fontsize=20, color=ORANGE_T, ha="center", va="center")
    ax.text(7.6, np.log2(0.68), "↓ 下雨時事故較少", fontsize=20, color=BLUE_T, ha="center", va="center")
    save(fig, "rain_by_hour.svg")


# ------------------------------------------------------------------ exposure (QIE)
def qie_breakeven():
    q = pd.read_csv(OUT_TABLES / "qie_moto_share.csv").set_index("light")
    be = pd.read_csv(OUT_TABLES / "rain_exposure_breakeven.csv").set_index("stratum")
    fig = fig_px(1664, 580)
    ax = fig.add_axes([0.04, 0.17, 0.4, 0.75])
    rows = [("天黑", "天黑", BLUE), ("日間", "白天", ORANGE)]
    for y, (k, lab, c) in enumerate(rows):
        r = q.loc[k]
        ax.plot([r.share_ratio_low, r.share_ratio_high], [y, y], color=c, lw=4, solid_capstyle="round")
        ax.plot(r.share_ratio, y, "o", color=c, ms=16, mec="#FCFCFB", mew=2.5)
        ax.text(r.share_ratio, y + 0.28, f"{r.share_ratio:.2f}", ha="center", fontsize=20, color=INK)
        ax.text(0.81, y, lab, va="center", fontsize=20, color=INK)
    ax.axvline(1, color=MUTED, lw=1.2)
    ax.set_xlim(0.8, 1.2)
    ax.set_ylim(-0.6, 1.7)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.xaxis.grid(True)
    ax.set_xticks([0.85, 0.9, 1.0, 1.1])
    ax.set_xlabel("下雨時，路上機車占比的變化")
    ax2 = fig.add_axes([0.56, 0.17, 0.42, 0.78])
    r = np.linspace(0.5, 1.06, 113)
    for lab, name, c in (("夜間", "夜間", BLUE), ("日間", "白天", ORANGE)):
        row = be.loc[lab]
        ax2.fill_between(r, row.CI_low / r, row.CI_high / r, color=c, alpha=0.13, lw=0)
        ax2.plot(r, row.rate_IRR / r, color=c, lw=3)
        ax2.plot(row.qie_share_ratio, row.per_rider_IRR_qie, "o", color=c, ms=14, mec="#FCFCFB", mew=2.5)
        ax2.text(0.51, row.rate_IRR / 0.5 + 0.06, name, fontsize=20, ha="right", va="bottom",
                 color=BLUE_T if lab == "夜間" else ORANGE_T)
    ax2.axhline(1, color=MUTED, lw=1.2)
    ax2.set_xlim(1.06, 0.5)
    ax2.set_ylim(0.8, 3.1)
    ax2.set_yticks([1, 1.5, 2, 2.5, 3])
    ax2.yaxis.grid(True)
    ax2.set_xlabel("雨天機車量 ÷ 無雨機車量（r）")
    ax2.set_ylabel("每位騎士的雨天風險比")
    save(fig, "qie_breakeven.svg")


# ------------------------------------------------------------------ police definitions
def police_defs():
    w = pd.read_csv(OUT_TABLES / "police_wet_effects.csv")
    light = pd.read_csv(OUT_TABLES / "sensitivity_rain_by_light.csv")
    fig = fig_px(1664, 520)
    ax = fig.add_axes([0.08, 0.17, 0.9, 0.72])
    defs = [("測站雨量（主模型）", BLUE), ("警方天候＝雨", ORANGE), ("警方路面＝濕", AQUA)]
    levels = [("夜間", "夜間"), ("晨昏", "晨昏"), ("日間", "白天")]
    for k, (lab, c) in enumerate(defs):
        for y, (lev, _) in enumerate(levels):
            if k == 0:
                r = light[(light.model == "主模型") & (light.light == lev)].iloc[0]
            else:
                r = w[(w.indicator == lab) & (w.light == lev)].iloc[0]
            yy = y + 0.22 - 0.22 * k
            ax.plot([r.CI_low, r.CI_high], [yy, yy], color=c, lw=3.5, solid_capstyle="round")
            ax.plot(r.IRR, yy, "o", color=c, ms=13, mec="#FCFCFB", mew=2,
                    label=lab if y == 0 else None)
    ax.set_yticks(range(len(levels)), [n for _, n in levels])
    ax.tick_params(axis="y", length=0, labelsize=20)
    ax.spines["left"].set_visible(False)
    ax.set_xscale("log")
    ticks = [0.8, 1, 1.25, 1.5, 2]
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.set_xlim(0.78, 2.0)
    ax.axvline(1, color=MUTED, lw=1.2)
    ax.xaxis.grid(True)
    ax.set_xlabel("下雨（路面濕）時的事故率比")
    ax.legend(loc="lower right", ncol=3, fontsize=18, bbox_to_anchor=(1, 1.0), handletextpad=0.2)
    save(fig, "police_defs.svg")


# ------------------------------------------------------------------ per-km rates
CLASS_COLORS = {"一般道路": "#9AA3AF", "縣鄉道": BLUE, "省道/快速道路": ORANGE}


def per_km():
    rt = pd.read_csv(OUT_TABLES / "road_rates_per_km.csv")
    rt = rt[rt.network.str.startswith("主要")]
    keys = ["一般道路", "縣鄉道", "省道/快速道路"]
    names = ["一般道路", "縣鄉道", "省道"]
    fig = fig_px(1664, 540)
    for k, county in enumerate(["新竹市", "新竹縣"]):
        ax = fig.add_axes([0.02 + 0.5 * k, 0.1, 0.44, 0.76])
        d = rt[rt.county == county].set_index("osm_class").reindex(keys)
        base = d.loc["一般道路", "per_km_year"]
        top = rt[rt.county != "合計"]["per_km_year"].max() * 1.25
        for i, (key, nm) in enumerate(zip(keys, names)):
            v = d.loc[key, "per_km_year"]
            ax.bar(i, v, width=0.62, color=CLASS_COLORS[key], zorder=2)
            ax.text(i, v + top * 0.02, f"{v:.1f}", ha="center", va="bottom", fontsize=22, color=INK)
            if key != "一般道路":
                ax.text(i, v + top * 0.12, f"{v / base:.1f}×", ha="center", va="bottom", fontsize=19,
                        color=ORANGE_T if v > base else BLUE_T)
        ax.set_xticks(range(3), names)
        ax.tick_params(axis="x", length=0, labelsize=20)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_ylim(0, top)
        ax.set_title(county, fontsize=22, color=INK, loc="left", pad=12)
    save(fig, "per_km.svg")


# ------------------------------------------------------------------ model fit
def model_fit():
    f = pd.read_csv(OUT_TABLES / "count_frequency_fit.csv").iloc[:9]
    fig = fig_px(1664, 520)
    ax = fig.add_axes([0.07, 0.15, 0.92, 0.72])
    series = [("M0_Poisson", ORANGE, "卜瓦松（只有主效果）"), ("M0_NB2", "#9DC0EE", "負二項（只有主效果）"),
              ("M1_NB2", BLUE_T, "負二項＋結構交互項（主模型）")]
    x = f["count"].to_numpy()
    w = 0.26
    for k, (col, c, lab) in enumerate(series):
        err = f[col] - f["observed"]
        ax.bar(x + (k - 1) * w, err, width=w * 0.92, color=c, label=lab, zorder=2)
    ax.axhline(0, color=INK, lw=1.2, zorder=3)
    ax.set_xticks(x, [str(v) for v in x])
    ax.tick_params(axis="x", length=0)
    ax.yaxis.grid(True, zorder=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("一格裡的事故件數")
    ax.set_ylabel("預測格數 − 實際格數")
    ax.legend(loc="lower right", bbox_to_anchor=(1, 0.98), ncol=3, fontsize=18)
    save(fig, "model_fit.svg")


def model_aic():
    c = pd.read_csv(OUT_TABLES / "model_comparison.csv")
    c["d"] = c["AIC"] - c["AIC"].min()
    names = {"M0 卜瓦松": "卜瓦松（只有主效果）", "M0 負二項": "負二項（只有主效果）",
             "M1 卜瓦松": "卜瓦松＋結構交互項", "M1 負二項（主模型）": "負二項＋結構交互項（主模型）",
             "M1 零膨脹負二項": "零膨脹負二項＋結構交互項"}
    fig = fig_px(1664, 480)
    ax = fig.add_axes([0.3, 0.08, 0.68, 0.88])
    y = np.arange(len(c))[::-1]
    for yy, r in zip(y, c.itertuples()):
        main = "主模型" in r.model
        ax.barh(yy, max(r.d, 60), height=0.6, color=BLUE if main else "#C9CED6", zorder=2)
        ax.text(max(r.d, 60) + 300, yy, "最佳" if main else f"+{r.d:,.0f}", va="center", fontsize=20,
                color=BLUE_T if main else BODY)
        ax.text(-0.01, yy, names[r.model], transform=ax.get_yaxis_transform(), ha="right",
                va="center", fontsize=20, color=INK)
    ax.set_yticks([])
    ax.set_xticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xlim(0, c["d"].max() * 1.15)
    save(fig, "model_aic.svg")


# ------------------------------------------------------------------ typhoons
def typhoons():
    ev = pd.read_csv(OUT_TABLES / "typhoon_events.csv", parse_dates=["start"])
    fig = fig_px(1000, 620)
    ax = fig.add_axes([0.2, 0.13, 0.76, 0.85])
    y = np.arange(len(ev))[::-1]
    for yy, r in zip(y, ev.itertuples()):
        c = ORANGE if r.ratio_high < 1 else "#9AA3AF"
        ax.plot([r.ratio_low, r.ratio_high], [yy, yy], color=c, lw=3, solid_capstyle="round")
        ax.plot(r.ratio, yy, "o", color=c, ms=11, mec="#FCFCFB", mew=1.5)
        ax.text(-0.01, yy, f"{r.start.year} {r.name}", transform=ax.get_yaxis_transform(),
                ha="right", va="center", fontsize=17.5, color=INK)
    ax.axvline(1, color=MUTED, lw=1.2)
    ax.set_xlim(0.4, 1.45)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.xaxis.grid(True)
    ax.set_xticks([0.5, 0.75, 1, 1.25])
    ax.set_xlabel("實際事故 ÷ 平時同時段預期")
    save(fig, "typhoons.svg")


# ------------------------------------------------------------------ severity
def severity():
    o = pd.read_csv(OUT_TABLES / "severity_or.csv")
    pick = [("省道/快速道路", "郊區省道（vs 市區道路）"), ("人與車", "撞到行人（vs 車與車）"),
            ("縣鄉道", "縣鄉道（vs 市區道路）"), ("單一車輛", "自摔、撞物（vs 車與車）"),
            ("彎道", "彎道（vs 直路）"), ("夜間", "夜間（vs 白天）"), ("雨", "下雨（vs 無雨）")]
    o = o.set_index("level")
    fig = fig_px(1664, 600)
    ax = fig.add_axes([0.24, 0.12, 0.74, 0.86])
    for y, (lev, lab) in enumerate(pick[::-1]):
        r = o.loc[lev]
        sig = r.p_value < 0.05
        c = ORANGE if sig else "#9AA3AF"
        ax.plot([r.CI_low, r.CI_high], [y, y], color=c, lw=4, solid_capstyle="round")
        ax.plot(r.OR, y, "o", color=c, ms=15, mec="#FCFCFB", mew=2.5)
        ax.text(r.CI_high * 1.08, y, f"{r.OR:.1f} 倍" + ("" if sig else "（不顯著）"),
                va="center", fontsize=20, color=INK if sig else MUTED)
        ax.text(0.25, y, lab, va="center", ha="right", fontsize=20, color=INK,
                transform=ax.get_yaxis_transform() if False else ax.transData)
    ax.set_xscale("log")
    ticks = [0.5, 1, 2, 5, 10, 30]
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.set_xlim(0.3, 120)
    ax.axvline(1, color=MUTED, lw=1.2)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.xaxis.grid(True)
    ax.set_xlabel("致死的勝算（倍）")
    save(fig, "severity.svg")


# ------------------------------------------------------------------ hotspot cells
def hotspot_map():
    """Full-height hotspot map for the opening chapter (1080 × 1000 px)."""
    cells = pd.read_csv(PROCESSED / "grid_cells.csv")
    dlon, dlat = CELL_M / M_PER_DEG_LON, CELL_M / M_PER_DEG_LAT
    fig = fig_px(1080, 1000)
    ax = fig.add_axes([0, 0, 1, 1])
    draw_towns(ax)
    x0, x1, y0, y1 = 120.895, 121.095, 24.712, 24.881
    norm = LogNorm(1, cells["n"].max())
    sub = cells[(cells["n"] >= 2) & cells["lon_c"].between(x0, x1) & cells["lat_c"].between(y0, y1)]
    for r in sub.itertuples():
        ax.add_patch(Rectangle((r.lon_min, r.lat_min), dlon, dlat, lw=0, fc=SEQ_CMAP(norm(r.n)),
                               zorder=1))
    for r in sub[sub["hotspot_fdr05"]].itertuples():
        ax.add_patch(Rectangle((r.lon_min, r.lat_min), dlon, dlat, fill=False, ec=ORANGE, lw=1.4,
                               zorder=2))
    for t, (x, y) in {"竹北市": (121.01, 24.852), "東區": (121.0, 24.775), "北區": (120.925, 24.82),
                      "香山區": (120.92, 24.765), "竹東鎮": (121.075, 24.745),
                      "湖口鄉": (121.03, 24.875), "寶山鄉": (121.03, 24.73)}.items():
        ax.text(x, y, t, fontsize=22, color=INK, ha="center",
                bbox=dict(boxstyle="round,pad=0.2", fc="#FCFCFB", ec="none", alpha=0.85), zorder=4)
    lax = fig.add_axes([0.03, 0.03, 0.4, 0.1])
    lax.axis("off")
    lax.set_xlim(0, 10)
    lax.set_ylim(0, 2)
    lax.add_patch(Rectangle((-0.2, -0.05), 7.8, 1.9, fc="#FCFCFB", ec="none", alpha=0.92))
    for i, c in enumerate(SEQ):
        lax.add_patch(Rectangle((i * 0.5, 1.05), 0.5, 0.6, fc=c, ec="none"))
    lax.text(3.8, 1.35, "事故越多越深", fontsize=19, color=BODY, va="center")
    lax.add_patch(Rectangle((0, 0.1), 0.5, 0.6, fill=False, ec=ORANGE, lw=2))
    lax.text(0.8, 0.4, "顯著熱點", fontsize=19, color=BODY, va="center")
    map_axes(ax, x0, x1, y0, y1)
    save(fig, "hotspot_map.svg")


# ------------------------------------------------------------------ 西大路 zoom
def xidalu():
    acc = pd.read_parquet(PROCESSED / "accidents_classified.parquet")
    acc = acc[~acc["coord_imputed"]]
    bbox = (120.948, 24.787, 120.992, 24.8135)
    roads = osm_roads(bbox, MAIN | MINOR)
    xi = [p for fc, n, p in roads if n == "西大路"]
    others = [(n, p) for fc, n, p in roads if n and n != "西大路" and "西大路" not in n]
    # junctions: vertices shared by 西大路 and a named cross street
    xi_pts = {tuple(np.round(pt, 6)) for p in xi for pt in p}
    junc = {}
    for n, p in others:
        for pt in p:
            k = tuple(np.round(pt, 6))
            if k in xi_pts:
                junc.setdefault(k, set()).add(n)
    J = pd.DataFrame([{"lon": k[0], "lat": k[1], "name": "／".join(sorted(v))} for k, v in junc.items()])
    # merge junction nodes within 30 m (dual carriageways)
    xy = np.column_stack([(J.lon - bbox[0]) * M_PER_DEG_LON, (J.lat - bbox[1]) * M_PER_DEG_LAT])
    lab = np.arange(len(J))
    for i, j in cKDTree(xy).query_pairs(30):
        lab[lab == lab[j]] = lab[i]
    J["g"] = lab
    J = J.groupby("g").agg(lon=("lon", "mean"), lat=("lat", "mean"),
                           name=("name", lambda s: "／".join(sorted(set("／".join(s).split("／")))))).reset_index()
    axy = np.column_stack([(acc.lon - bbox[0]) * M_PER_DEG_LON, (acc.lat - bbox[1]) * M_PER_DEG_LAT])
    jxy = np.column_stack([(J.lon - bbox[0]) * M_PER_DEG_LON, (J.lat - bbox[1]) * M_PER_DEG_LAT])
    J["n"] = [len(x) for x in cKDTree(axy).query_ball_point(jxy, 50)]
    J = J.sort_values("n", ascending=False).reset_index(drop=True)
    J["short"] = J["name"].str.replace(r"(一|二|三)段", lambda m: "123"["一二三".index(m.group(1))] + "段",
                                       regex=True)
    J.to_csv(OUT_TABLES / "xidalu_junctions.csv", index=False, encoding="utf-8-sig")
    fig = fig_px(1000, 600)
    ax = fig.add_axes([0, 0, 1, 1])
    draw_roads(ax, [(fc, n, p) for fc, n, p in roads if n != "西大路"], main_lw=3, minor_lw=1.4)
    for p in xi:
        ax.plot(p[:, 0], p[:, 1], color=ORANGE, lw=7, solid_capstyle="round", zorder=3)
    top = J.head(6)
    nmax = top["n"].max()
    for i, r in top.iterrows():
        ax.plot(r.lon, r.lat, "o", ms=30, color=INK, mec="#FCFCFB", mew=2.5, zorder=5)
        ax.text(r.lon, r.lat, str(i + 1), ha="center", va="center", fontsize=17.5, color="#FCFCFB",
                zorder=6)
    nw = max(xi, key=lambda p: p[:, 1].max())
    k = int(np.argmax(nw[:, 1]))
    ax.text(nw[k, 0] + 0.0012, nw[k, 1] - 0.0004, "西大路", fontsize=24, color=ORANGE_T, va="top",
            bbox=dict(boxstyle="round,pad=0.15", fc="#FCFCFB", ec="none", alpha=0.9), zorder=6)
    map_axes(ax, *bbox[::2], *bbox[1::2]) if False else map_axes(ax, bbox[0], bbox[2], bbox[1], bbox[3])
    save(fig, "xidalu.svg")
    return top


# ------------------------------------------------------------------ excess-accident points
def eb_points():
    cells = pd.read_csv(PROCESSED / "grid_cells.csv")
    top = cells[cells["eb_rank"] <= 20].sort_values("eb_rank").copy()
    jn = pd.read_csv(PROCESSED / "osm_junctions.csv")
    jxy = np.column_stack([jn.lon * M_PER_DEG_LON, jn.lat * M_PER_DEG_LAT])
    d, k = cKDTree(jxy).query(np.column_stack([top.lon_c * M_PER_DEG_LON, top.lat_c * M_PER_DEG_LAT]))
    top["px"] = np.where(d <= 180, jn.lon.to_numpy()[k], top.lon_c)
    top["py"] = np.where(d <= 180, jn.lat.to_numpy()[k], top.lat_c)
    top[["eb_rank", "county", "town", "label", "n", "mu", "excess", "px", "py"]].to_csv(
        OUT_TABLES / "eb_junction_points.csv", index=False, encoding="utf-8-sig")
    fig = fig_px(1664, 600)
    core = (120.944, 120.986, 24.786, 24.823)
    views = [(fig.add_axes([0, 0, 0.6, 1]), (120.88, 121.12, 24.715, 24.875)),
             (fig.add_axes([0.62, 0, 0.38, 1]), core)]
    for ax, (x0, x1, y0, y1) in views:
        draw_towns(ax)
        draw_roads(ax, osm_roads((x0, y0, x1, y1), MAIN if ax is views[0][0] else MAIN | MINOR),
                   main_lw=1.6 if ax is views[0][0] else 3, minor_lw=1.0)
        map_axes(ax, x0, x1, y0, y1)
    c0, c1, d0, d1 = core
    views[0][0].add_patch(Rectangle((c0, d0), c1 - c0, d1 - d0, fill=False, ec=INK, lw=1.5, zorder=4))
    placed = {0: [], 1: []}
    for r in top.itertuples():
        in_core = c0 <= r.px <= c1 and d0 <= r.py <= d1
        k = 1 if in_core else 0
        ax = views[k][0]
        x0, x1 = ax.get_xlim()
        gap = 40 * (x1 - x0) / (ax.get_window_extent().width)         # 40 px in data units
        clash = lambda x, y: any(np.hypot((x - a) * COS, y - b) < gap * COS   # noqa: E731
                                 for a, b in placed[k])
        x, y = r.px, r.py
        if clash(x, y):
            for m in (1, 2, 3):
                cands = [(r.px + m * gap, r.py), (r.px - m * gap, r.py),
                         (r.px, r.py - m * gap * COS), (r.px, r.py + m * gap * COS)]
                free = [c for c in cands if not clash(*c)]
                if free:
                    x, y = free[0]
                    break
        placed[k].append((x, y))
        if (x, y) != (r.px, r.py):
            ax.plot([r.px, x], [r.py, y], color=INK, lw=1.2, zorder=4)
            ax.plot(r.px, r.py, "o", ms=6, color=INK, zorder=4)
        ax.plot(x, y, "o", ms=26, color=ORANGE_T if r.county == "新竹縣" else INK,
                mec="#FCFCFB", mew=2, zorder=5)
        ax.text(x, y, str(int(r.eb_rank)), ha="center", va="center", fontsize=17.5,
                color="#FCFCFB", zorder=6)
    save(fig, "eb_points.svg")
    return top


# ------------------------------------------------------------------ 2025 per-km prediction
def oos_per_km():
    o = pd.read_csv(OUT_TABLES / "oos_per_km.csv")
    order = [("新竹市", "縣鄉道"), ("新竹市", "一般道路"), ("新竹市", "省道/快速道路"),
             ("新竹縣", "省道/快速道路"), ("新竹縣", "縣鄉道"), ("新竹縣", "一般道路")]
    fig = fig_px(1664, 560)
    ax = fig.add_axes([0.2, 0.15, 0.78, 0.83])
    for y, (c, cls) in enumerate(order[::-1]):
        r = o[(o.county == c) & (o.road_class == cls)].iloc[0]
        ax.plot([r.PI_low, r.PI_high], [y, y], color=BLUE, lw=10, alpha=0.3, solid_capstyle="round")
        ax.plot(r.pred_per_km, y, "|", color=BLUE, ms=26, mew=4)
        ax.plot(r.obs_per_km, y, "o", color=ORANGE, ms=15, mec="#FCFCFB", mew=2.5)
        ax.text(-0.01, y, f"{c} {cls.replace('/快速道路', '')}", transform=ax.get_yaxis_transform(),
                ha="right", va="center", fontsize=20, color=INK)
        ax.text(max(r.PI_high, r.obs_per_km) * 1.04, y, ("±0%" if abs(r.error_pct) < 0.5 else f"{r.error_pct:+.0f}%"), va="center",
                fontsize=19, color=BODY)
    ax.set_xscale("log")
    ticks = [3, 5, 10, 20, 30]
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.set_xlim(3, 34)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.xaxis.grid(True)
    ax.set_xlabel("2025 年每公里事故數（對數尺度）")
    ax.plot([], [], "|", color=BLUE, ms=20, mew=4, label="預測（淡藍 = 95% 區間）")
    ax.plot([], [], "o", color=ORANGE, ms=13, label="實際")
    ax.legend(loc="lower right", fontsize=18, ncol=2, bbox_to_anchor=(1, 0.98))
    save(fig, "oos_per_km.svg")


# ------------------------------------------------------------------ 2026 forecast
def forecast_2026():
    o = pd.read_csv(OUT_TABLES / "forecast_2026_per_km.csv")
    order = [("新竹市", "縣鄉道"), ("新竹市", "一般道路"), ("新竹市", "省道/快速道路"),
             ("新竹縣", "省道/快速道路"), ("新竹縣", "縣鄉道"), ("新竹縣", "一般道路")]
    fig = fig_px(1040, 600)
    ax = fig.add_axes([0.24, 0.15, 0.66, 0.74])
    for y, (c, cls) in enumerate(order[::-1]):
        r = o[(o.county == c) & (o.road_class == cls)].iloc[0]
        ax.plot([r.PI_low, r.PI_high], [y, y], color=BLUE, lw=12, alpha=0.3, solid_capstyle="round")
        ax.plot(r.pred_per_km, y, "|", color=BLUE, ms=28, mew=4)
        ax.plot(r.obs_2025_per_km, y, "o", color="#9AA3AF", ms=13, mec="#FCFCFB", mew=2)
        ax.text(-0.02, y, f"{c} {cls.replace('/快速道路', '')}", transform=ax.get_yaxis_transform(),
                ha="right", va="center", fontsize=20, color=INK)
        ax.text(1.02, y, f"{r.pred_per_km:.1f}", transform=ax.get_yaxis_transform(), ha="left",
                va="center", fontsize=22, color=BLUE_T, fontweight="bold")
    ax.set_xscale("log")
    ticks = [3, 5, 10, 20, 30]
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.set_xlim(3, 32)
    ax.set_ylim(-0.6, 5.6)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.xaxis.grid(True)
    ax.set_xlabel("每公里每年事故數（對數尺度）")
    ax.plot([], [], "|", color=BLUE, ms=20, mew=4, label="2026 預測（淡藍 = 95% 區間）")
    ax.plot([], [], "o", color="#9AA3AF", ms=12, label="2025 實際")
    ax.legend(loc="lower left", fontsize=18, ncol=2, bbox_to_anchor=(-0.3, 1.0))
    save(fig, "forecast_2026.svg")


# ------------------------------------------------------------------ robustness
def robust():
    eff = pd.read_csv(OUT_TABLES / "sensitivity_effects.csv")
    light = pd.read_csv(OUT_TABLES / "sensitivity_rain_by_light.csv")
    models = [("主模型", BLUE), ("排除颱風警報期間", ORANGE), ("排除颱風與豪雨日", AQUA)]
    rows = [("時段（工作日；參考 日間離峰）", "晨峰(07-08)", "晨峰"),
            ("天候（參考 無雨）", "雨", "雨天"),
            ("道路型態（市區道路；參考 直路）", "交岔路口", "路口"),
            (None, "日間", "白天下雨"), (None, "夜間", "夜間下雨")]
    fig = fig_px(900, 580)
    ax = fig.add_axes([0.2, 0.13, 0.78, 0.74])
    for y, (g, lev, lab) in enumerate(rows[::-1]):
        for k, (m, c) in enumerate(models):
            r = (light[(light.model == m) & (light.light == lev)].iloc[0] if g is None else
                 eff[(eff.model == m) & (eff.group == g) & (eff.level == lev)].iloc[0])
            yy = y + 0.2 - 0.2 * k
            ax.plot([r.CI_low, r.CI_high], [yy, yy], color=c, lw=3, solid_capstyle="round")
            ax.plot(r.IRR, yy, "o", color=c, ms=10, mec="#FCFCFB", mew=1.5,
                    label=m if y == 0 else None)
        ax.text(-0.02, y, lab, transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontsize=19, color=INK)
    ax.set_xscale("log")
    ticks = [0.8, 1, 1.5, 2, 3]
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.axvline(1, color=MUTED, lw=1.2)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.xaxis.grid(True)
    ax.set_xlabel("事故率比")
    ax.legend(loc="lower left", bbox_to_anchor=(-0.2, 1.0), ncol=3, fontsize=17.5,
              handletextpad=0.1, columnspacing=0.8)
    save(fig, "robust.svg")


if __name__ == "__main__":
    township_map()
    matching()
    rain_by_hour()
    qie_breakeven()
    police_defs()
    per_km()
    model_fit()
    model_aic()
    typhoons()
    severity()
    hotspot_map()
    print(xidalu()[["name", "n"]])
    eb_points()
    oos_per_km()
    forecast_2026()
    robust()
