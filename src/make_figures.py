"""Figures for the report (static PNGs in outputs/figures/)."""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.patches import Polygon, Rectangle

from config import LIGHT_ORDER, OUT_FIGS, OUT_TABLES, PERIOD_ORDER, PROCESSED, RAIN_BANDS

# ---- palette (reference data-viz palette, light mode)
SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, CRITICAL = "#2a78d6", "#eb6834", "#d03b3b"
SEQ = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
SEQ_CMAP = LinearSegmentedColormap.from_list("seq_blue", SEQ)
DIV_CMAP = LinearSegmentedColormap.from_list(
    "div", ["#184f95", "#6da7ec", "#f0efec", "#ec8a85", "#b8302f"])

plt.rcParams.update({
    "font.family": ["Noto Sans CJK TC", "PingFang TC", "Heiti TC", "sans-serif"],
    "axes.unicode_minus": False, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
    "axes.titlecolor": INK, "axes.titlesize": 13, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "xtick.color": MUTED, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
    "grid.color": GRID, "grid.linewidth": 0.8, "font.size": 10, "figure.dpi": 110,
    "savefig.dpi": 200, "legend.frameon": False,
})

# groups as named in outputs/tables/irr_effects.csv → (display title, reference label)
FOREST_GROUPS = [
    ("時段（工作日；參考 日間離峰）", "時段・工作日", "日間離峰(09-16)"),
    ("時段（休假日；參考 日間離峰）", "時段・休假日", "日間離峰(09-16)"),
    ("天候（參考 無雨）", "天候", "無雨"),
    ("光線（參考 日間）", "光線（太陽高度角）", "日間"),
    ("道路型態（市區道路；參考 直路）", "道路型態（市區道路）", "直路"),
    ("道路類別（直路；參考 市區道路）", "道路類別（直路）", "市區道路"),
]


def save(fig, name):
    fig.savefig(OUT_FIGS / name, bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


# ------------------------------------------------------------------ 1. forest
def _forest(ax, eff, groups, ticks, show_legend=False):
    rows = []
    for g, title, ref in groups:
        rows.append((title, None, None, True))
        rows.append((f"{ref}（參考）", g, None, False))
        for lev in eff.loc[eff["group"] == g, "level"].unique():
            rows.append((lev, g, lev, False))
    ypos = np.arange(len(rows))[::-1]
    for y, (label, g, lev, hdr) in zip(ypos, rows):
        if hdr:
            ax.text(-0.02, y, label, transform=ax.get_yaxis_transform(), ha="right",
                    va="center", fontweight="bold", color=INK, fontsize=10)
            continue
        ax.text(-0.02, y, label, transform=ax.get_yaxis_transform(), ha="right",
                va="center", color=MUTED if lev is None else INK2, fontsize=9)
        if lev is None:
            ax.plot(1, y, "o", ms=6, mfc=SURFACE, mec=MUTED, mew=1.2)
            continue
        for model, color, off in (("NB2", BLUE, 0.14), ("Poisson", ORANGE, -0.14)):
            r = eff[(eff["model"] == model) & (eff["group"] == g) & (eff["level"] == lev)].iloc[0]
            ax.plot([r.CI_low, r.CI_high], [y + off] * 2, color=color, lw=2,
                    solid_capstyle="round")
            ax.plot(r.IRR, y + off, "o", ms=6, color=color, mec=SURFACE, mew=1.5)
            if model == "NB2":
                ax.text(1.02, y, f"{r.IRR:.3g}  ({r.CI_low:.3g}–{r.CI_high:.3g})",
                        transform=ax.get_yaxis_transform(), va="center", fontsize=8.5, color=INK2)
    ax.axvline(1, color=AXIS, lw=1, zorder=0)
    ax.set_xscale("log")
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.set_xlim(ticks[0] * 0.8, ticks[-1] * 1.25)
    ax.xaxis.grid(True)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.text(1.02, len(rows) - 0.3, "NB2 IRR (95% CI)", transform=ax.get_yaxis_transform(),
            fontsize=8.5, color=MUTED, va="bottom")
    return len(rows)


def fig_forest():
    eff = pd.read_csv(OUT_TABLES / "irr_effects.csv")
    eff = eff[eff["model"].isin(["NB2", "Poisson"])]
    g_rate, g_road = FOREST_GROUPS[:4], FOREST_GROUPS[4:]
    n_rate = 2 * len(g_rate) + sum((eff.group == g).sum() // 2 for g, _, _ in g_rate)
    n_road = 2 * len(g_road) + sum((eff.group == g).sum() // 2 for g, _, _ in g_road)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8.6, 0.27 * (n_rate + n_road) + 2.6),
                                 height_ratios=[n_rate, n_road], gridspec_kw={"hspace": 0.32})
    _forest(a1, eff, g_rate, [0.1, 0.25, 0.5, 1, 2, 3])
    a1.set_title("(a) 事故率比（每暴露小時）", fontsize=11, loc="left")
    _forest(a2, eff, g_road, [0.005, 0.02, 0.1, 0.5, 1, 2])
    a2.set_title("(b) 道路事故頻率比（無道路長度/流量資料，非每公里風險）", fontsize=11, loc="left")
    a2.set_xlabel("IRR（對數尺度；> 1 代表高於參考組）")
    a1.plot([], [], "o-", color=BLUE, lw=2, label="負二項 NB2（主模型 M1）")
    a1.plot([], [], "o-", color=ORANGE, lw=2, label="卜瓦松（M1）")
    a1.legend(loc="lower left", bbox_to_anchor=(0, 1.03), ncol=2, fontsize=9, handlelength=1.6)
    fig.suptitle("圖 1　新竹縣市機車事故之影響因子：IRR 與 95% 信賴區間", x=0.01, ha="left",
                 fontsize=13, fontweight="bold", y=0.985)
    fig.subplots_adjust(top=0.92, bottom=0.07)
    fig.text(0.01, 0.005, "控制：縣市、日別、年度、月份，及時段×日別、縣市×道路、道路型態×類別。"
             "道路 IRR 為兩縣市平均（對數尺度）。", fontsize=8, color=MUTED)
    save(fig, "fig1_forest_irr.png")


# ------------------------------------------------------------------ 2. heatmap
def fig_heatmap():
    bands = [lab for _, _, lab in RAIN_BANDS]
    rb = pd.read_csv(OUT_TABLES / "rate_hour_rainband.csv")
    rw = pd.read_csv(OUT_TABLES / "rate_hour_weather.csv")
    rate = rb.pivot(index="rain_band", columns="hour", values="rate_per_h").reindex(bands)
    expo = rb.pivot(index="rain_band", columns="hour", values="exposure_h").reindex(bands)
    rw_rate = rw.pivot(index="weather", columns="hour", values="rate_per_h")
    ratio = pd.DataFrame({
        "雨 / 無雨": rw_rate.loc["雨"] / rw_rate.loc["無雨"],
        "小雨 / 無雨": rate.loc["小雨"] / rate.loc["無雨"],
        "中大雨 / 無雨": rate.loc["中大雨"] / rate.loc["無雨"],
    }).T

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 5.4), height_ratios=[3, 3],
                                 gridspec_kw={"hspace": 0.55})
    im = a1.imshow(rate.to_numpy(), aspect="auto", cmap=SEQ_CMAP, vmin=0)
    for (i, j), v in np.ndenumerate(rate.to_numpy()):
        a1.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7.5,
                color="#ffffff" if v > np.nanmax(rate.to_numpy()) * 0.55 else INK)
    a1.set_yticks(range(len(bands)), bands)
    a1.set_xticks(range(24), [f"{h:02d}" for h in range(24)])
    a1.set_title("圖 2a　每小時機車事故數（兩縣市合計），依時刻 × 降雨強度")
    cb = fig.colorbar(im, ax=a1, fraction=0.02, pad=0.01)
    cb.set_label("件 / 小時", color=INK2)
    cb.outline.set_visible(False)

    vals = ratio.to_numpy()
    lim = float(np.ceil(np.nanmax(np.abs(np.log2(vals))) * 4) / 4)
    im2 = a2.imshow(np.log2(vals), aspect="auto", cmap=DIV_CMAP,
                    norm=matplotlib.colors.Normalize(-lim, lim))
    for (i, j), v in np.ndenumerate(vals):
        a2.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5,
                color="#ffffff" if abs(np.log2(v)) > lim * 0.6 else INK)
    a2.set_yticks(range(len(ratio)), ratio.index)
    a2.set_xticks(range(24), [f"{h:02d}" for h in range(24)])
    a2.set_xlabel("時刻（時）")
    a2.set_title("圖 2b　粗事故率比（相對同時刻無雨；未調整月份等因素）")
    cb2 = fig.colorbar(im2, ax=a2, fraction=0.02, pad=0.01)
    ticks = [t for t in (0.5, 0.67, 1, 1.5, 2) if abs(np.log2(t)) <= lim]
    cb2.set_ticks(np.log2(ticks), labels=[f"{t:g}" for t in ticks])
    cb2.set_label("率比", color=INK2)
    cb2.outline.set_visible(False)
    for a in (a1, a2):
        a.tick_params(length=0)
        for sp in a.spines.values():
            sp.set_visible(False)
    thin = (expo < 30).to_numpy()                 # rows: 無雨, 小雨, 中大雨
    for (i, j), t in np.ndenumerate(thin):
        if t:
            a1.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, hatch="///",
                                   edgecolor=MUTED, lw=0))
            if i == 2:                            # 中大雨 / 無雨 row in panel b
                a2.add_patch(Rectangle((j - 0.5, 1.5), 1, 1, fill=False, hatch="///",
                                       edgecolor=MUTED, lw=0))
    fig.text(0.125, 0.0, "斜線 = 該時刻中大雨暴露不足 30 小時，比值不穩定。"
             "率 = Σ縣市（事故數 ÷ 暴露時數），即全新竹每小時預期事故數。",
             fontsize=8, color=MUTED)
    save(fig, "fig2_heatmap_hour_weather.png")


# ------------------------------------------------------------------ 3. strata
def fig_rain_strata():
    s = pd.read_csv(OUT_TABLES / "rain_irr_by_stratum.csv")
    eff = pd.read_csv(OUT_TABLES / "irr_effects.csv")
    rain_main = eff[(eff.model == "NB2") & (eff.level == "雨")].iloc[0]
    lr = pd.read_csv(OUT_TABLES / "lr_tests.csv").set_index("test")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), width_ratios=[6, 3.4],
                             gridspec_kw={"wspace": 0.55})
    for ax, by, order in ((axes[0], "時段 × 天候", PERIOD_ORDER),
                          (axes[1], "光線 × 天候", LIGHT_ORDER)):
        d = s[s["by"] == by].set_index("level").reindex(order)
        y = np.arange(len(d))[::-1]
        ax.axvline(1, color=AXIS, lw=1, zorder=0)
        ax.axvline(rain_main.IRR, color=BLUE, lw=1, alpha=0.35, zorder=0)
        ax.hlines(y, d.CI_low, d.CI_high, color=BLUE, lw=2)
        ax.plot(d.IRR, y, "o", color=BLUE, ms=7, mec=SURFACE, mew=1.5)
        for yy, (_, r) in zip(y, d.iterrows()):
            ax.text(r.CI_high * 1.02, yy, f"{r.IRR:.2f}", va="center", fontsize=8.5, color=INK2)
        ax.set_yticks(y, d.index)
        ax.set_xscale("log")
        ax.xaxis.grid(True)
        xt = [0.8, 1, 1.25, 1.5, 2, 2.5]
        ax.set_xticks(xt, [str(t) for t in xt])
        ax.minorticks_off()
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        row = lr.loc[f"負二項 M1 + {by}"]
        ax.set_title(f"{by}　LR = {row.LR:.1f}, df = {int(row.df)}, p = {row.p_value:.3g}",
                     fontsize=11)
        ax.set_xlabel("雨天 IRR（相對無雨）")
    fig.suptitle("圖 3　不同時段與光線下的雨天效果（NB2 交互作用模型）", x=0.01, ha="left",
                 fontsize=13, fontweight="bold", y=1.04)
    fig.text(0.01, -0.06, f"淡藍直線 = 主模型雨天 IRR {rain_main.IRR:.2f}；灰線 = 1。"
             "交互作用檢定為概似比檢定（NB2）。", fontsize=8, color=MUTED)
    save(fig, "fig3_rain_by_stratum.png")


# ------------------------------------------------------------------ 4. model fit
def fig_model_fit():
    f = pd.read_csv(OUT_TABLES / "count_frequency_fit.csv")
    comp = pd.read_csv(OUT_TABLES / "model_comparison.csv")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.3), width_ratios=[1, 1.5],
                                 gridspec_kw={"wspace": 0.45})
    # (a) ΔAIC
    d = comp.assign(dAIC=comp["AIC"] - comp["AIC"].min())
    y = np.arange(len(d))[::-1]
    a1.barh(y, d["dAIC"], height=0.5, color=[BLUE if "主模型" in m else "#c3c2b7" for m in d.model])
    for yy, r in zip(y, d.itertuples()):
        a1.text(r.dAIC + d["dAIC"].max() * 0.02, yy,
                f"{r.dAIC:,.0f}　(χ²/df {r.Pearson_chi2_df:.2f})", va="center", fontsize=8.5, color=INK2)
    a1.set_yticks(y, d["model"])
    a1.tick_params(axis="y", length=0)
    a1.spines["left"].set_visible(False)
    a1.xaxis.grid(True)
    a1.set_xlim(0, d["dAIC"].max() * 1.45)
    a1.set_xlabel("ΔAIC（相對最佳模型；越小越好）")
    a1.set_title("(a) 資訊準則", fontsize=11)
    # (b) rootogram residuals
    x = f["count"].to_numpy()
    a2.axhline(0, color=AXIS, lw=1)
    series = (("M0_Poisson", ORANGE, "M0 卜瓦松"), ("M0_NB2", "#1baf7a", "M0 負二項"),
              ("M1_Poisson", "#eda100", "M1 卜瓦松"), ("M1_NB2", BLUE, "M1 負二項（主模型）"))
    for col, color, lab in series:
        a2.plot(x, np.sqrt(f["observed"]) - np.sqrt(f[col]), "o-", color=color, lw=2, ms=6,
                mec=SURFACE, mew=1.5, label=lab)
    a2.set_xticks(x, [str(v) for v in x[:-1]] + [f"{x[-1]}+"])
    a2.yaxis.grid(True)
    a2.set_xlabel("每格事故數")
    a2.set_ylabel("√觀察 − √預期")
    a2.set_title("(b) 根號圖殘差：> 0 低估、< 0 高估", fontsize=11)
    a2.legend(loc="lower right", fontsize=8.5, ncol=2)
    fig.suptitle("圖 4　模型比較：卜瓦松 vs 負二項，主效果 (M0) vs 加入結構交互項 (M1)",
                 x=0.01, ha="left", fontsize=13, fontweight="bold", y=1.02)
    save(fig, "fig4_model_comparison.png")


# ------------------------------------------------------------------ 5. trend
def fig_monthly():
    acc = pd.read_parquet(PROCESSED / "accidents_classified.parquet")
    m = acc.groupby([acc["datetime"].dt.to_period("M"), "county"]).size().unstack()
    fig, ax = plt.subplots(figsize=(10, 3.6))
    x = m.index.to_timestamp()
    for county, color in (("新竹縣", BLUE), ("新竹市", ORANGE)):
        ax.plot(x, m[county], color=color, lw=2, solid_joinstyle="round")
        ax.text(x[-1] + pd.Timedelta(days=12), m[county].iloc[-1], county, va="center",
                fontsize=9.5, color=INK2)
        ax.plot(x[-1], m[county].iloc[-1], "o", color=color, ms=6, mec=SURFACE, mew=1.5)
    ax.yaxis.grid(True)
    ax.set_ylim(0, None)
    ax.set_ylabel("每月事故件數")
    ax.set_title("圖 5　每月機車事故件數（A1+A2）", pad=10)
    save(fig, "fig5_monthly_counts.png")


# ------------------------------------------------------------------ 6. map
def fig_map():
    cells = pd.read_csv(PROCESSED / "grid_cells.csv")
    towns = json.loads((PROCESSED / "hsinchu_towns.geojson").read_text())
    from hotspots import CELL_M, M_PER_DEG_LAT, M_PER_DEG_LON
    dlon, dlat = CELL_M / M_PER_DEG_LON, CELL_M / M_PER_DEG_LAT
    fig, axes = plt.subplots(1, 3, figsize=(16, 6.2), width_ratios=[1, 1.05, 1.0],
                             gridspec_kw={"wspace": 0.04})
    norm = LogNorm(1, cells["n"].max())
    core = (120.950, 120.990, 24.785, 24.822)
    views = [(axes[0], (120.88, 121.42, 24.48, 24.96), "(a) 全區", 2),
             (axes[1], (120.90, 121.07, 24.73, 24.87), "(b) 新竹市–竹北–竹東 都會區", 1),
             (axes[2], core, "(c) 新竹市舊城區（前 10 名多集中於此）", 1)]
    for ax, (x0, x1, y0, y1), title, nmin in views:
        for feat in towns["features"]:
            for poly in feat["geometry"]["coordinates"]:
                ax.add_patch(Polygon(np.array(poly[0]), closed=True, fc="#f0efec", ec="#898781",
                                     lw=0.6, zorder=0))
        sub = cells[(cells["n"] >= nmin) & cells["lon_c"].between(x0 - 0.01, x1 + 0.01)
                    & cells["lat_c"].between(y0 - 0.01, y1 + 0.01)]
        for r in sub.itertuples():
            ax.add_patch(Rectangle((r.lon_min, r.lat_min), dlon, dlat, lw=0,
                                   fc=SEQ_CMAP(norm(r.n)), zorder=1))
        for r in sub[sub["hotspot_fdr05"]].itertuples():
            ax.add_patch(Rectangle((r.lon_min, r.lat_min), dlon, dlat, fill=False,
                                   ec=CRITICAL, lw=0.6 if ax is not axes[2] else 1.2, zorder=2))
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_aspect(1 / np.cos(np.radians(24.8)))
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(title, fontsize=11)
    # core window outline on (b)
    axes[1].add_patch(Rectangle((core[0], core[2]), core[1] - core[0], core[3] - core[2],
                                fill=False, ec=INK, lw=1, ls="-", zorder=3))
    top = cells.head(10)
    for r in top.itertuples():
        in_core = core[0] <= r.lon_c <= core[1] and core[2] <= r.lat_c <= core[3]
        ax = axes[2] if in_core else axes[1]
        ax.annotate(str(r.rank), (r.lon_c, r.lat_c), ha="center", va="center", fontsize=8,
                    fontweight="bold", color="#ffffff", zorder=4,
                    bbox=dict(boxstyle="circle,pad=0.25", fc=INK, ec="none"))
    for feat in towns["features"]:
        ring = np.array(max((p[0] for p in feat["geometry"]["coordinates"]), key=len))
        axes[0].text(ring[:, 0].mean(), ring[:, 1].mean(), feat["properties"]["town"],
                     fontsize=7.5, color=INK2, ha="center", va="center", zorder=3)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=SEQ_CMAP)
    cb = fig.colorbar(sm, ax=axes, fraction=0.012, pad=0.01)
    cb.set_label("250 m 網格事故件數（2023–2025，對數色階）", color=INK2)
    cb.outline.set_visible(False)
    fig.suptitle("圖 6　機車事故高風險路段：250 m 網格（紅框 = Gi* 熱點，FDR 5%；黑圈數字 = 件數排名）",
                 x=0.01, ha="left", fontsize=13, fontweight="bold", y=0.93)
    save(fig, "fig6_hotspot_map.png")


if __name__ == "__main__":
    fig_forest()
    fig_heatmap()
    fig_rain_strata()
    fig_model_fit()
    fig_monthly()
    fig_map()
