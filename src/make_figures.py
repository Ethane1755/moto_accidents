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
             "道路 IRR 為兩縣市平均（對數尺度）。信賴區間為年月叢集穩健標準誤（36 群）。",
             fontsize=8, color=MUTED)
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
    wald = pd.read_csv(OUT_TABLES / "wald_tests_cluster.csv").set_index("test")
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
        row = wald.loc[f"負二項 M1 + {by}"]
        ax.set_title(f"{by}　Wald χ² = {row.chi2:.1f}, df = {int(row.df)}, p = {row.p_value:.2g}",
                     fontsize=11)
        ax.set_xlabel("雨天 IRR（相對無雨）")
    fig.suptitle("圖 3　不同時段與光線下的雨天效果（NB2 交互作用模型）", x=0.01, ha="left",
                 fontsize=13, fontweight="bold", y=1.04)
    fig.text(0.01, -0.06, f"淡藍直線 = 主模型雨天 IRR {rain_main.IRR:.2f}；灰線 = 1。"
             "交互作用檢定為叢集穩健 Wald 檢定（年月 36 群）；信賴區間同。", fontsize=8, color=MUTED)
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


# ------------------------------------------------------------------ helpers
AQUA, YELLOW = "#1baf7a", "#eda100"
CAT4 = [BLUE, ORANGE, AQUA, YELLOW]


def _dot_ci(ax, y, r, color, off=0.0, label=None):
    ax.plot([r["CI_low"], r["CI_high"]], [y + off] * 2, color=color, lw=2, solid_capstyle="round")
    ax.plot(r["IRR"] if "IRR" in r else r["OR"], y + off, "o", ms=6, color=color, mec=SURFACE,
            mew=1.5, label=label)


def _log_x(ax, ticks):
    ax.set_xscale("log")
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.xaxis.grid(True)
    ax.axvline(1, color=AXIS, lw=1, zorder=0)


# ------------------------------------------------------------------ 7. sensitivity
def fig_sensitivity():
    eff = pd.read_csv(OUT_TABLES / "sensitivity_effects.csv")
    light = pd.read_csv(OUT_TABLES / "sensitivity_rain_by_light.csv")
    models = ["主模型", "排除颱風警報期間", "排除颱風與豪雨日"]
    rows = [("時段（工作日；參考 日間離峰）", "晨峰(07-08)", "H1 晨峰（工作日）"),
            ("時段（工作日；參考 日間離峰）", "晚峰(17-19)", "H1 晚峰（工作日）"),
            ("天候（參考 無雨）", "雨", "H2 雨天（平均）"),
            ("道路型態（市區道路；參考 直路）", "交岔路口", "H3 交岔路口"),
            ("光線（參考 日間）", "夜間", "夜間（無雨）")]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    labels = []
    y0 = 0
    for g, lev, lab in rows + [(None, "日間", "H4 雨天・日間"), (None, "夜間", "H4 雨天・夜間")]:
        y = -y0
        labels.append((y, lab))
        for k, (m, c) in enumerate(zip(models, CAT4)):
            if g is None:
                r = light[(light.model == m) & (light.light == lev)].iloc[0]
            else:
                r = eff[(eff.model == m) & (eff.group == g) & (eff.level == lev)].iloc[0]
            _dot_ci(ax, y, r, c, off=0.2 - 0.2 * k, label=m if y0 == 0 else None)
        y0 += 1
    ax.set_yticks([y for y, _ in labels], [l for _, l in labels])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    _log_x(ax, [0.7, 0.85, 1, 1.25, 1.5, 2, 2.5, 3])
    ax.set_xlabel("IRR（對數尺度；95% 叢集穩健信賴區間）")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, fontsize=8.5, handlelength=1)
    ax.set_title("圖 7　敏感度分析：排除颱風警報期間與豪雨日後的主要效果", pad=28)
    fig.text(0.01, -0.02, "颱風警報期間 15 次（1,017 小時）；豪雨日 = 縣市日雨量 ≥ 80 mm。",
             fontsize=8, color=MUTED)
    save(fig, "fig7_sensitivity.png")


# ------------------------------------------------------------------ 8. exposure
def fig_exposure():
    q = pd.read_csv(OUT_TABLES / "qie_moto_share.csv").set_index("light")
    be = pd.read_csv(OUT_TABLES / "rain_exposure_breakeven.csv")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.4), width_ratios=[1, 1.15],
                                 gridspec_kw={"wspace": 0.4})
    labs = [("日間", "白天", ORANGE), ("天黑", "天黑（晨昏＋夜間）", BLUE)]
    y = np.arange(len(labs))[::-1]
    for yy, (k, lab, color) in zip(y, labs):
        r = q.loc[k]
        a1.plot([r.share_ratio_low, r.share_ratio_high], [yy] * 2, color=color, lw=2,
                solid_capstyle="round")
        a1.plot(r.share_ratio, yy, "o", color=color, ms=7, mec=SURFACE, mew=1.5)
        a1.text(r.share_ratio_high + 0.01, yy,
                f"{r.share_ratio:.2f}（{100 * r.moto_share_no_rain:.0f}% → {100 * r.moto_share_rain_raw:.0f}%）",
                va="center", fontsize=8.5, color=INK2)
    a1.set_yticks(y, [lab for _, lab, _ in labs])
    a1.tick_params(axis="y", length=0)
    a1.spines["left"].set_visible(False)
    a1.axvline(1, color=AXIS, lw=1, zorder=0)
    a1.set_xlim(0.8, 1.3)
    a1.set_ylim(-0.6, len(labs) - 0.4)
    a1.xaxis.grid(True)
    a1.set_xlabel("雨天 ÷ 無雨：路上車輛中機車的占比")
    a1.set_title("(a) 下雨時，路上機車占比怎麼變", fontsize=11)

    r = np.linspace(0.5, 1.06, 113)
    for (lab, color) in (("日間", ORANGE), ("夜間", BLUE)):
        row = be[be.stratum == lab].iloc[0]
        a2.fill_between(r, row.CI_low / r, row.CI_high / r, color=color, alpha=0.12, lw=0)
        a2.plot(r, row.rate_IRR / r, color=color, lw=2,
                label=f"{'白天' if lab == '日間' else '夜間'}（每小時 IRR {row.rate_IRR:.2f}）")
        a2.plot(row.qie_share_ratio, row.rate_IRR / row.qie_share_ratio, "o", color=color,
                ms=7, mec=SURFACE, mew=1.5)
    a2.axhline(1, color=AXIS, lw=1)
    a2.set_xlim(1.06, 0.5)
    a2.yaxis.grid(True)
    a2.set_xlabel("假設：雨天機車量 / 無雨機車量（r）")
    a2.set_ylabel("每位騎士的雨天風險比 = IRR ÷ r")
    a2.legend(loc="upper left", fontsize=8.5)
    a2.set_title("(b) 騎的人越少，每位騎士的雨天風險越高", fontsize=11)
    fig.suptitle("圖 8　雨天騎乘量：白天下雨機車變少，晚上沒有", x=0.01, ha="left",
                 fontsize=13, fontweight="bold", y=1.03)
    fig.text(0.01, -0.06, "(a) 準誘發暴露：雙車事故中無肇事因素一方的車種比例，調整時段、日別、月份、年度、縣市；"
             "95% 叢集穩健信賴區間。(b) 圓點 = 代入 (a) 的占比變化（假設汽車總量不變）。",
             fontsize=8, color=MUTED)
    save(fig, "fig8_exposure_breakeven.png")


# ------------------------------------------------------------------ 9. out-of-sample
def fig_oos():
    m = pd.read_csv(OUT_TABLES / "oos_monthly.csv")
    met = pd.read_csv(OUT_TABLES / "oos_metrics.csv")
    fig = plt.figure(figsize=(13, 4.4))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.05], wspace=0.35)
    for k, county in enumerate(["新竹市", "新竹縣"]):
        ax = fig.add_subplot(gs[0, k])
        nb = m[(m.model == "M1 負二項") & (m.county == county)].sort_values("month")
        ax.fill_between(nb.month, nb.PI_low, nb.PI_high, color=BLUE, alpha=0.15, lw=0,
                        label="M1 負二項 95% 預測區間")
        ax.plot(nb.month, nb.pred, color=BLUE, lw=2, label="M1 負二項 預測")
        ax.plot(nb.month, nb.obs, "o", color=INK, ms=5, mec=SURFACE, mew=1.2, label="2025 實際")
        ax.set_xticks(range(1, 13))
        ax.yaxis.grid(True)
        ax.set_ylim(min(nb.PI_low.min(), nb.obs.min()) * 0.85,
                    max(nb.PI_high.max(), nb.obs.max()) * 1.05)
        ax.set_xlabel("2025 年月份")
        ax.set_title(f"({'ab'[k]}) {county} 每月事故", fontsize=11)
        if k == 0:
            ax.set_ylabel("件數")
            ax.legend(loc="lower left", fontsize=8)
    ax = fig.add_subplot(gs[0, 2])
    base = met.loc[met.model == "歷史率（基準）", "mean_log_pred_density"].iloc[0]
    d = met.assign(gain=1000 * (met.mean_log_pred_density - base))
    y = np.arange(len(d))[::-1]
    ax.barh(y, d.gain, height=0.5,
            color=[BLUE if mm == "M1 負二項" else "#c3c2b7" for mm in d.model])
    for yy, r in zip(y, d.itertuples()):
        ax.text(max(r.gain, 0) + 4, yy, f"{r.gain:+.0f}　MAE {r.MAE:.3f}",
                va="center", ha="left", fontsize=8.5, color=INK2)
    ax.axvline(0, color=AXIS, lw=1)
    ax.set_yticks(y, d.model)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    lo, hi = d.gain.min(), d.gain.max()
    ax.set_xlim(min(lo, 0) * 1.1, hi + (hi - min(lo, 0)) * 0.75)
    ax.xaxis.grid(True)
    ax.set_xlabel("對數預測密度增益（× 10⁻³ / 格；> 0 優於基準）")
    ax.set_title("(c) 預測表現（相對歷史率基準）", fontsize=11)
    fig.suptitle("圖 9　樣本外驗證：以 2023–2024 年配適、預測 2025 年", x=0.01, ha="left",
                 fontsize=13, fontweight="bold", y=1.03)
    save(fig, "fig9_out_of_sample.png")


# ------------------------------------------------------------------ 10. road exposure
def fig_road_exposure():
    rt = pd.read_csv(OUT_TABLES / "road_rates_per_km.csv")
    eq = pd.read_csv(OUT_TABLES / "intersection_equivalence.csv")
    rt = rt[rt.network.str.startswith("主要")]
    eq = eq[eq.network.str.startswith("主要")]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.2), width_ratios=[1.3, 1],
                                 gridspec_kw={"wspace": 0.35})
    classes = ["一般道路", "縣鄉道", "省道/快速道路"]
    counties = [("新竹市", ORANGE), ("新竹縣", BLUE)]
    x = np.arange(len(classes))
    for k, (c, color) in enumerate(counties):
        d = rt[rt.county == c].set_index("osm_class").reindex(classes)
        xx = x + (k - 0.5) * 0.36
        a1.bar(xx, d.per_km_year, width=0.34, color=color, label=c)
        a1.vlines(xx, d.CI_low, d.CI_high, color=INK2, lw=1.2)
        for xi, r in zip(xx, d.itertuples()):
            a1.text(xi, r.CI_high * 1.03, f"{r.per_km_year:.2f}\n({r.km:,.0f} km)", ha="center",
                    va="bottom", fontsize=8, color=INK2)
    a1.set_xticks(x, classes)
    a1.tick_params(axis="x", length=0)
    a1.yaxis.grid(True)
    a1.set_ylim(0, rt[rt.county != "合計"].CI_high.max() * 1.3)
    a1.set_ylabel("每公里每年事故數")
    a1.legend(loc="upper left", fontsize=9)
    a1.set_title("(a) 依道路長度調整後的事故率（OSM 道路分類）", fontsize=11)

    d = eq.set_index("county").reindex(["新竹市", "新竹縣", "合計"])
    y = np.arange(len(d))[::-1]
    a2.barh(y, d.equivalent_segment_m, height=0.5, color=[ORANGE, BLUE, "#898781"])
    for yy, r in zip(y, d.itertuples()):
        a2.text(r.equivalent_segment_m * 1.02, yy,
                f"{r.equivalent_segment_m:,.0f} m　（{r.per_intersection_year:.3f} 件/路口/年）",
                va="center", fontsize=8.5, color=INK2)
    a2.set_yticks(y, d.index)
    a2.tick_params(axis="y", length=0)
    a2.spines["left"].set_visible(False)
    a2.set_xlim(0, d.equivalent_segment_m.max() * 1.9)
    a2.xaxis.grid(True)
    a2.set_xlabel("一個路口一年的事故數 ＝ 多少公尺路段的事故數")
    a2.set_title("(b) 交岔路口的風險換算成路段長度", fontsize=11)
    fig.suptitle("圖 10　以道路長度與路口數當暴露量（OpenStreetMap 路網）", x=0.01, ha="left",
                 fontsize=13, fontweight="bold", y=1.03)
    fig.text(0.01, -0.05, "事故依座標配對到 50 m 內最近的 OSM 道路，分子分母使用同一套道路分類。"
             "不含國道、快速公路與 service 類道路；誤差線 = 95% 卜瓦松信賴區間。仍未考慮各道路的車流量。",
             fontsize=8, color=MUTED)
    save(fig, "fig10_road_exposure.png")


# ------------------------------------------------------------------ 11. severity
def fig_severity():
    o = pd.read_csv(OUT_TABLES / "severity_or.csv")
    res = json.loads((OUT_TABLES / "severity_results.json").read_text())
    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    y = np.arange(len(o))[::-1]
    for yy, r in zip(y, o.itertuples()):
        sig = r.p_value < 0.05
        color = CRITICAL if sig and r.OR > 1 else (BLUE if sig else "#898781")
        ax.plot([r.CI_low, r.CI_high], [yy] * 2, color=color, lw=2, solid_capstyle="round")
        ax.plot(r.OR, yy, "o", color=color, ms=6, mec=SURFACE, mew=1.5)
        ax.text(1.02, yy, f"{r.OR:.2f}  ({r.CI_low:.2f}–{r.CI_high:.2f})",
                transform=ax.get_yaxis_transform(), va="center", fontsize=8.5, color=INK2)
    ax.set_yticks(y, [f"{r.factor}：{r.level}（vs {r.reference}）" for r in o.itertuples()])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    _log_x(ax, [0.2, 0.5, 1, 2, 5, 10, 30])
    ax.set_xlabel("勝算比 OR（死亡 A1 vs 受傷 A2；對數尺度）")
    ax.set_title("圖 11　事故嚴重度：哪些條件下的機車事故較可能致死", pad=10)
    fig.text(0.01, -0.03, f"Logistic 迴歸，{res['n']:,} 件事故中 {res['n_fatal']} 件死亡；"
             f"AUC = {res['auc']:.2f}。紅 = 顯著提高、藍 = 顯著降低、灰 = 不顯著（α = 0.05）。",
             fontsize=8, color=MUTED)
    save(fig, "fig11_severity.png")


# ------------------------------------------------------------------ 12. EB hotspots
def fig_eb_map():
    cells = pd.read_csv(PROCESSED / "grid_cells.csv")
    towns = json.loads((PROCESSED / "hsinchu_towns.geojson").read_text())
    from hotspots import CELL_M, M_PER_DEG_LAT, M_PER_DEG_LON
    dlon, dlat = CELL_M / M_PER_DEG_LON, CELL_M / M_PER_DEG_LAT
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.4), width_ratios=[1.25, 1],
                             gridspec_kw={"wspace": 0.04})
    lim = float(np.nanpercentile(np.abs(np.log2(cells["eb_ratio"].clip(0.05, 20))), 99))
    norm = matplotlib.colors.Normalize(-lim, lim)
    core = (120.950, 120.990, 24.785, 24.822)
    views = [(axes[0], (120.90, 121.12, 24.71, 24.88), "(a) 新竹市–竹北–竹東 都會區"),
             (axes[1], core, "(b) 新竹市舊城區")]
    top_eb = cells[cells["eb_rank"] <= 20]
    for ax, (x0, x1, y0, y1), title in views:
        for feat in towns["features"]:
            for poly in feat["geometry"]["coordinates"]:
                ax.add_patch(Polygon(np.array(poly[0]), closed=True, fc="#f0efec", ec="#898781",
                                     lw=0.6, zorder=0))
        sub = cells[(cells["n"] >= 2) & cells["lon_c"].between(x0 - 0.01, x1 + 0.01)
                    & cells["lat_c"].between(y0 - 0.01, y1 + 0.01)]
        for r in sub.itertuples():
            ax.add_patch(Rectangle((r.lon_min, r.lat_min), dlon, dlat, lw=0, zorder=1,
                                   fc=DIV_CMAP(norm(np.log2(np.clip(r.eb_ratio, 0.05, 20))))))
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_aspect(1 / np.cos(np.radians(24.8)))
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(title, fontsize=11)
    axes[0].add_patch(Rectangle((core[0], core[2]), core[1] - core[0], core[3] - core[2],
                                fill=False, ec=INK, lw=1, zorder=3))
    placed = {0: [], 1: []}
    for r in top_eb.sort_values("eb_rank").itertuples():
        in_core = core[0] <= r.lon_c <= core[1] and core[2] <= r.lat_c <= core[3]
        x0, x1, y0, y1 = views[0][1]
        if not in_core and not (x0 <= r.lon_c <= x1 and y0 <= r.lat_c <= y1):
            continue
        k = 1 if in_core else 0
        ax = axes[k]
        lon, lat = r.lon_c, r.lat_c
        gap = 0.0016 if k == 1 else 0.0045           # label size in degrees
        while any(abs(lon - a) < gap and abs(lat - b) < gap for a, b in placed[k]):
            lat -= gap                                # nudge down until clear
        placed[k].append((lon, lat))
        if lat != r.lat_c:
            ax.plot([r.lon_c, lon], [r.lat_c, lat], color="#c4501f", lw=0.8, zorder=4)
        ax.annotate(str(int(r.eb_rank)), (lon, lat), ha="center", va="center", fontsize=8,
                    fontweight="bold", color="#ffffff", zorder=4,
                    bbox=dict(boxstyle="circle,pad=0.25", fc="#c4501f", ec="none"))
    sm = plt.cm.ScalarMappable(norm=norm, cmap=DIV_CMAP)
    cb = fig.colorbar(sm, ax=axes, fraction=0.015, pad=0.01)
    ticks = [t for t in (0.25, 0.5, 1, 2, 4, 8) if abs(np.log2(t)) <= lim]
    cb.set_ticks(np.log2(ticks), labels=[f"{t:g}" for t in ticks])
    cb.set_label("EB 估計 ÷ 依道路長度預期的件數", color=INK2)
    cb.outline.set_visible(False)
    fig.suptitle("圖 12　依道路長度調整後的超額事故（Empirical Bayes；橘圈數字 = 超額件數排名）",
                 x=0.01, ha="left", fontsize=13, fontweight="bold", y=0.95)
    fig.text(0.01, 0.06, "紅 = 比同類道路預期的多、藍 = 較少。只顯示 ≥ 2 件的網格；不在兩圖範圍內的排名見 hotspots_eb_top20.csv。",
             fontsize=8, color=MUTED)
    save(fig, "fig12_eb_hotspots.png")


# ------------------------------------------------------------------ 13. police records
def fig_police():
    w = pd.read_csv(OUT_TABLES / "police_wet_effects.csv")
    light = pd.read_csv(OUT_TABLES / "sensitivity_rain_by_light.csv")
    lt = pd.read_csv(OUT_TABLES / "lighting_rain.csv")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.3), width_ratios=[1.2, 1],
                                 gridspec_kw={"wspace": 0.45})
    defs = [("測站雨量 ≥ 0.5 mm（主模型）", BLUE), ("警方天候＝雨", ORANGE), ("警方路面＝濕", AQUA)]
    levels = ["日間", "晨昏", "夜間"]
    y = np.arange(len(levels))[::-1]
    for k, (lab, color) in enumerate(defs):
        for yy, lev in zip(y, levels):
            if k == 0:
                r = light[(light.model == "主模型") & (light.light == lev)].iloc[0]
            else:
                r = w[(w.indicator == lab) & (w.light == lev)].iloc[0]
            _dot_ci(a1, yy, r, color, off=0.22 - 0.22 * k, label=lab if yy == y[0] else None)
    a1.set_yticks(y, ["白天", "晨昏", "夜間"])
    a1.tick_params(axis="y", length=0)
    a1.spines["left"].set_visible(False)
    _log_x(a1, [0.8, 1, 1.25, 1.5, 2])
    a1.set_xlabel("雨天（路面濕）事故率比")
    a1.legend(loc="upper right", fontsize=8.5)
    a1.set_title("(a) 三種「下雨」定義，結論相同", fontsize=11)

    lab2 = {"有照明未開啟或故障": "路燈未開或故障", "無照明": "無路燈"}
    y2 = np.arange(len(lt))[::-1]
    for yy, r in zip(y2, lt.itertuples()):
        a2.plot([r.CI_low, r.CI_high], [yy] * 2, color=INK2, lw=2, solid_capstyle="round")
        a2.plot(r.OR_rain, yy, "o", color=INK2, ms=7, mec=SURFACE, mew=1.5)
        a2.text(r.CI_high * 1.03, yy, f"{r.OR_rain:.2f}（雨 {100 * r.share_rain:.1f}% / 無雨 {100 * r.share_dry:.1f}%）",
                va="center", fontsize=8.5, color=INK2)
    a2.set_yticks(y2, [lab2[v] for v in lt.lighting])
    a2.tick_params(axis="y", length=0)
    a2.spines["left"].set_visible(False)
    _log_x(a2, [0.5, 0.75, 1, 1.5, 2])
    a2.set_xlim(0.5, 3.2)
    a2.set_ylim(-0.6, len(lt) - 0.4)
    a2.set_xlabel("勝算比（相對「路燈開啟」；> 1 = 雨天在此類道路更危險）")
    a2.set_title("(b) 夜間雨天的危險與路燈無關", fontsize=11)
    fig.suptitle("圖 13　善用警方記錄：路面濕的加權估計與路燈", x=0.01, ha="left",
                 fontsize=13, fontweight="bold", y=1.03)
    fig.text(0.01, -0.07, "(a) 警方定義：以測站降雨狀態估計「路面濕」的機率，分子分母一致；調整時段、日別、月份等；"
             "95% 叢集穩健信賴區間。(b) 2023 年 7 月起的夜間事故，僅比較事故間的路燈組成。",
             fontsize=8, color=MUTED)
    save(fig, "fig13_police_records.png")


if __name__ == "__main__":
    fig_forest()
    fig_heatmap()
    fig_rain_strata()
    fig_model_fit()
    fig_monthly()
    fig_map()
    fig_sensitivity()
    fig_exposure()
    fig_oos()
    fig_road_exposure()
    fig_severity()
    fig_eb_map()
    fig_police()
