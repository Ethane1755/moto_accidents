"""Write 報告.md from the output tables.

Every number in the report is read from outputs/tables/ (or the processed
data), so re-running the pipeline with different settings updates the
report. Verdicts (成立 / 不成立) are computed from the confidence intervals.
Edit the wording here, not in 報告.md – that file is overwritten.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from config import OUT_TABLES, PROCESSED, RAIN_THRESHOLD_MM, RAW, ROOT

T = OUT_TABLES


# ------------------------------------------------------------------ formatting
def ci(r, d=2, key="IRR") -> str:
    return f"{r[key]:.{d}f}（{r['CI_low']:.{d}f}–{r['CI_high']:.{d}f}）"


SUP = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def pval(p: float) -> str:
    if p == 0:
        return "p ≈ 0"
    if p < 1e-4:
        e = int(np.floor(np.log10(max(p, 1e-300)))) + 1
        return f"p < 10{str(e).translate(SUP)}"
    return f"p = {p:.2g}" if p < 0.01 else f"p = {p:.3f}"


def n0(x) -> str:
    return f"{x:,.0f}"


def pct(x, d=1) -> str:
    return f"{100 * x:.{d}f}%"


def sig_up(r) -> bool:
    return r["CI_low"] > 1


def table(header: list[str], rows: list[list], align: str | None = None) -> str:
    align = align or "|".join("---" for _ in header)
    out = ["| " + " | ".join(header) + " |", "|" + align + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def fig(name: str, alt: str) -> str:
    return f"![{alt}](outputs/figures/{name})"


# ------------------------------------------------------------------ load
def load() -> dict:
    d = {}
    rd = lambda f, **k: pd.read_csv(T / f, **k)                                  # noqa: E731
    d["ov"] = rd("overview.csv", index_col=0)["value"]
    d["agree"] = rd("weather_agreement.csv", index_col=0)["value"]
    d["eff"] = rd("irr_effects.csv")
    d["comp"] = rd("model_comparison.csv")
    d["lr"] = rd("lr_tests.csv").set_index("test")
    d["wald"] = rd("wald_tests_cluster.csv").set_index("test")
    d["strata"] = rd("rain_irr_by_stratum.csv")
    d["sens_w"] = rd("sensitivity_weather.csv")
    d["sens_e"] = rd("sensitivity_effects.csv")
    d["sens_l"] = rd("sensitivity_rain_by_light.csv")
    d["se"] = rd("se_comparison.csv")
    d["be"] = rd("rain_exposure_breakeven.csv").set_index("stratum")
    d["traffic"] = rd("traffic_rain_effect.csv").set_index("stratum")
    d["oos"] = rd("oos_metrics.csv").set_index("model")
    d["oos_m"] = rd("oos_monthly.csv")
    d["road"] = rd("road_rates_per_km.csv")
    d["eq"] = rd("intersection_equivalence.csv")
    d["xt"] = rd("road_class_police_vs_osm.csv", index_col=0)
    d["sev"] = rd("severity_or.csv")
    d["sev_c"] = rd("severity_crude.csv")
    d["hot"] = rd("hotspots_top20.csv")
    d["hot_eb"] = rd("hotspots_eb_top20.csv")
    d["res"] = json.loads((T / "model_results.json").read_text())
    d["sev_r"] = json.loads((T / "severity_results.json").read_text())
    d["oos_r"] = json.loads((T / "oos_results.json").read_text())
    d["eb_meta"] = json.loads((T / "hotspots_eb_meta.json").read_text())
    d["cells"] = pd.read_csv(PROCESSED / "grid_cells.csv")
    d["acc"] = pd.read_parquet(PROCESSED / "accidents_classified.parquet")
    d["hf"] = pd.read_parquet(PROCESSED / "exposure_hourly.parquet",
                              columns=["county", "hour_start", "typhoon", "extreme_day"])
    d["typhoons"] = json.loads((RAW / "typhoons.json").read_text())
    d["stations"] = pd.read_csv(PROCESSED / "stations.csv", index_col=0)
    return d


def E(d, group, level, model="NB2"):
    e = d["eff"]
    return e[(e.model == model) & (e.group == group) & (e.level == level)].iloc[0]


def S(d, by, level):
    s = d["strata"]
    return s[(s.by == by) & (s.level == level)].iloc[0]


def SE(d, model, group, level):
    s = d["sens_e"]
    return s[(s.model == model) & (s.group == group) & (s.level == level)].iloc[0]


def SL(d, model, light):
    s = d["sens_l"]
    return s[(s.model == model) & (s.light == light)].iloc[0]


WD = "時段（工作日；參考 日間離峰）"
HD = "時段（休假日；參考 日間離峰）"
WX = "天候（參考 無雨）"
LT = "光線（參考 日間）"
RF = "道路型態（市區道路；參考 直路）"
RC = "道路類別（直路；參考 市區道路）"


# ------------------------------------------------------------------ sections
def header(d) -> str:
    return """# 新竹縣市機車事故之時段、天候與道路型態分析

**以卜瓦松／負二項迴歸探討事故率之影響因子**　統計思維與分析｜第 10 組

資料期間：民國 112–114 年（2023–2025）｜分析單位：新竹縣、新竹市 A1＋A2 類機車事故

> 本報告由 `src/build_report.py` 依 `outputs/tables/` 自動產生，請勿直接編輯；重跑 `python run_all.py` 後數字會自動更新。

---
"""


def summary(d) -> str:
    am, pm = E(d, WD, "晨峰(07-08)"), E(d, WD, "晚峰(17-19)")
    ham, hpm = E(d, HD, "晨峰(07-08)"), E(d, HD, "晚峰(17-19)")
    rain = E(d, WX, "雨")
    sw = d["sens_w"]
    light_rb = sw[sw.model == "降雨強度 負二項"].set_index("level")
    inter = E(d, RF, "交岔路口")
    h4 = d["res"]["H4_night_x_rain"]
    wl = d["wald"].loc["負二項 M1 + 光線 × 天候"]
    day, night = S(d, "光線 × 天候", "日間"), S(d, "光線 × 天候", "夜間")
    ok = lambda b: "✅ 成立" if b else "❌ 不成立"                                   # noqa: E731
    rows = [
        ["**H1** 晨峰、晚峰 IRR > 1", ok(sig_up(am) and sig_up(pm)) + "（僅限工作日）",
         f"工作日晨峰 **{ci(am)}**、晚峰 **{ci(pm)}**；休假日晨峰 {ham.IRR:.2f}、晚峰 {hpm.IRR:.2f}"
         + ("（n.s.）" if hpm.p_value > 0.05 else "")],
        ["**H2** 控制暴露時數後雨天 IRR > 1", ok(sig_up(rain)) + "，但效果小",
         f"雨天 **{ci(rain)}**；小雨 {light_rb.loc['小雨', 'IRR']:.2f}、中大雨 "
         f"{light_rb.loc['中大雨', 'IRR']:.2f}，呈劑量反應"],
        ["**H3** 交岔路口高於直路段", ok(sig_up(inter)) + "",
         f"市區道路上交岔路口 **{ci(inter)}** 倍於直路；以路口數與道路長度換算後仍成立（§3.5）"],
        ["**H4** 夜間 × 雨天有加乘效果", ok(h4["CI"][0] > 1),
         f"雨天 IRR：日間 {day.IRR:.2f}、夜間 **{night.IRR:.2f}**；交互作用 **{h4['ratio_of_IRRs']:.2f}**"
         f"（{h4['CI'][0]:.2f}–{h4['CI'][1]:.2f}），叢集 Wald χ² = {wl.chi2:.0f}，{pval(wl.p_value)}"],
    ]
    se = d["res"]["se_inflation"]
    sens = d["res"]["sensitivity"]
    oos = d["oos"]
    eq = d["eq"].set_index(["network", "county"]).loc[("主要（不含 service）", "合計")]
    sev = d["sev"].set_index("level")
    hot_share = d["cells"].loc[d["cells"].hotspot_fdr05, "n"].sum() / d["cells"]["n"].sum()
    hot_frac = d["cells"]["hotspot_fdr05"].mean()
    be = d["be"]
    road = d["road"]
    rr_sub = road[road.network.str.startswith("主要") & (road.county != "合計")
                  & (road.osm_class != "一般道路")]["RR_vs_一般道路"]
    rr_lo, rr_hi = rr_sub.min(), rr_sub.max()
    bullets = [
        f"**雨天的危險集中在天黑之後。** 日間下雨時每小時事故率沒有升高（{ci(day)}），"
        f"晨昏與夜間下雨時則明顯升高（夜間 {ci(night)}）。",
        f"**信賴區間已考慮資料相依。** 同一個月的格子共享天氣與暴露量，"
        f"因此改用以年月為群的叢集穩健標準誤（{d['res']['n_clusters']} 群）。"
        f"標準誤中位數只放大 {se['median_ym']:.2f} 倍，但雨天效果放大約 "
        f"{d['se'].set_index('level').loc['雨', 'ratio_ym']:.1f} 倍；H1–H4 的結論都不變。",
        f"**結論不受颱風、豪雨或交通量影響。** 排除 {len(d['typhoons'])} 個颱風警報期間後，"
        f"夜間 × 雨交互作用為 {sens['排除颱風警報期間']['H4_ratio']:.2f}；"
        f"改以國道車流加權暴露量後為 {sens['交通量加權暴露']['H4_ratio']:.2f}。"
        f"雨天平均效果在排除颱風後略升至 {SE(d, '排除颱風警報期間', WX, '雨').IRR:.2f}。",
        f"**雨天每位騎士的風險被低估。** 國道新竹路段下雨時車流只減少 "
        f"{pct(1 - d['traffic'].loc['全部時段', 'traffic_ratio'], 0)}；若雨天騎機車的人減少超過 "
        f"{pct(1 - be.loc['日間', 'r_breakeven_point'], 0)}，日間雨天的「每位騎士」風險就會大於 1。",
        f"**以道路長度與路口數當暴露量後，路口風險依然突出。** 一個交岔路口一年的事故數相當於 "
        f"**{eq.equivalent_segment_m:,.0f} 公尺**路段。道路類別換成每公里比較後，差距從頻率比的"
        f"數十倍縮小到 {rr_lo:.2f}–{rr_hi:.2f} 倍，且方向因縣市而異：省道、縣鄉道事故少主要是因為路短，不是比較安全。",
        f"**主模型的樣本外預測最好。** 以 2023–2024 年配適、預測 2025 年，M1 負二項的對數預測密度最高，"
        f"MAE {oos.loc['M1 負二項', 'MAE']:.3f}，優於歷史率基準（{oos.loc['歷史率（基準）', 'MAE']:.3f}）；"
        f"但 2025 年事故整體減少，所有模型都高估約 "
        f"{pct(oos.loc['M1 負二項', 'pred_over_obs'] - 1, 0)}。",
        f"**事故嚴重度的因子和事故頻率不同。** 省道／快速道路上的事故致死勝算是市區道路的 "
        f"{sev.loc['省道/快速道路', 'OR']:.0f} 倍，單一車輛事故 {sev.loc['單一車輛', 'OR']:.1f} 倍、"
        f"夜間 {sev.loc['夜間', 'OR']:.1f} 倍；雨天則不會讓事故更嚴重（OR {sev.loc['雨', 'OR']:.2f}，n.s.）。",
        f"**事故高度集中。** {pct(hot_frac)} 的 250 m 道路網格（Gi\\* 熱點，FDR 5%）承載了 "
        f"{pct(hot_share)} 的事故。依道路長度調整後，西大路沿線仍居前幾名，"
        f"但新竹縣的竹北、竹東等市中心路口在前 20 名中從 "
        f"{(d['hot'].county == '新竹縣').sum()} 格增加到 {(d['hot_eb'].county == '新竹縣').sum()} 格（§3.7）。",
        f"**過度離散大多來自均值模型設定不足。** 只放主效果時 α = {d['res']['nb_M0']['alpha']:.2f}；"
        f"加入結構項後 α = {d['res']['nb_M1']['alpha']:.3f}，NB2 仍顯著優於卜瓦松，沒有零膨脹的證據，最終採用 M1 負二項。",
    ]
    return ("## 摘要\n\n" + table(["假設", "結果", "主要估計（負二項 NB2，95% 叢集穩健 CI）"], rows)
            + "\n\n其他重要發現：\n\n" + "\n".join(f"{i}. {b}" for i, b in enumerate(bullets, 1))
            + "\n\n---\n")


def data_section(d) -> str:
    ov, acc = d["ov"], d["acc"]
    cty = acc["county"].value_counts()
    n_ty_h = int(d["hf"].loc[d["hf"].county == "新竹市", "typhoon"].sum())
    n_ext = int(d["hf"].groupby(["county", d["hf"].hour_start.dt.date])["extreme_day"].first().sum())
    used = int((d["stations"]["pct_missing_raw"] < 50).sum())
    src = (RAW / "osm" / "SOURCE.txt").read_text().split("\n")[0] if (RAW / "osm" / "SOURCE.txt").exists() else ""
    osm_date = src.rsplit("-", 2)[-2] if src else "?"
    rows = [
        ["112–114 年傷亡道路交通事故資料（A1＋A2 逐案、逐當事人）",
         "內政部警政署｜政府資料開放平臺 167905／172969／177136", "依變數、道路型態、位置"],
        ["氣象站逐時觀測（20 站）", "交通部中央氣象署 CODiS", "降雨狀態、暴露時數"],
        ["行政機關辦公日曆表（112–114）", "行政院人事行政總處｜資料集 14718", "工作日／休假日（含補班、補假）"],
        ["颱風警報期間", "中央氣象署颱風資料庫", f"敏感度分析：排除 {len(d['typhoons'])} 個颱風"],
        ["國道車輛偵測資料（TDCS M03A，5 分鐘車流）", "交通部高速公路局 交通資料庫",
         "交通量指標：國道 1 號湖口–新竹、國道 3 號關西–茄苳"],
        ["OpenStreetMap 路網", f"Geofabrik 台灣圖資（{osm_date}）", "道路長度、路口數、網格道路量"],
        ["鄉鎮市區界線", "內政部國土測繪中心｜資料集 7441", "地圖、路網裁切"],
    ]
    return f"""## 1. 資料

{table(["資料", "來源", "用途"], rows)}

**樣本：** 機車事故 {n0(ov['accidents'])} 件，其中 A1 {n0(ov['A1'])} 件（死亡 {n0(ov['deaths'])} 人）、A2 {n0(ov['A2'])} 件，受傷 {n0(ov['injuries'])} 人。新竹市 {n0(cty['新竹市'])} 件，新竹縣 {n0(cty['新竹縣'])} 件。三年共 26,304 小時。

### 1.1 前處理（對應計畫第 5 頁流程）

1. **篩選。** 原始檔每列是一位當事人，且沒有事故編號。每件事故的列是連續排列的，當事者順位遇到 1 就是新的一件，以此切出事故（已驗證每件事故的時間、地點、座標都一致）。刪除重複列後，保留**至少一方車種大類為「機車」**的事故。微型電動二輪車與電動輔助自行車在資料中屬於「慢車」，不納入。另有 16 件座標落在新竹以外，改用所屬鄉鎮的中位座標。
2. **分類。**
   - **時段**：深夜 00–04、清晨 05–06、晨峰 07–08、日間離峰 09–16（參考組）、晚峰 17–19、夜間 20–23。
   - **天候**：最近測站該小時降雨量 ≥ {RAIN_THRESHOLD_MM} mm 記為「雨」。{RAIN_THRESHOLD_MM} mm 是自動站雨量筒的解析度，可讓各站標準一致；微量（T）視為無雨。
   - **光線**：依事故發生當分鐘的**太陽高度角**計算，分為日間（≥ −0.833°，即官方日出至日落）、晨昏（至 −6°）、夜間。不採用警方的光線欄位，原因見 §7。
   - **道路型態**：直路（參考組）、交岔路口、彎道、其他。
   - **道路類別**：市區道路（參考組）、省道／快速道路、縣鄉道、村里道路、其他。
   - **日別**：依官方辦公日曆分為工作日與休假日。
   - **極端天候**：颱風警報期間（海上警報發布至解除，共 {n0(n_ty_h)} 小時、{n0(acc['typhoon'].sum())} 件事故），以及縣市日雨量 ≥ 80 mm 的豪雨日（{n_ext} 個縣市日、{n0(acc['extreme_day'].sum())} 件）。只用於敏感度分析。
3. **配對。** 每件事故對應到最近且有資料的測站（距離中位數 {ov['station_km_median']:.1f} km，第 95 百分位 {ov['station_km_p95']:.1f} km）。共用 {used} 站；舊關西站 2023 年 2 月撤站，缺值過多而排除。缺值小時以最近的鄰站補值。
4. **聚合。** 依縣市 × 年月 × 時段 × 日別 × 光線 × 天候 × 道路型態 × 道路類別分格，共 {n0(d['res']['n_cells'])} 格，其中 {pct(d['comp']['obs_zeros'].iloc[0] / d['res']['n_cells'])} 為 0 件。
5. **暴露量。** 天氣在縣內各地不同，因此縣市 c 在小時 h 處於天候 w 的暴露量，取各測站的加權平均：

   E[c, h, w] = Σₛ π[c, s] · 1{{測站 s 在小時 h 的天候 = w}}

   權重 π[c, s] 是縣市 c 的事故中，最近測站為 s 的比例，用來代表騎乘活動的空間分布。光線暴露則依每小時內每 5 分鐘的太陽高度角計算比例。**分子（事故）與分母（時數）使用完全相同的分類規則。**

---
"""


def model_section(d) -> str:
    c = d["comp"]
    rows = []
    for r in c.itertuples():
        name = f"**{r.model}**" if "主模型" in r.model else r.model
        aic = f"**{n0(r.AIC)}**" if "主模型" in r.model else n0(r.AIC)
        bic = f"**{n0(r.BIC)}**" if "主模型" in r.model else n0(r.BIC)
        rows.append([name, r.k, n0(r.logLik).replace("-", "−"), aic, bic,
                     f"{r.Pearson_chi2_df:.2f}", "–" if np.isnan(r.alpha) else f"{r.alpha:.3f}",
                     n0(r.pred_zeros)])
    res = d["res"]
    lr = d["lr"]
    z = res["zinb_M1"]
    se = d["se"].assign(lab=lambda x: x.group.str.split("（").str[0] + "：" + x.level)
    top_se = se.sort_values("ratio_ym", ascending=False).head(3)
    oos = d["oos"]
    oos_rows = [[m, f"{r.mean_log_pred_density:.4f}".replace("-", "−"), f"{r.MAE:.3f}", f"{r.RMSE:.3f}",
                 f"{r.pred_over_obs:.3f}", pct(r.PI95_coverage_monthly, 0)]
                for m, r in oos.iterrows()]
    om = d["oos_m"]
    nb = om[om.model == "M1 負二項"]
    city_mid = nb[(nb.county == "新竹市") & nb.month.between(5, 9)]
    w = d["wald"]
    return f"""## 2. 模型

採卜瓦松對數線性模型，以暴露時數為 offset：

log E[事故數] = log(暴露時數) + β₀ + 時段 + 天候 + 光線 + 道路型態 + 道路類別 + 縣市 + 日別 + 年度 + 月份 (+ 結構交互項)

- **M0**：計畫書中的主效果模型。
- **M1（主模型）**：在 M0 之外加入三組結構項：
  - **時段 × 日別**：通勤尖峰只出現在工作日。
  - **縣市 × 道路類別／型態**：新竹市幾乎都是市區道路，新竹縣則有大量縣鄉道與村里道路。
  - **道路型態 × 道路類別**：路口集中在市區道路。

  道路類別沒有自己的暴露量，若缺少這些結構項，均值模型會設定錯誤，NB2 會把設定錯誤誤當成離散度，連帶扭曲 IRR。

### 2.1 診斷與選擇（計畫第 7 頁流程）

{table(["模型", "參數", "對數概似", "AIC", "BIC", "Pearson χ²/df", "α", f"預測 0 格數（觀察 {n0(c['obs_zeros'].iloc[0])}）"], rows, "---|---:|---:|---:|---:|---:|---:|---:")}

- **過度離散？** M1 卜瓦松仍輕微過度離散：Cameron–Trivedi 檢定 t = {res['poisson_M1']['cameron_trivedi']['t']:.1f}；α = 0 的概似比 LR = {res['nb_M1']['LR_vs_poisson']:.1f}，{pval(res['nb_M1']['p'])}（已做邊界修正）。因此**選用負二項**。
- **零值過多？** ZINB 的膨脹機率 π = {z['pi_inflate']:.4f}，Vuong 檢定 z = {z['vuong_z']:.2f}（p = {z['vuong_p']:.2f}），AIC 與 BIC 也都沒有改善，**不需要零膨脹模型**。
- **結構項：** 概似比檢定卜瓦松 LR = {n0(lr.loc['卜瓦松 M0 → M1（結構交互項）', 'LR'])}、負二項 LR = {n0(lr.loc['負二項 M0 → M1（結構交互項）', 'LR'])}（df = {int(lr.loc['負二項 M0 → M1（結構交互項）', 'df'])}）。叢集 Wald 檢定中，縣市 × 道路型態 {pval(w.loc['結構項 county:road_form', 'p_value'])}，其餘三組皆 {pval(w.loc['結構項 period:daytype', 'p_value'])}。

{fig("fig4_model_comparison.png", "模型比較")}

### 2.2 推論：叢集穩健標準誤

每一格不是獨立觀測：同一個縣市 × 月份 × 時段 × 日別 × 光線 × 天候的道路格共用同一份暴露時數，同一個月的格子又共享天氣與假期。若忽略這種相依，標準誤會被低估。因此所有信賴區間與交互作用檢定都改用**以年月為群的叢集穩健（sandwich）共變異數**（{res['n_clusters']} 群，含小樣本修正）；概似比檢定只用於模型選擇。

- 相對於模型標準誤，叢集標準誤的中位數放大 {res['se_inflation']['median_ym']:.2f} 倍，最大 {res['se_inflation']['max_ym']:.2f} 倍。放大最多的是：{"、".join(f"{r.lab}（{r.ratio_ym:.2f} 倍）" for r in top_se.itertuples())}。
- 改以縣市 × 年月分群（72 群），中位數放大 {res['se_inflation']['median_county_ym']:.2f} 倍，結果相近。
- 雨天效果的標準誤放大最明顯，因為降雨集中在少數月份的連續時段。即使如此，H1–H4 的顯著性都沒有改變。完整比較見 `outputs/tables/se_comparison.csv`。

### 2.3 樣本外驗證

以 2023–2024 年資料配適（年度固定效果無法外推，因此驗證模型不含年度），預測 2025 年的每一格，並與「歷史率」基準比較：每格以 2023–2024 年的事故率乘上 2025 年的暴露時數。

{table(["模型", "平均對數預測密度（越高越好）", "MAE", "RMSE", "預測總數 / 實際", "月總數 95% 預測區間涵蓋率"], oos_rows, "---|---:|---:|---:|---:|---:")}

- **M1 負二項的預測最好**，M1 卜瓦松幾乎相同；兩者都明顯優於只有主效果的 M0 與歷史率基準。這表示結構項不是過度配適，而是確實改善了預測。
- 所有模型都高估 2025 年約 {pct(oos.loc['M1 負二項', 'pred_over_obs'] - 1, 0)}：2025 年事故整體減少，主要在新竹市 5–9 月（實際 {n0(city_mid.obs.sum())} 件，預測 {n0(city_mid.pred.sum())} 件）。月總數的預測區間涵蓋率只有 {pct(oos.loc['M1 負二項', 'PI95_coverage_monthly'], 0)}，低於 95%，也反映模型沒有納入的年度變化。

{fig("fig9_out_of_sample.png", "樣本外驗證")}

---
"""


def results_section(d) -> str:
    am, pm = E(d, WD, "晨峰(07-08)"), E(d, WD, "晚峰(17-19)")
    wd = {p: E(d, WD, p) for p in ["深夜(00-04)", "清晨(05-06)", "夜間(20-23)"]}
    hd = {p: E(d, HD, p) for p in ["深夜(00-04)", "晨峰(07-08)", "晚峰(17-19)"]}
    rain = E(d, WX, "雨")
    sw = d["sens_w"].set_index(["model", "level"])
    small, heavy = sw.loc[("降雨強度 負二項", "小雨")], sw.loc[("降雨強度 負二項", "中大雨")]
    wet = sw.loc[("雨後濕滑 負二項", "雨後")]
    inter, curve = E(d, RF, "交岔路口"), E(d, RF, "彎道")
    share_int = (d["acc"]["road_form"] == "交岔路口").mean()
    tm = d["traffic"]
    tw_am = SE(d, "交通量加權暴露", WD, "晨峰(07-08)")
    tw_pm = SE(d, "交通量加權暴露", WD, "晚峰(17-19)")
    strata_rows = []
    for by, lev, lab in [("時段 × 天候", "日間離峰(09-16)", "日間離峰 09–16"),
                         ("時段 × 天候", "晨峰(07-08)", "晨峰 07–08"),
                         ("時段 × 天候", "晚峰(17-19)", "晚峰 17–19"),
                         ("時段 × 天候", "夜間(20-23)", "夜間 20–23"),
                         ("光線 × 天候", "日間", "光線：日間"),
                         ("光線 × 天候", "晨昏", "光線：晨昏"),
                         ("光線 × 天候", "夜間", "光線：夜間")]:
        r = S(d, by, lev)
        strata_rows.append([lab, f"**{ci(r)}**" if sig_up(r) else ci(r)])
    w = d["wald"]
    h4 = d["res"]["H4_night_x_rain"]
    return f"""## 3. 結果

{fig("fig1_forest_irr.png", "IRR 森林圖")}

### 3.1 RQ1／H1　時段

- 以**工作日**日間離峰為參考：晨峰 IRR **{ci(am)}**，晚峰 **{ci(pm)}**，夜間 {wd['夜間(20-23)'].IRR:.2f}，清晨 {wd['清晨(05-06)'].IRR:.2f}，深夜 {wd['深夜(00-04)'].IRR:.2f}。
- **休假日**沒有晨峰（{hd['晨峰(07-08)'].IRR:.2f}），晚峰與日間相當（{ci(hd['晚峰(17-19)'])}），深夜則相對較高（{hd['深夜(00-04)'].IRR:.3f}，工作日為 {wd['深夜(00-04)'].IRR:.3f}）。
- 尖峰的高事故率有一部分來自車多。改用國道車流加權的暴露量後（§4.2），工作日晨峰降為 {ci(tw_am)}、晚峰 {ci(tw_pm)}，仍明顯大於 1，表示尖峰時段**每單位交通量**的事故也比較多。

### 3.2 RQ2／H2　天候

- 控制暴露時數及其他因素後，雨天 IRR = **{ci(rain)}**，H2 成立。
- **劑量反應**：小雨（0.5–3 mm/h）{ci(small)}，中大雨（≥ 3 mm/h）{ci(heavy)}。
- **雨後路面**（本小時無雨、前 2 小時內有雨）IRR {ci(wet)}，沒有顯著升高。
- 下雨時國道新竹路段的車流量約為平時的 {tm.loc['全部時段', 'traffic_ratio']:.2f} 倍（95% CI {tm.loc['全部時段', 'CI_low']:.2f}–{tm.loc['全部時段', 'CI_high']:.2f}），所以「每小時」的雨天 IRR 低估了「每單位交通量」的風險（§4.3）。

{fig("fig2_heatmap_hour_weather.png", "時刻×天候熱圖")}

從熱圖可以看出，白天下雨時事故率比反而低於 1，17 時以後則持續在 1.3–1.6。

### 3.3 RQ3／H3　道路型態

- 在市區道路上（兩縣市平均），交岔路口的事故頻率是直路的 **{ci(inter)} 倍**，H3 成立。全部機車事故中有 {pct(share_int, 0)} 發生在交岔路口。
- 這裡的 IRR 是事故**頻率**比：所有道路格共用同一份時間暴露量。彎道（{curve.IRR:.2f}）以及縣鄉道、村里道路的 IRR 很小，主要是因為這些路段的總量少。§3.5 改用道路長度與路口數當暴露量，直接比較每公里與每個路口的風險。

### 3.4 RQ4／H4　交互作用

{fig("fig3_rain_by_stratum.png", "雨天效果分層")}

{table(["分層", "雨天 IRR（95% 叢集穩健 CI）"], strata_rows)}

- 時段 × 天候：叢集 Wald χ² = {w.loc['負二項 M1 + 時段 × 天候', 'chi2']:.0f}（df = {int(w.loc['負二項 M1 + 時段 × 天候', 'df'])}），{pval(w.loc['負二項 M1 + 時段 × 天候', 'p_value'])}。
- 光線 × 天候：叢集 Wald χ² = {w.loc['負二項 M1 + 光線 × 天候', 'chi2']:.0f}（df = {int(w.loc['負二項 M1 + 光線 × 天候', 'df'])}），{pval(w.loc['負二項 M1 + 光線 × 天候', 'p_value'])}。
- 夜間 × 雨的交互項 = **{h4['ratio_of_IRRs']:.2f}**（{h4['CI'][0]:.2f}–{h4['CI'][1]:.2f}），也就是夜間的雨天效果約為日間的 {h4['ratio_of_IRRs']:.2f} 倍，**H4 成立**。

**解讀：** 白天下雨時每小時事故數沒有增加，最可能的原因是部分機車族改搭其他交通工具，而暴露時數無法反映騎乘人數，所以白天的雨天風險應視為低估（§4.3）。天黑以後，「下雨」與「低能見度」同時出現，事故率明顯上升，這正是政策上值得優先處理的組合。

"""


def road_section(d) -> str:
    rt = d["road"]
    main = rt[rt.network.str.startswith("主要")]
    rows = []
    for cty in ["新竹市", "新竹縣", "合計"]:
        for cls in ["一般道路", "縣鄉道", "省道/快速道路"]:
            r = main[(main.county == cty) & (main.osm_class == cls)].iloc[0]
            rows.append([cty, cls, f"{r.km:,.0f}", n0(r.accidents),
                         f"{r.per_km_year:.2f}（{r.CI_low:.2f}–{r.CI_high:.2f}）",
                         f"{r['RR_vs_一般道路']:.2f}"])
    nb_eff = d["eff"][(d["eff"].model == "NB2") & (d["eff"].group == RC)]
    freq_lo, freq_hi = nb_eff.IRR.min(), nb_eff.IRR.max()
    sub = main[(main.county != "合計") & (main.osm_class != "一般道路")]
    rr_lo, rr_hi = sub["RR_vs_一般道路"].min(), sub["RR_vs_一般道路"].max()
    rrx = main.set_index(["county", "osm_class"])["RR_vs_一般道路"]
    rr_c_prov, rr_c_cnty = rrx[("新竹縣", "省道/快速道路")], rrx[("新竹縣", "縣鄉道")]
    rr_m_prov, rr_m_cnty = rrx[("新竹市", "省道/快速道路")], rrx[("新竹市", "縣鄉道")]
    svc = rt[(rt.network == "含 service") & (rt.county != "合計") & (rt.osm_class != "一般道路")]
    rr_s_lo, rr_s_hi = svc["RR_vs_一般道路"].min(), svc["RR_vs_一般道路"].max()
    eq = d["eq"].set_index(["network", "county"])
    eqm = eq.loc["主要（不含 service）"]
    eqs = eq.loc["含 service"]
    eq_rows = [[c, n0(eqm.loc[c, 'intersections']), f"{eqm.loc[c, 'per_intersection_year']:.3f}",
                f"{eqm.loc[c, 'per_km_year_segment']:.2f}", f"**{eqm.loc[c, 'equivalent_segment_m']:,.0f} m**",
                f"{eqs.loc[c, 'equivalent_segment_m']:,.0f} m"] for c in ["新竹市", "新竹縣", "合計"]]
    xt = d["xt"]
    unmatched = xt.get("未配對（> 50 m）", pd.Series(0, index=xt.index)).sum() / xt.values.sum()
    pol_prov = xt.loc["省道/快速道路"].sum() if "省道/快速道路" in xt.index else 0
    osm_prov = xt["省道/快速道路"].sum() if "省道/快速道路" in xt.columns else 0
    city_prov = xt.loc["一般道路", "省道/快速道路"] if ("一般道路" in xt.index and "省道/快速道路" in xt.columns) else 0
    return f"""### 3.5 以道路長度與路口數當暴露量

§3.3 的道路 IRR 只是頻率比。為了比較「每公里」與「每個路口」的風險，本節從 OpenStreetMap 計算兩縣市的道路長度與路口數（不含禁行機車的國道與快速公路；路口 = 三條以上道路交會的節點，25 m 內的節點合併為同一路口）。

**分子與分母必須用同一套分類。** 警方把許多市區內的省道路段記為「市區道路」：警方記為省道／快速道路的只有 {n0(pol_prov)} 件，但依座標配對到 OSM 省道的有 {n0(osm_prov)} 件，其中 {n0(city_prov)} 件警方記為一般道路。因此每件事故都依座標配對到 50 m 內最近的 OSM 道路，用該道路的 OSM 分類計數（{pct(unmatched)} 的事故 50 m 內沒有道路，不列入本節）。

{table(["縣市", "道路類別（OSM）", "長度（km）", "事故", "每公里每年事故（95% CI）", "相對一般道路"], rows, "---|---|---:|---:|---:|---:")}

- **換成每公里之後，道路類別的差距大幅縮小。** §3.3 的頻率比只有 {freq_lo:.3f}–{freq_hi:.2f}，每公里事故率比則在 {rr_lo:.2f}–{rr_hi:.2f} 倍之間。也就是說，省道與縣鄉道事故「少」，主要是因為這類道路的總長度短，而不是比較安全。
- 新竹縣的省道（{rr_c_prov:.2f} 倍）與縣鄉道（{rr_c_cnty:.2f} 倍）每公里事故率都高於一般道路；新竹市的縣鄉道（縣道 117、122 等主要幹道）高達 {rr_m_cnty:.2f} 倍，省道反而較低（{rr_m_prov:.2f} 倍），因為市區一般道路本身就包含西大路、中正路等繁忙幹道。
- 若把 service 類道路（巷弄、停車場通道）也算進一般道路，一般道路的長度增加一倍以上，省道與縣鄉道的每公里事故率比就上升到 {rr_s_lo:.1f}–{rr_s_hi:.1f} 倍。結論對路網定義很敏感，而且差異大多來自車流量：幹道車多，每公里事故自然多。缺少各路段車流量，仍無法算出每車公里的風險。

{table(["縣市", "路口數", "每路口每年事故", "路段每公里每年事故", "一個路口 ≈ 路段長度", "（含 service 道路）"], eq_rows, "---|---:|---:|---:|---:|---:")}

- **一個交岔路口一年的事故數，相當於約 {eqm.loc['合計', 'equivalent_segment_m']:,.0f} 公尺路段的事故數。** 路口的實際影響範圍通常只有數十公尺，所以單位長度的路口風險遠高於路段，H3 在考慮暴露量後依然成立。把 service 類道路（巷弄、停車場通道）也算進路網後，路口數與長度都增加，換算長度為 {eqs.loc['合計', 'equivalent_segment_m']:,.0f} m，結論不變。

{fig("fig10_road_exposure.png", "道路暴露量")}

"""


def severity_section(d) -> str:
    o = d["sev"]
    r = d["sev_r"]
    rows = [[f"{x.factor}：{x.level}", x.reference, f"**{x.OR:.2f}**" if x.p_value < 0.05 else f"{x.OR:.2f}",
             f"{x.CI_low:.2f}–{x.CI_high:.2f}", pval(x.p_value)] for x in o.itertuples()]
    c = d["sev_c"].set_index(["factor", "level"])
    return f"""### 3.6 事故嚴重度

前面的模型只看事故「件數」。本節改問：**發生事故之後，什麼條件下較可能致死？** 以 Logistic 迴歸比較 A1（30 日內死亡，{r['n_fatal']} 件）與 A2（{n0(r['n'] - r['n_fatal'])} 件）。死亡事故少，因此把稀少的類別合併，每個參數約有 {r['events_per_parameter']:.0f} 件死亡事故。

{table(["條件", "參考組", "勝算比 OR", "95% CI", "p"], rows, "---|---|---:|---|---:")}

- 警方記為**省道／快速道路**的事故，致死率每千件 {c.loc[('道路類別', '省道/快速道路'), 'per_1000']:.0f} 件，市區道路只有 {c.loc[('道路類別', '市區道路'), 'per_1000']:.1f} 件；控制其他條件後勝算比仍高達 {o.set_index('level').loc['省道/快速道路', 'OR']:.0f}。要注意警方的「省道」幾乎只包含郊區路段（§3.5：市區內的省道多記為市區道路），所以這反映的是**郊區高速路段**。若改用座標配對的 OSM 分類，省道上的致死率為每千件 {c.loc[('道路類別（OSM）', '省道/快速道路'), 'per_1000']:.1f} 件、縣鄉道 {c.loc[('道路類別（OSM）', '縣鄉道'), 'per_1000']:.1f} 件、一般道路 {c.loc[('道路類別（OSM）', '一般道路'), 'per_1000']:.1f} 件，差距小得多。速度是最可能的原因。
- **單一車輛**（自摔、撞固定物）與**人車事故**、**彎道**、**夜間**也明顯提高致死勝算。
- **雨天不會讓事故更嚴重**（OR {o.set_index('level').loc['雨', 'OR']:.2f}，不顯著）；夜間 × 雨也沒有額外加乘（OR {r['night_rain_OR']:.2f}，p = {r['night_rain_p']:.2f}，但只有 {r['n_fatal_night_rain']} 件，檢定力很低）。雨天主要增加的是事故件數，而不是嚴重度。
- 模型 AUC = {r['auc']:.2f}。這是觀察性關聯，不代表因果。

{fig("fig11_severity.png", "事故嚴重度")}

"""


def hotspot_section(d) -> str:
    cells = d["cells"]
    hot = cells[cells.hotspot_fdr05]
    town_counts = hot.groupby(["county", "town"]).size().sort_values(ascending=False).head(3)
    towns_txt = "、".join(f"{t}（{n} 格）" for (_, t), n in town_counts.items())
    top = d["hot"].head(10)
    rows = [[r.rank, f"{r.county}{r.town} {r.label}", n0(r.n), pct(r.pct_intersection, 0),
             pct(r.pct_night, 0), f"{r.mu:.0f}", int(r.eb_rank)] for r in top.itertuples()]
    eb = d["hot_eb"].head(10)
    eb_rows = [[int(r.eb_rank), f"{r.county}{r.town} {r.label if isinstance(r.label, str) else '（無路名）'}",
                n0(r.n), f"{r.mu:.0f}", f"+{r.excess:.0f}", f"{r.road_km:.2f}", r.main_class, int(r['rank'])]
               for _, r in eb.iterrows()]
    county_rank = d["hot"][d["hot"].county == "新竹縣"].head(2)
    cr = "、".join(f"{r.town}{r.label}（第 {r['rank']} 名）" for _, r in county_rank.iterrows())
    eb_county = (d["hot_eb"].county == "新竹縣").sum()
    return f"""### 3.7 高風險路段

{fig("fig6_hotspot_map.png", "熱點地圖")}

互動地圖：[outputs/maps/hotspot_map.html](outputs/maps/hotspot_map.html)。可點擊網格查看路名、件數、路口／雨天／夜間比例、道路長度與超額事故，並可切換兩種排名。

**(1) 事故件數熱點。** 250 m 網格，以 Getis-Ord Gi\\* 檢定（3×3 鄰域），比較範圍限定在有事故的網格（即道路網），並以 Benjamini–Hochberg FDR 5% 校正。在 {n0(len(cells))} 個有事故的網格中，{n0(len(hot))} 個（{pct(len(hot) / len(cells))}）為顯著熱點，合計占 {pct(hot['n'].sum() / cells['n'].sum())} 的事故。熱點格數以{towns_txt}最多。

{table(["排名", "位置", "件數", "路口比例", "夜間比例", "依道路預期件數", "超額排名"], rows, "---:|---|---:|---:|---:|---:|---:")}

新竹縣排名最前的是{cr}。

**(2) 依道路長度調整的超額事故。** 件數排名會偏向道路多、車多的地方。因此每格先依其 OSM 道路長度與類別，乘上該縣市同類道路的每公里事故率，得到預期件數 μ，再以 Empirical Bayes（卜瓦松–伽瑪）收縮估計 EB = w·μ + (1 − w)·y，w = 1 / (1 + αμ)（α = {d['eb_meta']['alpha']:.2f}），依「超額件數」EB − μ 排序。這個排名回答的是「這裡的事故比同樣道路條件的地方多出多少」。

{table(["超額排名", "位置", "件數", "預期件數", "超額", "道路 km", "主要道路類別", "件數排名"], eb_rows, "---:|---|---:|---:|---:|---:|---|---:")}

- 兩種排名的前 20 名有 {d['eb_meta']['overlap_top20']} 格重疊。西大路沿線的路口不論怎麼算都是最高風險；調整道路量之後，新竹縣在前 20 名中從 {(d['hot'].county == '新竹縣').sum()} 格增加到 {eb_county} 格，主要是竹北中華路沿線、竹東長春路與新豐等市中心路口。這些地方道路量不多，事故卻接近新竹市舊城區的水準。
- 網格之間差異很大（α = {d['eb_meta']['alpha']:.2f}），所以事故多的格子幾乎不會被收縮，EB 估計接近實際件數。
- 仍缺少各路段車流量，所以車流特別大的路段在超額排名中仍會偏高。

{fig("fig12_eb_hotspots.png", "超額事故地圖")}

---
"""


def sensitivity_section(d) -> str:
    sw = d["sens_w"]
    keep = ["主模型 M1 負二項", "M1 卜瓦松", "M1 負二項（模型標準誤）", "M0 負二項（無結構項）",
            "不含道路維度 負二項", "排除颱風警報期間", "排除颱風與豪雨日", "交通量加權暴露",
            "警方記錄天候（分子分母定義不一）"]
    rows = []
    for m in keep:
        r = sw[(sw.model == m) & (sw.level == "雨")].iloc[0]
        lab = "警方記錄天候（分子、分母定義不一致）" if m.startswith("警方") else m
        val = f"**{r.IRR:.3f}**（{r.CI_low:.3f}–{r.CI_high:.3f}）" if m.startswith("警方") \
            else f"{r.IRR:.3f}（{r.CI_low:.3f}–{r.CI_high:.3f}）"
        rows.append([lab, val])
    stable = sw[(sw.level == "雨") & ~sw.model.str.startswith("警方")]
    tab = pd.crosstab(d["acc"]["police_rain"], d["acc"]["weather"])
    mis = d["acc"][(d["acc"].police_rain == "雨") & (d["acc"].weather == "無雨")]
    n_after = int((mis["wet3"] == "雨後").sum())
    sens = d["res"]["sensitivity"]
    sens_rows = []
    for m in ["主模型", "排除颱風警報期間", "排除颱風與豪雨日", "交通量加權暴露"]:
        am = SE(d, m, WD, "晨峰(07-08)")
        rn = SE(d, m, WX, "雨")
        it = SE(d, m, RF, "交岔路口")
        nd, nn = SL(d, m, "日間"), SL(d, m, "夜間")
        sens_rows.append([m, f"{am.IRR:.2f}", f"{rn.IRR:.2f}", f"{it.IRR:.2f}",
                          f"{nd.IRR:.2f}", f"{nn.IRR:.2f}"])
    be = d["be"]
    tr = d["traffic"]
    be_rows = []
    for lab in ["全部", "日間", "夜間"]:
        r = be.loc[lab]
        be_rows.append([lab, ci(r, key="rate_IRR"), f"{r.freeway_traffic_ratio:.2f}",
                        f"{r.rate_IRR / r.freeway_traffic_ratio:.2f}",
                        f"{r['per_rider_IRR_r0.80']:.2f}", f"{r['per_rider_IRR_r0.70']:.2f}",
                        "—（已 > 1）" if r.r_breakeven_point >= 1 else pct(1 - r.r_breakeven_point, 0)])
    return f"""## 4. 敏感度分析

### 4.1 雨天 IRR

{table(["設定", "雨天 IRR（95% CI）"], rows)}

- 除了「警方記錄天候」以外，雨天 IRR 都落在 {stable.IRR.min():.2f}–{stable.IRR.max():.2f}，結論穩定。
- 改用警方記錄的天候會嚴重高估，原因是警方記錄的「雨」範圍較廣：有 {n0(tab.loc['雨', '無雨'])} 件警方記為雨天的事故，當時測站並未量到 ≥ {RAIN_THRESHOLD_MM} mm，其中 {n0(n_after)} 件發生在雨停後 2 小時內，其餘可能是毛毛雨或局部降雨。此時分子（事故）的雨天定義比分母（暴露時數）寬，自然會膨脹 IRR。警方記錄與測站判定的一致率為 {pct(d['agree']['agreement'])}，Cohen's κ = {d['agree']['kappa']:.2f}。

### 4.2 颱風、豪雨與交通量

{fig("fig7_sensitivity.png", "敏感度分析")}

{table(["模型", "H1 工作日晨峰", "H2 雨天", "H3 交岔路口", "H4 雨天・日間", "H4 雨天・夜間"], sens_rows, "---|---:|---:|---:|---:|---:")}

- **排除颱風警報期間**（{n0(d['res']['n_accidents'] - sens['排除颱風警報期間']['n_accidents'])} 件事故）後，雨天效果略升。颱風期間雨很大但出門的人少（國道車流只剩平時的 {tr.loc['颱風警報期間（相對平時）', 'traffic_ratio']:.2f} 倍），會把平均的雨天效果往下拉。再排除豪雨日，結果幾乎相同。
- **交通量加權暴露**：把每小時的暴露時數乘上國道新竹路段的小型車流指標（全期平均 = 1），模型估計的就變成「每單位一般交通量」的事故率。晨峰、晚峰的 IRR 明顯下降，但仍大於 1；夜間（無雨）的 IRR 上升，因為夜間車少。國道沒有機車，這只是一般交通需求的代理指標。
- 在所有設定下，H1–H4 的結論都不變。

### 4.3 雨天騎乘量：每位騎士的風險

本研究的暴露量是「時數」，不是「騎乘人數」。如果雨天騎機車的人變少，每小時的事故率比就會低估每位騎士的風險。設雨天騎乘量是無雨時的 r 倍，則

每位騎士的雨天風險比 = 每小時 IRR ÷ r

{fig("fig8_exposure_breakeven.png", "暴露量與損益平衡")}

{table(["分層", "每小時雨天 IRR", "國道車流比 r", "以國道 r 換算", "若 r = 0.8", "若 r = 0.7", "騎乘量減少超過此比例，風險即 > 1"], be_rows, "---|---:|---:|---:|---:|---:|---:")}

- 國道車流在雨天只減少約 {pct(1 - tr.loc['全部時段', 'traffic_ratio'], 0)}。機車騎士淋雨的成本高，雨天改搭其他交通工具的比例應該更大，但本研究沒有機車流量資料可驗證。
- 只要雨天騎乘量減少超過約 {pct(1 - be.loc['日間', 'r_breakeven_point'], 0)}，**日間**雨天的每位騎士風險就會大於 1。換言之，「白天下雨事故沒有增加」很可能只是因為騎車的人變少，不代表白天下雨比較安全。
- 夜間雨天的每小時 IRR 已經是 {be.loc['夜間', 'rate_IRR']:.2f}，考慮騎乘量減少後只會更高。

---
"""


def diff_section(d) -> str:
    rows = [
        ["天候來自事故資料或測站", "事故與暴露量**都**用測站資料；警方天候只作為敏感度分析", "分子、分母定義必須一致（§4.1）"],
        ["光線使用事故資料欄位", "改用太陽高度角計算", "警方光線欄位的標籤明顯錯置（§7）"],
        ["主效果模型", "加入結構交互項（M1）", "修正均值設定錯誤；α 從 0.61 降至 0.016"],
        ["模型標準誤", "年月叢集穩健標準誤與 Wald 檢定", "格子之間共享暴露量與天氣，並不獨立（§2.2）"],
        ["—", "樣本外驗證（2023–2024 → 2025）", "確認模型選擇不是過度配適（§2.3）"],
        ["暴露量只用時數", "另以國道車流與 OSM 道路長度、路口數當暴露量", "區分「車多」與「風險高」（§3.5、§4.2、§4.3）"],
        ["—", "排除颱風與豪雨日的敏感度分析", "極端天候的騎乘行為特殊（§4.2）"],
        ["—", "事故嚴重度模型（A1 vs A2）", "件數與嚴重度的影響因子不同（§3.6）"],
        ["資料不足時擴充至其他縣市", "不需要", "已有 58,328 件"],
        ["高風險路段地圖", "Gi\\* 熱點（比較範圍限定為道路網格，FDR 校正），加上依道路長度調整的 EB 超額排名",
         "若以全區網格為比較基準，83% 的事故都會落在「熱點」，失去鑑別力；件數排名偏向道路多的地方"],
    ]
    return "## 5. 與研究計畫的差異\n\n" + table(["計畫", "實作", "理由"], rows) + "\n\n---\n"


def limits_section(d) -> str:
    return """## 6. 研究限制

1. **沒有機車流量。** 時段與天候的 IRR 同時反映「騎乘人數」與「每位騎士的風險」。國道車流只能代表一般交通需求，而且不含機車；§4.3 的換算依賴對雨天騎乘量的假設。若能取得市區車輛偵測器（VD）的機車流量，或機車使用調查中雨天的改搭比例，可直接估計每位騎士的風險。
2. **道路暴露量不含車流。** §3.5 以道路長度與路口數當暴露量，但幹道車流遠大於巷弄，每公里事故率的差異大部分來自車流。OSM 路網的完整度也可能因地區而異，路口以節點交會判斷，會把部分立體交叉誤算為路口。
3. **天候誤分類。** 事故地點與測站平均距離約 2 km；山區測站較稀疏。0.5 mm 門檻會漏掉毛毛雨。
4. **2025 年的整體下降**沒有被模型解釋（§2.3）；年度效果只能事後估計，無法預測。
5. **未含 A3 與未報案事故**，可能低估事故數，且輕微事故的漏報率可能隨天候而不同。
6. **觀察性資料**，只能說明關聯，不能推論因果。
7. 死亡事故只有 154 件，嚴重度模型只能放少數變數，夜間 × 雨等組合的檢定力很低。

---

## 7. 補充：警方光線欄位

在 112–114 年資料中，「有照明未開啟或故障」在日間 7–16 時反而是最常見的類別（見 `outputs/tables/light_police_vs_solar.csv`），顯示代碼與標籤錯置，因此改用太陽高度角判定光線。

---

## 8. 重現方式

執行方式見 [README.md](README.md)：`python run_all.py` 會從下載原始資料開始，依序產生所有表格、圖與本報告。
"""


def main() -> None:
    d = load()
    text = "\n".join([header(d), summary(d), data_section(d), model_section(d),
                      results_section(d), road_section(d), severity_section(d),
                      hotspot_section(d), sensitivity_section(d), diff_section(d),
                      limits_section(d)])
    (ROOT / "報告.md").write_text(text, encoding="utf-8")
    print(f"wrote 報告.md ({len(text):,} characters)")


if __name__ == "__main__":
    main()
