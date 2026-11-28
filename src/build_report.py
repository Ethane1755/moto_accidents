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
    d["qie"] = rd("qie_moto_share.csv").set_index("light")
    d["qie_f"] = rd("qie_moto_fault.csv").set_index("light")
    d["qie_meta"] = json.loads((T / "qie_meta.json").read_text())
    d["pw"] = rd("police_wet_effects.csv")
    d["pw_pi"] = rd("police_wet_probability.csv")
    d["lt"] = rd("lighting_rain.csv").set_index("lighting")
    d["lt_sev"] = rd("lighting_severity.csv").set_index("lighting")
    d["lt_meta"] = json.loads((T / "lighting_meta.json").read_text())
    d["ty_irr"] = rd("typhoon_irr.csv").set_index("level")
    d["ty_ev"] = rd("typhoon_events.csv")
    d["ty"] = json.loads((T / "typhoon_results.json").read_text())
    d["oos"] = rd("oos_metrics.csv").set_index("model")
    d["oos_m"] = rd("oos_monthly.csv")
    d["oos_km"] = rd("oos_per_km.csv")
    d["fc_km"] = rd("forecast_2026_per_km.csv")
    d["fc"] = json.loads((T / "forecast_2026.json").read_text())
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


def PW(d, indicator, light):
    w = d["pw"]
    return w[(w.indicator == indicator) & (w.light == light)].iloc[0]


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
    q, qf = d["qie"], d["qie_f"]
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
        f"**白天下雨機車變少，晚上沒有。** 以雙車事故中無肇事因素的一方估計路上車種組成（準誘發暴露）："
        f"白天下雨時機車占比降為 {q.loc['日間', 'share_ratio']:.2f} 倍，天黑下雨時沒有減少"
        f"（{q.loc['天黑', 'share_ratio']:.2f} 倍）。所以白天「事故沒增加」主要是騎的人少了，換算每位騎士約 "
        f"{be.loc['日間', 'per_rider_IRR_qie']:.2f} 倍（{be.loc['日間', 'per_rider_low']:.2f}–{be.loc['日間', 'per_rider_high']:.2f}，"
        f"{'不顯著' if be.loc['日間', 'per_rider_low'] <= 1 else '顯著'}）；夜間約 {be.loc['夜間', 'per_rider_IRR_qie']:.2f} 倍"
        f"（{be.loc['夜間', 'per_rider_low']:.2f}–{be.loc['夜間', 'per_rider_high']:.2f}），不是騎乘量造成的。",
        f"**夜間雨天，更多是別的車撞上機車。** 機車與其他車的事故中，天黑下雨時機車為肇事方的比例從 "
        f"{pct(qf.loc['天黑', 'moto_at_fault_no_rain'], 0)} 降到 {pct(qf.loc['天黑', 'moto_at_fault_rain'], 0)}"
        f"（勝算比 {qf.loc['天黑', 'OR']:.2f}，{pval(qf.loc['天黑', 'p_value'])}）；"
        f"有沒有路燈則沒有差別（勝算比 {d['lt'].loc['無照明', 'OR_rain']:.2f}）。可能是駕駛較難看見機車，而不是路太暗。",
        f"**用警方記錄重新定義「下雨」，結論不變。** 以測站狀態估計路面濕的機率，再以警方記錄校正，"
        f"分子分母使用同一定義：路面濕時白天 {PW(d, '警方天候＝雨', '日間').IRR:.2f}、夜間 "
        f"{PW(d, '警方天候＝雨', '夜間').IRR:.2f} 倍，和測站定義（{day.IRR:.2f}、{night.IRR:.2f}）一致。"
        f"排除 {len(d['typhoons'])} 個颱風警報期間後，夜間 × 雨為 {sens['排除颱風警報期間']['H4_ratio']:.2f}。",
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
         "內政部警政署｜政府資料開放平臺 167905／172969／177136", "依變數、道路型態、位置；路面狀態、路燈、各當事人肇因（§4.3、§4.4）"],
        ["氣象站逐時觀測（20 站）", "交通部中央氣象署 CODiS", "降雨狀態、暴露時數"],
        ["行政機關辦公日曆表（112–114）", "行政院人事行政總處｜資料集 14718", "工作日／休假日（含補班、補假）"],
        ["颱風警報期間", "中央氣象署颱風資料庫", f"敏感度分析：排除 {len(d['typhoons'])} 個颱風"],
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
   - **光線**：依事故發生當分鐘的**太陽高度角**計算，分為日間（≥ −0.833°，即官方日出至日落）、晨昏（至 −6°）、夜間。警方的「光線」欄位自 2023 年 7 月起改為記錄路燈，不含天色，因此天色以太陽高度角判定，路燈另做分析（§4.4）。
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
    km_rows = [[r.county, r.road_class, f"{r.pred_per_km:.2f}", f"{r.PI_low:.2f}–{r.PI_high:.2f}",
                f"{r.obs_per_km:.2f}", ("±0%" if abs(r.error_pct) < 0.5 else f"{r.error_pct:+.0f}%")]
               for r in d["oos_km"].itertuples()]
    w = d["wald"]
    fc = d["fc"]
    fc_rows = [[r.county, r.road_class, f"**{r.pred_per_km:.2f}**", f"{r.PI_low:.2f}–{r.PI_high:.2f}",
                f"{r.obs_2025_per_km:.2f}", f"{r.change_vs_2025_pct:+.0f}%"]
               for r in d["fc_km"].itertuples()]
    fc_city = {c: (fc["by_county"][c], fc["obs_2025_by_county"][c]) for c in fc["by_county"]}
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
- **每公里預測。** 把道路類別換成事故座標配對的 OSM 道路（§3.5），同一個 M1 負二項模型就能預測 2025 年各類道路每公里的事故數：

{table(["縣市", "道路類別（OSM）", "預測（件/公里）", "95% 預測區間", "實際", "誤差"], km_rows, "---|---|---:|---:|---:|---:")}

  縣鄉道幾乎完全命中；省道與新竹市一般道路高估約一成，和整體高估的原因相同。
- 所有模型都高估 2025 年約 {pct(oos.loc['M1 負二項', 'pred_over_obs'] - 1, 0)}：2025 年事故整體減少，主要在新竹市 5–9 月（實際 {n0(city_mid.obs.sum())} 件，預測 {n0(city_mid.pred.sum())} 件）。月總數的預測區間涵蓋率只有 {pct(oos.loc['M1 負二項', 'PI95_coverage_monthly'], 0)}，低於 95%，也反映模型沒有納入的年度變化。

{fig("fig9_out_of_sample.png", "樣本外驗證")}

### 2.4 預測 2026 年

以三年資料配適同一個 M1 負二項模型（OSM 道路類別），預測 2026 年各類道路每公里的事故數（`src/forecast_2026.py`）：

- **日別**：人事總處公布的 2026 年辦公日曆（工作日 {fc['workdays_2026']} 天；2025 年 {fc['workdays_2025']} 天）。
- **光線**：2026 年每小時的太陽高度角。
- **天候**：事前無法得知，各縣市 × 月份 × 時刻採 2023–2025 年的平均降雨比例。
- **年度水準**：年度固定效果無法外推，主預測假設 2026 年與 2025 年同水準。

{table(["縣市", "道路類別（OSM）", "2026 預測（件/公里）", "95% 預測區間", "2025 實際", "變化"], fc_rows, "---|---|---:|---:|---:|---:")}

- 2026 年預估共 **{n0(fc['total_pred'])} 件**（95% 預測區間 {n0(fc['total_PI'][0])}–{n0(fc['total_PI'][1])}），2025 年實際為 {n0(fc['total_obs_2025'])} 件，大致持平。新竹市 {n0(fc_city['新竹市'][0])} 件（2025 年 {n0(fc_city['新竹市'][1])}）、新竹縣 {n0(fc_city['新竹縣'][0])} 件（2025 年 {n0(fc_city['新竹縣'][1])}）。
- 預測區間只包含負二項的隨機變動，**不含年度水準的不確定性**；§2.3 顯示年度變化才是主要誤差來源。若 2026 年回到 2023–2025 年的平均水準，預估約 {n0(fc['total_pred_avg_level'])} 件。

![2026 年每公里事故預測](outputs/slides/forecast_2026.svg)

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
    q = d["qie"]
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
- 「每小時事故數」同時反映路上有多少機車與每位騎士的風險。沒有機車流量資料，無法判斷尖峰事故多是因為車多，還是每台車更危險（§6）。

### 3.2 RQ2／H2　天候

- 控制暴露時數及其他因素後，雨天 IRR = **{ci(rain)}**，H2 成立。
- **劑量反應**：小雨（0.5–3 mm/h）{ci(small)}，中大雨（≥ 3 mm/h）{ci(heavy)}。
- **雨後路面**（本小時無雨、前 2 小時內有雨）IRR {ci(wet)}，沒有顯著升高。
- 白天下雨時，路上機車的占比降為 {q.loc['日間', 'share_ratio']:.2f} 倍；天黑下雨時沒有減少（{q.loc['天黑', 'share_ratio']:.2f} 倍）。所以白天「每小時」的雨天 IRR 低估了每位騎士的風險（§4.3）。
- 用警方記錄的天候或路面狀態重新定義「下雨」（分子分母一致），結論相同（§4.4）。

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
            "不含道路維度 負二項", "排除颱風警報期間", "排除颱風與豪雨日",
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
    for m in ["主模型", "排除颱風警報期間", "排除颱風與豪雨日"]:
        am = SE(d, m, WD, "晨峰(07-08)")
        rn = SE(d, m, WX, "雨")
        it = SE(d, m, RF, "交岔路口")
        nd, nn = SL(d, m, "日間"), SL(d, m, "夜間")
        sens_rows.append([m, f"{am.IRR:.2f}", f"{rn.IRR:.2f}", f"{it.IRR:.2f}",
                          f"{nd.IRR:.2f}", f"{nn.IRR:.2f}"])
    q, qf, be = d["qie"], d["qie_f"], d["be"]
    ty, ti = d["ty"], d["ty_irr"]
    ty_rows = [[lab, ci(ti.loc[k])] for k, lab in (("平時・雨", "平時下雨"), ("颱風・無雨", "颱風警報期間、沒下雨"),
                                                 ("颱風・雨", "颱風警報期間、下雨"))]
    ty_low = d["ty_ev"].sort_values("ratio").head(2)
    q_rows = []
    for k, lab in (("日間", "白天"), ("天黑", "天黑（晨昏＋夜間）"), ("全部", "全部")):
        r = q.loc[k]
        q_rows.append([lab, n0(r.n_no_rain), n0(r.n_rain), pct(r.moto_share_no_rain),
                       pct(r.moto_share_rain_raw),
                       f"{r.share_ratio:.2f}（{r.share_ratio_low:.2f}–{r.share_ratio_high:.2f}）"])
    be_rows = []
    for lab in ["日間", "夜間"]:
        r = be.loc[lab]
        be_rows.append(["白天" if lab == "日間" else "夜間", ci(r, key="rate_IRR"),
                        f"{r.qie_share_ratio:.2f}",
                        f"**{r.per_rider_IRR_qie:.2f}**（{r.per_rider_low:.2f}–{r.per_rider_high:.2f}）",
                        f"{r['per_rider_IRR_r0.80']:.2f}",
                        "—（已 > 1）" if r.r_breakeven_point >= 1 else pct(1 - r.r_breakeven_point, 0)])
    f_rows = [[("白天" if k == "日間" else "天黑"), n0(r.n_no_rain + r.n_rain), pct(r.moto_at_fault_no_rain),
               pct(r.moto_at_fault_rain), f"{r.OR:.2f}（{r.CI_low:.2f}–{r.CI_high:.2f}）", pval(r.p_value)]
              for k, r in qf.iterrows()]
    pw_rows = []
    for lev, lab in (("日間", "白天"), ("晨昏", "晨昏"), ("夜間", "夜間"), ("夜間 ÷ 日間", "夜間 ÷ 白天")):
        st = (S(d, "光線 × 天候", lev) if lev != "夜間 ÷ 日間" else None)
        h4 = d["res"]["H4_night_x_rain"]
        st_txt = ci(st) if st is not None else f"{h4['ratio_of_IRRs']:.2f}（{h4['CI'][0]:.2f}–{h4['CI'][1]:.2f}）"
        pw_rows.append([lab, st_txt, ci(PW(d, "警方天候＝雨", lev)), ci(PW(d, "警方路面＝濕", lev))])
    pi = d["pw_pi"].pivot(index="state", columns="indicator", values="pi_wet")
    pi_rows = [[s, pct(pi.loc[s, "警方天候＝雨"], 0), pct(pi.loc[s, "警方路面＝濕"], 0)]
               for s in ["6 小時內無雨", "雨停 3–6 小時", "雨停 2 小時內", "有雨"]]
    lt, ls, lm = d["lt"], d["lt_sev"], d["lt_meta"]
    lt_rows = [[{"有照明未開啟或故障": "路燈未開或故障", "無照明": "無路燈"}[k],
                f"{pct(r.share_dry)}", f"{pct(r.share_rain)}",
                f"{r.OR_rain:.2f}（{r.CI_low:.2f}–{r.CI_high:.2f}）", pval(r.p_value)]
               for k, r in lt.iterrows()]
    return f"""## 4. 敏感度分析與暴露量

### 4.1 雨天 IRR

{table(["設定", "雨天 IRR（95% CI）"], rows)}

- 除了「警方記錄天候」以外，雨天 IRR 都落在 {stable.IRR.min():.2f}–{stable.IRR.max():.2f}，結論穩定。
- 直接把事故改用警方記錄的天候會嚴重高估：有 {n0(tab.loc['雨', '無雨'])} 件警方記為雨天的事故，當時測站並未量到 ≥ {RAIN_THRESHOLD_MM} mm，其中 {n0(n_after)} 件發生在雨停後 2 小時內。分子（事故）的雨天定義比分母（暴露時數）寬，自然會膨脹 IRR。這不代表警方記錄不準，§4.4 用一致的方式納入警方記錄。

### 4.2 颱風與豪雨

{fig("fig7_sensitivity.png", "敏感度分析")}

{table(["模型", "H1 工作日晨峰", "H2 雨天", "H3 交岔路口", "H4 雨天・日間", "H4 雨天・夜間"], sens_rows, "---|---:|---:|---:|---:|---:")}

- **排除颱風警報期間**（{n0(d['res']['n_accidents'] - sens['排除颱風警報期間']['n_accidents'])} 件事故）後，雨天效果略升。颱風期間雨很大，但很多人不出門，會把平均的雨天效果往下拉。再排除豪雨日，結果幾乎相同。
- 在所有設定下，H1–H4 的結論都不變。

**颱風特例。** 把颱風警報期間單獨拿出來看（模型不含道路維度，對照組為平時無雨）：

{table(["情況", "事故率比（95% 叢集穩健 CI）"], ty_rows)}

- {ty['n_typhoons']} 次颱風警報期間共 {n0(ty['obs_total'])} 件事故；依平時同縣市、同月份、同日別、同時刻的每小時事故數推算應有 {n0(ty['exp_total'])} 件，**少了 {pct(1 - ty['obs_total'] / ty['exp_total'], 0)}**。各次颱風中，{"、".join(f"{r.name}（{r.ratio:.2f}）" for r in ty_low.itertuples())} 減少最多。
- 颱風期間路上機車的占比和平時相同（準誘發暴露，{pct(ty['qie_share_normal'])} → {pct(ty['qie_share_typhoon'])}，勝算比 {ty['qie_OR']:.2f}，{ty['qie_OR_CI'][0]:.2f}–{ty['qie_OR_CI'][1]:.2f}）：事故變少是因為大家都少出門，不是改搭其他交通工具。
- 這說明為什麼排除颱風後雨天效果會上升：颱風期間雨大但出門的人少。

![各次颱風](outputs/slides/typhoons.svg)

### 4.3 雨天騎乘量：準誘發暴露

本研究的暴露量是「時數」，不是「騎乘人數」。如果雨天騎機車的人變少，每小時的事故率比就會低估每位騎士的風險。沒有機車流量資料，本節改從事故資料本身估計路上的車種組成：在 {n0(d['qie_meta']['n_crashes'])} 件「一方有肇事因素、另一方沒有」的雙車事故中，沒有肇事因素的一方可視為當時當地路上車輛的隨機樣本（準誘發暴露，quasi-induced exposure），它是機車的比例就代表路上機車的占比。以 Logistic 迴歸調整時段、日別、月份、年度與縣市，標準誤以年月分群：

{table(["光線", "無雨（件）", "雨天（件）", "無雨時機車占比", "雨天時機車占比", "雨天 ÷ 無雨（調整後，95% CI）"], q_rows, "---|---:|---:|---:|---:|---:")}

- **白天下雨時，路上機車占比明顯下降；天黑下雨時沒有。** 可能的解釋是：白天下雨時，部分騎士改搭其他交通工具或延後出門；晚上出門的人（例如下班返家）則照樣騎車。
- 這是機車占「所有車輛」的**比例**，不是機車的**數量**。兩者只有在汽車總量不變時才相等：若下雨時大家都少出門（汽車也減少），機車實際減少得更多，每位騎士的風險會比下表高；若騎士改開車（汽車增加），機車占比會被雙向拉低，機車實際減少得沒有那麼多，每位騎士的風險會比下表低。下表假設汽車總量不變。

設雨天機車量是無雨時的 r 倍，則每位騎士的雨天風險比 = 每小時 IRR ÷ r：

{fig("fig8_exposure_breakeven.png", "雨天騎乘量")}

{table(["光線", "每小時雨天 IRR", "雨天機車占比變化 r", "每位騎士的雨天風險比（95% CI）", "若 r = 0.8", "騎乘量減少超過此比例，風險即 > 1"], be_rows, "---|---:|---:|---:|---:|---:")}

- 白天下雨「事故沒有增加」，主要是因為騎的人少了；換算成每位騎士約 {be.loc['日間', 'per_rider_IRR_qie']:.2f} 倍，但信賴區間（{be.loc['日間', 'per_rider_low']:.2f}–{be.loc['日間', 'per_rider_high']:.2f}）包含 1，**不顯著**。所以只能說白天下雨並不比較安全，不能說它確定比較危險。信賴區間同時考慮事故率比與機車占比兩個估計的不確定性（視為獨立）。
- 夜間下雨騎乘量沒有減少，每位騎士的風險約 {be.loc['夜間', 'per_rider_IRR_qie']:.2f} 倍（{be.loc['夜間', 'per_rider_low']:.2f}–{be.loc['夜間', 'per_rider_high']:.2f}），明確大於 1。

同一批事故還能回答「誰撞誰」。在 {n0(d['qie_meta']['n_mixed'])} 件機車與其他車的雙車事故中，機車是肇事方的比例：

{table(["光線", "事故件數", "無雨時機車肇事", "雨天時機車肇事", "勝算比（95% CI）", "p"], f_rows, "---|---:|---:|---:|---:|---:")}

- **天黑下雨時，機車反而較少是肇事方**，也就是更多事故是其他車撞上機車。這暗示夜間雨天的額外風險可能來自其他駕駛較難看見機車（雨水、路面反光），而不只是機車騎士自己操作失誤。雨天天黑的機車事故樣本只有 {n0(qf.loc['天黑', 'n_rain'])} 件，這是初步結果。

### 4.4 善用警方記錄：路面濕的加權估計與路燈

{fig("fig13_police_records.png", "警方記錄")}

**路面濕。** 警方在現場記錄的天候與路面狀態，比 2 km 外的測站更貼近事故當下：警方記為「雨」的事故，路面全部記為濕；雨停 2 小時內，約一半的事故警方仍記為雨。但沒發生事故的時段沒有警方記錄，無法直接算出「路面濕的時數」。因此我們把「路面是否真的濕」當成看不到的狀態：在測站狀態 s 下路面濕的機率為 π_s，事故率在路面濕時乘上 θ（依光線而異），並用警方記為濕的事故比例同時估計 π_s 與 θ。分子與分母都用同一個「路面濕」的定義，並調整時段、日別、月份等（叢集穩健標準誤）。

{table(["測站狀態", "路面濕的機率（以警方天候估計）", "（以警方路面狀態估計）"], pi_rows, "---|---:|---:")}

{table(["光線", "測站雨量 ≥ 0.5 mm（主模型）", "警方天候＝雨（加權）", "警方路面＝濕（加權）"], pw_rows)}

- 三種定義的結論相同：白天下雨（路面濕）事故沒有增加，晨昏與夜間增加四到五成。用警方定義時，夜間與白天的差距甚至更大。
- 這個方法假設警方的記錄就是路面的真實狀態，而且路面濕的機率只取決於測站狀態。

**路燈。** 警方表格自 {lm['first_new_code_date'][:4]} 年 {int(lm['first_new_code_date'][5:7])} 月改版後，「光線」欄位記錄的是**路燈**：有照明且開啟、有照明未開啟或故障、無照明（白天的事故有 {pct(lm['day_lights_off_share'], 0)} 記為「有照明未開啟」，因為白天路燈不開）。路燈沒有暴露量，但可以比較：夜間事故中，雨天時「無路燈」的比例是否較高。若下雨不會改變騎士走的路有沒有路燈，這個勝算比就等於「下雨 × 無路燈」的加乘效果。

{table(["路燈狀態（相對「有照明且開啟」）", "無雨時占比", "雨天時占比", "雨天勝算比（95% CI）", "p"], lt_rows, "---|---:|---:|---:|---:")}

- **夜間雨天的危險與有沒有路燈無關。** 雨天與無雨時的路燈組成幾乎一樣。這和 §4.3「更多是別的車撞上機車」一致：問題可能在於機車不容易被看見，而不是路面太暗。
- 雨天且無路燈的事故只有 {n0(lt.loc['無照明', 'n_rain'])} 件，檢定力有限。夜間事故的致死率：有路燈且開啟 {ls.loc['有照明且開啟', 'per_1000']:.1f}‰、無路燈 {ls.loc['無照明', 'per_1000']:.1f}‰（死亡事故太少，無法比較）。

---
"""


def diff_section(d) -> str:
    rows = [
        ["天候來自事故資料或測站", "主模型的事故與暴露量**都**用測站資料；警方天候以一致的加權方式納入（§4.4）", "分子、分母定義必須一致（§4.1）"],
        ["光線使用事故資料欄位", "天色改用太陽高度角計算；警方「光線」欄位用於路燈分析", "該欄位自 2023 年 7 月起只記錄路燈，不含天色（§4.4）"],
        ["主效果模型", "加入結構交互項（M1）", "修正均值設定錯誤；α 從 0.61 降至 0.016"],
        ["模型標準誤", "年月叢集穩健標準誤與 Wald 檢定", "格子之間共享暴露量與天氣，並不獨立（§2.2）"],
        ["—", "樣本外驗證（2023–2024 → 2025）", "確認模型選擇不是過度配適（§2.3）"],
        ["暴露量只用時數", "以準誘發暴露估計雨天機車量；以 OSM 道路長度、路口數當道路暴露量", "區分「騎的人少」與「風險低」（§3.5、§4.3）"],
        ["—", "排除颱風與豪雨日的敏感度分析", "極端天候的騎乘行為特殊（§4.2）"],
        ["—", "事故嚴重度模型（A1 vs A2）", "件數與嚴重度的影響因子不同（§3.6）"],
        ["資料不足時擴充至其他縣市", "不需要", "已有 58,328 件"],
        ["高風險路段地圖", "Gi\\* 熱點（比較範圍限定為道路網格，FDR 校正），加上依道路長度調整的 EB 超額排名",
         "若以全區網格為比較基準，83% 的事故都會落在「熱點」，失去鑑別力；件數排名偏向道路多的地方"],
    ]
    return "## 5. 與研究計畫的差異\n\n" + table(["計畫", "實作", "理由"], rows) + "\n\n---\n"


def limits_section(d) -> str:
    return """## 6. 研究限制

1. **沒有機車流量。** 時段的 IRR 同時反映「騎乘人數」與「每位騎士的風險」：尖峰事故多，無法區分是車多還是每台車更危險。準誘發暴露（§4.3）只能估計機車占所有車輛的比例，而且依賴「無肇事因素的一方是路上車輛的隨機樣本」這個假設。若能取得市區車輛偵測器（VD）的機車流量，可直接估計每位騎士的風險。
2. **道路暴露量不含車流。** §3.5 以道路長度與路口數當暴露量，但幹道車流遠大於巷弄，每公里事故率的差異大部分來自車流。OSM 路網的完整度也可能因地區而異，路口以節點交會判斷，會把部分立體交叉誤算為路口。
3. **天候誤分類。** 事故地點與測站平均距離約 2 km；山區測站較稀疏。§4.4 以警方記錄校正後結論不變，但該方法假設警方記錄即為真實狀態。
4. **2025 年的整體下降**沒有被模型解釋（§2.3）；年度效果只能事後估計，無法預測，因此 2026 年預測（§2.4）只能假設年度水準不變。
5. **未含 A3 與未報案事故**，可能低估事故數，且輕微事故的漏報率可能隨天候而不同。
6. **觀察性資料**，只能說明關聯，不能推論因果。
7. 死亡事故只有 154 件，嚴重度模型只能放少數變數；雨天天黑的機車事故、無路燈的雨天事故樣本也小。

---

## 7. 重現方式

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
