# 新竹縣市機車事故之時段、天候與道路型態分析

統計思維與分析｜第 10 組。研究計畫見 `統計學簡報＿第10組.pdf`，完整結果見 **[報告.md](報告.md)**。

本專案以 2023–2025 年（民國 112–114 年）新竹縣市 A1＋A2 類機車事故，搭配中央氣象署逐時測站資料，用含暴露時數 offset 的卜瓦松／負二項迴歸，估計時段、天候、光線與道路型態對事故率的影響（IRR），並畫出高風險路段地圖。

另外加入：叢集穩健標準誤、樣本外驗證（2023–2024 → 2025）、排除颱風／豪雨的敏感度分析、以準誘發暴露估計雨天機車量、以警方記錄加權估計路面濕的效果、夜間路燈分析、OpenStreetMap 道路長度當道路暴露量、事故嚴重度模型，以及依道路長度調整的 Empirical Bayes 熱點排名。

## 執行

需要 Python 3.11 以上。

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python run_all.py                 # 全部流程（下載有快取）
.venv/bin/python run_all.py --from models   # 從某一步重跑
```

第一次執行會下載原始資料到 `data/raw/`：事故與氣象資料約 210 MB（氣象署測站資料約需 15 分鐘），以及 Geofabrik 台灣圖資約 265 MB（只保留道路圖層）。之後的步驟約 4 分鐘可跑完。

`報告.md` 由 `src/build_report.py` 依輸出表格自動產生；要修改報告文字請改該程式，直接編輯 `報告.md` 會在下次執行時被覆蓋。

## 流程

| 步驟 | 程式 | 內容 |
|---|---|---|
| download | `src/download_data.py`（含 `download_roads.py`） | 事故 ZIP（警政署）、20 個測站逐時資料（CODiS）、辦公日曆、鄉鎮界線、颱風警報期間、OSM 路網 |
| clean | `src/clean_accidents.py` | 逐當事人資料 → 逐事故；保留機車事故；修正座標；整理雙車事故的當事人（準誘發暴露用） |
| weather | `src/build_weather.py` | 測站 × 小時降雨矩陣；微量／缺值處理；以鄰站補值 |
| panel | `src/build_panel.py` | 時段、天候、光線（太陽高度角）、日別分類；配對最近測站；颱風／豪雨標記；聚合並計算暴露時數 |
| qie | `src/exposure_qie.py` | 準誘發暴露：雨天路上機車占比、雨天機車肇事比例 |
| roads | `src/build_roads.py` | OSM 道路長度與路口數、事故配對最近道路、每公里事故率、網格道路長度 |
| describe | `src/describe.py` | 描述統計、時刻 × 降雨強度事故率、警方與測站天候一致性 |
| models | `src/fit_models.py` | 卜瓦松 → 負二項 → 零膨脹；叢集穩健標準誤；交互作用；敏感度分析；雨天騎乘量換算 |
| typhoon | `src/typhoon.py` | 颱風警報期間的特例分析：事故率比、各次颱風實際 vs 預期、機車占比 |
| police_wet | `src/police_wet.py` | 以警方天候／路面狀態加權估計路面濕的效果 |
| validate | `src/validate.py` | 樣本外驗證（2023–2024 配適、預測 2025） |
| forecast | `src/forecast_2026.py` | 預測 2026 年每公里事故（2026 辦公日曆、平均降雨，年度水準同 2025） |
| severity | `src/severity.py` | 事故嚴重度 Logistic 迴歸（A1 vs A2） |
| lighting | `src/lighting.py` | 夜間路燈狀態與雨天（2023 年 7 月起的警方路燈欄位） |
| hotspots | `src/hotspots.py` | 250 m 網格 Getis-Ord Gi\* 熱點、EB 超額事故排名、路名擷取、互動地圖 |
| figures | `src/make_figures.py` | 圖 1–13 |
| slides | `src/make_slide_figures.py` | 簡報用向量圖（`outputs/slides/*.svg`）：鄉鎮地圖、配對示意、西大路路口、超額事故路口等 |
| report | `src/build_report.py` | 依輸出表格產生 `報告.md` |

所有可調整的定義集中在 `src/config.py`，包括研究期間、測站清單、降雨門檻 0.5 mm、時段切點與道路分類。

## 產出

- `outputs/figures/`：圖 1 森林圖、圖 2 時刻 × 天候熱圖、圖 3 雨天效果分層、圖 4 模型比較、圖 5 月趨勢、圖 6 熱點地圖、圖 7 敏感度分析、圖 8 雨天騎乘量、圖 9 樣本外驗證、圖 10 道路暴露量、圖 11 事故嚴重度、圖 12 超額事故地圖、圖 13 警方記錄（路面濕與路燈）
- `outputs/slides/`：簡報用 SVG（無標題、大字級、文字已轉為路徑）
- `outputs/maps/hotspot_map.html`：互動熱點地圖（Leaflet，需連網載入底圖；可切換件數排名與超額事故排名）
- `outputs/tables/`：
  - `irr_effects.csv`：報告用的 IRR（`NB2` 列為叢集穩健信賴區間）
  - `irr_coefficients_M1.csv`：所有係數
  - `model_comparison.csv`、`lr_tests.csv`、`wald_tests_cluster.csv`：模型比較、概似比與叢集 Wald 檢定
  - `se_comparison.csv`：模型標準誤 vs 叢集穩健標準誤
  - `rain_irr_by_stratum.csv`：交互作用下各分層的雨天 IRR
  - `sensitivity_weather.csv`、`sensitivity_effects.csv`、`sensitivity_rain_by_light.csv`：敏感度分析
  - `qie_moto_share.csv`、`qie_moto_fault.csv`、`rain_exposure_breakeven.csv`：雨天機車占比、肇事比例與每位騎士風險換算
  - `police_wet_effects.csv`、`police_wet_probability.csv`：警方記錄加權的路面濕效果
  - `lighting_rain.csv`、`lighting_severity.csv`：夜間路燈分析
  - `typhoon_irr.csv`、`typhoon_events.csv`、`typhoon_results.json`：颱風特例
  - `oos_metrics.csv`、`oos_monthly.csv`、`oos_calibration.csv`、`oos_per_km.csv`：樣本外驗證（含每公里預測）
  - `forecast_2026_per_km.csv`、`forecast_2026.json`：2026 年預測
  - `road_rates_per_km.csv`、`intersection_equivalence.csv`、`road_class_police_vs_osm.csv`：道路暴露量
  - `severity_or.csv`、`severity_crude.csv`：事故嚴重度
  - `hotspots_top20.csv`、`hotspots_eb_top20.csv`：件數與超額事故前 20 名
  - `table1_descriptive.csv`：描述統計
  - `model_results.json`：關鍵數值
- `data/processed/`：
  - `accidents_moto.csv`：逐事故清理後資料
  - `accidents_classified.parquet`：加上分類後的逐事故資料
  - `panel_*.parquet`：分析用的格資料

## 資料來源

- 內政部警政署「112／113／114 年傷亡道路交通事故資料」（政府資料開放平臺 167905、172969、177136）
- 交通部中央氣象署 CODiS 氣候觀測資料查詢服務（逐時觀測）
- 行政院人事行政總處「中華民國政府行政機關辦公日曆表」（資料集 14718；2023–2025 建模，2026 年僅用於預測）
- 內政部國土測繪中心「鄉鎮市區界線（TWD97 經緯度）」（資料集 7441）
- 中央氣象署颱風資料庫「颱風警報列表」
- OpenStreetMap 路網（Geofabrik 台灣圖資），© OpenStreetMap contributors，ODbL；地圖底圖同
