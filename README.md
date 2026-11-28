# 新竹縣市機車事故之時段、天候與道路型態分析

統計思維與分析｜第 10 組。研究計畫見 `統計學簡報＿第10組.pdf`，完整結果見 **[報告.md](報告.md)**。

本專案以 2023–2025 年（民國 112–114 年）新竹縣市 A1＋A2 類機車事故，搭配中央氣象署逐時測站資料，用含暴露時數 offset 的卜瓦松／負二項迴歸，估計時段、天候、光線與道路型態對事故率的影響（IRR），並畫出高風險路段地圖。

## 執行

需要 Python 3.11 以上。

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python run_all.py                 # 全部流程（下載有快取）
.venv/bin/python run_all.py --from models   # 從某一步重跑
```

第一次執行會下載約 210 MB 的原始資料到 `data/raw/`，其中氣象署測站資料約需 15 分鐘。之後的步驟約 2 分鐘可跑完。

## 流程

| 步驟 | 程式 | 內容 |
|---|---|---|
| download | `src/download_data.py` | 事故 ZIP（警政署）、20 個測站逐時資料（CODiS）、辦公日曆、鄉鎮界線 |
| clean | `src/clean_accidents.py` | 逐當事人資料 → 逐事故；保留機車事故；修正座標 |
| weather | `src/build_weather.py` | 測站 × 小時降雨矩陣；微量／缺值處理；以鄰站補值 |
| panel | `src/build_panel.py` | 時段、天候、光線（太陽高度角）、日別分類；配對最近測站；聚合並計算暴露時數 |
| describe | `src/describe.py` | 描述統計、時刻 × 降雨強度事故率、警方與測站天候一致性 |
| models | `src/fit_models.py` | 卜瓦松 → 負二項 → 零膨脹；概似比檢定；交互作用；敏感度分析 |
| hotspots | `src/hotspots.py` | 250 m 網格 Getis-Ord Gi\* 熱點、路名擷取、互動地圖 |
| figures | `src/make_figures.py` | 圖 1–6 |

所有可調整的定義集中在 `src/config.py`，包括研究期間、測站清單、降雨門檻 0.5 mm、時段切點與道路分類。

## 產出

- `outputs/figures/`：圖 1 森林圖、圖 2 時刻 × 天候熱圖、圖 3 雨天效果分層、圖 4 模型比較、圖 5 月趨勢、圖 6 熱點地圖
- `outputs/maps/hotspot_map.html`：互動熱點地圖（Leaflet，需連網載入底圖）
- `outputs/tables/`：
  - `irr_effects.csv`：報告用的 IRR
  - `irr_coefficients_M1.csv`：所有係數
  - `model_comparison.csv`、`lr_tests.csv`：模型比較與概似比檢定
  - `rain_irr_by_stratum.csv`：交互作用下各分層的雨天 IRR
  - `sensitivity_weather.csv`：敏感度分析
  - `hotspots_top20.csv`：前 20 名熱點
  - `table1_descriptive.csv`：描述統計
  - `model_results.json`：關鍵數值
- `data/processed/`：
  - `accidents_moto.csv`：逐事故清理後資料
  - `accidents_classified.parquet`：加上分類後的逐事故資料
  - `panel_*.parquet`：分析用的格資料

## 資料來源

- 內政部警政署「112／113／114 年傷亡道路交通事故資料」（政府資料開放平臺 167905、172969、177136）
- 交通部中央氣象署 CODiS 氣候觀測資料查詢服務（逐時觀測）
- 行政院人事行政總處「中華民國政府行政機關辦公日曆表」（資料集 14718）
- 內政部國土測繪中心「鄉鎮市區界線（TWD97 經緯度）」（資料集 7441）
- 地圖底圖 © OpenStreetMap contributors
