"""Shared paths, study definitions, and category mappings.

All analysis choices that a reader might want to change (study window, rain
threshold, time-period cut points, category groupings) live here so the other
scripts stay mechanical.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
INTERIM = ROOT / "data" / "interim"
PROCESSED = ROOT / "data" / "processed"
OUT_TABLES = ROOT / "outputs" / "tables"
OUT_FIGS = ROOT / "outputs" / "figures"
OUT_MAPS = ROOT / "outputs" / "maps"

for p in (RAW, INTERIM, PROCESSED, OUT_TABLES, OUT_FIGS, OUT_MAPS):
    p.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- study scope
ROC_YEARS = (112, 113, 114)                 # 2023–2025
STUDY_START = "2023-01-01 00:00"
STUDY_END = "2025-12-31 23:00"              # last hour-start included
COUNTIES = ("新竹縣", "新竹市")
TZ = "Asia/Taipei"

# 政府資料開放平臺 dataset ids → "傷亡道路交通事故資料" (A1+A2 逐案)
ACCIDENT_DATASETS = {112: 167905, 113: 172969, 114: 177136}

# Bounding box used to flag obviously wrong coordinates
BBOX = dict(lat_min=24.40, lat_max=25.00, lon_min=120.85, lon_max=121.45)

# ---------------------------------------------------------------- weather
# CWA (中央氣象署) CODiS stations in 新竹縣/新竹市 that report hourly and were
# operating during 2023–2025 (from codis.cwa.gov.tw/api/station_list).
# id: (stn_type for the API, name)
STATIONS = {
    "467571": ("cwb", "新竹"),
    "C0D660": ("auto_C0", "新竹市東區"),
    "C0D670": ("auto_C0", "海天一線"),
    "C0D680": ("auto_C0", "香山濕地"),
    "C0D690": ("auto_C0", "外湖"),
    "C0D590": ("auto_C0", "新豐"),
    "C0D650": ("auto_C0", "湖口"),
    "C1D380": ("auto_C1", "新埔"),
    "C0D700": ("auto_C0", "關西"),
    "C0D390": ("auto_C0", "關西(舊)"),
    "C0D560": ("auto_C0", "竹東"),
    "C0D580": ("auto_C0", "寶山"),
    "C0D540": ("auto_C0", "橫山"),
    "C0D430": ("auto_C0", "峨眉"),
    "C0D480": ("auto_C0", "打鐵坑"),
    "C1D630": ("auto_C1", "飛鳳山"),
    "C0D360": ("auto_C0", "梅花"),
    "C1D640": ("auto_C1", "外坪(五指山)"),
    "C1D400": ("auto_C1", "鳥嘴山"),
    "C1D410": ("auto_C1", "白蘭"),
}

# An hour is "rain" when the station's hourly accumulation >= this value.
# 0.5 mm is the tipping-bucket resolution of the automatic (C0/C1) stations,
# so this keeps every station on the same footing.
RAIN_THRESHOLD_MM = 0.5
# Intensity bands for the dose–response sensitivity model (mm/h)
RAIN_BANDS = [(-1e9, 0.5, "無雨"), (0.5, 3.0, "小雨"), (3.0, 1e9, "中大雨")]
# Wet-road sensitivity: "雨後" = no rain this hour but rain in the previous N hours
WET_LAG_H = 2
WET_ORDER = ["無雨", "雨後", "雨"]

# ---------------------------------------------------------------- time periods
# hour-of-day (0–23) → period label; reference = 日間離峰
PERIODS = {
    **{h: "深夜(00-04)" for h in range(0, 5)},
    **{h: "清晨(05-06)" for h in range(5, 7)},
    **{h: "晨峰(07-08)" for h in range(7, 9)},
    **{h: "日間離峰(09-16)" for h in range(9, 17)},
    **{h: "晚峰(17-19)" for h in range(17, 20)},
    **{h: "夜間(20-23)" for h in range(20, 24)},
}
PERIOD_ORDER = ["日間離峰(09-16)", "深夜(00-04)", "清晨(05-06)", "晨峰(07-08)",
                "晚峰(17-19)", "夜間(20-23)"]

# Light condition from solar elevation (degrees) at the event time
LIGHT_ORDER = ["日間", "晨昏", "夜間"]          # ≥−0.833°, −6°..−0.833°, <−6°
SITE_LAT, SITE_LON = 24.80, 121.00              # Hsinchu centroid for sun position

# ---------------------------------------------------------------- road
def road_form(major: str, minor: str) -> str:
    """道路型態 → 直路 / 交岔路口 / 彎道 / 其他."""
    if major == "交岔路":
        return "交岔路口"
    if minor == "直路":
        return "直路"
    if minor == "彎曲路及附近":
        return "彎道"
    return "其他"


ROAD_FORM_ORDER = ["直路", "交岔路口", "彎道", "其他"]

ROAD_CLASS_MAP = {
    "市區道路": "市區道路",
    "省道": "省道/快速道路",
    "快速(公)道": "省道/快速道路",
    "縣道": "縣鄉道",
    "鄉道": "縣鄉道",
    "村里道路": "村里道路",
}
ROAD_CLASS_ORDER = ["市區道路", "省道/快速道路", "縣鄉道", "村里道路", "其他"]

WEATHER_ORDER = ["無雨", "雨"]
DAYTYPE_ORDER = ["工作日", "休假日"]
COUNTY_ORDER = ["新竹市", "新竹縣"]
