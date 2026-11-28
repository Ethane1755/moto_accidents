"""Steps 2–5 – 分類、配對、聚合、暴露量.

Output: a cell-level panel
    county × year-month × period × day-type × light × weather × road form × road class
with the accident count y and exposure hours E for that cell.

Exposure (暴露時數)
-------------------
Weather differs across the county, so county-level weather exposure is a
traffic-weighted average over stations:

    E[c, h, w] = Σ_s π[c, s] · 1{weather_s(h) = w}

where π[c, s] is the share of county c's accidents whose nearest station is s
(a proxy for where people ride). Every accident is classified by its own
nearest station, so numerator and denominator use the same rule. Within an
hour the light-state fractions come from solar elevation sampled every 5
minutes, and E[c, h, l, w] = light_frac[h, l] · E[c, h, w].

Extreme weather
---------------
Typhoon-warning hours (CWA sea-warning start → all-clear) and days whose
county-average rainfall reaches the CWA heavy-rain level (≥ 80 mm/day) are
flagged, and the main panel is rebuilt without them as a sensitivity check.

Road form / road class have no exposure measure (no road length or traffic
counts), so every road cell shares the time exposure – their IRRs are ratios
of accident frequency, not per-kilometre risk.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from build_weather import haversine_km
from config import (COUNTY_ORDER, DAYTYPE_ORDER, LIGHT_ORDER, PERIODS, PROCESSED,
                    RAIN_BANDS, RAIN_THRESHOLD_MM, RAW, ROAD_CLASS_MAP,
                    ROAD_CLASS_ORDER, ROAD_FORM_ORDER, SITE_LAT, SITE_LON,
                    STUDY_END, STUDY_START, WET_LAG_H, WET_ORDER, road_form)


# ------------------------------------------------------------------ helpers
def solar_elevation(ts_local: pd.DatetimeIndex | pd.Series,
                    lat: float = SITE_LAT, lon: float = SITE_LON) -> np.ndarray:
    """Solar elevation angle in degrees (low-precision almanac, ~0.01°)."""
    ts = pd.DatetimeIndex(ts_local) - pd.Timedelta(hours=8)          # → UTC
    n = ts.to_julian_date().to_numpy() - 2451545.0
    L = np.mod(280.460 + 0.9856474 * n, 360)
    g = np.radians(np.mod(357.528 + 0.9856003 * n, 360))
    lam = np.radians(L + 1.915 * np.sin(g) + 0.020 * np.sin(2 * g))
    eps = np.radians(23.439 - 4e-7 * n)
    ra = np.arctan2(np.cos(eps) * np.sin(lam), np.cos(lam))
    dec = np.arcsin(np.sin(eps) * np.sin(lam))
    gmst_deg = np.mod(280.46061837 + 360.98564736629 * n, 360)
    ha = np.radians(gmst_deg + lon) - ra
    phi = np.radians(lat)
    return np.degrees(np.arcsin(np.sin(phi) * np.sin(dec)
                                + np.cos(phi) * np.cos(dec) * np.cos(ha)))


def light_state(elev: np.ndarray) -> np.ndarray:
    """日間 = after official sunrise/before sunset (−0.833° incl. refraction);
    晨昏 = civil twilight (down to −6°); 夜間 = darker than civil twilight."""
    return np.where(elev >= -0.833, "日間", np.where(elev >= -6, "晨昏", "夜間"))


def rain_band(p: np.ndarray) -> np.ndarray:
    out = np.empty(p.shape, dtype=object)
    for lo, hi, lab in RAIN_BANDS:
        out[(p >= lo) & (p < hi)] = lab
    return out


def wet_state(precip: pd.DataFrame) -> pd.DataFrame:
    """無雨 / 雨後 (no rain this hour, but ≥ threshold in either of the previous
    WET_LAG_H hours – road likely still wet) / 雨."""
    prev = precip.shift(1).rolling(WET_LAG_H, min_periods=1).max()
    st = np.where(precip >= RAIN_THRESHOLD_MM, "雨",
                  np.where(prev >= RAIN_THRESHOLD_MM, "雨後", "無雨"))
    return pd.DataFrame(st, index=precip.index, columns=precip.columns)


EXTREME_DAY_MM = 80.0      # 中央氣象署「大雨」: 24 h rainfall ≥ 80 mm
# station rain state, used with the police labels to estimate wet-road exposure
STATE_ORDER = ["6 小時內無雨", "雨停 3–6 小時", "雨停 2 小時內", "有雨"]
STATE_LAG_H = 6


def station_state(precip: pd.DataFrame) -> pd.DataFrame:
    """0 = no rain in the last 6 h, 1 = rain 3–6 h ago, 2 = rain in the last 2 h
    (not now), 3 = rain now (≥ threshold)."""
    prev2 = precip.shift(1).rolling(WET_LAG_H, min_periods=1).max()
    prev6 = precip.shift(1).rolling(STATE_LAG_H, min_periods=1).max()
    code = np.select([precip >= RAIN_THRESHOLD_MM, prev2 >= RAIN_THRESHOLD_MM,
                      prev6 >= RAIN_THRESHOLD_MM], [3, 2, 1], 0)
    return pd.DataFrame(code, index=precip.index, columns=precip.columns)


def typhoon_hours() -> pd.DatetimeIndex:
    hours = []
    for t in json.loads((RAW / "typhoons.json").read_text()):
        start = pd.Timestamp(t["sea_start_datetime"]).floor("h")
        end = pd.Timestamp(t["sea_end_datetime"]).ceil("h")
        hours.append(pd.date_range(start, end, freq="h", inclusive="left"))
    return pd.DatetimeIndex(np.concatenate(hours)).unique()


def load_calendar() -> pd.Series:
    frames = []
    for roc in ("112", "113", "114"):
        path = RAW / "calendar" / f"{roc}.csv"
        try:
            df = pd.read_csv(path, dtype=str, encoding="utf-8-sig")
        except UnicodeDecodeError:                     # some years are Big5
            df = pd.read_csv(path, dtype=str, encoding="cp950")
        frames.append(df)
    cal = pd.concat(frames)
    cal["date"] = pd.to_datetime(cal["西元日期"], format="%Y%m%d")
    return (cal.set_index("date")["是否放假"].astype(int)
               .map({0: "工作日", 2: "休假日"}))


# ------------------------------------------------------------------ build
def assign_stations(acc: pd.DataFrame, stations: pd.DataFrame) -> pd.Series:
    usable = stations[stations["pct_missing_raw"] < 50]
    d = haversine_km(acc["lat"].to_numpy()[:, None], acc["lon"].to_numpy()[:, None],
                     usable["lat"].to_numpy()[None, :], usable["lon"].to_numpy()[None, :])
    return pd.Series(usable.index.to_numpy()[d.argmin(1)], index=acc.index), d.min(1)


def hourly_frame(precip: pd.DataFrame, weights: pd.DataFrame,
                 calendar: pd.Series) -> pd.DataFrame:
    """One row per county × hour with light fractions and weather fractions."""
    hours = pd.date_range(STUDY_START, STUDY_END, freq="h")
    # light fractions from 12 samples per hour
    offs = pd.to_timedelta(np.arange(2.5, 60, 5), unit="min")
    samples = (hours.values[:, None] + offs.values[None, :]).ravel()
    states = light_state(solar_elevation(pd.DatetimeIndex(samples))).reshape(len(hours), -1)
    light = pd.DataFrame({f"L_{l}": (states == l).mean(1) for l in LIGHT_ORDER}, index=hours)

    rain = (precip.loc[hours] >= RAIN_THRESHOLD_MM).astype(float)
    bands = {lab: ((precip.loc[hours] >= lo) & (precip.loc[hours] < hi)).astype(float)
             for lo, hi, lab in RAIN_BANDS}
    wet = wet_state(precip).loc[hours]
    wets = {lab: (wet == lab).astype(float) for lab in WET_ORDER}
    state = station_state(precip).loc[hours]
    frames = []
    for county in COUNTY_ORDER:
        w = weights.loc[county].reindex(precip.columns).fillna(0.0)
        f = light.copy()
        f["county"] = county
        f["P_mm"] = precip.loc[hours].fillna(0.0).to_numpy() @ w.to_numpy()
        f["W_雨"] = rain.to_numpy() @ w.to_numpy()
        f["W_無雨"] = 1.0 - f["W_雨"]
        for lab, m in bands.items():
            f[f"B_{lab}"] = m.to_numpy() @ w.to_numpy()
        for lab, m in wets.items():
            f[f"R_{lab}"] = m.to_numpy() @ w.to_numpy()
        for k in range(len(STATE_ORDER)):
            f[f"S_{k}"] = (state == k).to_numpy().astype(float) @ w.to_numpy()
        frames.append(f)
    hf = pd.concat(frames)
    hf.index.name = "hour_start"
    hf = hf.reset_index()
    hf["hour"] = hf["hour_start"].dt.hour
    hf["period"] = hf["hour"].map(PERIODS)
    hf["year"] = hf["hour_start"].dt.year
    hf["month"] = hf["hour_start"].dt.month
    hf["daytype"] = hf["hour_start"].dt.normalize().map(calendar)
    # extreme-weather flags
    hf["typhoon"] = hf["hour_start"].isin(typhoon_hours())
    day = hf["hour_start"].dt.normalize()
    daily = hf.groupby(["county", day])["P_mm"].transform("sum")
    hf["extreme_day"] = daily >= EXTREME_DAY_MM
    return hf


def classify_accidents(acc: pd.DataFrame, precip: pd.DataFrame,
                       calendar: pd.Series) -> pd.DataFrame:
    acc = acc.copy()
    acc["hour_start"] = acc["datetime"].dt.floor("h")
    acc["hour"] = acc["datetime"].dt.hour
    acc["period"] = acc["hour"].map(PERIODS)
    acc["year"] = acc["datetime"].dt.year
    acc["month"] = acc["datetime"].dt.month
    acc["daytype"] = acc["datetime"].dt.normalize().map(calendar)
    acc["sun_elev"] = solar_elevation(acc["datetime"])
    acc["light"] = light_state(acc["sun_elev"].to_numpy())
    # station precipitation for the accident hour
    p = precip.stack().rename("precip_mm")
    key = pd.MultiIndex.from_arrays([acc["hour_start"], acc["station_id"]])
    acc["precip_mm"] = p.reindex(key).to_numpy()
    acc["weather"] = np.where(acc["precip_mm"] >= RAIN_THRESHOLD_MM, "雨", "無雨")
    acc["rain_band"] = rain_band(acc["precip_mm"].to_numpy())
    acc["wet3"] = wet_state(precip).stack().reindex(key).to_numpy()
    acc["st_state"] = np.array(STATE_ORDER, dtype=object)[
        station_state(precip).stack().reindex(key).to_numpy().astype(int)]
    acc["surface_wet"] = acc["road_surface"].notna() & acc["road_surface"].ne("乾燥")
    acc["police_rain"] = np.where(acc["police_weather"].isin(["雨", "暴雨"]), "雨", "無雨")
    acc["road_form"] = [road_form(a, b) for a, b in
                        zip(acc["road_form_major"], acc["road_form_minor"])]
    acc["road_class"] = acc["road_class_raw"].map(ROAD_CLASS_MAP).fillna("其他")
    return acc


DIMS = ["county", "year", "month", "period", "daytype", "light"]


def exposure_cells(hf: pd.DataFrame, wcols: dict[str, str]) -> pd.DataFrame:
    """Aggregate hour-level fractions into exposure hours per cell."""
    parts = []
    for light in LIGHT_ORDER:
        for wlab, wcol in wcols.items():
            e = hf[f"L_{light}"] * hf[wcol]
            parts.append(hf[DIMS[:-1]].assign(light=light, weather=wlab, exposure=e))
    long = pd.concat(parts)
    cells = long.groupby(DIMS + ["weather"], as_index=False)["exposure"].sum()
    return cells[cells["exposure"] > 1e-9]


def make_panel(acc: pd.DataFrame, hf: pd.DataFrame, weather_col: str,
               wcols: dict[str, str], road: bool = True) -> pd.DataFrame:
    cells = exposure_cells(hf, wcols)
    keys = DIMS + ["weather"]
    a = acc.rename(columns={weather_col: "weather_x"}).drop(columns=["weather"], errors="ignore")
    a = a.rename(columns={"weather_x": "weather"})
    if road:
        grid = pd.MultiIndex.from_product([ROAD_FORM_ORDER, ROAD_CLASS_ORDER],
                                          names=["road_form", "road_class"]).to_frame(index=False)
        cells = cells.merge(grid, how="cross")
        keys = keys + ["road_form", "road_class"]
    counts = a.groupby(keys).size().rename("y").reset_index()
    panel = cells.merge(counts, on=keys, how="left")
    lost = len(a) - panel["y"].sum()
    if lost:
        print(f"  warning: {lost:.0f} accidents fell in zero-exposure cells")
    panel["y"] = panel["y"].fillna(0).astype(int)
    panel["ym"] = panel["year"].astype(str) + "-" + panel["month"].astype(str).str.zfill(2)
    return panel


def make_state_panel(acc: pd.DataFrame, hf: pd.DataFrame) -> pd.DataFrame:
    """Panel by station rain state (no road dims) with the number of accidents
    the police recorded as rain (k_police) and as a wet road surface (k_surface)."""
    wcols = {lab: f"S_{k}" for k, lab in enumerate(STATE_ORDER)}
    panel = make_panel(acc, hf, "st_state", wcols, road=False)
    keys = DIMS + ["weather"]
    a = acc.drop(columns=["weather"]).rename(columns={"st_state": "weather"})
    for col, mask in (("k_police", a["police_rain"].eq("雨")), ("k_surface", a["surface_wet"])):
        k = a[mask].groupby(keys).size().rename(col).reset_index()
        panel = panel.merge(k, on=keys, how="left")
        panel[col] = panel[col].fillna(0).astype(int)
    return panel


def main() -> None:
    acc = pd.read_parquet(PROCESSED / "accidents_moto.parquet")
    stations = pd.read_csv(PROCESSED / "stations.csv", index_col=0)
    precip = pd.read_parquet(PROCESSED / "precip_hourly.parquet")
    calendar = load_calendar()

    acc["station_id"], acc["station_km"] = assign_stations(acc, stations)
    print("nearest-station distance (km):",
          acc["station_km"].describe()[["mean", "50%", "max"]].round(2).to_dict())
    weights = (acc.groupby(["county", "station_id"]).size()
                  .groupby(level=0).transform(lambda s: s / s.sum())
                  .unstack(fill_value=0.0))
    weights.to_csv(PROCESSED / "station_weights.csv", encoding="utf-8-sig")

    acc = classify_accidents(acc, precip, calendar)
    assert acc["daytype"].notna().all() and acc["precip_mm"].notna().all()

    hf = hourly_frame(precip, weights, calendar)
    hf.to_parquet(PROCESSED / "exposure_hourly.parquet")
    flags = hf[["county", "hour_start", "typhoon", "extreme_day"]]
    acc = acc.drop(columns=["typhoon", "extreme_day"], errors="ignore").merge(
        flags, on=["county", "hour_start"], how="left")
    acc.to_parquet(PROCESSED / "accidents_classified.parquet")
    keep_t = ~hf["typhoon"]
    keep_x = ~(hf["typhoon"] | hf["extreme_day"])
    print(f"typhoon hours: {hf.loc[hf.county == COUNTY_ORDER[0], 'typhoon'].sum()}, "
          f"accidents in them: {acc['typhoon'].sum()}; extreme-rain county-days: "
          f"{hf.groupby(['county', hf.hour_start.dt.date])['extreme_day'].first().sum()}, "
          f"accidents in them: {acc['extreme_day'].sum()}")

    main_w = {"無雨": "W_無雨", "雨": "W_雨"}
    band_w = {lab: f"B_{lab}" for _, _, lab in RAIN_BANDS}
    panels = {
        "panel_main": make_panel(acc, hf, "weather", main_w, road=True),
        "panel_rainband": make_panel(acc, hf, "rain_band", band_w, road=False),
        "panel_policeweather": make_panel(acc, hf, "police_rain", main_w, road=False),
        "panel_main_noroad": make_panel(acc, hf, "weather", main_w, road=False),
        "panel_main_notyphoon": make_panel(acc[~acc["typhoon"]], hf[keep_t], "weather",
                                           main_w, road=True),
        "panel_main_noextreme": make_panel(acc[~(acc["typhoon"] | acc["extreme_day"])],
                                           hf[keep_x], "weather", main_w, road=True),
        "panel_state": make_state_panel(acc, hf),
        "panel_wet3": make_panel(acc, hf, "wet3", {lab: f"R_{lab}" for lab in WET_ORDER},
                                 road=False),
    }
    for name, p in panels.items():
        p.to_parquet(PROCESSED / f"{name}.parquet")
        print(f"{name}: {len(p):,} cells, {p['y'].sum():,} accidents, "
              f"{(p['y'] == 0).mean():.1%} zero cells, exposure total {p['exposure'].sum():,.0f} h")


if __name__ == "__main__":
    main()
