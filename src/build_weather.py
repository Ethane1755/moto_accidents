"""Step 2 – hourly precipitation matrix (hour × station), gap-filled.

CODiS conventions handled here
* DataTime marks the END of the hour; the midnight hour is stamped T23:59.
  hour_start = ceil(DataTime, 1h) − 1h.
* Precipitation −9.8 = trace (T, < 0.5 mm) → 0.0; any other negative code
  (instrument fault / accumulated later / unknown) → missing.

Missing station-hours are filled from the nearest station with a valid value
in that same hour, so every station has a complete series.
"""
from __future__ import annotations

import glob
import json

import numpy as np
import pandas as pd

from config import PROCESSED, RAW, STATIONS, STUDY_END, STUDY_START


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def station_table() -> pd.DataFrame:
    js = json.load(open(RAW / "weather" / "station_list.json"))
    rows = []
    for grp in js["data"]:
        for s in grp["item"]:
            if s["stationID"] in STATIONS:
                rows.append({"station_id": s["stationID"], "name": s["stationName"],
                             "lat": s["latitude"], "lon": s["longitude"],
                             "altitude_m": s["altitude"], "end_date": s["stationEndDate"]})
    return pd.DataFrame(rows).drop_duplicates("station_id").set_index("station_id")


def load_raw() -> pd.DataFrame:
    recs = []
    for sid in STATIONS:
        for f in sorted(glob.glob(str(RAW / "weather" / "hourly" / sid / "*.json"))):
            recs += json.load(open(f))
    df = pd.DataFrame(recs)
    t = pd.to_datetime(df["obs_time"])
    df["hour_start"] = t.dt.ceil("h") - pd.Timedelta(hours=1)
    p = pd.to_numeric(df["precip_mm"], errors="coerce")
    df["trace"] = p.eq(-9.8)
    p = p.mask(df["trace"], 0.0)      # trace → 0 mm
    p = p.mask(p < 0)                 # other negative codes → missing
    df["precip_mm"] = p
    return df.drop_duplicates(["station_id", "hour_start"])


def build() -> tuple[pd.DataFrame, pd.DataFrame]:
    stations = station_table()
    raw = load_raw()
    hours = pd.date_range(STUDY_START, STUDY_END, freq="h")
    wide = (raw.pivot(index="hour_start", columns="station_id", values="precip_mm")
               .reindex(index=hours, columns=list(STATIONS)))
    stations["pct_missing_raw"] = wide.isna().mean().round(4) * 100

    # nearest-neighbour gap filling (neighbours ordered by distance)
    ids = list(wide.columns)
    lat = stations.loc[ids, "lat"].to_numpy()
    lon = stations.loc[ids, "lon"].to_numpy()
    dist = haversine_km(lat[:, None], lon[:, None], lat[None, :], lon[None, :])
    filled = wide.copy()
    vals = wide.to_numpy()
    for j, sid in enumerate(ids):
        col = filled[sid].to_numpy().copy()
        for k in np.argsort(dist[j])[1:]:
            miss = np.isnan(col)
            if not miss.any():
                break
            col[miss] = vals[miss, k]
        filled[sid] = col
    stations["pct_missing_filled"] = filled.isna().mean().round(4) * 100
    filled.index.name = "hour_start"
    return filled, stations


if __name__ == "__main__":
    filled, stations = build()
    filled.to_parquet(PROCESSED / "precip_hourly.parquet")
    stations.to_csv(PROCESSED / "stations.csv", encoding="utf-8-sig")
    print(stations.to_string())
    print("share of station-hours with rain ≥0.5 mm:", round((filled >= 0.5).mean().mean(), 4))
