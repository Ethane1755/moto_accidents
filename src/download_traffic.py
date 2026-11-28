"""Freeway traffic counts (高公局 TDCS M03A) for the Hsinchu freeway sections.

Motorcycles are not allowed on freeways, so these counts are only a *general
traffic-demand index*: they tell us how much road travel changes by hour of day
and in rain, not how many motorcycles are on the road.

Each daily archive (~2 MB) holds 5-minute counts per gantry, direction and
vehicle type. We keep hourly totals of small vehicles (types 31 小客車 and
32 小貨車) for gantries inside Hsinchu County/City and cache one small CSV per day.
"""
from __future__ import annotations

import io
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

from config import RAW, STUDY_END, STUDY_START

URL = "https://tisvcloud.freeway.gov.tw/history/TDCS/M03A/M03A_{d}.tar.gz"
OUT = RAW / "freeway"
# 國道1號 湖口–新竹 (km 88–98) and 國道3號 關西–茄苳 (km 74–105)
GANTRIES = {"01F0880", "01F0928", "01F0950", "01F0956", "01F0979", "01F0980",
            "03F0746", "03F0783", "03F0846", "03F0961", "03F0996", "03F1022", "03F1051"}
VEHICLE_TYPES = {31, 32}


def fetch_day(day: pd.Timestamp) -> str:
    d = day.strftime("%Y%m%d")
    dest = OUT / f"{d}.csv"
    if dest.exists():
        return "cached"
    for attempt in range(4):
        try:
            r = requests.get(URL.format(d=d), timeout=120)
            r.raise_for_status()
            break
        except requests.RequestException:
            if attempt == 3:
                return "failed"
            time.sleep(5 * (attempt + 1))
    frames = []
    with tarfile.open(fileobj=io.BytesIO(r.content), mode="r:gz") as tar:
        for m in tar.getmembers():
            if m.isfile() and m.name.endswith(".csv"):
                frames.append(pd.read_csv(tar.extractfile(m), header=None,
                                          names=["t", "gantry", "dir", "vtype", "volume"]))
    df = pd.concat(frames)
    df = df[df["gantry"].str[:7].isin(GANTRIES) & df["vtype"].isin(VEHICLE_TYPES)]
    df["hour_start"] = pd.to_datetime(df["t"]).dt.floor("h")
    out = (df.groupby(["hour_start", "gantry"])["volume"].sum().reset_index())
    out.to_csv(dest, index=False)
    return "ok"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    days = pd.date_range(STUDY_START, STUDY_END, freq="D")
    with ThreadPoolExecutor(max_workers=4) as ex:
        status = list(ex.map(fetch_day, days))
    s = pd.Series(status).value_counts()
    print(f"freeway traffic: {dict(s)}")
    failed = [d.date() for d, st in zip(days, status) if st == "failed"]
    if failed:
        print("failed days:", failed[:20])


if __name__ == "__main__":
    main()
