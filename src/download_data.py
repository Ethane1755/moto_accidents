"""Step 0 – download raw data.

1. 傷亡道路交通事故資料 (A1+A2, 112–114) from 政府資料開放平臺 (NPA ZIPs)
2. Hourly observations for the Hsinchu stations from CWA CODiS
3. 行政機關辦公日曆表 (official work/holiday calendar) from 政府資料開放平臺
4. 鄉鎮市區界線 (township boundaries)
5. 颱風警報期間 from the CWA typhoon database
6. Freeway traffic counts (download_traffic.py) and OSM roads (download_roads.py)

Everything is cached under data/raw/, so re-running only fetches what is missing.
"""
from __future__ import annotations

import json
import time
from datetime import date, timedelta

import requests

from config import ACCIDENT_DATASETS, RAW, STATIONS

SESSION = requests.Session()
SESSION.headers["User-Agent"] = "moto-accidents-research/1.0"


def _dataset_meta(dataset_id: int) -> dict:
    r = SESSION.get(f"https://data.gov.tw/api/v2/rest/dataset/{dataset_id}", timeout=60)
    r.raise_for_status()
    return r.json()["result"]


# ------------------------------------------------------------------ accidents
def download_accidents() -> None:
    out = RAW / "accidents"
    out.mkdir(parents=True, exist_ok=True)
    for roc_year, ds in ACCIDENT_DATASETS.items():
        dest = out / f"{roc_year}.zip"
        if dest.exists() and dest.stat().st_size > 1_000_000:
            print(f"[accidents] {dest.name} cached")
            continue
        meta = _dataset_meta(ds)
        url = meta["distribution"][0]["resourceDownloadUrl"]
        print(f"[accidents] downloading {roc_year} ← {url}")
        with SESSION.get(url, stream=True, timeout=1200) as r:
            r.raise_for_status()
            with open(dest, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)


# ------------------------------------------------------------------ weather
CODIS = "https://codis.cwa.gov.tw/api"
CHUNK_DAYS = 15        # the API rejects ranges of ~a month; 15 days is safe


def download_station_list() -> None:
    dest = RAW / "weather" / "station_list.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return
    r = SESSION.post(f"{CODIS}/station_list", timeout=60)
    r.raise_for_status()
    dest.write_bytes(r.content)


def _fetch_chunk(stn_id: str, stn_type: str, start: date, end: date) -> list[dict]:
    """Hourly records whose DataTime is in (start 00:00, end+1 00:00]."""
    s = f"{start.isoformat()}T01:00:00"
    e = f"{(end + timedelta(days=1)).isoformat()}T00:00:00"
    payload = {
        "date": f"{start.isoformat()}T00:00:00.000+08:00",
        "type": "report_date",
        "stn_ID": stn_id,
        "stn_type": stn_type,
        "more": "",
        "start": s,
        "end": e,
    }
    for attempt in range(5):
        try:
            r = SESSION.post(f"{CODIS}/station", data=payload, timeout=120)
            r.raise_for_status()
            js = r.json()
            if js is None or js.get("code") != 200:
                return []
            recs = []
            for blk in js.get("data", []):
                for d in blk.get("dts", []):
                    p = d.get("Precipitation") or {}
                    pdur = d.get("PrecipitationDuration") or {}
                    t = d.get("AirTemperature") or {}
                    recs.append({
                        "station_id": stn_id,
                        "obs_time": d["DataTime"],
                        "precip_mm": p.get("Accumulation"),
                        "precip_dur_h": pdur.get("Total"),
                        "temp_c": t.get("Instantaneous"),
                    })
            return recs
        except (requests.RequestException, ValueError) as exc:
            wait = 2 ** attempt
            print(f"    retry {stn_id} {start} ({exc}); sleeping {wait}s")
            time.sleep(wait)
    raise RuntimeError(f"failed {stn_id} {start}")


def download_weather(first=date(2023, 1, 1), last=date(2026, 1, 1)) -> None:
    """Fetch hourly obs per station (one JSON cache file per 15-day chunk)."""
    base = RAW / "weather" / "hourly"
    for stn_id, (stn_type, name) in STATIONS.items():
        sdir = base / stn_id
        sdir.mkdir(parents=True, exist_ok=True)
        cur, n_new = first, 0
        while cur <= last:
            end = min(cur + timedelta(days=CHUNK_DAYS - 1), last)
            dest = sdir / f"{cur.isoformat()}.json"
            if not dest.exists():
                recs = _fetch_chunk(stn_id, stn_type, cur, end)
                dest.write_text(json.dumps(recs, ensure_ascii=False))
                n_new += 1
                time.sleep(0.3)          # be polite to the CWA server
            cur = end + timedelta(days=1)
        print(f"[weather] {stn_id} {name}: {n_new} new chunks")


# ------------------------------------------------------------------ calendar
CALENDAR_DATASET = 14718      # 中華民國政府行政機關辦公日曆表


def download_calendar() -> None:
    out = RAW / "calendar"
    out.mkdir(parents=True, exist_ok=True)
    meta = _dataset_meta(CALENDAR_DATASET)
    picks: dict[str, dict] = {}
    for res in meta["distribution"]:
        desc = res["resourceDescription"]
        roc = desc[:3]
        if roc in ("112", "113", "114") and "Google" not in desc:
            # prefer a revised ("更新") release when the year has one
            if roc not in picks or "更新" in desc:
                picks[roc] = res
    for roc, res in picks.items():
        dest = out / f"{roc}.csv"
        if dest.exists():
            continue
        print(f"[calendar] {res['resourceDescription']} ← {res['resourceDownloadUrl']}")
        r = SESSION.get(res["resourceDownloadUrl"], timeout=120)
        r.raise_for_status()
        dest.write_bytes(r.content)


# ------------------------------------------------------------------ boundaries
BOUNDARY_DATASET = 7441       # 鄉鎮市區界線(TWD97經緯度) – 內政部國土測繪中心


def download_boundaries() -> None:
    import zipfile
    out = RAW / "boundaries"
    out.mkdir(parents=True, exist_ok=True)
    dest = out / "towns.zip"
    if not dest.exists():
        url = _dataset_meta(BOUNDARY_DATASET)["distribution"][0]["resourceDownloadUrl"]
        print(f"[boundaries] ← {url}")
        r = SESSION.get(url, timeout=600)
        r.raise_for_status()
        dest.write_bytes(r.content)
    with zipfile.ZipFile(dest) as z:
        for n in z.namelist():
            if n.startswith("TOWN_MOI_"):
                z.extract(n, out / "towns")


# ------------------------------------------------------------------ typhoons
TYPHOON_URL = "https://rdc28.cwa.gov.tw/TDB/public/warning_typhoon_list/get_warning_typhoon"


def download_typhoons() -> None:
    """Typhoon warning periods (sea-warning start to all-clear, local time)."""
    dest = RAW / "typhoons.json"
    if dest.exists():
        return
    rows = []
    for year in (2023, 2024, 2025):
        r = SESSION.post(TYPHOON_URL, data={"year": year}, timeout=60, headers={
            "X-Requested-With": "XMLHttpRequest",
            "Referer": "https://rdc28.cwa.gov.tw/TDB/public/warning_typhoon_list/"})
        r.raise_for_status()
        rows += json.loads(r.content.decode("utf-8-sig"))
    keep = ["id", "cht_name", "eng_name", "sea_start_datetime", "sea_end_datetime",
            "max_intensity", "warning_count"]
    dest.write_text(json.dumps([{k: t.get(k) for k in keep} for t in rows],
                               ensure_ascii=False, indent=1))
    print(f"[typhoons] {len(rows)} warnings")


if __name__ == "__main__":
    import download_roads
    import download_traffic
    download_accidents()
    download_calendar()
    download_boundaries()
    download_station_list()
    download_weather()
    download_typhoons()
    download_traffic.main()
    download_roads.main()
