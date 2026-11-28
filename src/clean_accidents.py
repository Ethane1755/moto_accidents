"""Step 1 – 篩選: build one row per motorcycle-involved A1/A2 accident in Hsinchu.

Raw NPA files have one row per *party* (當事者) and no accident id. Rows of one
accident are contiguous and party order (當事者順位) restarts at 1, so a new
accident starts wherever 當事者順位 == 1.
"""
from __future__ import annotations

import re
import zipfile

import numpy as np
import pandas as pd

from config import BBOX, INTERIM, PROCESSED, RAW, ROC_YEARS

TOWNSHIPS = {
    "新竹市": ["東區", "北區", "香山區"],
    "新竹縣": ["竹北市", "竹東鎮", "新埔鎮", "關西鎮", "湖口鄉", "新豐鄉", "芎林鄉",
              "橫山鄉", "北埔鄉", "寶山鄉", "峨眉鄉", "尖石鄉", "五峰鄉"],
}
_TOWN_RE = re.compile(
    r"^(新竹市|新竹縣)(" + "|".join(sum(TOWNSHIPS.values(), [])) + ")")

KEEP = [
    "事故類別名稱", "發生日期", "發生時間", "處理單位名稱警局層", "發生地點",
    "天候名稱", "光線名稱", "道路類別-第1當事者-名稱", "速限-第1當事者",
    "道路型態大類別名稱", "道路型態子類別名稱", "事故位置大類別名稱",
    "事故類型及型態大類別名稱", "死亡受傷人數", "當事者順位",
    "當事者區分-類別-大類別名稱-車種", "當事者區分-類別-子類別名稱-車種",
    "經度", "緯度", "路面狀況-路面狀態名稱", "肇因研判子類別名稱-個別",
]
NO_FAULT = "尚未發現肇事因素"


def read_party_rows() -> pd.DataFrame:
    cache = INTERIM / "hsinchu_parties.parquet"
    if cache.exists():
        cached = pd.read_parquet(cache)
        if set(KEEP) <= set(cached.columns):
            return cached
    frames = []
    for roc in ROC_YEARS:
        z = zipfile.ZipFile(RAW / "accidents" / f"{roc}.zip", metadata_encoding="cp950")
        for info in sorted(z.infolist(), key=lambda i: i.filename):
            if "交通事故資料" not in info.filename:
                continue
            with z.open(info) as f:
                df = pd.read_csv(f, dtype=str, encoding="utf-8-sig", usecols=KEEP)
            # party-level row order matters for accident ids → keep file order
            df["src_file"] = info.filename
            df["src_row"] = np.arange(len(df))
            df = df[df["發生地點"].str.startswith(("新竹縣", "新竹市"), na=False)]
            frames.append(df)
            print(f"  {info.filename}: {len(df):,} Hsinchu party rows")
    out = pd.concat(frames, ignore_index=True)
    out.to_parquet(cache)
    return out


def _parse_casualties(s: str) -> tuple[int, int]:
    m = re.match(r"死亡(\d+);受傷(\d+)", s or "")
    return (int(m.group(1)), int(m.group(2))) if m else (0, 0)


def number_parties(parties: pd.DataFrame) -> pd.DataFrame:
    n0 = len(parties)
    parties = parties.drop_duplicates(subset=[c for c in parties.columns if c != "src_row"])
    print(f"duplicate party rows removed: {n0 - len(parties)}")
    parties = parties.sort_values(["src_file", "src_row"]).copy()
    parties["acc_id"] = (parties["當事者順位"] == "1").cumsum()
    return parties


def build_two_vehicle(parties: pd.DataFrame) -> pd.DataFrame:
    """Two-vehicle crashes (any vehicle types) in which exactly one party has a
    recorded cause and the other has none (尚未發現肇事因素). Used for the
    quasi-induced exposure analysis: the no-fault party is treated as a
    random draw from the vehicles on the road at that time and place."""
    vtype = parties["當事者區分-類別-大類別名稱-車種"]
    n_all = parties.groupby("acc_id").size()
    veh = parties[vtype.notna() & ~vtype.isin(["人"])]
    n_veh = veh.groupby("acc_id").size()
    keep = n_all[(n_all == 2) & (n_veh.reindex(n_all.index) == 2)].index
    two = veh[veh["acc_id"].isin(keep)].copy()
    two["no_fault"] = two["肇因研判子類別名稱-個別"].eq(NO_FAULT)
    one = two.groupby("acc_id")["no_fault"].transform("sum") == 1
    two = two[one]
    two["datetime"] = pd.to_datetime(two["發生日期"] + two["發生時間"], format="%Y%m%d%H%M%S")
    two["lat"] = pd.to_numeric(two["緯度"], errors="coerce")
    two["lon"] = pd.to_numeric(two["經度"], errors="coerce")
    two["county"] = two["發生地點"].str[:3]
    two["is_moto"] = two["當事者區分-類別-大類別名稱-車種"].eq("機車")
    two["vehicle"] = two["當事者區分-類別-大類別名稱-車種"]
    two = two[two["lat"].between(BBOX["lat_min"], BBOX["lat_max"])
              & two["lon"].between(BBOX["lon_min"], BBOX["lon_max"])]
    return two[["acc_id", "datetime", "county", "lat", "lon", "vehicle", "is_moto",
                "no_fault"]].reset_index(drop=True)


def build_accidents(parties: pd.DataFrame) -> pd.DataFrame:

    vtype = parties["當事者區分-類別-大類別名稱-車種"]
    parties["is_moto"] = vtype.eq("機車")
    g = parties.groupby("acc_id", sort=True)
    acc = g.first()
    acc["n_parties"] = g.size()
    acc["n_moto"] = g["is_moto"].sum()
    acc = acc[acc["n_moto"] > 0].copy()

    # --- tidy fields
    acc["datetime"] = pd.to_datetime(acc["發生日期"] + acc["發生時間"], format="%Y%m%d%H%M%S")
    acc["severity"] = acc["事故類別名稱"]
    dead_inj = acc["死亡受傷人數"].map(_parse_casualties)
    acc["deaths"] = dead_inj.str[0]
    acc["injuries"] = dead_inj.str[1]
    town = acc["發生地點"].str.extract(_TOWN_RE)
    acc["county"], acc["township"] = town[0], town[1]
    acc["county"] = acc["county"].fillna(acc["發生地點"].str[:3])

    acc["lat"] = pd.to_numeric(acc["緯度"], errors="coerce")
    acc["lon"] = pd.to_numeric(acc["經度"], errors="coerce")
    bad = ~(acc["lat"].between(BBOX["lat_min"], BBOX["lat_max"])
            & acc["lon"].between(BBOX["lon_min"], BBOX["lon_max"]))
    acc["coord_imputed"] = bad
    # impute impossible coordinates with the township median
    med = acc.loc[~bad].groupby("township")[["lat", "lon"]].median()
    for col in ("lat", "lon"):
        acc.loc[bad, col] = acc.loc[bad, "township"].map(med[col])
    print(f"coordinates outside Hsinchu (imputed with township median): {bad.sum()}")

    acc = acc.rename(columns={
        "處理單位名稱警局層": "police_unit", "發生地點": "location",
        "天候名稱": "police_weather", "光線名稱": "police_light",
        "道路類別-第1當事者-名稱": "road_class_raw", "速限-第1當事者": "speed_limit",
        "道路型態大類別名稱": "road_form_major", "道路型態子類別名稱": "road_form_minor",
        "事故位置大類別名稱": "position_major", "事故類型及型態大類別名稱": "crash_type",
        "路面狀況-路面狀態名稱": "road_surface",
    })
    cols = ["datetime", "severity", "deaths", "injuries", "county", "township",
            "location", "lat", "lon", "coord_imputed", "police_unit", "police_weather",
            "police_light", "road_class_raw", "speed_limit", "road_form_major",
            "road_form_minor", "position_major", "crash_type", "road_surface",
            "n_parties", "n_moto"]
    acc = acc[cols].sort_values("datetime").reset_index(drop=True)
    acc.index.name = "acc_id"
    return acc


if __name__ == "__main__":
    parties = number_parties(read_party_rows())
    acc = build_accidents(parties)
    two = build_two_vehicle(parties)
    two.to_parquet(PROCESSED / "two_vehicle_parties.parquet")
    print(f"two-vehicle crashes with one no-fault party: {two['acc_id'].nunique():,}")
    acc.to_parquet(PROCESSED / "accidents_moto.parquet")
    acc.to_csv(PROCESSED / "accidents_moto.csv", encoding="utf-8-sig")
    print(f"motorcycle-involved accidents: {len(acc):,}")
    print(acc.groupby([acc.datetime.dt.year, "county", "severity"]).size().unstack())
