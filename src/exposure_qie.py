"""How does rain change the number of motorcycles on the road?
Quasi-induced exposure from the accident data itself.

In a two-vehicle crash where one party has a recorded cause and the other
has none (尚未發現肇事因素), the no-fault party is treated as a random draw
from the vehicles on the road at that time and place (the standard
quasi-induced exposure assumption). So the share of motorcycles among
no-fault parties tracks the motorcycles' share of traffic.

1. Share of motorcycles among no-fault parties, rain vs no rain, separately
   for daylight and darkness (晨昏＋夜間), from a logistic regression with
   time period, day type, month, year and county controls. The odds ratio is
   converted to a share ratio at the no-rain share.
2. In crashes between a motorcycle and another vehicle: is the motorcycle
   the party at fault more or less often in rain?

Rain and light are classified exactly as in the main analysis (nearest
station, ≥ 0.5 mm; solar elevation). Standard errors are clustered by
year-month. Caveats: this gives the motorcycles' share of traffic, not the
total amount of traffic, and it rests on the no-fault party being a random
draw from traffic.
"""
from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

from build_panel import assign_stations, light_state, load_calendar, solar_elevation
from config import OUT_TABLES, PERIOD_ORDER, PERIODS, PROCESSED, RAIN_THRESHOLD_MM

warnings.filterwarnings("ignore")
LIGHT2 = ["日間", "天黑"]
CONTROLS = "C(period) + daytype + C(month) + C(year) + county"


def classify(two: pd.DataFrame) -> pd.DataFrame:
    acc = two.drop_duplicates("acc_id").set_index("acc_id")[["datetime", "county", "lat", "lon"]]
    stations = pd.read_csv(PROCESSED / "stations.csv", index_col=0)
    precip = pd.read_parquet(PROCESSED / "precip_hourly.parquet")
    acc["station_id"], _ = assign_stations(acc, stations)
    hs = acc["datetime"].dt.floor("h")
    key = pd.MultiIndex.from_arrays([hs, acc["station_id"]])
    acc["mm"] = precip.stack().reindex(key).to_numpy()
    acc["rain"] = (acc["mm"] >= RAIN_THRESHOLD_MM).astype(int)
    acc["light2"] = np.where(light_state(solar_elevation(acc["datetime"])) == "日間", "日間", "天黑")
    acc["period"] = acc["datetime"].dt.hour.map(PERIODS)            # plain labels: empty levels drop out
    acc["month"] = acc["datetime"].dt.month
    acc["year"] = acc["datetime"].dt.year
    acc["daytype"] = acc["datetime"].dt.normalize().map(load_calendar())
    acc["ym"] = acc["datetime"].dt.strftime("%Y-%m")
    acc = acc.dropna(subset=["mm", "daytype"])
    return two.join(acc.drop(columns=["datetime", "county", "lat", "lon"]), on="acc_id", how="inner")


def rain_or(d: pd.DataFrame, outcome: str, light: str | None):
    """Odds ratio of `outcome` for rain vs no rain, within one light state."""
    sub = d if light is None else d[d["light2"] == light]
    m = smf.logit(f"{outcome} ~ rain + {CONTROLS}", sub).fit(
        disp=False, maxiter=200, cov_type="cluster",
        cov_kwds={"groups": pd.factorize(sub["ym"])[0]})
    b, se = m.params["rain"], m.bse["rain"]
    return b, se, sub


def main() -> None:
    two = classify(pd.read_parquet(PROCESSED / "two_vehicle_parties.parquet"))
    nf = two[two["no_fault"]].assign(moto=lambda x: x["is_moto"].astype(int))
    share_rows = []
    for light in LIGHT2 + [None]:
        b, se, sub = rain_or(nf, "moto", light)
        p0 = sub.loc[sub["rain"] == 0, "moto"].mean()
        odds0 = p0 / (1 - p0)
        conv = lambda orr: orr * odds0 / (1 + orr * odds0) / p0                   # noqa: E731
        share_rows.append({
            "light": light or "全部", "n_no_rain": int((sub["rain"] == 0).sum()),
            "n_rain": int((sub["rain"] == 1).sum()),
            "moto_share_no_rain": p0, "moto_share_rain_raw": sub.loc[sub["rain"] == 1, "moto"].mean(),
            "OR": np.exp(b), "OR_low": np.exp(b - 1.96 * se), "OR_high": np.exp(b + 1.96 * se),
            "share_ratio": conv(np.exp(b)), "share_ratio_low": conv(np.exp(b - 1.96 * se)),
            "share_ratio_high": conv(np.exp(b + 1.96 * se)),
            "p_value": 2 * stats.norm.sf(abs(b / se))})
    share = pd.DataFrame(share_rows)
    share.to_csv(OUT_TABLES / "qie_moto_share.csv", index=False, encoding="utf-8-sig")
    print(share.round(3).to_string(index=False))

    # crashes between one motorcycle and one other vehicle: is the motorcycle at fault?
    mixed = two[two.groupby("acc_id")["is_moto"].transform("sum") == 1]
    mf = mixed[mixed["is_moto"]].assign(at_fault=lambda x: (~x["no_fault"]).astype(int))
    fault_rows = []
    for light in LIGHT2:
        b, se, sub = rain_or(mf, "at_fault", light)
        fault_rows.append({
            "light": light, "n_no_rain": int((sub["rain"] == 0).sum()),
            "n_rain": int((sub["rain"] == 1).sum()),
            "moto_at_fault_no_rain": sub.loc[sub["rain"] == 0, "at_fault"].mean(),
            "moto_at_fault_rain": sub.loc[sub["rain"] == 1, "at_fault"].mean(),
            "OR": np.exp(b), "CI_low": np.exp(b - 1.96 * se), "CI_high": np.exp(b + 1.96 * se),
            "p_value": 2 * stats.norm.sf(abs(b / se))})
    fault = pd.DataFrame(fault_rows)
    fault.to_csv(OUT_TABLES / "qie_moto_fault.csv", index=False, encoding="utf-8-sig")
    print(fault.round(3).to_string(index=False))
    (OUT_TABLES / "qie_meta.json").write_text(json.dumps({
        "n_crashes": int(two["acc_id"].nunique()),
        "n_mixed": int(mf["acc_id"].nunique())}, ensure_ascii=False))


if __name__ == "__main__":
    main()
