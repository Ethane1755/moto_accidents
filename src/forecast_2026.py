"""Forecast 2026 accidents per km by county × OSM road class.

Model   M1 negative binomial with the OSM road dimension (as validate.per_km),
        fitted on all three years 2023–2025.
Exposure for 2026
  * calendar: the official 2026 (民國 115) office calendar → 工作日 / 休假日
  * light:    solar elevation for every 2026 hour (same rule as build_panel)
  * weather:  unknown in advance, so each county × month × hour of day gets
              its 2023–2025 average rain fraction (a "typical year" of rain)
Year level
  C(year) cannot be estimated for 2026. The main forecast assumes 2026 stays
  at the 2025 level; the alternative uses the 2023–2025 average level.
Intervals are NB prediction intervals (μ ± 1.96·√(μ + αμ²) per group); they
do not include uncertainty about the year level, which the 2025 validation
showed is the main source of error.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from build_panel import light_state, solar_elevation
from config import COUNTY_ORDER, LIGHT_ORDER, OUT_TABLES, PERIODS, PROCESSED, RAW
from fit_models import F_M1, fit_nb, fit_poisson, prep
from validate import OSM_CLASSES, osm_class_km, osm_panel, road_grid

YEAR = 2026
LEVEL_YEARS = (2023, 2024, 2025)


def calendar_2026() -> pd.Series:
    cal = pd.read_csv(RAW / "calendar" / "115.csv", dtype=str, encoding="utf-8-sig")
    cal["date"] = pd.to_datetime(cal["西元日期"], format="%Y%m%d")
    return cal.set_index("date")["是否放假"].astype(int).map({0: "工作日", 2: "休假日"})


def exposure_2026() -> pd.DataFrame:
    hours = pd.date_range(f"{YEAR}-01-01 00:00", f"{YEAR}-12-31 23:00", freq="h")
    offs = pd.to_timedelta(np.arange(2.5, 60, 5), unit="min")
    samples = (hours.values[:, None] + offs.values[None, :]).ravel()
    states = light_state(solar_elevation(pd.DatetimeIndex(samples))).reshape(len(hours), -1)
    light = pd.DataFrame({l: (states == l).mean(1) for l in LIGHT_ORDER}, index=hours)

    hf = pd.read_parquet(PROCESSED / "exposure_hourly.parquet")
    clim = (hf.assign(rain=hf["W_雨"].fillna(0.0))
              .groupby(["county", "month", "hour"])["rain"].mean())
    cal = calendar_2026()
    base = pd.DataFrame({"hour_start": hours})
    base["month"], base["hour"] = hours.month, hours.hour
    base["period"] = base["hour"].map(PERIODS)
    base["daytype"] = hours.normalize().map(cal).to_numpy()
    assert base["daytype"].notna().all()
    parts = []
    for county in COUNTY_ORDER:
        b = base.assign(county=county)
        rain = clim.loc[county].reindex(pd.MultiIndex.from_arrays([b["month"], b["hour"]])).to_numpy()
        for l in LIGHT_ORDER:
            for w, frac in (("雨", rain), ("無雨", 1 - rain)):
                parts.append(b.assign(light=l, weather=w, exposure=light[l].to_numpy() * frac))
    long = pd.concat(parts)
    cells = (long.groupby(["county", "month", "period", "daytype", "light", "weather"],
                          as_index=False)["exposure"].sum())
    cells = cells[cells["exposure"] > 1e-9]
    return cells.merge(road_grid(), how="cross")


def main() -> None:
    panel = osm_panel()
    p = fit_poisson(F_M1, panel)
    nb = fit_nb(F_M1, panel, start=np.append(p.params.to_numpy(), 0.05))
    a = float(nb.params["alpha"])

    cells = exposure_2026()
    road_class = cells["road_class"].copy()
    preds = {}
    for lvl in LEVEL_YEARS:
        c = prep(cells.assign(year=lvl))
        c["road_class"] = pd.Categorical(road_class, categories=OSM_CLASSES)
        preds[lvl] = np.asarray(nb.predict(c, exposure=c["exposure"]))
    cells["mu"] = preds[2025]
    cells["mu_avg"] = np.mean([preds[y] for y in LEVEL_YEARS], axis=0)
    cells["var"] = cells["mu"] + a * cells["mu"] ** 2

    obs25 = panel[panel["year"] == 2025].groupby(["county", "road_class"], observed=True)["y"].sum()
    g = cells.groupby(["county", "road_class"])[["mu", "mu_avg", "var"]].sum()
    km = osm_class_km()
    rows = []
    for (county, cls), r in g.iterrows():
        if cls == "未配對":
            continue
        L, sd = km[(county, cls)], np.sqrt(r["var"])
        o = int(obs25[(county, cls)])
        rows.append({"county": county, "road_class": cls, "km": L,
                     "pred_2026": r["mu"], "pred_per_km": r["mu"] / L,
                     "PI_low": (r["mu"] - 1.96 * sd) / L, "PI_high": (r["mu"] + 1.96 * sd) / L,
                     "pred_per_km_avg_level": r["mu_avg"] / L,
                     "obs_2025": o, "obs_2025_per_km": o / L,
                     "change_vs_2025_pct": 100 * (r["mu"] - o) / o})
    out = pd.DataFrame(rows)
    out.to_csv(OUT_TABLES / "forecast_2026_per_km.csv", index=False, encoding="utf-8-sig")
    print(out.round(2).to_string(index=False))

    tot, sd = cells["mu"].sum(), np.sqrt(cells["var"].sum())
    by_county = cells.groupby("county")["mu"].sum()
    days = calendar_2026().value_counts()
    cal25 = pd.read_parquet(PROCESSED / "exposure_hourly.parquet")
    d25 = (cal25[(cal25["year"] == 2025) & (cal25["county"] == COUNTY_ORDER[0])]
           .assign(d=lambda d: d["hour_start"].dt.normalize())
           .drop_duplicates("d")["daytype"].value_counts())
    res = {"year": YEAR, "alpha": a,
           "total_pred": float(tot), "total_PI": [float(tot - 1.96 * sd), float(tot + 1.96 * sd)],
           "total_pred_avg_level": float(cells["mu_avg"].sum()),
           "total_obs_2025": int(panel.loc[panel["year"] == 2025, "y"].sum()),
           "by_county": {k: float(v) for k, v in by_county.items()},
           "obs_2025_by_county": {k: int(v) for k, v in panel[panel["year"] == 2025]
                                  .groupby("county", observed=True)["y"].sum().items()},
           "workdays_2026": int(days.get("工作日", 0)), "workdays_2025": int(d25.get("工作日", 0)),
           "exposure_hours_2026": float(cells.drop_duplicates(
               ["county", "month", "period", "daytype", "light", "weather"])["exposure"].sum())}
    (OUT_TABLES / "forecast_2026.json").write_text(json.dumps(res, ensure_ascii=False, indent=2))
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
