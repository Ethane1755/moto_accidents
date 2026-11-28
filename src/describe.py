"""Descriptive tables: counts, exposure hours and crude rates; weather validation.

Crude rate = Σ_county (accidents / exposure hours), i.e. the expected number of
motorcycle accidents per hour in the whole of Hsinchu (縣 + 市) in that state.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import (DAYTYPE_ORDER, LIGHT_ORDER, OUT_TABLES, PERIOD_ORDER, PROCESSED,
                    RAIN_BANDS, ROAD_CLASS_ORDER, ROAD_FORM_ORDER, WEATHER_ORDER)

BAND_ORDER = [lab for _, _, lab in RAIN_BANDS]
# dimension → (accident column, exposure columns {level: hf column} or None for row-count)
STATE_DIMS = {
    "weather": {"無雨": "W_無雨", "雨": "W_雨"},
    "rain_band": {lab: f"B_{lab}" for lab in BAND_ORDER},
    "light": {l: f"L_{l}" for l in LIGHT_ORDER},
}


def exposure_by(hf: pd.DataFrame, dims: list[str]) -> pd.DataFrame:
    """Exposure hours per county × dims (dims may include one state dim)."""
    state = [d for d in dims if d in STATE_DIMS]
    plain = [d for d in dims if d not in STATE_DIMS]
    if not state:
        return hf.groupby(["county"] + plain).size().rename("exposure").reset_index()
    (sd,) = state
    parts = [hf[["county"] + plain].assign(**{sd: lev, "exposure": hf[col]})
             for lev, col in STATE_DIMS[sd].items()]
    return pd.concat(parts).groupby(["county"] + dims, as_index=False)["exposure"].sum()


def rates(acc: pd.DataFrame, hf: pd.DataFrame, dims: list[str]) -> pd.DataFrame:
    n = acc.groupby(["county"] + dims).size().rename("accidents").reset_index()
    e = exposure_by(hf, dims)
    m = e.merge(n, on=["county"] + dims, how="left").fillna({"accidents": 0})
    m["rate"] = m["accidents"] / m["exposure"]
    out = m.groupby(dims, as_index=False).agg(accidents=("accidents", "sum"),
                                              exposure_h=("exposure", "sum"),
                                              rate_per_h=("rate", "sum"))
    return out


def cohen_kappa(a: pd.Series, b: pd.Series) -> float:
    ct = pd.crosstab(a, b).to_numpy().astype(float)
    n = ct.sum()
    po = np.trace(ct) / n
    pe = (ct.sum(0) * ct.sum(1)).sum() / n ** 2
    return (po - pe) / (1 - pe)


def main() -> None:
    acc = pd.read_parquet(PROCESSED / "accidents_classified.parquet")
    hf = pd.read_parquet(PROCESSED / "exposure_hourly.parquet")

    # --- Table 1: by factor
    rows = []
    for dim, order, label in [("period", PERIOD_ORDER, "時段"), ("weather", WEATHER_ORDER, "天候"),
                              ("rain_band", BAND_ORDER, "降雨強度"), ("light", LIGHT_ORDER, "光線"),
                              ("daytype", DAYTYPE_ORDER, "日別"), ("county", None, "縣市")]:
        if dim == "county":
            t = acc.groupby("county").size().rename("accidents").reset_index()
            t["exposure_h"] = hf.groupby("county").size().reindex(t["county"]).to_numpy()
            t["rate_per_h"] = t["accidents"] / t["exposure_h"]
            t = t.rename(columns={"county": "level"})
        else:
            t = rates(acc, hf, [dim]).rename(columns={dim: "level"})
            t["level"] = pd.Categorical(t["level"], order)
            t = t.sort_values("level")
            t["exposure_h"] = t["exposure_h"] / 2          # county-hours → clock hours (avg.)
        t.insert(0, "factor", label)
        rows.append(t)
    for dim, order, label in [("road_form", ROAD_FORM_ORDER, "道路型態"),
                              ("road_class", ROAD_CLASS_ORDER, "道路類別")]:
        t = acc[dim].value_counts().reindex(order).rename("accidents").reset_index()
        t.columns = ["level", "accidents"]
        t.insert(0, "factor", label)
        rows.append(t)
    t1 = pd.concat(rows, ignore_index=True)
    t1["share"] = t1["accidents"] / len(acc)
    t1.to_csv(OUT_TABLES / "table1_descriptive.csv", index=False, encoding="utf-8-sig")
    print(t1.round(3).to_string(index=False))

    # --- hour × rain band rates for the heatmap
    rates(acc, hf, ["hour", "rain_band"]).to_csv(OUT_TABLES / "rate_hour_rainband.csv",
                                                 index=False, encoding="utf-8-sig")
    rates(acc, hf, ["hour", "weather"]).to_csv(OUT_TABLES / "rate_hour_weather.csv",
                                               index=False, encoding="utf-8-sig")

    # --- overview
    ov = {
        "accidents": len(acc), "A1": int((acc["severity"] == "A1").sum()),
        "A2": int((acc["severity"] == "A2").sum()), "deaths": int(acc["deaths"].sum()),
        "injuries": int(acc["injuries"].sum()),
        "station_km_median": float(acc["station_km"].median()),
        "station_km_p95": float(acc["station_km"].quantile(0.95)),
    }
    pd.Series(ov).to_csv(OUT_TABLES / "overview.csv", header=["value"], encoding="utf-8-sig")
    print(ov)

    # --- Weather validation: police record vs station rain
    ct = pd.crosstab(acc["police_weather"], acc["weather"], margins=True)
    ct.to_csv(OUT_TABLES / "weather_police_vs_station.csv", encoding="utf-8-sig")
    k = cohen_kappa(acc["police_rain"], acc["weather"])
    agree = (acc["police_rain"] == acc["weather"]).mean()
    pd.Series({"kappa": k, "agreement": agree}).to_csv(
        OUT_TABLES / "weather_agreement.csv", header=["value"], encoding="utf-8-sig")
    print(ct)
    print(f"police vs station rain: agreement {agree:.3f}, Cohen's κ {k:.3f}")

    # --- police light vs solar light (documents the label problem)
    pd.crosstab(acc["police_light"], acc["light"]).to_csv(
        OUT_TABLES / "light_police_vs_solar.csv", encoding="utf-8-sig")


if __name__ == "__main__":
    main()
