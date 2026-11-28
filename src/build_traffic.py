"""Traffic-demand index from freeway counts and the traffic-weighted panel.

Index
-----
For every gantry-direction g and hour h the small-vehicle count v[g,h] is
divided by that gantry's mean count; the index is the average over gantries
that reported data, rescaled to mean 1 over the study period. Gantry-hours
with zero counts where that gantry's median for the hour of day is > 50 are
treated as outages; hours with no usable gantry are filled with the median of
the same month × day type × hour.

Does traffic drop in rain?
--------------------------
OLS of log(index) on the area rain fraction (accident-weighted average of the
two counties' W_雨) with hour × day-type and year × month fixed effects and a
typhoon dummy; standard errors clustered by date. exp(β) is the ratio of
traffic in a rain hour to a dry hour at the same time of day.

Traffic-weighted exposure
-------------------------
E'[c,h,l,w] = index[h] · light_frac[h,l] · E[c,h,w] – exposure measured in
"index-weighted hours", so model rates become accidents per unit of general
traffic. Freeways carry no motorcycles; this is a sensitivity analysis, not a
measure of motorcycle exposure.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from build_panel import make_panel
from config import OUT_TABLES, PERIOD_ORDER, PROCESSED, RAW, STUDY_END, STUDY_START

# the fixed effects overlap the intercept; OLS uses the pseudo-inverse and the
# rain coefficients are unaffected
warnings.filterwarnings("ignore", message="The design matrix is rank-deficient")


def traffic_index() -> pd.DataFrame:
    files = sorted((RAW / "freeway").glob("*.csv"))
    v = pd.concat(pd.read_csv(f, parse_dates=["hour_start"]) for f in files)
    wide = v.pivot_table(index="hour_start", columns="gantry", values="volume", aggfunc="sum")
    hours = pd.date_range(STUDY_START, STUDY_END, freq="h")
    wide = wide.reindex(hours)
    med_by_hour = wide.groupby(wide.index.hour).transform("median")
    wide = wide.mask((wide == 0) & (med_by_hour > 50))          # outages
    rel = wide / wide.mean()
    idx = rel.mean(axis=1)
    n_g = rel.notna().sum(axis=1)
    out = pd.DataFrame({"index": idx, "n_gantries": n_g})
    out.index.name = "hour_start"
    return out.reset_index()


def main() -> None:
    hf = pd.read_parquet(PROCESSED / "exposure_hourly.parquet")
    acc = pd.read_parquet(PROCESSED / "accidents_classified.parquet")
    ti = traffic_index()

    # fill hours with no data
    cal = hf.drop_duplicates("hour_start")[["hour_start", "daytype", "month", "hour"]]
    ti = ti.merge(cal, on="hour_start", how="left")
    fill = ti.groupby(["month", "daytype", "hour"])["index"].transform("median")
    ti["filled"] = ti["index"].isna()
    ti["index"] = ti["index"].fillna(fill)
    ti["index"] = ti["index"] / ti["index"].mean()
    ti[["hour_start", "index", "n_gantries", "filled"]].to_parquet(
        PROCESSED / "traffic_hourly.parquet")
    print(f"traffic index: {len(ti):,} hours, {ti['filled'].sum()} filled, "
          f"median gantries {ti['n_gantries'].median():.0f}")

    # ---- rain effect on traffic
    share = acc["county"].value_counts(normalize=True)
    area = (hf.assign(w=hf["county"].map(share))
              .assign(rain=lambda d: d["W_雨"] * d["w"],
                      night=lambda d: d["L_夜間"] * d["w"])
              .groupby("hour_start")[["rain", "night"]].sum())
    t = hf.drop_duplicates("hour_start").set_index("hour_start")[
        ["hour", "period", "daytype", "year", "month", "typhoon"]]
    d = t.join(area).join(ti.set_index("hour_start")[["index", "filled"]])
    d = d[~d["filled"] & (d["index"] > 0)].copy()
    d["log_idx"] = np.log(d["index"])
    d["date"] = d.index.normalize()
    d["typhoon"] = d["typhoon"].astype(int)
    d["period"] = pd.Categorical(d["period"], categories=PERIOD_ORDER)
    fe = "C(hour):C(daytype) + C(year):C(month) + typhoon"
    rows = []

    def fit(formula, data):
        groups = pd.factorize(data["date"])[0]
        return smf.ols(formula, data).fit(cov_type="cluster", cov_kwds={"groups": groups})

    def add(label, res, term):
        b, se = res.params[term], res.bse[term]
        rows.append({"stratum": label, "traffic_ratio": np.exp(b),
                     "CI_low": np.exp(b - 1.96 * se), "CI_high": np.exp(b + 1.96 * se),
                     "n_hours": int(res.nobs)})

    nt = d[d["typhoon"] == 0]
    add("全部時段", fit(f"log_idx ~ rain + {fe}", nt), "rain")
    # by light: hours that are mostly night vs mostly day
    add("日間（太陽高度 ≥ −0.833°）", fit(f"log_idx ~ rain + {fe}", nt[nt["night"] < 0.5]), "rain")
    add("夜間", fit(f"log_idx ~ rain + {fe}", nt[nt["night"] >= 0.5]), "rain")
    by_p = fit(f"log_idx ~ rain:period + {fe}", nt)
    for p in PERIOD_ORDER:
        add(f"時段 {p}", by_p, f"rain:period[{p}]")
    ty = fit(f"log_idx ~ rain + {fe}", d)
    rows.append({"stratum": "颱風警報期間（相對平時）", "traffic_ratio": np.exp(ty.params["typhoon"]),
                 "CI_low": np.exp(ty.params["typhoon"] - 1.96 * ty.bse["typhoon"]),
                 "CI_high": np.exp(ty.params["typhoon"] + 1.96 * ty.bse["typhoon"]),
                 "n_hours": int(ty.nobs)})
    eff = pd.DataFrame(rows)
    eff.to_csv(OUT_TABLES / "traffic_rain_effect.csv", index=False, encoding="utf-8-sig")
    print(eff.round(3).to_string(index=False))

    prof = (ti.merge(cal[["hour_start"]], on="hour_start")
              .groupby(["daytype", "hour"])["index"].mean().unstack(0))
    prof.to_csv(OUT_TABLES / "traffic_profile_by_hour.csv", encoding="utf-8-sig")

    # ---- traffic-weighted panel
    scale = hf["hour_start"].map(ti.set_index("hour_start")["index"])
    hfs = hf.copy()
    for c in [c for c in hf.columns if c.startswith("L_")]:
        hfs[c] = hf[c] * scale
    panel = make_panel(acc, hfs, "weather", {"無雨": "W_無雨", "雨": "W_雨"}, road=True)
    panel.to_parquet(PROCESSED / "panel_main_traffic.parquet")
    print(f"panel_main_traffic: {len(panel):,} cells, {panel['y'].sum():,} accidents")


if __name__ == "__main__":
    main()
