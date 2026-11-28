"""Typhoon warnings as a special case.

1. Rate ratios for 平時・雨 / 颱風・無雨 / 颱風・雨 against 平時・無雨, from the
   negative binomial model without road dimensions (same controls as the
   main model), cluster-robust by year-month.
2. Each typhoon: observed accidents during its warning vs the number expected
   from normal (non-typhoon) hours with the same county, month, day type and
   hour of day.
3. Quasi-induced exposure: motorcycle share among no-fault parties during
   typhoon warnings vs normal hours.
"""
from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

from build_panel import make_panel
from config import OUT_TABLES, PROCESSED, RAW
from exposure_qie import CONTROLS, classify
from fit_models import CLUSTER, F_NOROAD, cluster_cov, fit_nb, prep, weather_rows

warnings.filterwarnings("ignore")
LEVELS = ["平時・無雨", "平時・雨", "颱風・無雨", "颱風・雨"]


def main() -> None:
    hf = pd.read_parquet(PROCESSED / "exposure_hourly.parquet")
    acc = pd.read_parquet(PROCESSED / "accidents_classified.parquet")
    ty = hf["typhoon"].astype(float)
    hf = hf.assign(**{"T_0": hf["W_無雨"] * (1 - ty), "T_1": hf["W_雨"] * (1 - ty),
                      "T_2": hf["W_無雨"] * ty, "T_3": hf["W_雨"] * ty})
    acc["ty_weather"] = np.where(acc["typhoon"], "颱風・", "平時・") + acc["weather"]
    panel = make_panel(acc, hf, "ty_weather", {lab: f"T_{i}" for i, lab in enumerate(LEVELS)},
                       road=False)
    panel = prep(panel, weather_levels=LEVELS)
    m = fit_nb(F_NOROAD, panel)
    irr = weather_rows(m, "負二項（不含道路維度）", LEVELS, cluster_cov(m, panel[CLUSTER]))
    irr.to_csv(OUT_TABLES / "typhoon_irr.csv", index=False, encoding="utf-8-sig")
    print(irr.round(3).to_string(index=False))

    # ---- each typhoon: observed vs expected from normal hours
    hf["date"] = hf["hour_start"].dt.normalize()
    key = ["county", "month", "daytype", "hour"]
    normal_h = hf[~hf["typhoon"]].groupby(key).size()
    normal_a = acc[~acc["typhoon"]].groupby(key).size()
    rate = (normal_a / normal_h).fillna(0).rename("rate")
    rows = []
    for t in json.loads((RAW / "typhoons.json").read_text()):
        s = pd.Timestamp(t["sea_start_datetime"]).floor("h")
        e = pd.Timestamp(t["sea_end_datetime"]).ceil("h")
        w = hf[(hf["hour_start"] >= s) & (hf["hour_start"] < e)]
        exp = w.join(rate, on=key)["rate"].sum()
        obs = int(((acc["hour_start"] >= s) & (acc["hour_start"] < e)).sum())
        lo, hi = (stats.chi2.ppf(0.025, 2 * obs) / 2 if obs else 0), stats.chi2.ppf(0.975, 2 * obs + 2) / 2
        rows.append({"id": t["id"], "name": t["cht_name"], "start": s, "hours": int(len(w) / 2),
                     "observed": obs, "expected": exp, "ratio": obs / exp,
                     "ratio_low": lo / exp, "ratio_high": hi / exp,
                     "rain_share": float(w["W_雨"].mean())})
    ev = pd.DataFrame(rows).sort_values("start")
    ev.to_csv(OUT_TABLES / "typhoon_events.csv", index=False, encoding="utf-8-sig")
    print(ev.round(2).to_string(index=False))

    # ---- motorcycle share among no-fault parties
    two = classify(pd.read_parquet(PROCESSED / "two_vehicle_parties.parquet"))
    hours = set(hf.loc[hf["typhoon"], "hour_start"])
    two["typhoon"] = two["datetime"].dt.floor("h").isin(hours).astype(int)
    nf = two[two["no_fault"]].assign(moto=lambda x: x["is_moto"].astype(int))
    q = smf.logit(f"moto ~ typhoon + {CONTROLS}", nf).fit(
        disp=False, cov_type="cluster", cov_kwds={"groups": pd.factorize(nf["ym"])[0]})
    b, se = q.params["typhoon"], q.bse["typhoon"]
    p0 = nf.loc[nf["typhoon"] == 0, "moto"].mean()
    odds0 = p0 / (1 - p0)
    conv = lambda o: o * odds0 / (1 + o * odds0) / p0                            # noqa: E731
    sev = acc.groupby("typhoon")["severity"].agg(n="size", fatal=lambda s: int((s == "A1").sum()))
    res = {
        "n_typhoons": len(ev), "typhoon_hours": int(hf.loc[hf["county"] == "新竹市", "typhoon"].sum()),
        "accidents": int(acc["typhoon"].sum()),
        "obs_total": int(ev["observed"].sum()), "exp_total": float(ev["expected"].sum()),
        "qie_n_typhoon": int((nf["typhoon"] == 1).sum()),
        "qie_share_normal": float(p0),
        "qie_share_typhoon": float(nf.loc[nf["typhoon"] == 1, "moto"].mean()),
        "qie_OR": float(np.exp(b)), "qie_OR_CI": [float(np.exp(b - 1.96 * se)), float(np.exp(b + 1.96 * se))],
        "qie_share_ratio": float(conv(np.exp(b))),
        "fatal_per_1000_typhoon": float(1000 * sev.loc[True, "fatal"] / sev.loc[True, "n"]),
        "fatal_per_1000_normal": float(1000 * sev.loc[False, "fatal"] / sev.loc[False, "n"]),
    }
    (OUT_TABLES / "typhoon_results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1,
                                                                default=float))
    print(res)


if __name__ == "__main__":
    main()
