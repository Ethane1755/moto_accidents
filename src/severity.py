"""Severity: given that a motorcycle crash happened, is it more likely fatal (A1)?

Logistic regression of A1 (death within 30 days) vs A2 on the proposal's
conditions plus crash type. Only 154 crashes are fatal, so sparse levels are
merged (村里道路 + 其他 → 村里/其他; the two "single vehicle" and two
"pedestrian" codes are combined) to keep ~10 events per parameter.
Crude fatality rates per 1,000 crashes come with Wilson 95% intervals.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

from config import LIGHT_ORDER, OUT_TABLES, PROCESSED

CRASH_GROUP = {"車與車": "車與車", "車輛本身": "單一車輛", "汽(機)車本身": "單一車輛",
               "人與車": "人與車", "人與汽(機)車": "人與車"}
CLASS_GROUP = {"市區道路": "市區道路", "省道/快速道路": "省道/快速道路", "縣鄉道": "縣鄉道",
               "村里道路": "村里/其他", "其他": "村里/其他"}
ORDERS = {"light": LIGHT_ORDER, "weather": ["無雨", "雨"],
          "road_form": ["直路", "交岔路口", "彎道", "其他"],
          "road_class4": ["市區道路", "省道/快速道路", "縣鄉道", "村里/其他"],
          "county": ["新竹市", "新竹縣"], "daytype": ["工作日", "休假日"],
          "crash_group": ["車與車", "單一車輛", "人與車"]}
LABELS = {"light": "光線", "weather": "天候", "road_form": "道路型態", "road_class4": "道路類別",
          "county": "縣市", "daytype": "日別", "crash_group": "事故類型"}
FORMULA = "fatal ~ " + " + ".join(ORDERS)


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / d
    return c - h, c + h


def auc(y, score) -> float:
    """Area under the ROC curve via the Mann–Whitney rank statistic."""
    r = stats.rankdata(score)
    n1 = y.sum()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1)))


def main() -> None:
    a = pd.read_parquet(PROCESSED / "accidents_classified.parquet")
    a["fatal"] = (a["severity"] == "A1").astype(int)
    a["crash_group"] = a["crash_type"].map(CRASH_GROUP).fillna("車與車")
    a["road_class4"] = a["road_class"].map(CLASS_GROUP).fillna("村里/其他")
    for c, o in ORDERS.items():
        a[c] = pd.Categorical(a[c], categories=o)

    crude = []
    for c in ORDERS:
        for lev, g in a.groupby(c, observed=True):
            k, n = int(g["fatal"].sum()), len(g)
            lo, hi = wilson(k, n)
            crude.append({"factor": LABELS[c], "level": lev, "n": n, "fatal": k,
                          "per_1000": 1000 * k / n, "CI_low": 1000 * lo, "CI_high": 1000 * hi})
    osm = pd.read_parquet(PROCESSED / "accidents_osm.parquet")["osm_class"]
    a_osm = a.join(osm).dropna(subset=["osm_class"])
    for lev, g in a_osm.groupby("osm_class"):
        k, n = int(g["fatal"].sum()), len(g)
        lo, hi = wilson(k, n)
        crude.append({"factor": "道路類別（OSM）", "level": lev, "n": n, "fatal": k,
                      "per_1000": 1000 * k / n, "CI_low": 1000 * lo, "CI_high": 1000 * hi})
    pd.DataFrame(crude).to_csv(OUT_TABLES / "severity_crude.csv", index=False,
                               encoding="utf-8-sig")

    m = smf.logit(FORMULA, a).fit(disp=False, maxiter=200)
    rows = []
    for term in m.params.index:
        if term == "Intercept":
            continue
        var, lev = term.split("[T.")
        b, se = m.params[term], m.bse[term]
        rows.append({"factor": LABELS[var], "level": lev.rstrip("]"),
                     "reference": ORDERS[var][0], "OR": np.exp(b),
                     "CI_low": np.exp(b - 1.96 * se), "CI_high": np.exp(b + 1.96 * se),
                     "p_value": m.pvalues[term]})
    orr = pd.DataFrame(rows)
    orr.to_csv(OUT_TABLES / "severity_or.csv", index=False, encoding="utf-8-sig")
    print(orr.round(3).to_string(index=False))

    # rain at night: does a night-time rain crash have higher fatality odds?
    # (one indicator – the full light × weather block is too sparse to estimate)
    a["night_rain"] = ((a["light"] == "夜間") & (a["weather"] == "雨")).astype(int)
    mi = smf.logit(FORMULA + " + night_rain", a).fit(disp=False, maxiter=200)
    lr = 2 * (mi.llf - m.llf)
    res = {"n": len(a), "n_fatal": int(a["fatal"].sum()), "n_params": int(len(m.params)),
           "events_per_parameter": float(a["fatal"].sum() / (len(m.params) - 1)),
           "pseudo_r2": float(m.prsquared), "auc": None,
           "night_rain_OR": float(np.exp(mi.params["night_rain"])),
           "night_rain_CI": np.exp(mi.conf_int().loc["night_rain"]).tolist(),
           "night_rain_LR": float(lr), "night_rain_p": float(stats.chi2.sf(lr, 1)),
           "n_fatal_night_rain": int(a.loc[a["night_rain"] == 1, "fatal"].sum())}
    res["auc"] = auc(a["fatal"].to_numpy(), np.asarray(m.predict()))
    (OUT_TABLES / "severity_results.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2))
    print(res)


if __name__ == "__main__":
    main()
