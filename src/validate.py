"""Out-of-sample validation: fit on 2023–2024, predict every 2025 cell.

The year fixed effect cannot be estimated for an unseen year, so the
validation models drop C(year); everything else is as in fit_models.py.

Compared models
  * M0 / M1 × 卜瓦松 / 負二項
  * 歷史率（基準）: each cell's 2023–2024 accident rate per exposure hour
    (county × period × day type × light × weather × road form × road class),
    with +0.5 added to the counts so empty cells do not predict zero.

Metrics on the 2025 cells
  * mean log predictive density (higher is better; scored with each model's
    own distribution – the baseline is scored as Poisson)
  * MAE and RMSE of cell counts
  * total predicted / observed (calibration-in-the-large)
  * coverage of 95% prediction intervals for the 24 county × month totals

Per-kilometre prediction
  The road dimension is rebuilt from the OSM class of each accident's
  matched road (build_roads.py), so predicted 2025 accidents can be divided
  by the length of that road class: predicted vs observed accidents per km
  for county × OSM road class.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy import stats

from config import OUT_TABLES, PERIOD_ORDER, PROCESSED, ROAD_FORM_ORDER
from fit_models import F_M0, F_M1, fit_nb, fit_poisson, prep

OSM_CLASSES = ["一般道路", "省道/快速道路", "縣鄉道", "未配對"]
DIMS = ["county", "year", "month", "period", "daytype", "light", "weather"]

TRAIN_YEARS, TEST_YEAR = (2023, 2024), 2025
CELL = ["county", "period", "daytype", "light", "weather", "road_form", "road_class"]


def no_year(f: str) -> str:
    return f.replace(" + C(year)", "")


def lpd(y, mu, alpha=None):
    if alpha is None:
        return stats.poisson.logpmf(y, mu)
    n = 1 / alpha
    return stats.nbinom.logpmf(y, n, n / (n + mu))


def main() -> None:
    panel = prep(pd.read_parquet(PROCESSED / "panel_main.parquet"))
    train = panel[panel["year"].isin(TRAIN_YEARS)].reset_index(drop=True)
    test = panel[panel["year"] == TEST_YEAR].reset_index(drop=True)
    y = test["y"].to_numpy()
    print(f"train {len(train):,} cells / {train['y'].sum():,} accidents; "
          f"test {len(test):,} cells / {y.sum():,} accidents")

    preds = {}
    for name, f in (("M0", F_M0), ("M1", F_M1)):
        f = no_year(f)
        p = fit_poisson(f, train)
        preds[f"{name} 卜瓦松"] = (np.asarray(p.predict(test, offset=np.log(test["exposure"]))), None)
        nb = fit_nb(f, train, start=np.append(p.params.to_numpy(), 0.05 if name == "M1" else 0.3))
        mu = np.asarray(nb.predict(test, exposure=test["exposure"]))
        preds[f"{name} 負二項"] = (mu, float(nb.params["alpha"]))
    hist = (train.groupby(CELL, observed=True)
                 .agg(y=("y", "sum"), e=("exposure", "sum")).reset_index())
    hist["rate"] = (hist["y"] + 0.5) / hist["e"]
    r = test.merge(hist[CELL + ["rate"]], on=CELL, how="left")["rate"]
    r = r.fillna((train["y"].sum() + 0.5) / train["exposure"].sum())
    preds["歷史率（基準）"] = (r.to_numpy() * test["exposure"].to_numpy(), None)

    month_key = test["county"].astype(str) + "|" + test["month"].astype(str)
    obs_m = test.groupby(month_key)["y"].sum()
    rows, monthly, calib = [], [], []
    for name, (mu, a) in preds.items():
        mt = pd.DataFrame({"k": month_key, "mu": mu,
                           "var": mu + (a or 0.0) * mu ** 2}).groupby("k").sum()
        lo = mt["mu"] - 1.96 * np.sqrt(mt["var"])
        hi = mt["mu"] + 1.96 * np.sqrt(mt["var"])
        cover = ((obs_m >= lo) & (obs_m <= hi)).mean()
        rows.append({"model": name, "mean_log_pred_density": float(lpd(y, mu, a).mean()),
                     "MAE": float(np.abs(y - mu).mean()),
                     "RMSE": float(np.sqrt(((y - mu) ** 2).mean())),
                     "pred_total": float(mu.sum()), "obs_total": int(y.sum()),
                     "pred_over_obs": float(mu.sum() / y.sum()),
                     "monthly_MAPE": float((np.abs(mt["mu"] - obs_m) / obs_m).mean()),
                     "PI95_coverage_monthly": float(cover)})
        for k, row in mt.iterrows():
            c, m = k.split("|")
            monthly.append({"model": name, "county": c, "month": int(m), "pred": row["mu"],
                            "PI_low": lo[k], "PI_high": hi[k], "obs": int(obs_m[k])})
        for dim in ("period", "weather", "light", "road_form"):
            g = pd.DataFrame({"lev": test[dim].astype(str), "mu": mu, "y": y}).groupby("lev").sum()
            for lev, row in g.iterrows():
                calib.append({"model": name, "dim": dim, "level": lev,
                              "pred": row["mu"], "obs": row["y"], "ratio": row["mu"] / row["y"]})
    met = pd.DataFrame(rows)
    met.to_csv(OUT_TABLES / "oos_metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(monthly).to_csv(OUT_TABLES / "oos_monthly.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(calib).to_csv(OUT_TABLES / "oos_calibration.csv", index=False,
                               encoding="utf-8-sig")
    print(met.round(4).to_string(index=False))

    # Is the 2025 miss a level shift? Re-scale each model to the observed total.
    best = met.sort_values("mean_log_pred_density", ascending=False).iloc[0]["model"]
    res = {"train_years": list(TRAIN_YEARS), "test_year": TEST_YEAR,
           "n_test_cells": len(test), "n_test_accidents": int(y.sum()),
           "best_by_log_density": best,
           "metrics": met.set_index("model").to_dict(orient="index")}
    (OUT_TABLES / "oos_results.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2, default=float))


def road_grid() -> pd.DataFrame:
    return pd.MultiIndex.from_product([ROAD_FORM_ORDER, OSM_CLASSES],
                                      names=["road_form", "road_class"]).to_frame(index=False)


def osm_class_km() -> pd.Series:
    """Length (km) of each county × OSM road class in the main network."""
    return (pd.read_csv(OUT_TABLES / "road_rates_per_km.csv")
              .query("network.str.startswith('主要') and county != '合計'", engine="python")
              .set_index(["county", "osm_class"])["km"])


def osm_panel() -> pd.DataFrame:
    """The main panel with the road dimension rebuilt from OSM road classes."""
    cells = pd.read_parquet(PROCESSED / "panel_main_noroad.parquet")[DIMS + ["exposure", "ym"]]
    cells = cells.merge(road_grid(), how="cross")
    acc = pd.read_parquet(PROCESSED / "accidents_classified.parquet")
    osm = pd.read_parquet(PROCESSED / "accidents_osm.parquet")["osm_class"]
    acc["road_class"] = acc.join(osm)["osm_class"].fillna("未配對")
    keys = DIMS + ["road_form", "road_class"]
    counts = acc.groupby(keys).size().rename("y").reset_index()
    panel = cells.merge(counts, on=keys, how="left")
    panel["y"] = panel["y"].fillna(0).astype(int)
    road_class = panel["road_class"].copy()          # prep() would recode it to police classes
    panel = prep(panel)
    panel["road_class"] = pd.Categorical(road_class, categories=OSM_CLASSES)
    return panel


def per_km() -> pd.DataFrame:
    """2025 accidents per km by county × OSM road class: predicted vs observed."""
    panel = osm_panel()
    train = panel[panel["year"].isin(TRAIN_YEARS)].reset_index(drop=True)
    test = panel[panel["year"] == TEST_YEAR].reset_index(drop=True)
    f = no_year(F_M1)
    p = fit_poisson(f, train)
    nb = fit_nb(f, train, start=np.append(p.params.to_numpy(), 0.05))
    a = float(nb.params["alpha"])
    test["mu"] = np.asarray(nb.predict(test, exposure=test["exposure"]))
    test["var"] = test["mu"] + a * test["mu"] ** 2
    pred = test.groupby(["county", "road_class"], observed=True)[["mu", "var", "y"]].sum()
    hist = train.groupby(["county", "road_class"], observed=True)["y"].sum() / len(TRAIN_YEARS)
    km = osm_class_km()
    rows = []
    for (county, cls), r in pred.iterrows():
        if cls == "未配對":
            continue
        L = km[(county, cls)]
        sd = np.sqrt(r["var"])
        rows.append({"county": county, "road_class": cls, "km": L,
                     "pred_per_km": r["mu"] / L, "PI_low": (r["mu"] - 1.96 * sd) / L,
                     "PI_high": (r["mu"] + 1.96 * sd) / L, "obs_per_km": r["y"] / L,
                     "hist_per_km": hist[(county, cls)] / L,
                     "pred": r["mu"], "obs": int(r["y"]),
                     "error_pct": 100 * (r["mu"] - r["y"]) / r["y"]})
    out = pd.DataFrame(rows)
    out.to_csv(OUT_TABLES / "oos_per_km.csv", index=False, encoding="utf-8-sig")
    print(out.round(2).to_string(index=False))
    return out


if __name__ == "__main__":
    main()
    per_km()
