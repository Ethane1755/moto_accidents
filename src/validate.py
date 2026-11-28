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
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy import stats

from config import OUT_TABLES, PERIOD_ORDER, PROCESSED
from fit_models import F_M0, F_M1, fit_nb, fit_poisson, prep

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


if __name__ == "__main__":
    main()
