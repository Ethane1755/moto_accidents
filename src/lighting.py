"""Street lighting at night and rain (police 光線 field, July 2023 onward).

From 2023-07 the police form's 光線 field records street lighting only:
有照明且開啟 / 有照明未開啟或故障 / 無照明 (daylight is no longer coded, so
day/night still comes from solar elevation). Before that the field mixed
natural light and lighting (日間自然光線, 夜間有照明 …).

There is no exposure for lit vs unlit roads, so a rate ratio cannot be
computed. A case-only comparison still answers whether rain is worse on
unlit roads: if the share of riding on unlit roads does not change with rain
(rain does not move the street lights), then the odds ratio of "unlit" for
rain vs dry among night crashes equals the interaction rain × unlit. An OR
above 1 would mean rain is more dangerous on unlit roads.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

from config import OUT_TABLES, PROCESSED
from severity import wilson

NEW_CODES = ["有照明且開啟", "有照明未開啟或故障", "無照明"]
START = "2023-07-01"


def main() -> None:
    a = pd.read_parquet(PROCESSED / "accidents_classified.parquet")
    a = a[(a["datetime"] >= START) & (a["light"] == "夜間") & a["police_light"].isin(NEW_CODES)].copy()
    a["ym"] = a["datetime"].dt.strftime("%Y-%m")
    a["rain"] = (a["weather"] == "雨").astype(int)
    ct = pd.crosstab(a["police_light"], a["weather"]).reindex(NEW_CODES)
    share = ct / ct.sum()
    rows = []
    for lev in NEW_CODES[1:]:
        sub = a[a["police_light"].isin([NEW_CODES[0], lev])].assign(
            y=lambda d: (d["police_light"] == lev).astype(int))
        m = smf.logit("y ~ rain + C(period) + county + C(month) + C(year)", sub).fit(
            disp=False, cov_type="cluster", cov_kwds={"groups": pd.factorize(sub["ym"])[0]})
        b, se = m.params["rain"], m.bse["rain"]
        rows.append({"lighting": lev, "reference": NEW_CODES[0],
                     "n_dry": int(ct.loc[lev, "無雨"]), "n_rain": int(ct.loc[lev, "雨"]),
                     "share_dry": share.loc[lev, "無雨"], "share_rain": share.loc[lev, "雨"],
                     "OR_rain": np.exp(b), "CI_low": np.exp(b - 1.96 * se),
                     "CI_high": np.exp(b + 1.96 * se), "p_value": 2 * stats.norm.sf(abs(b / se))})
    res = pd.DataFrame(rows)
    res.to_csv(OUT_TABLES / "lighting_rain.csv", index=False, encoding="utf-8-sig")
    print(ct, "\n", res.round(3).to_string(index=False))

    sev = []
    for lev in NEW_CODES:
        g = a[a["police_light"] == lev]
        k, n = int((g["severity"] == "A1").sum()), len(g)
        lo, hi = wilson(k, n)
        sev.append({"lighting": lev, "n": n, "fatal": k, "per_1000": 1000 * k / n,
                    "CI_low": 1000 * lo, "CI_high": 1000 * hi})
    sev = pd.DataFrame(sev)
    sev.to_csv(OUT_TABLES / "lighting_severity.csv", index=False, encoding="utf-8-sig")
    print(sev.round(2).to_string(index=False))

    acc = pd.read_parquet(PROCESSED / "accidents_classified.parquet")
    old = acc["datetime"] < START
    (OUT_TABLES / "lighting_meta.json").write_text(json.dumps({
        "n_night_new_code": len(a), "first_new_code_date": START,
        "n_old_code": int(old.sum()),
        "day_lights_off_share": float((acc.loc[~old & (acc.light == "日間"), "police_light"]
                                       == "有照明未開啟或故障").mean())},
        ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
