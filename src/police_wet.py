"""Wet-road effect using the police labels, with a consistent denominator.

The police record whether it was raining (or the road was wet) at the scene,
which is more accurate than a station 2 km away, but only for hours with an
accident: there is no police record for the exposure hours. This model uses
both sources without mixing definitions.

Each panel cell has a station rain state s (6 小時內無雨 / 雨停 3–6 小時 /
雨停 2 小時內 / 有雨). In state s the road is wet with unknown probability
π_s. With wet-road rate ratio θ_l = exp(γ_l) in light state l:

    E[accidents]            = E · exp(xβ) · (π_s θ_l + 1 − π_s)
    P(police: wet | crash)  = π_s θ_l / (π_s θ_l + 1 − π_s)

The counts identify exp(xβ) and the mix; the share of crashes the police
mark as wet in each state separates π_s from θ_l. Accidents are Poisson,
police-wet counts binomial given the accidents; standard errors are
cluster-robust by year-month. The police label is taken as the truth about
the road, so a wrong label (e.g. a local shower the station missed) counts
as wet. Two labels are used: 天候 = 雨 and 路面狀態 ≠ 乾燥.
"""
from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from scipy.special import expit, logit
from statsmodels.base.model import GenericLikelihoodModel

from build_panel import STATE_ORDER
from config import LIGHT_ORDER, OUT_TABLES, PROCESSED
from fit_models import CLUSTER, ORDERS, cluster_cov

warnings.filterwarnings("ignore")
X_FORMULA = "y ~ period + light + county + daytype + C(year) + C(month) + period:daytype"
LABELS = {"k_police": "警方天候＝雨", "k_surface": "警方路面＝濕"}


class LatentWet(GenericLikelihoodModel):
    def __init__(self, y, k, X, logE, state, light, **kw):
        super().__init__(y, X, **kw)
        self.k, self.logE = k, logE
        self.state, self.light = state, light
        self.nb = X.shape[1]
        self.ns, self.nl = state.max() + 1, light.max() + 1

    def _split(self, p):
        b = p[: self.nb]
        g = p[self.nb: self.nb + self.nl]
        t = p[self.nb + self.nl:]
        return b, g, t

    def loglikeobs(self, p):
        b, g, t = self._split(p)
        pi = expit(t)[self.state]
        th = np.exp(g)[self.light]
        mix = pi * th + 1 - pi
        mu = np.exp(self.logE + self.exog @ b) * mix
        q = np.clip(pi * th / mix, 1e-12, 1 - 1e-12)
        y = self.endog
        return (stats.poisson.logpmf(y, mu)
                + stats.binom.logpmf(self.k, y, q))


def fit_one(panel: pd.DataFrame, kcol: str):
    base = smf.glm(X_FORMULA, panel, offset=np.log(panel["exposure"]),
                   family=__import__("statsmodels.api").api.families.Poisson()).fit()
    X = base.model.exog
    state = panel["weather"].map({s: i for i, s in enumerate(STATE_ORDER)}).to_numpy()
    light = panel["light"].map({l: i for i, l in enumerate(LIGHT_ORDER)}).to_numpy()
    share = panel.groupby("weather")[kcol].sum() / panel.groupby("weather")["y"].sum()
    t0 = logit(share.reindex(STATE_ORDER).clip(0.01, 0.99).to_numpy())
    start = np.concatenate([base.params.to_numpy(), np.zeros(len(LIGHT_ORDER)), t0])
    names = list(base.model.exog_names) + [f"wet:{l}" for l in LIGHT_ORDER] + \
        [f"pi:{s}" for s in STATE_ORDER]
    mod = LatentWet(panel["y"].to_numpy(), panel[kcol].to_numpy(), X,
                    np.log(panel["exposure"].to_numpy()), state, light)
    mod.exog_names[:] = base.model.exog_names
    res = mod.fit(start_params=start, method="bfgs", maxiter=5000, disp=False)
    res = mod.fit(start_params=res.params, method="newton", maxiter=50, disp=False)
    V = cluster_cov(res, panel[CLUSTER])
    p = np.asarray(res.params)
    rows = []
    nb = mod.nb
    for j, l in enumerate(LIGHT_ORDER):
        i = nb + j
        se = np.sqrt(V[i, i])
        rows.append({"indicator": LABELS[kcol], "light": l, "IRR": np.exp(p[i]),
                     "CI_low": np.exp(p[i] - 1.96 * se), "CI_high": np.exp(p[i] + 1.96 * se),
                     "p_value": 2 * stats.norm.sf(abs(p[i] / se))})
    # night vs day ratio
    i_d, i_n = nb + LIGHT_ORDER.index("日間"), nb + LIGHT_ORDER.index("夜間")
    c = np.zeros(len(p)); c[i_n], c[i_d] = 1, -1
    est, se = c @ p, np.sqrt(c @ V @ c)
    rows.append({"indicator": LABELS[kcol], "light": "夜間 ÷ 日間", "IRR": np.exp(est),
                 "CI_low": np.exp(est - 1.96 * se), "CI_high": np.exp(est + 1.96 * se),
                 "p_value": 2 * stats.norm.sf(abs(est / se))})
    pis = []
    for j, s in enumerate(STATE_ORDER):
        i = nb + len(LIGHT_ORDER) + j
        se = np.sqrt(V[i, i])
        pis.append({"indicator": LABELS[kcol], "state": s, "pi_wet": expit(p[i]),
                    "CI_low": expit(p[i] - 1.96 * se), "CI_high": expit(p[i] + 1.96 * se)})
    conv = bool(res.mle_retvals.get("converged", False))
    return pd.DataFrame(rows), pd.DataFrame(pis), conv


def main() -> None:
    panel = pd.read_parquet(PROCESSED / "panel_state.parquet")
    for col in ("period", "light", "county", "daytype"):
        panel[col] = pd.Categorical(panel[col], categories=ORDERS[col])
    eff, pis, info = [], [], {}
    for kcol in ("k_police", "k_surface"):
        e, pi, conv = fit_one(panel, kcol)
        eff.append(e); pis.append(pi)
        info[LABELS[kcol]] = {"converged": conv}
        print(e.round(3).to_string(index=False)); print(pi.round(3).to_string(index=False))
    pd.concat(eff).to_csv(OUT_TABLES / "police_wet_effects.csv", index=False, encoding="utf-8-sig")
    pd.concat(pis).to_csv(OUT_TABLES / "police_wet_probability.csv", index=False,
                          encoding="utf-8-sig")
    (OUT_TABLES / "police_wet_meta.json").write_text(json.dumps(info, ensure_ascii=False))


if __name__ == "__main__":
    main()
