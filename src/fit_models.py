"""Step 6 – 卜瓦松 → 負二項 → 零膨脹, interactions, sensitivity analyses.

Mean model (log link, offset = log exposure hours)

  M0 (proposal, main effects only)
      period + weather + light + road form + road class + county + day type
      + year + month
  M1 (final) = M0 + structural terms
      period × day type          – commuting peaks exist on workdays only
      county × road class/form   – the two counties have very different road mixes
      road form × road class     – intersections are mostly on urban roads
  These terms are needed because road cells have no exposure of their own;
  without them the mean is misspecified and NB2 inflates α and distorts IRRs.

Reported effects are linear combinations of M1 coefficients (see EFFECTS).

Inference
---------
Cells are not independent: all road cells of a county × month × period ×
day-type × light × weather cell share one exposure, and weather spells and
holidays link cells within a month. Confidence intervals and Wald tests
therefore use cluster-robust (sandwich) covariance with year-month clusters
(36 clusters, small-sample corrected). Model-based and county × year-month
clustered standard errors are reported for comparison (se_comparison.csv).
Likelihood-ratio tests assume independence and are kept for model selection
only; hypothesis tests use the clustered Wald tests.
"""
from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.discrete.count_model import ZeroInflatedNegativeBinomialP
from statsmodels.discrete.discrete_model import NegativeBinomial
from statsmodels.tools.sm_exceptions import ConvergenceWarning, HessianInversionWarning

from config import (COUNTY_ORDER, DAYTYPE_ORDER, LIGHT_ORDER, OUT_TABLES, PERIOD_ORDER,
                    PROCESSED, RAIN_BANDS, ROAD_CLASS_ORDER, ROAD_FORM_ORDER,
                    WEATHER_ORDER, WET_ORDER)

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=HessianInversionWarning)

ORDERS = {
    "period": PERIOD_ORDER, "weather": WEATHER_ORDER, "light": LIGHT_ORDER,
    "road_form": ROAD_FORM_ORDER, "road_class": ROAD_CLASS_ORDER,
    "county": COUNTY_ORDER, "daytype": DAYTYPE_ORDER,
}
LABELS = {"period": "時段", "weather": "天候", "light": "光線", "road_form": "道路型態",
          "road_class": "道路類別", "county": "縣市", "daytype": "日別",
          "C(year)": "年度", "C(month)": "月份"}

CONTROLS = "county + daytype + C(year) + C(month)"
F_M0 = f"y ~ period + weather + light + road_form + road_class + {CONTROLS}"
STRUCT = " + period:daytype + county:road_class + county:road_form + road_form:road_class"
F_M1 = F_M0 + STRUCT
F_NOROAD = f"y ~ period + weather + light + {CONTROLS} + period:daytype"
INTERACTIONS = {          # label → (term, stratifying factor, its levels)
    "時段 × 天候": ("period:weather", "period", PERIOD_ORDER),
    "光線 × 天候": ("light:weather", "light", LIGHT_ORDER),
}


def T(var: str, level: str) -> str:
    return f"{var}[T.{level}]"


def I(a: str, b: str) -> str:
    return f"{a}:{b}"


def build_effects() -> list[tuple[str, str, dict[str, float]]]:
    """(group, level, {coefficient name: weight}) for every reported IRR."""
    eff = []
    for p in PERIOD_ORDER[1:]:
        eff.append(("時段（工作日；參考 日間離峰）", p, {T("period", p): 1}))
    for p in PERIOD_ORDER[1:]:
        eff.append(("時段（休假日；參考 日間離峰）", p,
                    {T("period", p): 1, I(T("period", p), T("daytype", "休假日")): 1}))
    eff.append(("天候（參考 無雨）", "雨", {T("weather", "雨"): 1}))
    for l in LIGHT_ORDER[1:]:
        eff.append(("光線（參考 日間）", l, {T("light", l): 1}))
    # road form on 市區道路, averaged over the two counties (log scale)
    for f in ROAD_FORM_ORDER[1:]:
        eff.append(("道路型態（市區道路；參考 直路）", f,
                    {T("road_form", f): 1, I(T("county", "新竹縣"), T("road_form", f)): 0.5}))
    # road class on 直路, averaged over the two counties
    for c in ROAD_CLASS_ORDER[1:]:
        eff.append(("道路類別（直路；參考 市區道路）", c,
                    {T("road_class", c): 1, I(T("county", "新竹縣"), T("road_class", c)): 0.5}))
    eff.append(("日別（日間離峰；參考 工作日）", "休假日", {T("daytype", "休假日"): 1}))
    return eff


EFFECTS = build_effects()


def prep(panel: pd.DataFrame, weather_levels=WEATHER_ORDER) -> pd.DataFrame:
    p = panel.copy()
    for col, order in ORDERS.items():
        if col in p:
            levels = weather_levels if col == "weather" else order
            p[col] = pd.Categorical(p[col], categories=levels)
    return p


# ------------------------------------------------------------------ fitting
def fit_poisson(formula, data, cov_type="nonrobust"):
    return smf.glm(formula, data, family=sm.families.Poisson(),
                   offset=np.log(data["exposure"])).fit(cov_type=cov_type)


def fit_nb(formula, data, start=None):
    mod = NegativeBinomial.from_formula(formula, data, exposure=data["exposure"],
                                        loglike_method="nb2")
    if start is None:
        pois = fit_poisson(formula, data)
        start = np.append(pois.params.to_numpy(), 0.05)
    # Newton is fastest but can diverge from a poor α start; fall back in turn
    for method, maxiter in (("newton", 100), ("bfgs", 3000), ("lbfgs", 5000), ("nm", 20000)):
        try:
            res = mod.fit(start_params=start, method=method, maxiter=maxiter, disp=False)
        except (np.linalg.LinAlgError, ValueError):
            continue
        if (np.isfinite(res.llf) and res.mle_retvals.get("converged", False)
                and np.all(np.isfinite(np.asarray(res.bse)))):
            return res
    raise RuntimeError(f"NB2 did not converge: {formula}")


def fit_zinb(nb_res, data):
    """ZINB (logit inflation with a constant only), started from the NB2 fit."""
    mod = ZeroInflatedNegativeBinomialP(
        nb_res.model.endog, nb_res.model.exog, exog_infl=np.ones((len(data), 1)),
        exposure=data["exposure"].to_numpy(), p=2, inflation="logit")
    start = np.concatenate([[-4.0], nb_res.params.to_numpy()])
    return mod.fit(start_params=start, method="bfgs", maxiter=5000, disp=False)


# ------------------------------------------------------------------ helpers
def cluster_cov(res, groups) -> np.ndarray:
    """Cluster-robust sandwich covariance H⁻¹ (Σ_g s_g s_gᵀ) H⁻¹ with the
    usual G/(G−1)·(N−1)/(N−K) small-sample correction."""
    params = np.asarray(res.params)
    S = np.asarray(res.model.score_obs(params))
    Hinv = np.linalg.pinv(-np.asarray(res.model.hessian(params)))
    g = pd.factorize(np.asarray(groups))[0]
    G = g.max() + 1
    Sg = np.zeros((G, S.shape[1]))
    np.add.at(Sg, g, S)
    n, k = S.shape
    return G / (G - 1) * (n - 1) / (n - k) * Hinv @ (Sg.T @ Sg) @ Hinv


def _names_beta_cov(res, cov=None):
    names = list(res.model.exog_names)
    beta = pd.Series(np.asarray(res.params)[: len(names)], index=names)
    V = np.asarray(res.cov_params()) if cov is None else np.asarray(cov)
    cov = pd.DataFrame(V[: len(names), : len(names)], index=names, columns=names)
    return names, beta, cov


def wald_block(res, cov, pattern) -> dict:
    """Joint Wald test that every coefficient whose name matches `pattern` is 0."""
    names, beta, V = _names_beta_cov(res, cov)
    terms = [n for n in names if pattern(n)]
    b = beta[terms].to_numpy()
    W = float(b @ np.linalg.solve(V.loc[terms, terms].to_numpy(), b))
    return {"chi2": W, "df": len(terms), "p_value": float(stats.chi2.sf(W, len(terms)))}


def lincom(res, weights: dict[str, float], cov=None) -> dict:
    names, beta, cov = _names_beta_cov(res, cov)
    c = pd.Series(0.0, index=names)
    for k, w in weights.items():
        if k in c.index:
            c[k] = w
    est = float(c @ beta)
    se = float(np.sqrt(c @ cov @ c))
    return {"IRR": np.exp(est), "CI_low": np.exp(est - 1.96 * se),
            "CI_high": np.exp(est + 1.96 * se), "p_value": 2 * stats.norm.sf(abs(est / se)),
            "se_log": se}


def effects_table(res, model: str, cov=None) -> pd.DataFrame:
    return pd.DataFrame([{"model": model, "group": g, "level": lev, **lincom(res, w, cov)}
                         for g, lev, w in EFFECTS])


def coef_table(res, model: str, cov=None) -> pd.DataFrame:
    names, beta, cov = _names_beta_cov(res, cov)
    se = np.sqrt(np.diag(cov))
    rows = []
    for (term, b), s in zip(beta.items(), se):
        if term == "Intercept":
            continue
        rows.append({"model": model, "term": term, "IRR": np.exp(b),
                     "CI_low": np.exp(b - 1.96 * s), "CI_high": np.exp(b + 1.96 * s),
                     "p_value": 2 * stats.norm.sf(abs(b / s))})
    return pd.DataFrame(rows)


def weather_rows(res, model: str, levels: list[str], cov=None) -> pd.DataFrame:
    return pd.DataFrame([{"model": model, "level": lev,
                          **lincom(res, {T("weather", lev): 1}, cov)} for lev in levels[1:]])


def rain_by_light(res, cov) -> dict[str, dict]:
    """Rain IRR in each light state from a model with light × weather."""
    out = {}
    for lev in LIGHT_ORDER:
        w = {T("weather", "雨"): 1}
        if lev != LIGHT_ORDER[0]:
            w[I(T("light", lev), T("weather", "雨"))] = 1
        out[lev] = lincom(res, w, cov)
    return out


def is_interaction(by: str):
    return lambda n: n.startswith(f"{by}[T.") and n.endswith(":weather[T.雨]")


def cameron_trivedi(y, mu):
    """H0: Var = μ vs H1: Var = μ + α μ² (auxiliary OLS without intercept)."""
    aux = ((y - mu) ** 2 - y) / mu
    ols = sm.OLS(aux, mu).fit()
    return float(ols.params[0]), float(ols.tvalues[0]), float(ols.pvalues[0] / 2)


def lr_test(restricted_llf, full_llf, df, boundary=False):
    lr = 2 * (full_llf - restricted_llf)
    p = stats.chi2.sf(lr, df)
    return lr, (0.5 * p if boundary else p)        # α = 0 lies on the boundary


def pred_count_freq(mu, alpha=None, kmax=12):
    """Expected number of cells with count k (last bin = k or more)."""
    ks = np.arange(kmax)
    if alpha is None:
        pmf = stats.poisson.pmf(ks[None, :], mu[:, None])
    else:
        n = 1.0 / alpha
        pmf = stats.nbinom.pmf(ks[None, :], n, n / (n + mu[:, None]))
    freq = pmf.sum(0)
    return np.append(freq, len(mu) - freq.sum())


def vuong(ll1, ll2, k1, k2):
    m = ll1 - ll2
    n = len(m)
    raw = np.sqrt(n) * m.mean() / m.std(ddof=1)
    bic = np.sqrt(n) * (m.mean() - (k1 - k2) * np.log(n) / (2 * n)) / m.std(ddof=1)
    return raw, 2 * stats.norm.sf(abs(raw)), bic, 2 * stats.norm.sf(abs(bic))


def comp_row(name, k, llf, n, y, mu, var):
    return {"model": name, "k": k, "logLik": llf, "AIC": -2 * llf + 2 * k,
            "BIC": -2 * llf + k * np.log(n),
            "Pearson_chi2_df": float(((y - mu) ** 2 / var).sum() / (n - k))}


# ------------------------------------------------------------------ main
CLUSTER = "ym"                     # year-month clusters (36)
SENS_PANELS = {                    # label → panel file (all with road dimensions)
    "排除颱風警報期間": "panel_main_notyphoon",
    "排除颱風與豪雨日": "panel_main_noextreme",
}
BREAKEVEN_R = [1.0, 0.95, 0.9, 0.8, 0.7, 0.6, 0.5]


def main() -> None:
    out: dict = {}
    panel = prep(pd.read_parquet(PROCESSED / "panel_main.parquet"))
    y = panel["y"].to_numpy()
    n = len(y)
    expo = panel["exposure"].to_numpy()
    groups = panel[CLUSTER]
    groups_cym = panel["county"].astype(str) + panel["ym"]
    out["n_clusters"] = int(groups.nunique())
    print(f"panel: {n:,} cells, {y.sum():,} accidents, {(y == 0).mean():.1%} zeros, "
          f"{out['n_clusters']} clusters")

    # ---- 1. Poisson (M0 = proposal's main effects; M1 = + structural terms)
    p0 = fit_poisson(F_M0, panel)
    p1 = fit_poisson(F_M1, panel)
    mu_p1 = p1.fittedvalues.to_numpy()
    ct = cameron_trivedi(y, mu_p1)
    out["poisson_M1"] = {"pearson_chi2_df": float(p1.pearson_chi2 / p1.df_resid),
                         "deviance_df": float(p1.deviance / p1.df_resid),
                         "cameron_trivedi": dict(zip(("alpha", "t", "p_one_sided"), ct))}
    print(f"Poisson M1: Pearson χ²/df = {out['poisson_M1']['pearson_chi2_df']:.3f}; "
          f"Cameron–Trivedi α = {ct[0]:.4f} (t = {ct[1]:.2f})")

    # ---- 2. NB2
    nb0 = fit_nb(F_M0, panel, start=np.append(p0.params.to_numpy(), 0.3))
    nb1 = fit_nb(F_M1, panel, start=np.append(p1.params.to_numpy(), 0.05))
    a0, a1 = float(nb0.params["alpha"]), float(nb1.params["alpha"])
    mu_nb1 = np.asarray(nb1.predict())
    lr_nb, p_nb = lr_test(p1.llf, nb1.llf, 1, boundary=True)
    out["nb_M1"] = {"alpha": a1, "alpha_CI": np.asarray(nb1.conf_int().loc["alpha"]).tolist(),
                    "LR_vs_poisson": lr_nb, "p": p_nb}
    out["nb_M0"] = {"alpha": a0}
    print(f"NB2: α(M0) = {a0:.3f}, α(M1) = {a1:.4f}; LR(Poisson→NB2, M1) = {lr_nb:.1f}, p = {p_nb:.2g}")
    V = {"nb1": cluster_cov(nb1, groups), "p1": cluster_cov(p1, groups),
         "nb0": cluster_cov(nb0, groups), "p0": cluster_cov(p0, groups)}

    # ---- 3. Zero inflation: ZINB on M1
    zinb = fit_zinb(nb1, panel)
    zp = np.asarray(zinb.params)
    pi0, a_z = 1 / (1 + np.exp(-zp[0])), zp[-1]
    lam = np.exp(nb1.model.exog @ zp[1:-1] + np.log(expo))
    p0_z = pi0 + (1 - pi0) * (1 + a_z * lam) ** (-1 / a_z)
    mu_z, var_z = (1 - pi0) * lam, (1 - pi0) * lam * (1 + lam * (pi0 + a_z))
    v = vuong(zinb.model.loglikeobs(zp), nb1.model.loglikeobs(nb1.params.to_numpy()),
              len(zp), len(nb1.params))
    out["zinb_M1"] = {"pi_inflate": float(pi0), "alpha": float(a_z),
                      "converged": bool(zinb.mle_retvals.get("converged", False)),
                      "vuong_z": v[0], "vuong_p": v[1], "vuong_bic_z": v[2], "vuong_bic_p": v[3]}
    print(f"ZINB: π = {pi0:.4f}; Vuong z = {v[0]:.2f} (p = {v[1]:.3f}), BIC-corrected {v[2]:.2f}")

    mu_p0 = p0.fittedvalues.to_numpy()
    mu_nb0 = np.asarray(nb0.predict())
    rows = [
        {**comp_row("M0 卜瓦松", len(p0.params), p0.llf, n, y, mu_p0, mu_p0),
         "alpha": np.nan, "pred_zeros": np.exp(-mu_p0).sum()},
        {**comp_row("M0 負二項", len(nb0.params), nb0.llf, n, y, mu_nb0, mu_nb0 + a0 * mu_nb0 ** 2),
         "alpha": a0, "pred_zeros": ((1 + a0 * mu_nb0) ** (-1 / a0)).sum()},
        {**comp_row("M1 卜瓦松", len(p1.params), p1.llf, n, y, mu_p1, mu_p1),
         "alpha": np.nan, "pred_zeros": np.exp(-mu_p1).sum()},
        {**comp_row("M1 負二項（主模型）", len(nb1.params), nb1.llf, n, y, mu_nb1,
                    mu_nb1 + a1 * mu_nb1 ** 2),
         "alpha": a1, "pred_zeros": ((1 + a1 * mu_nb1) ** (-1 / a1)).sum()},
        {**comp_row("M1 零膨脹負二項", len(zp), float(zinb.llf), n, y, mu_z, var_z),
         "alpha": float(a_z), "pred_zeros": float(p0_z.sum())},
    ]
    comp = pd.DataFrame(rows)
    comp["obs_zeros"] = int((y == 0).sum())
    comp.to_csv(OUT_TABLES / "model_comparison.csv", index=False, encoding="utf-8-sig")
    print(comp.round(3).to_string(index=False))

    kmax = 12
    freq = pd.DataFrame({
        "count": np.arange(kmax + 1),
        "observed": np.append(np.bincount(y, minlength=kmax)[:kmax], (y >= kmax).sum()),
        "M0_Poisson": pred_count_freq(mu_p0, None, kmax),
        "M0_NB2": pred_count_freq(mu_nb0, a0, kmax),
        "M1_Poisson": pred_count_freq(mu_p1, None, kmax),
        "M1_NB2": pred_count_freq(mu_nb1, a1, kmax),
    })
    freq.to_csv(OUT_TABLES / "count_frequency_fit.csv", index=False, encoding="utf-8-sig")

    # ---- 4. Reported effects (cluster-robust CIs) + standard-error comparison
    eff = pd.concat([effects_table(nb1, "NB2", V["nb1"]),
                     effects_table(p1, "Poisson", V["p1"]),
                     effects_table(nb0, "NB2 (M0)", V["nb0"]),
                     effects_table(p0, "Poisson (M0)", V["p0"]),
                     effects_table(nb1, "NB2 模型標準誤")])
    eff.to_csv(OUT_TABLES / "irr_effects.csv", index=False, encoding="utf-8-sig")
    pd.concat([coef_table(nb1, "NB2 (M1)", V["nb1"]), coef_table(p1, "Poisson (M1)", V["p1"])]
              ).to_csv(OUT_TABLES / "irr_coefficients_M1.csv", index=False, encoding="utf-8-sig")
    se_cmp = effects_table(nb1, "x")[["group", "level", "IRR"]].assign(
        se_model=effects_table(nb1, "x")["se_log"],
        se_cluster_ym=effects_table(nb1, "x", V["nb1"])["se_log"],
        se_cluster_county_ym=effects_table(nb1, "x", cluster_cov(nb1, groups_cym))["se_log"])
    se_cmp["ratio_ym"] = se_cmp["se_cluster_ym"] / se_cmp["se_model"]
    se_cmp["ratio_county_ym"] = se_cmp["se_cluster_county_ym"] / se_cmp["se_model"]
    se_cmp.to_csv(OUT_TABLES / "se_comparison.csv", index=False, encoding="utf-8-sig")
    out["se_inflation"] = {"median_ym": float(se_cmp["ratio_ym"].median()),
                           "max_ym": float(se_cmp["ratio_ym"].max()),
                           "median_county_ym": float(se_cmp["ratio_county_ym"].median())}
    print(eff[eff.model == "NB2"].round(3).to_string(index=False))
    print(f"cluster/model SE ratio: median {out['se_inflation']['median_ym']:.2f}, "
          f"max {out['se_inflation']['max_ym']:.2f}")

    # ---- 5. Model-selection LR tests; interactions with clustered Wald tests (H4)
    lr_rows = []
    lr, p = lr_test(p0.llf, p1.llf, len(p1.params) - len(p0.params))
    lr_rows.append({"test": "卜瓦松 M0 → M1（結構交互項）", "LR": lr,
                    "df": len(p1.params) - len(p0.params), "p_value": p})
    lr, p = lr_test(nb0.llf, nb1.llf, len(nb1.params) - len(nb0.params))
    lr_rows.append({"test": "負二項 M0 → M1（結構交互項）", "LR": lr,
                    "df": len(nb1.params) - len(nb0.params), "p_value": p})
    lr_rows.append({"test": "M1 卜瓦松 → 負二項（α = 0）", "LR": lr_nb, "df": 1, "p_value": p_nb})
    wald_rows, strata = [], []
    struct_terms = ["period:daytype", "county:road_class", "county:road_form",
                    "road_form:road_class"]
    for term in struct_terms:
        a_, b_ = term.split(":")
        w = wald_block(nb1, V["nb1"], lambda nm, a_=a_, b_=b_: nm.count(":") == 1
                       and nm.split(":")[0].startswith(f"{a_}[") and nm.split(":")[1].startswith(f"{b_}["))
        wald_rows.append({"test": f"結構項 {term}", **w})
    for label, (term, by, levels) in INTERACTIONS.items():
        nb_i = fit_nb(F_M1 + f" + {term}", panel)
        Vi = cluster_cov(nb_i, groups)
        df = len(nb_i.params) - len(nb1.params)
        lr, p = lr_test(nb1.llf, nb_i.llf, df)
        lr_rows.append({"test": f"負二項 M1 + {label}", "LR": lr, "df": df, "p_value": p})
        pi = fit_poisson(F_M1 + f" + {term}", panel)
        lrp, pp = lr_test(p1.llf, pi.llf, len(pi.params) - len(p1.params))
        lr_rows.append({"test": f"卜瓦松 M1 + {label}", "LR": lrp,
                        "df": len(pi.params) - len(p1.params), "p_value": pp})
        wald_rows.append({"test": f"負二項 M1 + {label}", **wald_block(nb_i, Vi, is_interaction(by))})
        for lev in levels:
            w = {T("weather", "雨"): 1}
            if lev != levels[0]:
                w[I(T(by, lev), T("weather", "雨"))] = 1
            strata.append({"by": label, "level": lev, **lincom(nb_i, w, Vi)})
        coef_table(nb_i, f"NB2 M1 + {label}", Vi).to_csv(
            OUT_TABLES / f"irr_interaction_{by}.csv", index=False, encoding="utf-8-sig")
        if by == "light":
            nb_light, V_light = nb_i, Vi
            r = lincom(nb_i, {I(T("light", "夜間"), T("weather", "雨")): 1}, Vi)
            r_m = lincom(nb_i, {I(T("light", "夜間"), T("weather", "雨")): 1})
            out["H4_night_x_rain"] = {"ratio_of_IRRs": r["IRR"], "CI": [r["CI_low"], r["CI_high"]],
                                      "p": r["p_value"], "p_model_se": r_m["p_value"],
                                      "LR": lr, "df": df, "LR_p": p,
                                      "wald_cluster": wald_rows[-1]}
        print(f"{label}: LR = {lr:.2f}, df = {df}, p = {p:.3g}; "
              f"clustered Wald χ² = {wald_rows[-1]['chi2']:.2f}, p = {wald_rows[-1]['p_value']:.3g}")
    lrt = pd.DataFrame(lr_rows)
    lrt.to_csv(OUT_TABLES / "lr_tests.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(wald_rows).to_csv(OUT_TABLES / "wald_tests_cluster.csv", index=False,
                                   encoding="utf-8-sig")
    pd.DataFrame(strata).to_csv(OUT_TABLES / "rain_irr_by_stratum.csv", index=False,
                                encoding="utf-8-sig")
    print(lrt.round(4).to_string(index=False))
    print(pd.DataFrame(wald_rows).round(4).to_string(index=False))

    # ---- 6. Sensitivity analyses for the weather effect
    sens = [weather_rows(nb1, "主模型 M1 負二項", WEATHER_ORDER, V["nb1"]),
            weather_rows(p1, "M1 卜瓦松", WEATHER_ORDER, V["p1"]),
            weather_rows(nb1, "M1 負二項（模型標準誤）", WEATHER_ORDER),
            weather_rows(nb0, "M0 負二項（無結構項）", WEATHER_ORDER, V["nb0"])]
    nr = prep(pd.read_parquet(PROCESSED / "panel_main_noroad.parquet"))
    m = fit_nb(F_NOROAD, nr)
    sens.append(weather_rows(m, "不含道路維度 負二項", WEATHER_ORDER, cluster_cov(m, nr[CLUSTER])))
    rb_levels = [lab for _, _, lab in RAIN_BANDS]
    rb = prep(pd.read_parquet(PROCESSED / "panel_rainband.parquet"), weather_levels=rb_levels)
    m = fit_nb(F_NOROAD, rb)
    sens.append(weather_rows(m, "降雨強度 負二項", rb_levels, cluster_cov(m, rb[CLUSTER])))
    wt = prep(pd.read_parquet(PROCESSED / "panel_wet3.parquet"), weather_levels=WET_ORDER)
    m = fit_nb(F_NOROAD, wt)
    sens.append(weather_rows(m, "雨後濕滑 負二項", WET_ORDER, cluster_cov(m, wt[CLUSTER])))
    pw = prep(pd.read_parquet(PROCESSED / "panel_policeweather.parquet"))
    m = fit_nb(F_NOROAD, pw)
    sens.append(weather_rows(m, "警方記錄天候（分子分母定義不一）", WEATHER_ORDER,
                             cluster_cov(m, pw[CLUSTER])))

    # whole-model sensitivity: typhoon hours and heavy-rain days excluded
    sens_eff = [effects_table(nb1, "主模型", V["nb1"])]
    light_rows = [{"model": "主模型", "light": k, **v}
                  for k, v in rain_by_light(nb_light, V_light).items()]
    out["sensitivity"] = {}
    for label, fname in SENS_PANELS.items():
        sp = prep(pd.read_parquet(PROCESSED / f"{fname}.parquet"))
        m = fit_nb(F_M1, sp)
        Vm = cluster_cov(m, sp[CLUSTER])
        sens.append(weather_rows(m, label, WEATHER_ORDER, Vm))
        sens_eff.append(effects_table(m, label, Vm))
        mi = fit_nb(F_M1 + " + light:weather", sp)
        Vmi = cluster_cov(mi, sp[CLUSTER])
        light_rows += [{"model": label, "light": k, **v}
                       for k, v in rain_by_light(mi, Vmi).items()]
        h4 = lincom(mi, {I(T("light", "夜間"), T("weather", "雨")): 1}, Vmi)
        out["sensitivity"][label] = {"n_accidents": int(sp["y"].sum()),
                                     "alpha": float(m.params["alpha"]),
                                     "H4_ratio": h4["IRR"], "H4_CI": [h4["CI_low"], h4["CI_high"]],
                                     "H4_p": h4["p_value"]}
        print(f"sensitivity {label}: {sp['y'].sum():,} accidents; night×rain {h4['IRR']:.3f} "
              f"({h4['CI_low']:.3f}–{h4['CI_high']:.3f})")
    sens_df = pd.concat(sens, ignore_index=True)
    sens_df.to_csv(OUT_TABLES / "sensitivity_weather.csv", index=False, encoding="utf-8-sig")
    pd.concat(sens_eff).to_csv(OUT_TABLES / "sensitivity_effects.csv", index=False,
                               encoding="utf-8-sig")
    pd.DataFrame(light_rows).to_csv(OUT_TABLES / "sensitivity_rain_by_light.csv", index=False,
                                    encoding="utf-8-sig")
    print(sens_df.round(3).to_string(index=False))

    # ---- 7. Break-even: how much would riding have to fall in rain?
    # per-rider IRR = (rate IRR) / r, where r = riders in a rain hour / riders in a dry hour.
    # r is anchored on the quasi-induced exposure estimate of the motorcycles' share of
    # traffic in rain (exposure_qie.py); it equals r if total traffic does not change.
    q = pd.read_csv(OUT_TABLES / "qie_moto_share.csv").set_index("light")

    def per_rider_ci(r, qq):
        se1 = (np.log(r["CI_high"]) - np.log(r["CI_low"])) / (2 * 1.96)
        se2 = (np.log(qq["share_ratio_high"]) - np.log(qq["share_ratio_low"])) / (2 * 1.96)
        est, se = np.log(r["IRR"] / qq["share_ratio"]), np.hypot(se1, se2)
        return np.exp(est - 1.96 * se), np.exp(est + 1.96 * se)

    rbl = rain_by_light(nb_light, V_light)
    rain_rows = [("全部", lincom(nb1, {T("weather", "雨"): 1}, V["nb1"]), q.loc["全部"]),
                 ("日間", rbl["日間"], q.loc["日間"]), ("夜間", rbl["夜間"], q.loc["天黑"])]
    be = []
    for lab, r, qq in rain_rows:
        row = {"stratum": lab, "rate_IRR": r["IRR"], "CI_low": r["CI_low"], "CI_high": r["CI_high"],
               "qie_share_ratio": qq["share_ratio"], "qie_low": qq["share_ratio_low"],
               "qie_high": qq["share_ratio_high"],
               "per_rider_IRR_qie": r["IRR"] / qq["share_ratio"],
               # CI combining both estimates (log scale, treated as independent)
               **dict(zip(("per_rider_low", "per_rider_high"), per_rider_ci(r, qq))),
               "r_breakeven_point": r["IRR"],      # per-rider IRR > 1 when r < this
               "r_breakeven_significant": r["CI_low"]}
        for rr in BREAKEVEN_R:
            row[f"per_rider_IRR_r{rr:.2f}"] = r["IRR"] / rr
        be.append(row)
    be = pd.DataFrame(be)
    be.to_csv(OUT_TABLES / "rain_exposure_breakeven.csv", index=False, encoding="utf-8-sig")
    print(be.round(3).to_string(index=False))

    # ---- 8. Save
    out["n_cells"], out["n_accidents"] = n, int(y.sum())
    out["formula_M0"], out["formula_M1"] = F_M0, F_M1
    (OUT_TABLES / "model_results.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2, default=float))
    (OUT_TABLES / "summary_M1_nb2.txt").write_text(str(nb1.summary()))
    (OUT_TABLES / "summary_M1_poisson.txt").write_text(str(p1.summary()))


if __name__ == "__main__":
    main()
