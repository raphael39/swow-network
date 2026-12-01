"""Regression models on the per-token table (`data/processed/model_en.parquet`).

    log_ffd_c, log_gd_c   linear mixed model (statsmodels MixedLM, REML), random intercept per
                          SWOW word (`swow_node`), unweighted: every token counts once whatever its
                          number of valid readers
    skipping              binomial GLM on n_skipped out of n_readers (counts), standard errors clustered by
                          SWOW word (statsmodels has no frequentist binomial mixed model)

Predictors: `switch` and `repetition` (0/1) and the standardised continuous predictors
(`CONTINUOUS`, suffix `_z`): surprisal, Zipf frequency, word length, association strength
previous -> current, and log in-degree. In-degree is logged first because it is very skewed
(0 to about 1,000, median 62).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import patsy
import polars as pl
import statsmodels.api as sm
import statsmodels.formula.api as smf

CONTINUOUS = ["surprisal_context", "zipf_frequency", "word_length", "assoc_strength", "log_degree"]
PREDICTORS = ["switch", "repetition", *(f"{c}_z" for c in CONTINUOUS)]
DURATION_OUTCOMES = ["log_ffd_c", "log_gd_c"]


def prepare(model_table: pl.DataFrame) -> pd.DataFrame:
    """Add log_degree and the standardised `_z` columns; return a pandas frame for statsmodels."""
    df = model_table.with_columns(log_degree=(pl.col("degree") + 1).log())
    # surprisal_sentence is standardised too, for the robustness check that swaps it in
    df = df.with_columns(
        ((pl.col(c) - pl.col(c).mean()) / pl.col(c).std()).alias(f"{c}_z") for c in [*CONTINUOUS, "surprisal_sentence"]
    )
    binary = [c for c in ("switch", "repetition", "new_sentence") if c in df.columns]
    return df.with_columns(pl.col(binary).cast(pl.Int64)).to_pandas()


def formula(outcome: str, predictors: list[str] | None = None) -> str:
    return f"{outcome} ~ " + " + ".join(predictors or PREDICTORS)


def fit_duration(data: pd.DataFrame, outcome: str, predictors: list[str] | None = None):
    """Linear mixed model with a random intercept per SWOW word, on tokens where `outcome` is not null."""
    rows = data.dropna(subset=[outcome])
    model = smf.mixedlm(formula(outcome, predictors), rows, groups=rows["swow_node"])
    # The gradient optimisers are unreliable on these data: lbfgs (statsmodels' default) stopped at a
    # zero word variance with an infinite likelihood, bfgs did not converge for gaze duration. So fit
    # with two derivative-free optimisers and require them to agree.
    fits = [model.fit(reml=True, method=[method]) for method in ("powell", "nm")]
    best = max(fits, key=lambda r: r.llf)
    agree = abs(fits[0].llf - fits[1].llf) < 0.1 and np.allclose(fits[0].fe_params, fits[1].fe_params, atol=1e-3)
    if not (all(r.converged for r in fits) and np.isfinite(best.llf) and agree):
        raise RuntimeError(f"{outcome}: mixed model fits disagree or failed (llf {[r.llf for r in fits]})")
    return best


def fit_skipping(data: pd.DataFrame, predictors: list[str] | None = None):
    """Binomial GLM on the share of readers who skipped, SEs clustered by SWOW word."""
    exog = patsy.dmatrix(formula("skip_rate", predictors).split("~")[1], data, return_type="dataframe")
    endog = np.column_stack([data["n_skipped"], data["n_readers"] - data["n_skipped"]])
    model = sm.GLM(endog, exog, family=sm.families.Binomial())
    groups = pd.factorize(data["swow_node"])[0]
    return model.fit(cov_type="cluster", cov_kwds={"groups": groups})


def coefficients(result, outcome: str) -> pl.DataFrame:
    """Fixed effects as a table: outcome, term, estimate, se, z, p, 95% CI."""
    ci = result.conf_int()
    terms = [t for t in result.params.index if t != "Group Var"]
    return pl.DataFrame({
        "outcome": outcome,
        "term": terms,
        "estimate": [result.params[t] for t in terms],
        "se": [result.bse[t] for t in terms],
        "z": [result.tvalues[t] for t in terms],
        "p": [result.pvalues[t] for t in terms],
        "ci_low": [ci.loc[t, 0] for t in terms],
        "ci_high": [ci.loc[t, 1] for t in terms],
    })


def percent(log_estimate: float) -> float:
    """A coefficient on a log scale as a % change in milliseconds."""
    return 100 * (np.exp(log_estimate) - 1)


def vif(data: pd.DataFrame, predictors: list[str] | None = None) -> pl.DataFrame:
    """Variance inflation factor per predictor (computed with an intercept)."""
    from statsmodels.stats.outliers_influence import variance_inflation_factor

    predictors = predictors or PREDICTORS
    exog = sm.add_constant(data[predictors].astype(float))
    return pl.DataFrame({
        "term": predictors,
        "vif": [variance_inflation_factor(exog.values, i + 1) for i in range(len(predictors))],
    })


def fit_weighted(data: pd.DataFrame, outcome: str, predictors: list[str] | None = None):
    """Sensitivity check: least squares weighted by the number of valid readers, SEs clustered by SWOW word."""
    rows = data.dropna(subset=[outcome])
    model = smf.wls(formula(outcome, predictors), rows, weights=rows["n_valid"])
    groups = pd.factorize(rows["swow_node"])[0]
    return model.fit(cov_type="cluster", cov_kwds={"groups": groups})
