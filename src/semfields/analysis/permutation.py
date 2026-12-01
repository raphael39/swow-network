"""Hypothesis 2: do the real communities predict reading better than random communities?

Residual-based permutation test:

1. Fit the controls-only model once (ordinary least squares: repetition, surprisal, frequency,
   length, association strength, log in-degree) and keep the residuals: the part of the reading
   time the controls do not explain.
2. Statistic: mean residual of switches minus mean residual of stays (the switch effect after
   the controls, in log units).
3. Null distribution: shuffle the community labels over all SWOW words of the partition, which
   keeps the number and sizes of the communities, recompute every token's switch value and the
   statistic. Repeat `n_perm` times.

The p value is the share of random partitions with a statistic at least as large as the real one
(one-sided: switches are slower) with the usual +1 correction. The same shuffles give the null
distribution of the stay rate, which shows whether the real communities group neighbouring words
more than chance does.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import polars as pl
import statsmodels.formula.api as smf

from semfields.analysis import models

CONTROLS = [p for p in models.PREDICTORS if p != "switch"]


def control_residuals(data: pd.DataFrame, outcome: str, controls: list[str] | None = None) -> pd.DataFrame:
    """Rows with a non-null outcome and `resid`: residual of the controls-only least-squares model."""
    rows = data.dropna(subset=[outcome]).copy()
    rows["resid"] = smf.ols(models.formula(outcome, controls or CONTROLS), rows).fit().resid
    return rows


def switch_effect(resid: np.ndarray, switch: np.ndarray) -> np.ndarray:
    """Mean residual of switches minus stays; `switch` may be 2-d (one permutation per row)."""
    switch = np.atleast_2d(switch).astype(float)
    n_switch = switch.sum(axis=1)
    sum_switch = switch @ resid
    return sum_switch / n_switch - (resid.sum() - sum_switch) / (len(resid) - n_switch)


def permutation_test(
    rows: pd.DataFrame, partition: pl.DataFrame, n_perm: int = 10_000, seed: int = 0, batch: int = 1_000,
) -> dict:
    """Real statistic, null distribution and p values for one outcome and token set."""
    nodes = partition["swow_node"].to_list()
    labels = partition["community"].to_numpy()
    index = {node: i for i, node in enumerate(nodes)}
    current = np.array([index[n] for n in rows["swow_node"]])
    previous = np.array([index[n] for n in rows["prev_node"]])
    resid = rows["resid"].to_numpy()

    real_switch = labels[current] != labels[previous]
    assert (real_switch == rows["switch"].to_numpy().astype(bool)).all(), "partition does not match the switch table"
    observed = float(switch_effect(resid, real_switch)[0])

    rng = np.random.default_rng(seed)
    null_effect, null_stay = [], []
    for start in range(0, n_perm, batch):
        shuffled = np.stack([rng.permutation(labels) for _ in range(min(batch, n_perm - start))])
        switch = shuffled[:, current] != shuffled[:, previous]
        null_effect.append(switch_effect(resid, switch))
        null_stay.append(1 - switch.mean(axis=1))
    null_effect, null_stay = np.concatenate(null_effect), np.concatenate(null_stay)
    stay = 1 - real_switch.mean()
    return {
        "n_tokens": len(rows),
        "observed": observed,
        "null_mean": float(null_effect.mean()),
        "null_sd": float(null_effect.std()),
        "p_one_sided": float(((null_effect >= observed).sum() + 1) / (n_perm + 1)),
        "p_two_sided": float(((np.abs(null_effect - null_effect.mean()) >= abs(observed - null_effect.mean())).sum() + 1)
                             / (n_perm + 1)),
        "stay_rate": float(stay),
        "null_stay_mean": float(null_stay.mean()),
        "p_stay": float(((null_stay >= stay).sum() + 1) / (n_perm + 1)),
        "null_effect": null_effect,
    }
