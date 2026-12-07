"""Multi-shop SimGym benchmark evaluation against observed human ΔA2C shifts (v1 Feb & v2 May)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import betaln


def exact_beta_prob_greater(k_c: int, n_c: int, k_t: int, n_t: int) -> float:
    """Exact posterior P(p_t > p_c) under independent Beta(1, 1) priors."""
    a1, b1, a2, b2 = 1 + k_t, 1 + n_t - k_t, 1 + k_c, 1 + n_c - k_c
    i = np.arange(a1)
    return float(np.exp(betaln(a2 + i, b1 + b2) - np.log(b1 + i) - betaln(1 + i, b1) - betaln(a2, b2)).sum())


def alignment_bootstrap_ci(human: np.ndarray, agent: np.ndarray, resamples: int = 10_000, seed: int = 0) -> list[float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(human), (resamples, len(human)))
    vals = (np.sign(human[idx]) == np.sign(agent[idx])).mean(axis=1)
    return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]


def pearson_fisher_ci(r: float, n: int) -> list[float]:
    if n <= 3 or not np.isfinite(r):
        return [float("nan"), float("nan")]
    r_clip = float(np.clip(r, -0.999999, 0.999999))
    z = np.arctanh(r_clip)
    se = 1.0 / np.sqrt(n - 3)
    return [round(float(np.tanh(z - 1.96 * se)), 4), round(float(np.tanh(z + 1.96 * se)), 4)]


def evaluate_multi_shop(
    sessions_paths: list[str | Path],
    human_shifts_path: str | Path,
    *,
    target_cohort: str | None = None,
    bootstrap_resamples: int = 10_000,
    seed: int = 0,
) -> dict[str, Any]:
    """Compare simulated ΔA2C against real human ΔA2C across multiple shops."""
    rows = []
    for sp in sessions_paths:
        p = Path(sp)
        if p.exists():
            rows.extend(json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip())
    df = pd.DataFrame(rows)
    if df.empty:
        return {"shops": 0}

    ok = df[~df["end"].astype(str).str.startswith(("error", "model_error", "budget"))]
    both = ok.groupby(["shop_id", "trial", "agent_id"])["arm"].transform("nunique") == 2
    ok = ok[both]
    if target_cohort:
        ok = ok[ok["cohort"] == target_cohort]

    g = ok.groupby(["shop_id", "trial", "arm"])["a2c"].agg(["sum", "count"]).unstack("arm")
    shifts = pd.DataFrame(
        {
            "k_c": g[("sum", "control")],
            "n_c": g[("count", "control")],
            "k_t": g[("sum", "treatment")],
            "n_t": g[("count", "treatment")],
        }
    ).reset_index()
    shifts["delta"] = shifts["k_t"] / shifts["n_t"] - shifts["k_c"] / shifts["n_c"]
    per_shop = (
        shifts.groupby("shop_id")
        .agg(delta=("delta", "mean"), k_c=("k_c", "sum"), n_c=("n_c", "sum"), k_t=("k_t", "sum"), n_t=("n_t", "sum"))
        .reset_index()
    )

    human = pd.read_csv(human_shifts_path)
    merged = per_shop.merge(human, on="shop_id")
    if merged.empty:
        return {"shops": 0}

    x = merged["human_delta"].to_numpy(dtype=float)
    y = merged["delta"].to_numpy(dtype=float)
    r = float(stats.pearsonr(x, y)[0]) if len(merged) > 2 and x.std() > 0 and y.std() > 0 else float("nan")
    slope = float(np.polyfit(x, y, 1)[0]) if len(merged) > 2 and x.std() > 0 else float("nan")
    probs = np.array(
        [exact_beta_prob_greater(int(r_.k_c), int(r_.n_c), int(r_.k_t), int(r_.n_t)) for r_ in merged.itertuples()]
    )
    align_prob = float(np.where(x > 0, probs, 1.0 - probs).mean())

    return {
        "shops": len(merged),
        "target_cohort": target_cohort or "all",
        "sign_alignment": round(float((np.sign(x) == np.sign(y)).mean()), 4),
        "alignment_ci95": alignment_bootstrap_ci(x, y, resamples=bootstrap_resamples, seed=seed),
        "pearson_r": round(r, 4) if np.isfinite(r) else None,
        "pearson_ci95": pearson_fisher_ci(r, len(merged)),
        "slope_agent_on_human": round(slope, 4) if np.isfinite(slope) else None,
        "bayesian_alignment_prob": round(align_prob, 4),
    }
