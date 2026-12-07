"""Paired single-store A/B statistical analysis (McNemar exact test, bootstrap 95% CI, Bayesian P(B > A))."""

from __future__ import annotations

import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def load_paired_sessions(sessions_path: str | Path) -> tuple[list[dict[str, Any]], list[dict[str, dict[str, Any]]]]:
    rows = [
        json.loads(line)
        for line in Path(sessions_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    valid = [r for r in rows if not str(r.get("end", "")).startswith(("error", "model_error", "budget"))]
    grouped: dict[tuple[int, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in valid:
        grouped[(int(r["trial"]), str(r["agent_id"]))][str(r["arm"])] = r
    pairs = [arms for arms in grouped.values() if "control" in arms and "treatment" in arms]
    return rows, pairs


def mcnemar_exact(only_control: int, only_treatment: int) -> float:
    """Exact two-sided binomial McNemar p-value on discordant pairs."""
    n = only_control + only_treatment
    if n == 0:
        return 1.0
    k = min(only_control, only_treatment)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2**n))


def bayesian_prob_better(k_ctrl: int, n_ctrl: int, k_treat: int, n_treat: int, draws: int = 20_000, seed: int = 0) -> float:
    rng = random.Random(seed)
    wins = sum(
        rng.betavariate(1 + k_treat, 1 + n_treat - k_treat) > rng.betavariate(1 + k_ctrl, 1 + n_ctrl - k_ctrl)
        for _ in range(draws)
    )
    return wins / draws


def paired_bootstrap_ci(diffs: list[int], resamples: int = 10_000, seed: int = 0) -> tuple[float, float]:
    if not diffs:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples))
    return (means[int(0.025 * resamples)], means[int(0.975 * resamples) - 1])


def summarize_pairs(pairs: list[dict[str, dict[str, Any]]], resamples: int = 10_000, seed: int = 0) -> dict[str, Any]:
    n = len(pairs)
    if n == 0:
        return {"pairs": 0}
    ctrl = [int(bool(p["control"]["a2c"])) for p in pairs]
    treat = [int(bool(p["treatment"]["a2c"])) for p in pairs]
    diffs = [t - c for c, t in zip(ctrl, treat)]
    only_ctrl = sum(1 for c, t in zip(ctrl, treat) if c and not t)
    only_treat = sum(1 for c, t in zip(ctrl, treat) if t and not c)
    lo, hi = paired_bootstrap_ci(diffs, resamples=resamples, seed=seed)
    p_val = mcnemar_exact(only_ctrl, only_treat)
    prob = bayesian_prob_better(sum(ctrl), n, sum(treat), n, seed=seed)
    verdict = "helped" if lo > 0 else ("hurt" if hi < 0 else "no clear effect")
    return {
        "pairs": n,
        "a2c_control": round(sum(ctrl) / n, 4),
        "a2c_treatment": round(sum(treat) / n, 4),
        "diff": round(sum(diffs) / n, 4),
        "ci95": [round(lo, 4), round(hi, 4)],
        "only_control_added": only_ctrl,
        "only_treatment_added": only_treat,
        "mcnemar_p": round(p_val, 4),
        "p_treatment_better": round(prob, 4),
        "verdict": verdict,
    }


def evaluate_single_ab(
    sessions_path: str | Path,
    *,
    bootstrap_resamples: int = 10_000,
    seed: int = 0,
) -> dict[str, Any]:
    """Compute complete paired A/B statistics and per-cohort readouts from sessions.jsonl."""
    rows, pairs = load_paired_sessions(sessions_path)
    out: dict[str, Any] = {
        "sessions_total": len(rows),
        "sessions_errored": sum(str(r.get("end", "")).startswith(("error", "model_error", "budget")) for r in rows),
        "total_cost_usd": round(sum(float(r.get("cost_usd") or 0.0) for r in rows), 5),
        **summarize_pairs(pairs, resamples=bootstrap_resamples, seed=seed),
        "by_cohort": {},
    }
    cohorts = sorted({str(p["control"].get("cohort", "default")) for p in pairs})
    for coh in cohorts:
        sub = [p for p in pairs if str(p["control"].get("cohort", "default")) == coh]
        out["by_cohort"][coh] = summarize_pairs(sub, resamples=bootstrap_resamples, seed=seed)
    for arm in ("control", "treatment"):
        rs = [p[arm] for p in pairs]
        out[f"ended_{arm}"] = dict(Counter(r.get("termination_reason") or r.get("end") for r in rs).most_common())
        out[f"mean_steps_{arm}"] = round(sum(int(r.get("steps", 0)) for r in rs) / max(len(rs), 1), 2)
    return out
