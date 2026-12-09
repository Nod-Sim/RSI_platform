"""Behavioral A/B convergence gate for Spec Kit workflows (`rsi-ab gate`).

Computes Shopify SimGym session-quality metrics, paired A/B statistics, between-trial
self-consistency, optional multi-shop human alignment, and emits a deterministic
`ship | iterate | rollback | underpowered | error` verdict plus discordant trace excerpts.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .multi_shop import evaluate_multi_shop
from .single_ab import evaluate_single_ab


def _session_quality(df: pd.DataFrame, traces_dir: Path) -> dict[str, Any]:
    """SimGym v1 Table 3 behavioral quality + URL revisit incoherence."""
    n = len(df)
    if n == 0:
        return {
            "sessions": 0,
            "goal_reached_rate": 0.0,
            "timeout_rate": 0.0,
            "loop_rate": 0.0,
            "error_rate": 0.0,
            "avg_steps": 0.0,
            "sd_steps": 0.0,
            "url_revisit_share": None,
        }

    ends = df["end"].astype(str)
    revisit_shares: list[float] = []
    if traces_dir.exists():
        for row in df.itertuples():
            tf = traces_dir / f"t{row.trial}_{row.arm}_{row.agent_id}.json"
            if not tf.exists():
                continue
            try:
                trace = json.loads(tf.read_text(encoding="utf-8")).get("trace", [])
            except (OSError, json.JSONDecodeError):
                continue
            urls = [s.get("url", "") for s in trace if s.get("url")]
            if len(urls) > 1:
                revisit_shares.append(1.0 - len(set(urls)) / len(urls))

    return {
        "sessions": int(n),
        "goal_reached_rate": round(float(df["goal_reached"].mean()), 4) if "goal_reached" in df else 0.0,
        "timeout_rate": round(float((ends.isin(["step_limit", "time_limit"])).mean()), 4),
        "loop_rate": round(float((ends == "loop").mean()), 4),
        "error_rate": round(float(ends.str.startswith(("error", "model_error", "budget")).mean()), 4),
        "avg_steps": round(float(df["steps"].mean()), 2) if "steps" in df else 0.0,
        "sd_steps": round(float(df["steps"].std(ddof=1)), 2) if ("steps" in df and n > 1) else 0.0,
        "url_revisit_share": round(float(np.mean(revisit_shares)), 4) if revisit_shares else None,
    }


def _trial_consistency(df: pd.DataFrame) -> dict[str, Any]:
    """SimGym v1 Sec. 4.1 between-trial sign agreement & per-agent ΔA2C Pearson r."""
    ok = df[~df["end"].astype(str).str.startswith(("error", "model_error", "budget"))]
    trials = sorted(int(t) for t in ok["trial"].unique()) if not ok.empty else []
    per_trial: dict[str, float] = {}
    for t in trials:
        g = ok[ok["trial"] == t]
        c = g[g["arm"] == "control"]
        tr = g[g["arm"] == "treatment"]
        if len(c) and len(tr):
            per_trial[f"trial_{t}_delta"] = round(float(tr["a2c"].mean() - c["a2c"].mean()), 4)

    out: dict[str, Any] = {"trials": len(trials), "per_trial_delta": per_trial}
    if len(trials) >= 2:
        t1, t2 = trials[0], trials[1]
        d1 = per_trial.get(f"trial_{t1}_delta")
        d2 = per_trial.get(f"trial_{t2}_delta")
        if d1 is not None and d2 is not None:
            out["sign_agreement"] = bool(np.sign(d1) == np.sign(d2) and d1 != 0)
        piv = ok.pivot_table(index=["agent_id", "trial"], columns="arm", values="a2c", aggfunc="first").reset_index()
        if {"control", "treatment"} <= set(piv.columns):
            piv["delta"] = piv["treatment"].astype(float) - piv["control"].astype(float)
            s1 = piv[piv["trial"] == t1].set_index("agent_id")["delta"]
            s2 = piv[piv["trial"] == t2].set_index("agent_id")["delta"]
            common = s1.index.intersection(s2.index)
            if len(common) > 2 and s1.loc[common].std() > 0 and s2.loc[common].std() > 0:
                out["per_agent_pearson_r"] = round(float(np.corrcoef(s1.loc[common], s2.loc[common])[0, 1]), 4)
            else:
                out["per_agent_pearson_r"] = None
    return out


def _discordant_excerpts(rows: list[dict[str, Any]], max_items: int = 10) -> list[dict[str, Any]]:
    by: dict[tuple[int, str], dict[str, dict[str, Any]]] = {}
    for r in rows:
        if str(r.get("end", "")).startswith(("error", "model_error", "budget")):
            continue
        by.setdefault((int(r["trial"]), str(r["agent_id"])), {})[str(r["arm"])] = r
    out: list[dict[str, Any]] = []
    for (trial, aid), arms in sorted(by.items()):
        if "control" in arms and "treatment" in arms and bool(arms["control"]["a2c"]) != bool(arms["treatment"]["a2c"]):
            c, t = arms["control"], arms["treatment"]
            out.append(
                {
                    "trial": trial,
                    "agent_id": aid,
                    "cohort": str(c.get("cohort", "default")),
                    "direction": "only_treatment" if t["a2c"] else "only_control",
                    "control_reason": c.get("termination_reason") or c.get("end"),
                    "control_explanation": str(c.get("explanation", ""))[:260],
                    "treatment_reason": t.get("termination_reason") or t.get("end"),
                    "treatment_explanation": str(t.get("explanation", ""))[:260],
                }
            )
            if len(out) >= max_items:
                break
    return out


def evaluate_gate(
    run_dir: str | Path,
    *,
    min_pairs: int = 60,
    max_error_rate: float = 0.10,
    max_failure_rate: float = 0.25,
    bootstrap_resamples: int = 10_000,
    human_shifts_path: str | Path | None = None,
    target_cohort: str | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """Evaluate a completed `rsi-ab` run as a Spec Kit behavioral convergence gate."""
    rdir = Path(run_dir)
    sessions_path = rdir / "sessions.jsonl"
    if not sessions_path.exists():
        raise FileNotFoundError(f"No sessions.jsonl found in {rdir}")

    rows = [json.loads(l) for l in sessions_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    df = pd.DataFrame(rows)
    ab = evaluate_single_ab(sessions_path, bootstrap_resamples=bootstrap_resamples, seed=seed)
    quality = _session_quality(df, rdir / "traces")
    consistency = _trial_consistency(df) if not df.empty else {"trials": 0, "per_trial_delta": {}}
    discordant = _discordant_excerpts(rows)

    pairs = int(ab.get("pairs", 0))
    ci = ab.get("ci95") or [0.0, 0.0]
    lo, hi = float(ci[0]), float(ci[1])
    p_better = float(ab.get("p_treatment_better", 0.5))

    if pairs == 0 or quality["error_rate"] > max_error_rate or (quality["timeout_rate"] + quality["loop_rate"]) > max_failure_rate:
        verdict = "error"
        rationale = (
            f"Simulation reliability failed gate (pairs={pairs}, error_rate={quality['error_rate']:.1%}, "
            f"timeout+loop={(quality['timeout_rate'] + quality['loop_rate']):.1%}). Fix browser/runner issues before deciding."
        )
    elif lo > 0 and p_better >= 0.95:
        verdict = "ship"
        rationale = (
            f"Treatment increased A2C by {ab['diff']:+.1%} (95% CI [{lo:+.1%}, {hi:+.1%}], "
            f"Bayesian P(B>A)={p_better:.1%}, McNemar p={ab['mcnemar_p']:.4f}) over {pairs} pairs."
        )
    elif hi < 0 and p_better <= 0.05:
        verdict = "rollback"
        rationale = (
            f"Treatment hurt A2C by {ab['diff']:+.1%} (95% CI [{lo:+.1%}, {hi:+.1%}], "
            f"Bayesian P(B>A)={p_better:.1%}, McNemar p={ab['mcnemar_p']:.4f}) over {pairs} pairs."
        )
    elif pairs < min_pairs:
        verdict = "underpowered"
        rationale = (
            f"Only {pairs} valid pairs (< min_pairs={min_pairs}) and 95% CI [{lo:+.1%}, {hi:+.1%}] crosses 0. "
            f"Increase n_agents/trials before making a ship/rollback decision."
        )
    else:
        verdict = "iterate"
        rationale = (
            f"No statistically clear shift over {pairs} pairs (ΔA2C={ab['diff']:+.1%}, 95% CI [{lo:+.1%}, {hi:+.1%}], "
            f"P(B>A)={p_better:.1%}). Inspect discordant shopper traces to refine the UI change or drop it."
        )

    result: dict[str, Any] = {
        "verdict": verdict,
        "rationale": rationale,
        "run_dir": str(rdir),
        "single_ab": ab,
        "session_quality": quality,
        "trial_consistency": consistency,
        "discordant_excerpts": discordant,
    }
    if human_shifts_path:
        result["human_benchmark"] = evaluate_multi_shop(
            [sessions_path],
            human_shifts_path,
            target_cohort=target_cohort,
            bootstrap_resamples=bootstrap_resamples,
            seed=seed,
        )
    return result


def render_gate_md(gate: dict[str, Any]) -> str:
    """Render a concise Markdown behavioral gate summary for `.specify/experiments/<slug>/gate.md`."""
    ab = gate["single_ab"]
    q = gate["session_quality"]
    c = gate["trial_consistency"]
    ci = ab.get("ci95") or [0.0, 0.0]

    revisit_val = q["url_revisit_share"]
    revisit_str = f"{revisit_val:.1%}" if revisit_val is not None else "N/A"
    lines = [
        f"# Behavioral A/B Gate Verdict: `{gate['verdict'].upper()}`",
        "",
        f"> **Summary:** {gate['rationale']}",
        "",
        "## SimGym Paired A/B Metrics",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Valid pairs | {ab.get('pairs', 0)} (errored sessions: {ab.get('sessions_errored', 0)}) |",
        f"| Control A2C (A) | {ab.get('a2c_control', 0.0):.1%} |",
        f"| Treatment A2C (B) | {ab.get('a2c_treatment', 0.0):.1%} |",
        f"| ΔA2C (B − A) | {ab.get('diff', 0.0):+.1%} (95% CI [{ci[0]:+.1%}, {ci[1]:+.1%}]) |",
        f"| Bayesian P(B > A) | {ab.get('p_treatment_better', 0.5):.3f} |",
        f"| Exact McNemar p-value | {ab.get('mcnemar_p', 1.0):.4f} |",
        f"| Discordant pairs (only A / only B) | {ab.get('only_control_added', 0)} / {ab.get('only_treatment_added', 0)} |",
        f"| Between-trial sign agreement | {c.get('sign_agreement', 'N/A (need >=2 trials)')} |",
        f"| Between-trial per-agent Pearson r | {c.get('per_agent_pearson_r', 'N/A')} |",
        "",
        "## Session Behavioral Quality (SimGym Table 3)",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Goal Reached | {q['goal_reached_rate']:.1%} |",
        f"| Step/Time Limit Timeout | {q['timeout_rate']:.1%} |",
        f"| Stuck in Loop | {q['loop_rate']:.1%} |",
        f"| Avg Journey Length | {q['avg_steps']:.2f} ± {q['sd_steps']:.2f} steps |",
        f"| URL Revisit Share | {revisit_str} |",
        "",
    ]

    if "human_benchmark" in gate:
        hb = gate["human_benchmark"]
        lines += [
            "## Multi-Shop Human Alignment",
            "",
            f"- **Sign Alignment:** {hb.get('sign_alignment', 0.0):.1%} (95% CI {hb.get('alignment_ci95')})",
            f"- **Pearson r:** {hb.get('pearson_r')} (95% CI {hb.get('pearson_ci95')})",
            f"- **Slope (agent on human):** {hb.get('slope_agent_on_human')}",
            f"- **Bayesian Alignment Prob:** {hb.get('bayesian_alignment_prob')}",
            "",
        ]

    if gate["discordant_excerpts"]:
        lines += ["## Discordant Shopper Excerpts (Why Behavior Flipped)", ""]
        for d in gate["discordant_excerpts"]:
            lines.append(
                f"- **t{d['trial']} `{d['agent_id']}` (`{d['cohort']}` · {d['direction']})**\n"
                f"  - Control ({d['control_reason']}): {d['control_explanation']}\n"
                f"  - Treatment ({d['treatment_reason']}): {d['treatment_explanation']}"
            )
        lines.append("")

    return "\n".join(lines) + "\n"
