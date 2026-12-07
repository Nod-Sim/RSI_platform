"""Markdown report generator (deterministic statistics + optional provider-agnostic LLM trace analysis)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..config import ExperimentConfig
from ..llm import LLMProvider


def _collect_diverged_excerpts(sessions_path: Path, max_pairs: int = 12) -> str:
    rows = [json.loads(l) for l in sessions_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    by: dict[tuple[int, str], dict[str, dict[str, Any]]] = {}
    for r in rows:
        by.setdefault((int(r["trial"]), str(r["agent_id"])), {})[str(r["arm"])] = r
    lines = []
    for (trial, aid), arms in sorted(by.items()):
        if "control" in arms and "treatment" in arms and bool(arms["control"]["a2c"]) != bool(arms["treatment"]["a2c"]):
            c, t = arms["control"], arms["treatment"]
            lines.append(
                f"- {aid} (trial {trial}, cohort={c['cohort']}): "
                f"control a2c={int(c['a2c'])} ({c.get('termination_reason') or c['end']}: {c.get('explanation', '')[:140]}) | "
                f"treatment a2c={int(t['a2c'])} ({t.get('termination_reason') or t['end']}: {t.get('explanation', '')[:140]})"
            )
            if len(lines) >= max_pairs:
                break
    return "\n".join(lines) or "(no discordant pairs)"


def generate_report_md(
    cfg: ExperimentConfig,
    stats_data: dict[str, Any],
    sessions_path: Path,
    out_path: Path,
    analyst_llm: LLMProvider | None = None,
) -> str:
    """Write a clear, reproducible REPORT.md combining paired stats and optional LLM trace synthesis."""
    ci = stats_data.get("ci95", [float("nan"), float("nan")])
    lines = [
        f"# A/B Simulation Report: {cfg.name}",
        "",
        "## Experiment Setup",
        f"- **Store:** `{cfg.target.shop_name}` (`{cfg.target.shop_id}`)",
        f"- **Control (A):** `{cfg.target.control_url}`",
        f"- **Treatment (B):** `{cfg.target.treatment_url}`",
        f"- **Runner / Model:** `{cfg.simulation.runner}` · `{cfg.profile(cfg.simulation.llm_profile).model}`",
        f"- **Perception / Memory:** `{cfg.simulation.perception}` / `{cfg.simulation.memory}`",
        f"- **Population Mode:** `{cfg.population.mode}` (paper `{cfg.population.paper_version}`)",
        "",
        "## Headline Results (Paired Add-to-Cart)",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Valid paired visits | {stats_data.get('pairs', 0)} (errored sessions: {stats_data.get('sessions_errored', 0)}) |",
        f"| Control A2C (A) | {stats_data.get('a2c_control', 0.0):.1%} |",
        f"| Treatment A2C (B) | {stats_data.get('a2c_treatment', 0.0):.1%} |",
        f"| Difference (B − A) | {stats_data.get('diff', 0.0):+.1%} (95% CI: [{ci[0]:+.1%}, {ci[1]:+.1%}]) |",
        f"| Discordant pairs (only A / only B) | {stats_data.get('only_control_added', 0)} / {stats_data.get('only_treatment_added', 0)} |",
        f"| Exact McNemar p-value | {stats_data.get('mcnemar_p', 1.0):.4f} |",
        f"| Bayesian P(B > A) | {stats_data.get('p_treatment_better', 0.5):.1%} |",
        f"| Verdict | **{stats_data.get('verdict', 'no clear effect')}** |",
        f"| Total recorded LLM cost | ${stats_data.get('total_cost_usd', 0.0):.4f} |",
        "",
    ]

    by_cohort = stats_data.get("by_cohort") or {}
    if by_cohort:
        lines += [
            "## Breakdown by Cohort",
            "",
            "| Cohort | Pairs | Control A2C | Treatment A2C | Diff (B − A) | McNemar p | Verdict |",
            "|---|---:|---:|---:|---:|---:|---|",
        ]
        for coh, s in by_cohort.items():
            if not s.get("pairs"):
                continue
            lines.append(
                f"| `{coh}` | {s['pairs']} | {s['a2c_control']:.1%} | {s['a2c_treatment']:.1%} "
                f"| {s['diff']:+.1%} | {s['mcnemar_p']:.4f} | {s['verdict']} |"
            )
        lines.append("")

    if analyst_llm is not None:
        diverged = _collect_diverged_excerpts(sessions_path)
        summary_text, _ = analyst_llm.complete_text(
            "You are an e-commerce experimentation analyst. Summarize why simulated shoppers behaved differently "
            "between control and treatment using only the provided numbers and discordant trace excerpts. Be concise and honest about uncertainty.",
            f"Stats JSON:\n{json.dumps(stats_data, indent=1)}\n\nDiscordant shopper excerpts:\n{diverged}",
        )
        lines += ["## Qualitative Trace Synthesis (LLM Analyst)", "", summary_text.strip(), ""]

    lines += [
        "## Caveats",
        "- Outcomes reflect simulated AI shoppers, not live human traffic.",
        "- Per SimGym v1/v2 sensitivity curves, reliable directional estimates typically require 300–600 agents across 2 trials.",
    ]
    md = "\n".join(lines) + "\n"
    out_path.write_text(md, encoding="utf-8")
    return md
