"""End-to-end config-driven orchestrator connecting Stages 1–8."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from .config import ExperimentConfig
from .connectors import IngestResult, ingest_analytics
from .evaluation import evaluate_multi_shop, evaluate_single_ab, generate_report_md
from .llm import build_llm_provider
from .personas import build_or_load_population
from .runners import build_agent_runner


def run_ingest_stage(cfg: ExperimentConfig, out_dir: str | Path | None = None) -> IngestResult:
    """Stage 0: Pull and pseudonymize pre-experiment events + historical A/B outcomes."""
    if cfg.connector is None:
        raise ValueError("ExperimentConfig has no 'connector' section configured")
    target_dir = Path(out_dir) if out_dir is not None else Path(cfg.output_dir) / "ingested"
    return ingest_analytics(cfg.connector, shop_id=cfg.target.shop_id, out_dir=target_dir)


def run_personas_stage(cfg: ExperimentConfig) -> list[dict[str, Any]]:
    """Run Stages 1–6 (segmentation + preferences + intents + archetypes + prompts)."""
    return build_or_load_population(cfg, cfg.output_dir)


def run_simulation_stage(cfg: ExperimentConfig, agents: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """Run Stage 7 (live-browser paired control vs treatment simulation)."""
    out = Path(cfg.output_dir)
    if agents is None:
        pop_file = out / "population.json"
        if not pop_file.exists():
            agents = run_personas_stage(cfg)
        else:
            agents = json.loads(pop_file.read_text(encoding="utf-8"))
    runner = build_agent_runner(cfg)
    rows = asyncio.run(runner.run_population(agents, out))
    (out / "resolved_config.json").write_text(cfg.model_dump_json(indent=2), encoding="utf-8")
    return rows


def run_evaluation_stage(cfg: ExperimentConfig) -> dict[str, Any]:
    """Run Stage 8 (paired stats / multi-shop validity + optional Markdown report)."""
    out = Path(cfg.output_dir)
    sessions_path = out / "sessions.jsonl"
    if not sessions_path.exists():
        raise FileNotFoundError(f"Expected simulation output at {sessions_path}; run simulation first.")

    human_shifts_path = cfg.evaluation.human_shifts_path
    if not human_shifts_path and (out / "ingested" / "human_shifts.csv").exists():
        human_shifts_path = str(out / "ingested" / "human_shifts.csv")

    if cfg.evaluation.mode == "multi_shop" and human_shifts_path:
        stats_data = evaluate_multi_shop(
            [sessions_path],
            human_shifts_path,
            target_cohort=cfg.evaluation.target_cohort,
            bootstrap_resamples=cfg.evaluation.bootstrap_resamples,
            seed=cfg.seed,
        )
    else:
        stats_data = evaluate_single_ab(
            sessions_path,
            bootstrap_resamples=cfg.evaluation.bootstrap_resamples,
            seed=cfg.seed,
        )

    (out / "stats.json").write_text(json.dumps(stats_data, indent=2), encoding="utf-8")
    if cfg.evaluation.write_report_md and cfg.evaluation.mode == "single_ab":
        analyst_llm = (
            build_llm_provider(cfg.profile(cfg.evaluation.analyst_llm_profile), seed=cfg.seed)
            if (cfg.evaluation.llm_trace_audit and cfg.evaluation.analyst_llm_profile)
            else None
        )
        generate_report_md(cfg, stats_data, sessions_path, out / "REPORT.md", analyst_llm=analyst_llm)
    return stats_data


def run_experiment(cfg: ExperimentConfig) -> dict[str, Any]:
    """Run the complete config-driven pipeline (Stages 0–8) in one call."""
    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if cfg.connector is not None and not (out / "ingested" / "ingest_summary.json").exists():
        run_ingest_stage(cfg, out / "ingested")
    agents = run_personas_stage(cfg)
    run_simulation_stage(cfg, agents=agents)
    return run_evaluation_stage(cfg)
