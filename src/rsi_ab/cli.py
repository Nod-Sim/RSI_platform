"""CLI entry point for `rsi-ab`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .browser import DemoStorePair
from .config import (
    AnalyticsConnectorConfig,
    ColdStartConfig,
    ExperimentConfig,
    LLMProfileConfig,
    PopulationConfig,
    SimulationConfig,
    StoreTargetConfig,
    load_config,
)
from .connectors import ingest_analytics
from .evaluation import evaluate_gate, render_gate_md
from .orchestrator import (
    run_evaluation_stage,
    run_experiment,
    run_ingest_stage,
    run_personas_stage,
    run_simulation_stage,
)


def _cmd_demo_run(args: argparse.Namespace) -> None:
    """Zero-cost end-to-end smoke test against the built-in 2-arm demo store."""
    with DemoStorePair() as pair:
        cfg = ExperimentConfig(
            name="demo_smoke",
            seed=args.seed,
            output_dir=args.out,
            target=StoreTargetConfig(
                shop_id="demo-apparel",
                shop_name="Demo Apparel Store",
                industry="Apparel",
                control_url=pair.control_url,
                treatment_url=pair.treatment_url,
            ),
            population=PopulationConfig(
                mode="cold_start",
                n_agents=args.agents,
                cold_start=ColdStartConfig(include_apparel_sizes=True),
            ),
            simulation=SimulationConfig(
                runner="structured_loop",
                llm_profile="shopper",
                perception="text",
                trials=1,
                concurrency=min(4, args.agents),
                max_steps=8,
            ),
            llm_profiles={"shopper": LLMProfileConfig(backend="mock", model="mock")},
        )
        stats = run_experiment(cfg)
    print(json.dumps(stats, indent=2))
    print(f"\nReport written to: {Path(args.out) / 'REPORT.md'}")


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="rsi-ab",
        description="Config-driven e-commerce A/B testing harness with traffic-grounded browser agents.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    for cmd_name, help_text in (
        ("run", "Run full pipeline (Stages 1-8) from a YAML config"),
        ("personas", "Run Stages 1-6 only (segmentation + persona/intent generation)"),
        ("simulate", "Run Stage 7 only (live-browser control vs treatment simulation)"),
        ("eval", "Run Stage 8 only (paired stats + REPORT.md)"),
        ("validate", "Validate a YAML experiment config without running"),
    ):
        p = sub.add_parser(cmd_name, help=help_text)
        p.add_argument("config", help="Path to experiment YAML file")

    p_ingest = sub.add_parser(
        "ingest",
        help="Run Stage 0 (ingest & pseudonymize pre-experiment events + human A/B outcomes from analytics platforms)",
    )
    p_ingest.add_argument("config", nargs="?", default=None, help="Optional experiment YAML with a 'connector:' block")
    p_ingest.add_argument("--provider", choices=["posthog", "amplitude", "mixpanel", "statsig", "file"], default=None)
    p_ingest.add_argument("--shop-id", default="default-shop")
    p_ingest.add_argument("--host", default=None)
    p_ingest.add_argument("--project-id", default=None)
    p_ingest.add_argument("--events-export", default=None, help="Offline events file (.json/.jsonl/.csv/.zip/.gz)")
    p_ingest.add_argument("--experiments-export", default=None, help="Offline experiments file (.json/.jsonl/.csv)")
    p_ingest.add_argument("--start-date", default=None, help="Inclusive ISO start date")
    p_ingest.add_argument("--end-date", default=None, help="Exclusive pre-experiment ISO cutoff date")
    p_ingest.add_argument("--out", default=None, help="Output directory for sessions.csv, events.csv, human_shifts.csv")

    p_demo = sub.add_parser("demo-run", help="Run a free zero-spend end-to-end demo on the built-in 2-arm store")
    p_demo.add_argument("--agents", type=int, default=6)
    p_demo.add_argument("--out", default="runs/demo_smoke")
    p_demo.add_argument("--seed", type=int, default=42)

    p_gate = sub.add_parser("gate", help="Score a completed run as a Spec Kit behavioral convergence gate")
    p_gate.add_argument("run_dir", help="Path to a run directory containing sessions.jsonl")
    p_gate.add_argument("--min-pairs", type=int, default=60)
    p_gate.add_argument("--human-shifts", default=None, help="Optional human_shifts.csv for multi-shop alignment")
    p_gate.add_argument("--target-cohort", default=None, help="Optional cohort filter for multi-shop alignment")
    p_gate.add_argument("--md-out", default=None, help="Optional path to write Markdown gate report")
    p_gate.add_argument("--seed", type=int, default=0)

    args = parser.parse_args()
    if args.command == "ingest":
        if args.config:
            cfg = load_config(args.config)
            res = run_ingest_stage(cfg, out_dir=args.out)
        else:
            if not args.provider:
                parser.error("ingest requires either a config YAML path or --provider")
            conn_cfg = AnalyticsConnectorConfig(
                provider=args.provider,
                host=args.host,
                project_id=args.project_id,
                events_export_path=args.events_export,
                experiments_export_path=args.experiments_export,
                start_date=args.start_date,
                end_date=args.end_date,
            )
            res = ingest_analytics(conn_cfg, shop_id=args.shop_id, out_dir=args.out or "data/ingested")
        print(json.dumps(res.to_dict(), indent=2))
        return
    if args.command == "demo-run":
        _cmd_demo_run(args)
        return
    if args.command == "gate":
        gate = evaluate_gate(
            args.run_dir,
            min_pairs=args.min_pairs,
            human_shifts_path=args.human_shifts,
            target_cohort=args.target_cohort,
            seed=args.seed,
        )
        if args.md_out:
            out_md = Path(args.md_out)
            out_md.parent.mkdir(parents=True, exist_ok=True)
            out_md.write_text(render_gate_md(gate), encoding="utf-8")
        print(json.dumps(gate, indent=2))
        return

    cfg = load_config(args.config)
    if args.command == "validate":
        print(cfg.model_dump_json(indent=2))
    elif args.command == "personas":
        agents = run_personas_stage(cfg)
        print(f"Built {len(agents)} agents -> {Path(cfg.output_dir) / 'population.json'}")
    elif args.command == "simulate":
        rows = run_simulation_stage(cfg)
        print(f"Completed {len(rows)} sessions -> {Path(cfg.output_dir) / 'sessions.jsonl'}")
    elif args.command == "eval":
        stats = run_evaluation_stage(cfg)
        print(json.dumps(stats, indent=2))
    elif args.command == "run":
        stats = run_experiment(cfg)
        print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
