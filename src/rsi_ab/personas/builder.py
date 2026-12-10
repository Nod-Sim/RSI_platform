"""Cold-start (zero-clickstream) e-commerce persona builder & BYOP loader."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from ..config import ExperimentConfig
from ..connectors import ingest_analytics
from ..llm import build_llm_provider
from .pipeline import MAY_PURCHASE_GUIDE, build_traffic_grounded_population, compose_prompt

_COHORT_DEPTH = {"skimmers": 0.2, "engaged_browsers": 0.5, "deep_researchers": 0.8}
_TOPS = [("S", 0.2), ("M", 0.35), ("L", 0.3), ("XL", 0.15)]
_WAIST = [("29", 0.1), ("30", 0.2), ("31", 0.15), ("32", 0.25), ("33", 0.1), ("34", 0.15), ("36", 0.05)]


def _weighted_choice(rng: random.Random, weights_map: dict[str, float]) -> str:
    keys = list(weights_map.keys())
    weights = [float(weights_map[k]) for k in keys]
    return rng.choices(keys, weights=weights, k=1)[0]


def build_cold_start_population(cfg: ExperimentConfig) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate a balanced e-commerce shopper population when no clickstream logs exist."""
    rng = random.Random(cfg.seed)
    cs = cfg.population.cold_start
    cats = cs.categories or ["products"]
    agents: list[dict[str, Any]] = []

    for i in range(cfg.population.n_agents):
        cat = cats[i % len(cats)] if i < len(cats) else rng.choice(cats)
        price = _weighted_choice(rng, cs.price_tier_shares)
        cohort = _weighted_choice(rng, cs.cohort_shares)
        depth = _COHORT_DEPTH[cohort]
        vals = {
            "premium": round(rng.random() * (1.0 if price == "premium" else 0.7), 2),
            "performance": round(rng.random(), 2),
            "ethics": round(rng.random() * 0.8, 2),
        }
        arch = {"behavior": {"price_sensitivity": price, "exploration_depth": depth}, "values": vals}
        intent = {
            "category": cat,
            "purchase_focused": None,
            "text": f"You are looking for {cat}. You are researching options.\n{MAY_PURCHASE_GUIDE}",
        }
        prefs = {"product_categories": [cat] + [c for c in cats if c != cat], "individual_products": []}
        prompt = compose_prompt(intent, arch, prefs)
        if cs.include_apparel_sizes:
            top = rng.choices([x[0] for x in _TOPS], weights=[x[1] for x in _TOPS], k=1)[0]
            waist = rng.choices([x[0] for x in _WAIST], weights=[x[1] for x in _WAIST], k=1)[0]
            prompt += f"\n\nYOUR SIZE\nTops: {top}. Bottoms: {waist} waist."
        agents.append(
            {
                "agent_id": f"{cfg.target.shop_id}-{i:04d}",
                "shop_id": cfg.target.shop_id,
                "cluster": cohort,
                "cohort": cohort,
                "intent": intent,
                "archetype": arch,
                "products": prefs,
                "prompt": prompt,
            }
        )

    cohorts = sorted({a["cohort"] for a in agents})
    clusters = [
        {
            "cluster": c,
            "cohort": c,
            "share": round(sum(a["cohort"] == c for a in agents) / len(agents), 4),
            "agents": sum(a["cohort"] == c for a in agents),
        }
        for c in cohorts
    ]
    return agents, clusters


def load_byop_population(path: str | Path, shop_id: str) -> list[dict[str, Any]]:
    """Load Bring-Your-Own-Personas from a JSON list or JSONL file."""
    p = Path(path)
    text = p.read_text(encoding="utf-8").strip()
    if p.suffix == ".jsonl" or (text and not text.startswith("[")):
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        rows = json.loads(text)

    normalized: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        prompt = row.get("prompt") or row.get("persona")
        if not prompt:
            raise ValueError(f"Agent record {idx} in {p} is missing 'prompt' (or 'persona') text")
        normalized.append(
            {
                **row,
                "agent_id": str(row.get("agent_id") or row.get("agent") or f"{shop_id}-{idx:04d}"),
                "shop_id": str(row.get("shop_id") or shop_id),
                "cluster": row.get("cluster", row.get("cohort", "custom")),
                "cohort": str(row.get("cohort", "custom")),
                "prompt": str(prompt),
            }
        )
    return normalized


def build_or_load_population(cfg: ExperimentConfig, out_dir: str | Path) -> list[dict[str, Any]]:
    """Unified Stage 1–6 entry point driven strictly by ExperimentConfig."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pop = cfg.population

    if pop.mode in ("traffic_grounded", "connector"):
        resolved_cfg = cfg
        if pop.mode == "connector":
            if cfg.connector is None:
                raise ValueError("population.mode='connector' requires top-level 'connector' configuration")
            ingested_dir = out / "ingested"
            sessions_csv = ingested_dir / "sessions.csv"
            events_csv = ingested_dir / "events.csv"
            if not (sessions_csv.exists() and events_csv.exists()):
                res = ingest_analytics(cfg.connector, shop_id=cfg.target.shop_id, out_dir=ingested_dir)
                sessions_csv, events_csv = res.sessions_path, res.events_path
            resolved_pop = pop.model_copy(
                update={
                    "mode": "traffic_grounded",
                    "sessions_path": str(sessions_csv),
                    "events_path": str(events_csv),
                }
            )
            resolved_cfg = cfg.model_copy(update={"population": resolved_pop})

        llm = (
            build_llm_provider(cfg.profile(pop.llm_profile), seed=cfg.seed, cache_dir=pop.llm_cache_dir)
            if pop.llm_profile
            else None
        )
        agents, clusters, seg_meta = build_traffic_grounded_population(resolved_cfg, llm=llm)
        (out / "clusters.json").write_text(
            json.dumps({"segmentation": seg_meta, "clusters": clusters}, indent=1), encoding="utf-8"
        )
    elif pop.mode == "cold_start":
        agents, clusters = build_cold_start_population(cfg)
        (out / "clusters.json").write_text(json.dumps({"mode": "cold_start", "clusters": clusters}, indent=1), encoding="utf-8")
    elif pop.mode == "byop":
        assert pop.agents_file is not None
        agents = load_byop_population(pop.agents_file, cfg.target.shop_id)
    else:
        raise ValueError(f"Unknown population.mode: {pop.mode}")

    (out / "population.json").write_text(json.dumps(agents, indent=1), encoding="utf-8")
    return agents
