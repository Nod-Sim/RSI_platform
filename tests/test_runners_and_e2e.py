from pathlib import Path

from rsi_ab.browser import DemoStorePair
from rsi_ab.config import (
    ColdStartConfig,
    EvaluationConfig,
    ExperimentConfig,
    LLMProfileConfig,
    PopulationConfig,
    SimulationConfig,
    StoreTargetConfig,
)
from rsi_ab.orchestrator import run_experiment
from rsi_ab.runners import LoopGuard, render_agent_prompt


def test_loop_guard_triggers_on_repeated_clicks_and_ignores_scrolls() -> None:
    g = LoopGuard(repeats=3)
    assert not g.record_and_check("http://x/p", "click", {"element_id": 5})
    assert not g.record_and_check("http://x/p", "click", {"element_id": 5})
    assert g.record_and_check("http://x/p", "click", {"element_id": 5})
    # Scroll resets loop streak
    assert not g.record_and_check("http://x/p", "scroll", {"direction": "down"})
    assert not g.record_and_check("http://x/p", "scroll", {"direction": "down"})
    assert not g.record_and_check("http://x/p", "scroll", {"direction": "down"})


def test_persona_ablation_rendering() -> None:
    agent = {
        "prompt": "FULL PROMPT TEXT",
        "intent": {"category": "jeans", "text": "You are looking for jeans. You are researching options."},
    }
    assert render_agent_prompt(agent, "full") == "FULL PROMPT TEXT"
    assert "researching options" in render_agent_prompt(agent, "shopping_intent_only")
    assert render_agent_prompt(agent, "product_only") == "INTENT\nYou are looking for jeans."


def test_end_to_end_demo_store_with_playwright(tmp_path: Path) -> None:
    out_dir = tmp_path / "e2e_run"
    with DemoStorePair() as pair:
        cfg = ExperimentConfig(
            name="e2e-demo",
            seed=42,
            output_dir=str(out_dir),
            target=StoreTargetConfig(
                shop_id="demo-apparel",
                shop_name="Demo Apparel Store",
                industry="Apparel",
                control_url=pair.control_url,
                treatment_url=pair.treatment_url,
            ),
            population=PopulationConfig(
                mode="cold_start",
                n_agents=4,
                cold_start=ColdStartConfig(include_apparel_sizes=True),
            ),
            simulation=SimulationConfig(
                runner="structured_loop",
                llm_profile="shopper",
                perception="multimodal",
                trials=1,
                concurrency=2,
                max_steps=6,
            ),
            evaluation=EvaluationConfig(
                mode="single_ab",
                bootstrap_resamples=500,
                write_report_md=True,
                llm_trace_audit=True,
                analyst_llm_profile="shopper",
            ),
            llm_profiles={"shopper": LLMProfileConfig(backend="mock", model="mock")},
        )
        stats = run_experiment(cfg)

    assert stats["pairs"] == 4
    assert stats["sessions_total"] == 8
    assert stats["sessions_errored"] == 0
    assert (out_dir / "sessions.jsonl").exists()
    assert (out_dir / "stats.json").exists()
    assert (out_dir / "REPORT.md").exists()
    assert "Qualitative Trace Synthesis" in (out_dir / "REPORT.md").read_text(encoding="utf-8")
