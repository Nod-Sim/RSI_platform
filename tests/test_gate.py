import json
from pathlib import Path

from rsi_ab.evaluation import evaluate_gate, render_gate_md


def _write_run(run_dir: Path, rows: list[dict]) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "sessions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _make_pairs(n: int, k_ctrl: int, k_treat: int, trials: int = 2) -> list[dict]:
    rows = []
    for t in range(1, trials + 1):
        for i in range(n):
            rows.append(
                {
                    "shop_id": "s1",
                    "trial": t,
                    "agent_id": f"a{i:03d}",
                    "arm": "control",
                    "cohort": "skimmers",
                    "a2c": i < k_ctrl,
                    "steps": 5,
                    "end": "agent_terminated",
                    "termination_reason": "added_to_cart_goal_met" if i < k_ctrl else "not_convinced",
                    "goal_reached": True,
                    "explanation": "Control note",
                }
            )
            rows.append(
                {
                    "shop_id": "s1",
                    "trial": t,
                    "agent_id": f"a{i:03d}",
                    "arm": "treatment",
                    "cohort": "skimmers",
                    "a2c": i < k_treat,
                    "steps": 6,
                    "end": "agent_terminated",
                    "termination_reason": "added_to_cart_goal_met" if i < k_treat else "not_convinced",
                    "goal_reached": True,
                    "explanation": "Treatment note",
                }
            )
    return rows


def test_gate_verdict_ship_and_markdown(tmp_path: Path) -> None:
    rdir = tmp_path / "ship_run"
    _write_run(rdir, _make_pairs(30, k_ctrl=4, k_treat=18, trials=2))
    gate = evaluate_gate(rdir, min_pairs=40, bootstrap_resamples=1000, seed=0)
    assert gate["verdict"] == "ship"
    assert gate["single_ab"]["pairs"] == 60
    assert gate["trial_consistency"]["sign_agreement"] is True
    assert gate["session_quality"]["goal_reached_rate"] == 1.0
    md = render_gate_md(gate)
    assert "SHIP" in md
    assert "Between-trial sign agreement" in md


def test_gate_verdict_rollback(tmp_path: Path) -> None:
    rdir = tmp_path / "rollback_run"
    _write_run(rdir, _make_pairs(30, k_ctrl=18, k_treat=4, trials=2))
    gate = evaluate_gate(rdir, min_pairs=40, bootstrap_resamples=1000, seed=0)
    assert gate["verdict"] == "rollback"


def test_gate_verdict_underpowered(tmp_path: Path) -> None:
    rdir = tmp_path / "small_run"
    _write_run(rdir, _make_pairs(10, k_ctrl=2, k_treat=3, trials=1))
    gate = evaluate_gate(rdir, min_pairs=60, bootstrap_resamples=1000, seed=0)
    assert gate["verdict"] == "underpowered"


def test_gate_verdict_iterate(tmp_path: Path) -> None:
    rdir = tmp_path / "flat_run"
    _write_run(rdir, _make_pairs(35, k_ctrl=10, k_treat=10, trials=2))
    gate = evaluate_gate(rdir, min_pairs=60, bootstrap_resamples=1000, seed=0)
    assert gate["verdict"] == "iterate"


def test_gate_verdict_error_on_high_loop_rate(tmp_path: Path) -> None:
    rdir = tmp_path / "loop_run"
    rows = _make_pairs(10, k_ctrl=2, k_treat=2, trials=1)
    for r in rows[:10]:
        r["end"] = "loop"
        r["goal_reached"] = False
    _write_run(rdir, rows)
    gate = evaluate_gate(rdir, min_pairs=10, bootstrap_resamples=500, seed=0)
    assert gate["verdict"] == "error"
