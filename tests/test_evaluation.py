import json
from pathlib import Path

import pandas as pd

from rsi_ab.evaluation import evaluate_multi_shop, evaluate_single_ab


def test_single_ab_paired_mcnemar_and_ci(tmp_path: Path) -> None:
    sessions = tmp_path / "sessions.jsonl"
    rows = []
    # 20 pairs: control adds 4/20, treatment adds 14/20 (only_control=0, only_treatment=10) -> significant help
    for i in range(20):
        c_a2c = i < 4
        t_a2c = i < 14
        rows.append({"trial": 1, "agent_id": f"a{i}", "arm": "control", "cohort": "skimmers", "a2c": c_a2c, "steps": 5, "end": "agent_terminated"})
        rows.append({"trial": 1, "agent_id": f"a{i}", "arm": "treatment", "cohort": "skimmers", "a2c": t_a2c, "steps": 5, "end": "agent_terminated"})
    sessions.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    res = evaluate_single_ab(sessions, bootstrap_resamples=2000, seed=0)
    assert res["pairs"] == 20
    assert res["diff"] == 0.5
    assert res["only_control_added"] == 0
    assert res["only_treatment_added"] == 10
    assert res["mcnemar_p"] < 0.005
    assert res["verdict"] == "helped"


def test_multi_shop_alignment_and_pearson(tmp_path: Path) -> None:
    sessions = tmp_path / "sessions.jsonl"
    rows = []
    specs = [("s1", 2, 6), ("s2", 6, 2), ("s3", 3, 5), ("s4", 5, 1)]
    for shop_id, kc, kt in specs:
        for i in range(10):
            rows.append({"shop_id": shop_id, "trial": 1, "agent_id": f"a{i}", "arm": "control", "cohort": "skimmers", "a2c": i < kc, "end": "agent_terminated"})
            rows.append({"shop_id": shop_id, "trial": 1, "agent_id": f"a{i}", "arm": "treatment", "cohort": "skimmers", "a2c": i < kt, "end": "agent_terminated"})
    sessions.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    human = tmp_path / "human.csv"
    pd.DataFrame(
        [
            {"shop_id": "s1", "human_delta": 0.05},
            {"shop_id": "s2", "human_delta": -0.05},
            {"shop_id": "s3", "human_delta": 0.02},
            {"shop_id": "s4", "human_delta": -0.06},
        ]
    ).to_csv(human, index=False)

    res = evaluate_multi_shop([sessions], human, target_cohort="skimmers", bootstrap_resamples=1000, seed=0)
    assert res["shops"] == 4
    assert res["sign_alignment"] == 1.0
    assert res["pearson_r"] > 0.9
