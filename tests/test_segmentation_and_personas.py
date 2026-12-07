from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rsi_ab.config import (
    ExperimentConfig,
    LLMProfileConfig,
    PopulationConfig,
    SegmentationConfig,
    StoreTargetConfig,
)
from rsi_ab.llm import MockLLMProvider
from rsi_ab.personas import build_or_load_population
from rsi_ab.segmentation import segment_sessions


def _make_synthetic_clickstream(tmp_path: Path, n_sessions: int = 200) -> tuple[Path, Path]:
    rng = np.random.default_rng(7)
    cats = {
        "hoodies": ["Organic Heavyweight Hoodie", "Durable Fleece Pullover"],
        "jeans": ["Artisan Selvedge Jeans", "Budget Straight Jeans"],
        "t-shirts": ["Eco Recycled Cotton Tee", "Classic Crew Tee"],
    }
    types = [
        (0.45, 1, 0.0, 0.00),
        (0.25, 3, 0.2, 0.10),
        (0.15, 7, 1.0, 0.35),
        (0.10, 4, 0.5, 0.90),
        (0.05, 14, 3.0, 0.30),
    ]
    sessions, events = [], []
    for i in range(n_sessions):
        t_idx = int(rng.choice(len(types), p=[x[0] for x in types]))
        _, pv_mu, sr_mu, a2c_p = types[t_idx]
        pv = max(1, int(rng.poisson(pv_mu)))
        n_ev = 1 if t_idx == 0 else pv + int(rng.integers(1, 5))
        a2c = int(rng.random() < a2c_p)
        chk = int(a2c and rng.random() < 0.7)
        pur = int(chk and rng.random() < 0.7)
        sid, bid = f"s{i}", f"b{rng.integers(0, 40)}"
        cart_v = float(rng.integers(30, 140)) if a2c else 0.0
        ord_v = cart_v if pur else 0.0
        sessions.append(
            {
                "shop_id": "shop-1",
                "session_id": sid,
                "buyer_token": bid,
                "duration_s": float(rng.gamma(2, 15 + 25 * pv)),
                "n_events": n_ev,
                "product_views": pv,
                "distinct_items": min(pv, 6),
                "searches": int(rng.poisson(sr_mu)),
                "a2c": a2c,
                "checkout": chk,
                "purchase": pur,
                "cart_value": cart_v,
                "order_value": ord_v,
            }
        )
        for j in range(pv):
            c = list(cats.keys())[int(rng.integers(0, len(cats)))]
            title = cats[c][int(rng.integers(0, len(cats[c])))]
            act = "purchase" if (pur and j == pv - 1) else ("add" if (a2c and j == pv - 1) else "view")
            events.append(
                {
                    "shop_id": "shop-1",
                    "session_id": sid,
                    "buyer_token": bid,
                    "action": act,
                    "category": c,
                    "title": title,
                    "price": float(rng.integers(25, 130)),
                }
            )
    sp, ep = tmp_path / "sessions.csv", tmp_path / "events.csv"
    pd.DataFrame(sessions).to_csv(sp, index=False)
    pd.DataFrame(events).to_csv(ep, index=False)
    return sp, ep


@pytest.mark.parametrize("method", ["kmeans", "gmm", "agglomerative", "rules"])
@pytest.mark.parametrize("scaling", ["zscore", "robust", "log1p_zscore"])
def test_pluggable_segmentation_methods(tmp_path: Path, method: str, scaling: str) -> None:
    sp, _ = _make_synthetic_clickstream(tmp_path)
    df = pd.read_csv(sp)
    res = segment_sessions(df, SegmentationConfig(method=method, k=5, scaling=scaling), seed=0)
    assert "cluster" in res.sessions.columns
    assert "dist" in res.sessions.columns
    assert res.cluster_table["share"].sum() == pytest.approx(1.0, abs=1e-6)
    assert "immediate_bouncers" in set(res.cluster_table["cohort"])


@pytest.mark.parametrize("paper_version", ["v1_feb", "v2_may"])
@pytest.mark.parametrize("use_llm", [False, True])
def test_traffic_grounded_personas_both_versions(tmp_path: Path, paper_version: str, use_llm: bool) -> None:
    sp, ep = _make_synthetic_clickstream(tmp_path)
    out_dir = tmp_path / f"out_{paper_version}_{use_llm}"
    cfg = ExperimentConfig(
        name="pop-test",
        seed=1,
        output_dir=str(out_dir),
        target=StoreTargetConfig(shop_id="shop-1", control_url="http://localhost:1", treatment_url="http://localhost:2"),
        population=PopulationConfig(
            mode="traffic_grounded",
            paper_version=paper_version,
            n_agents=24,
            sessions_path=str(sp),
            events_path=str(ep),
            llm_profile="mock" if use_llm else None,
            segmentation=SegmentationConfig(method="gmm", k=5),
        ),
        simulation={"llm_profile": "mock"},
        llm_profiles={"mock": LLMProfileConfig(backend="mock", model="mock")},
    )
    agents = build_or_load_population(cfg, out_dir)
    assert len(agents) == 24
    assert all("immediate_bouncers" != a["cohort"] for a in agents)
    assert all("INTENT" in a["prompt"] and "SHOPPING PROFILE" in a["prompt"] for a in agents)
    assert (out_dir / "population.json").exists()
    assert (out_dir / "clusters.json").exists()
    # Verify MockLLM works standalone too
    m = MockLLMProvider(seed=0)
    out, _ = m.complete_json("sys", "usr", {"type": "object", "properties": {"ok": {"type": "boolean"}}})
    assert isinstance(out["ok"], bool)


def test_byop_loader_reads_jsonl(tmp_path: Path) -> None:
    byop = tmp_path / "custom.jsonl"
    byop.write_text(
        '{"agent_id": "u1", "cohort": "vip", "prompt": "You want a jacket."}\n'
        '{"agent_id": "u2", "cohort": "budget", "prompt": "You want a tee."}\n',
        encoding="utf-8",
    )
    cfg = ExperimentConfig(
        name="byop-test",
        output_dir=str(tmp_path / "out"),
        target=StoreTargetConfig(shop_id="s", control_url="http://localhost:1", treatment_url="http://localhost:2"),
        population=PopulationConfig(mode="byop", agents_file=str(byop)),
    )
    agents = build_or_load_population(cfg, tmp_path / "out")
    assert [a["agent_id"] for a in agents] == ["u1", "u2"]
    assert agents[0]["cohort"] == "vip"
