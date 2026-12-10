"""Zero-cost tests for PostHog, Amplitude, Mixpanel, Statsig, and File analytics connectors."""

from __future__ import annotations

import gzip
import io
import json
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from rsi_ab.browser import DemoStorePair
from rsi_ab.config import (
    AnalyticsConnectorConfig,
    ExperimentConfig,
    LLMProfileConfig,
    PopulationConfig,
    SegmentationConfig,
    SimulationConfig,
    StoreTargetConfig,
)
from rsi_ab.connectors import Pseudonymizer, ingest_analytics, strip_pii
from rsi_ab.evaluation import evaluate_multi_shop
from rsi_ab.orchestrator import run_experiment


def _make_sample_posthog_events() -> list[dict[str, Any]]:
    """Synthetic multi-buyer pre-experiment event stream covering 4 behavioral patterns + 1 post-cutoff leak."""
    rows: list[dict[str, Any]] = []
    # 12 synthetic users across distinct behavioral tiers so k-means can segment cleanly
    for u in range(12):
        uid = f"user_{u:02d}@example.com"  # intentionally PII-like to verify pseudonymization
        base_day = f"2026-01-{10 + (u % 10):02d}"
        if u < 3:
            # Bouncer / 1-event visitor
            rows.append(
                {
                    "event": "$pageview",
                    "distinct_id": uid,
                    "timestamp": f"{base_day}T10:00:00Z",
                    "properties": {
                        "$current_url": "https://shop.example.com/",
                        "email": uid,
                        "$ip": "203.0.113.42",
                    },
                }
            )
        elif u < 6:
            # Skimmer: quick view, no cart
            rows.append(
                {
                    "event": "Product Viewed",
                    "distinct_id": uid,
                    "timestamp": f"{base_day}T11:00:00Z",
                    "properties": {
                        "$session_id": f"ph-sess-{u}",
                        "product_id": f"tee-{u}",
                        "title": "Organic Cotton Heavyweight Tee",
                        "category": "t-shirts",
                        "price": 29.95,
                        "description": "Sustainable organic cotton durable everyday tee",
                        "email": uid,
                    },
                }
            )
            rows.append(
                {
                    "event": "$pageview",
                    "distinct_id": uid,
                    "timestamp": f"{base_day}T11:00:45Z",
                    "properties": {"$session_id": f"ph-sess-{u}", "$current_url": "https://shop.example.com/products/boxy-hoodie"},
                }
            )
        elif u < 9:
            # Engaged browser: search + multiple views + A2C
            rows.extend(
                [
                    {
                        "event": "Products Searched",
                        "distinct_id": uid,
                        "timestamp": f"{base_day}T12:00:00Z",
                        "properties": {"query": "hoodie", "ip": "198.51.100.7"},
                    },
                    {
                        "event": "Product Viewed",
                        "distinct_id": uid,
                        "timestamp": f"{base_day}T12:01:00Z",
                        "properties": {
                            "product_id": "hoodie-1",
                            "name": "Artisan Luxury Fleece Hoodie",
                            "category": "hoodies",
                            "price": 88.0,
                            "description": "Handcrafted designer heavyweight hoodie",
                        },
                    },
                    {
                        "event": "Product Viewed",
                        "distinct_id": uid,
                        "timestamp": f"{base_day}T12:03:00Z",
                        "properties": {
                            "product_id": "hoodie-2",
                            "name": "Everyday Zip Hoodie",
                            "category": "hoodies",
                            "price": 54.0,
                            "description": "Durable tested cotton fleece",
                        },
                    },
                    {
                        "event": "Product Added",
                        "distinct_id": uid,
                        "timestamp": f"{base_day}T12:05:00Z",
                        "properties": {
                            "product_id": "hoodie-2",
                            "name": "Everyday Zip Hoodie",
                            "category": "hoodies",
                            "price": 54.0,
                        },
                    },
                ]
            )
        else:
            # Deep researcher & purchaser (also tests timeout session splitting: 2 sessions > 30m apart)
            rows.extend(
                [
                    {
                        "event": "Products Searched",
                        "distinct_id": uid,
                        "timestamp": f"{base_day}T14:00:00Z",
                        "properties": {"query": "jeans"},
                    },
                    {
                        "event": "Product Viewed",
                        "distinct_id": uid,
                        "timestamp": f"{base_day}T14:02:00Z",
                        "properties": {
                            "product_id": "jeans-1",
                            "name": "Fair Trade Selvedge Jeans",
                            "category": "jeans",
                            "price": 120.0,
                            "description": "Organic fair trade durable 14oz denim",
                        },
                    },
                    {
                        "event": "Product Viewed",
                        "distinct_id": uid,
                        "timestamp": f"{base_day}T14:05:00Z",
                        "properties": {
                            "product_id": "jeans-2",
                            "name": "Slim Straight Jeans",
                            "category": "jeans",
                            "price": 65.0,
                            "description": "Reliable everyday denim",
                        },
                    },
                    {
                        "event": "Product Added",
                        "distinct_id": uid,
                        "timestamp": f"{base_day}T14:08:00Z",
                        "properties": {"product_id": "jeans-2", "name": "Slim Straight Jeans", "category": "jeans", "price": 65.0},
                    },
                    {
                        "event": "Checkout Started",
                        "distinct_id": uid,
                        "timestamp": f"{base_day}T14:09:00Z",
                        "properties": {"product_id": "jeans-2", "price": 65.0},
                    },
                    {
                        "event": "Order Completed",
                        "distinct_id": uid,
                        "timestamp": f"{base_day}T14:11:00Z",
                        "properties": {"product_id": "jeans-2", "name": "Slim Straight Jeans", "category": "jeans", "price": 65.0},
                    },
                    # Separate return session 2 hours later (must split on session_timeout_s=1800)
                    {
                        "event": "Product Viewed",
                        "distinct_id": uid,
                        "timestamp": f"{base_day}T16:30:00Z",
                        "properties": {"product_id": "jacket-1", "name": "Weatherproof Jacket", "category": "jackets", "price": 145.0},
                    },
                ]
            )

    # Post-experiment event AFTER 2026-02-01 cutoff (must be excluded by causal window!)
    rows.append(
        {
            "event": "Order Completed",
            "distinct_id": "post_exp_leak@example.com",
            "timestamp": "2026-02-05T09:00:00Z",
            "properties": {"product_id": "leak-1", "name": "Post Exp Leak Item", "category": "leaks", "price": 999.0},
        }
    )
    return rows


def test_pseudonymizer_and_pii_stripping() -> None:
    cleaned = strip_pii({"email": "a@b.com", "$ip": "1.2.3.4", "product_id": "sku-1", "price": 42.0})
    assert "email" not in cleaned
    assert "$ip" not in cleaned
    assert cleaned["product_id"] == "sku-1"

    p = Pseudonymizer(enabled=True, salt="unit-test-salt")
    t1 = p.buyer_token("alice@example.com")
    t2 = p.buyer_token("alice@example.com")
    assert t1 == t2
    assert t1.startswith("buyer_")
    assert "alice" not in t1


def test_posthog_live_api_via_mock_transport(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("POSTHOG_API_KEY", "phx_test_secret")
    sample_events = _make_sample_posthog_events()
    hogql_rows = [[r["event"], r["distinct_id"], r["timestamp"], json.dumps(r["properties"])] for r in sample_events]
    experiments_payload = {
        "results": [
            {
                "id": 101,
                "name": "PDP Fit Guide Test",
                "shop_id": "demo-shop",
                "start_date": "2026-02-01",
                "end_date": "2026-02-15",
                "variants": {
                    "control": {"exposure": 1000, "conversions": 100},
                    "test": {"exposure": 1000, "conversions": 135},
                },
            }
        ]
    }
    calls: list[tuple[str, str]] = []

    def fake_transport(
        method: str, url: str, headers: dict[str, str], body: bytes | None, timeout_s: int
    ) -> tuple[int, bytes]:
        calls.append((method, url))
        assert headers["Authorization"] == "Bearer phx_test_secret"
        if url.endswith("/query/"):
            req_body = json.loads((body or b"{}").decode("utf-8"))
            assert "HogQLQuery" == req_body["query"]["kind"]
            return 200, json.dumps(
                {"columns": ["event", "distinct_id", "timestamp", "properties"], "results": hogql_rows}
            ).encode("utf-8")
        if url.endswith("/experiments/"):
            return 200, json.dumps(experiments_payload).encode("utf-8")
        raise AssertionError(f"Unexpected URL: {url}")

    cfg = AnalyticsConnectorConfig(
        provider="posthog",
        host="https://us.posthog.com",
        project_id="999",
        start_date="2026-01-01",
        end_date="2026-02-01",
    )
    res = ingest_analytics(cfg, shop_id="demo-shop", out_dir=tmp_path / "ingested", transport=fake_transport)

    assert len(calls) == 2
    assert res.n_buyers == 12
    assert res.n_sessions == 15  # 12 users + 3 second-sessions from timeout splitting
    assert res.n_experiments == 1
    assert res.human_shifts_path is not None and res.human_shifts_path.exists()

    # Verify causal cutoff dropped the 2026-02-05 post-experiment leak AND no raw email exists anywhere
    sessions_text = res.sessions_path.read_text(encoding="utf-8")
    events_text = res.events_path.read_text(encoding="utf-8")
    assert "@example.com" not in sessions_text
    assert "@example.com" not in events_text
    assert "Post Exp Leak Item" not in events_text

    sessions_df = pd.read_csv(res.sessions_path)
    assert {"duration_s", "n_events", "product_views", "distinct_items", "searches", "a2c", "checkout", "purchase", "cart_value", "order_value"}.issubset(
        sessions_df.columns
    )
    assert int(sessions_df["purchase"].sum()) == 3
    assert float(sessions_df["order_value"].sum()) == pytest.approx(195.0)

    shifts_df = pd.read_csv(res.human_shifts_path)
    assert float(shifts_df.loc[0, "human_delta"]) == pytest.approx(0.035)


def test_amplitude_zip_gzip_export_and_mixpanel_ndjson(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Build a real Amplitude-style .zip containing a .json.gz NDJSON chunk
    amp_events = [
        {
            "event_type": "Product Viewed",
            "user_id": "amp-u1",
            "session_id": 1700001,
            "event_time": "2026-01-12 10:00:00",
            "event_properties": {"product_id": "sku-9", "name": "Trail Runner", "category": "shoes", "price": 110.0},
        },
        {
            "event_type": "Product Added",
            "user_id": "amp-u1",
            "session_id": 1700001,
            "event_time": "2026-01-12 10:02:00",
            "event_properties": {"product_id": "sku-9", "name": "Trail Runner", "category": "shoes", "price": 110.0},
        },
    ]
    gz_bytes = gzip.compress("\n".join(json.dumps(e) for e in amp_events).encode("utf-8"))
    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, "w") as zf:
        zf.writestr("20260112_0.json.gz", gz_bytes)
    zip_path = tmp_path / "amplitude_export.zip"
    zip_path.write_bytes(zip_buf.getvalue())

    amp_res = ingest_analytics(
        AnalyticsConnectorConfig(provider="amplitude", events_export_path=str(zip_path)),
        shop_id="amp-shop",
        out_dir=tmp_path / "amp_out",
    )
    assert amp_res.n_sessions == 1
    amp_s = pd.read_csv(amp_res.sessions_path)
    assert int(amp_s.loc[0, "a2c"]) == 1
    assert float(amp_s.loc[0, "cart_value"]) == pytest.approx(110.0)

    # Test Mixpanel live NDJSON API via mock transport
    monkeypatch.setenv("MIXPANEL_API_SECRET", "mp_secret_123")
    mp_ndjson = "\n".join(
        [
            json.dumps(
                {
                    "event": "view_item",
                    "properties": {
                        "distinct_id": "mp-u1",
                        "time": 1768212000,  # 2026-01-12T10:00:00Z
                        "item_id": "hat-1",
                        "item_name": "Wool Beanie",
                        "category": "accessories",
                        "price": 24.0,
                    },
                }
            ),
            json.dumps(
                {
                    "event": "add_to_cart",
                    "properties": {
                        "distinct_id": "mp-u1",
                        "time": 1768212120,
                        "item_id": "hat-1",
                        "item_name": "Wool Beanie",
                        "category": "accessories",
                        "price": 24.0,
                    },
                }
            ),
        ]
    ).encode("utf-8")

    def mp_transport(
        method: str, url: str, headers: dict[str, str], body: bytes | None, timeout_s: int
    ) -> tuple[int, bytes]:
        assert method == "GET"
        assert "/api/2.0/export?" in url
        assert headers["Authorization"].startswith("Basic ")
        return 200, mp_ndjson

    mp_res = ingest_analytics(
        AnalyticsConnectorConfig(provider="mixpanel", start_date="2026-01-10", end_date="2026-01-20"),
        shop_id="mp-shop",
        out_dir=tmp_path / "mp_out",
        transport=mp_transport,
    )
    assert mp_res.n_sessions == 1
    assert int(pd.read_csv(mp_res.sessions_path).loc[0, "a2c"]) == 1


def test_statsig_console_api_human_shifts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STATSIG_CONSOLE_KEY", "console-test-key")

    def statsig_transport(
        method: str, url: str, headers: dict[str, str], body: bytes | None, timeout_s: int
    ) -> tuple[int, bytes]:
        assert headers["STATSIG-API-KEY"] == "console-test-key"
        if url.endswith("/console/v1/experiments"):
            return 200, json.dumps({"data": [{"id": "exp_checkout_v2", "name": "Checkout V2"}]}).encode("utf-8")
        if url.endswith("/console/v1/experiments/exp_checkout_v2/pulse_results"):
            return 200, json.dumps(
                {
                    "data": {
                        "results": [
                            {
                                "metricName": "add_to_cart",
                                "control": {"name": "Control", "unitCount": 5000, "mean": 0.12},
                                "test": {"name": "Treatment", "unitCount": 5000, "mean": 0.155},
                            }
                        ]
                    }
                }
            ).encode("utf-8")
        raise AssertionError(f"Unexpected URL: {url}")

    res = ingest_analytics(
        AnalyticsConnectorConfig(provider="statsig"),
        shop_id="statsig-shop",
        out_dir=tmp_path / "statsig_out",
        transport=statsig_transport,
    )
    assert res.n_experiments == 1
    assert res.human_shifts_path is not None
    df = pd.read_csv(res.human_shifts_path)
    assert df.loc[0, "shop_id"] == "statsig-shop"
    assert float(df.loc[0, "human_delta"]) == pytest.approx(0.035)


def test_file_connector_and_end_to_end_simulation(tmp_path: Path) -> None:
    """Full Stage 0 -> Stages 1-6 -> Stage 7 DemoStorePair -> Stage 8 end-to-end test at $0."""
    raw_events_path = tmp_path / "posthog_export.json"
    raw_events_path.write_text(json.dumps({"results": _make_sample_posthog_events()}), encoding="utf-8")

    raw_exps_path = tmp_path / "posthog_experiments.json"
    raw_exps_path.write_text(
        json.dumps(
            [
                {
                    "id": "exp-1",
                    "name": "Demo Badge Test",
                    "shop_id": "demo-connected",
                    "variants": {
                        "control": {"exposure": 400, "conversions": 40},
                        "treatment": {"exposure": 400, "conversions": 64},
                    },
                }
            ]
        ),
        encoding="utf-8",
    )

    with DemoStorePair() as pair:
        cfg = ExperimentConfig(
            name="e2e-connector-test",
            seed=7,
            output_dir=str(tmp_path / "run_e2e"),
            target=StoreTargetConfig(
                shop_id="demo-connected",
                shop_name="Demo Connected Store",
                industry="Apparel",
                control_url=pair.control_url,
                treatment_url=pair.treatment_url,
            ),
            connector=AnalyticsConnectorConfig(
                provider="posthog",
                events_export_path=str(raw_events_path),
                experiments_export_path=str(raw_exps_path),
                start_date="2026-01-01",
                end_date="2026-02-01",
            ),
            population=PopulationConfig(
                mode="connector",
                n_agents=4,
                segmentation=SegmentationConfig(method="kmeans", k=3),
            ),
            simulation=SimulationConfig(
                runner="structured_loop",
                llm_profile="shopper",
                perception="text",
                trials=1,
                concurrency=2,
                max_steps=6,
            ),
            llm_profiles={"shopper": LLMProfileConfig(backend="mock", model="mock")},
        )
        stats = run_experiment(cfg)

    out_dir = tmp_path / "run_e2e"
    assert (out_dir / "ingested" / "sessions.csv").exists()
    assert (out_dir / "ingested" / "events.csv").exists()
    assert (out_dir / "ingested" / "human_shifts.csv").exists()
    assert (out_dir / "population.json").exists()
    assert (out_dir / "REPORT.md").exists()
    assert stats["sessions_total"] == 8
    assert stats["sessions_errored"] == 0

    # Confirm emitted human_shifts.csv plugs directly into Stage 8 evaluate_multi_shop
    ms = evaluate_multi_shop(
        [out_dir / "sessions.jsonl"],
        out_dir / "ingested" / "human_shifts.csv",
        bootstrap_resamples=200,
    )
    assert ms["shops"] == 1
    assert "sign_alignment" in ms
    assert "bayesian_alignment_prob" in ms
