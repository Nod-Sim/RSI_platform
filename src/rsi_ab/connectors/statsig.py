"""Statsig Console API & experimentation outcomes connector.

Primarily ingests experiment definitions and real human Pulse lifts into
`human_shifts.csv` for Stage 8 SimGym calibration (Sign Alignment, Pearson r,
Calibration Slope, Bayesian Alignment Probability). Also supports optional
offline event exports when provided.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .base import (
    AnalyticsConnector,
    ExperimentOutcome,
    NormalizedEvent,
    extract_normalized_event,
)
from .posthog import _extract_posthog_experiment_outcome, _load_json_or_ndjson


def _extract_statsig_experiment_outcome(
    exp: dict[str, Any],
    pulse: dict[str, Any] | None,
    *,
    default_shop_id: str,
) -> ExperimentOutcome | None:
    """Parse Statsig experiment + Pulse results into canonical ExperimentOutcome."""
    exp_id = str(exp.get("id") or exp.get("name") or "")
    exp_name = str(exp.get("name") or exp_id or "statsig_experiment")
    shop_id = str(exp.get("shop_id") or default_shop_id)

    # First try Statsig pulse format: {"data": {"results": [{"metricName": ..., "control": ..., "test": ...}]}}
    source = pulse if pulse is not None else exp
    results_block = source.get("pulse_results") or source.get("results")
    if isinstance(source.get("data"), dict):
        results_block = source["data"].get("results") or source["data"].get("metrics") or results_block

    if isinstance(results_block, list) and results_block:
        metric = results_block[0]
        if isinstance(metric, dict):
            ctrl = metric.get("control") or {}
            test = metric.get("test") or metric.get("treatment") or {}
            if isinstance(ctrl, dict) and isinstance(test, dict):
                n_c = int(ctrl.get("unitCount") or ctrl.get("units") or ctrl.get("n") or 0)
                n_t = int(test.get("unitCount") or test.get("units") or test.get("n") or 0)
                r_c = ctrl.get("mean") if ctrl.get("mean") is not None else ctrl.get("rate")
                r_t = test.get("mean") if test.get("mean") is not None else test.get("rate")
                if r_c is not None and r_t is not None:
                    r_cf, r_tf = float(r_c), float(r_t)
                    k_c = int(ctrl.get("numerator") or round(r_cf * n_c))
                    k_t = int(test.get("numerator") or round(r_tf * n_t))
                    return ExperimentOutcome(
                        shop_id=shop_id,
                        experiment_id=exp_id or exp_name,
                        experiment_name=exp_name,
                        control_key=str(ctrl.get("name") or "Control"),
                        treatment_key=str(test.get("name") or "Test"),
                        n_control=n_c,
                        k_control=k_c,
                        n_treatment=n_t,
                        k_treatment=k_t,
                        rate_control=r_cf,
                        rate_treatment=r_tf,
                        human_delta=r_tf - r_cf,
                        start_date=str(exp.get("startTime") or exp.get("start_date") or "") or None,
                        end_date=str(exp.get("endTime") or exp.get("end_date") or "") or None,
                        metric_name=str(metric.get("metricName") or metric.get("name") or "conversion"),
                    )

    # Fallback to generic variants dict/list structure
    return _extract_posthog_experiment_outcome(exp, default_shop_id=default_shop_id)


class StatsigConnector(AnalyticsConnector):
    """Connects to Statsig Console API or local Statsig experiment exports."""

    provider_name = "statsig"
    default_host = "https://statsigapi.net"
    default_api_key_env = "STATSIG_CONSOLE_KEY"

    def _headers(self) -> dict[str, str]:
        key = self._require_env(self.cfg.api_key_env or self.default_api_key_env)
        return {"STATSIG-API-KEY": key, "Accept": "application/json"}

    def fetch_events(self) -> list[NormalizedEvent]:
        if not self.cfg.events_export_path:
            return []
        rows = _load_json_or_ndjson(Path(self.cfg.events_export_path))
        events: list[NormalizedEvent] = []
        for row in rows:
            meta = dict(row.get("metadata") or {}) if isinstance(row.get("metadata"), dict) else {}
            if row.get("value") is not None and "value" not in meta:
                meta["value"] = row["value"]
            user = row.get("user") if isinstance(row.get("user"), dict) else {}
            uid = user.get("userID") or row.get("userID") or row.get("user_id")
            ev = extract_normalized_event(
                shop_id=str(row.get("shop_id") or self.shop_id),
                event_name=str(row.get("eventName") or row.get("event") or ""),
                raw_user_id=uid,
                timestamp=row.get("time") or row.get("timestamp"),
                properties=meta,
                mapping=self.cfg.mapping,
            )
            if ev is not None:
                events.append(ev)
        return events

    def fetch_experiments(self) -> list[ExperimentOutcome]:
        filter_ids = {str(x) for x in self.cfg.experiment_ids}
        if self.cfg.experiments_export_path:
            raw_list = _load_json_or_ndjson(Path(self.cfg.experiments_export_path))
            outcomes: list[ExperimentOutcome] = []
            for item in raw_list:
                eid = str(item.get("id") or item.get("name") or "")
                if filter_ids and eid not in filter_ids:
                    continue
                out = _extract_statsig_experiment_outcome(item, None, default_shop_id=self.shop_id)
                if out is not None:
                    outcomes.append(out)
            return outcomes

        host = (self.cfg.host or self.default_host).rstrip("/")
        headers = self._headers()
        _, raw_bytes = self.transport("GET", f"{host}/console/v1/experiments", headers, None, 30)
        payload = json.loads(raw_bytes.decode("utf-8"))
        exps = payload.get("data", payload) if isinstance(payload, dict) else payload
        if not isinstance(exps, list):
            return []

        outcomes = []
        for exp in exps:
            if not isinstance(exp, dict):
                continue
            eid = str(exp.get("id") or exp.get("name") or "")
            if not eid or (filter_ids and eid not in filter_ids):
                continue
            pulse: dict[str, Any] | None = None
            if "pulse_results" not in exp and "results" not in exp:
                try:
                    _, p_bytes = self.transport(
                        "GET", f"{host}/console/v1/experiments/{eid}/pulse_results", headers, None, 30
                    )
                    pulse = json.loads(p_bytes.decode("utf-8"))
                except RuntimeError:
                    pulse = None
            out = _extract_statsig_experiment_outcome(exp, pulse, default_shop_id=self.shop_id)
            if out is not None:
                outcomes.append(out)
        return outcomes
