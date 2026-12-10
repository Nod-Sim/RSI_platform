"""Generic CSV / JSON / JSONL analytics export connector (Segment, GA4, warehouse dumps)."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from .base import (
    AnalyticsConnector,
    ExperimentOutcome,
    NormalizedEvent,
    extract_normalized_event,
)
from .posthog import _extract_posthog_experiment_outcome, _load_json_or_ndjson, _parse_properties


class FileConnector(AnalyticsConnector):
    """Ingests raw event & experiment exports from local CSV, JSON, or JSONL files."""

    provider_name = "file"

    def _row_to_event(self, row: dict[str, Any]) -> NormalizedEvent | None:
        props = _parse_properties(row.get("properties"))
        for k, v in row.items():
            if k not in {"event", "event_name", "action", "timestamp", "time", "properties"} and k not in props:
                props[k] = v
        event_name = str(row.get("event") or row.get("event_name") or row.get("action") or "")
        uid = row.get("distinct_id") or row.get("user_id") or row.get("buyer_id") or props.get("distinct_id")
        ts = row.get("timestamp") or row.get("time") or row.get("event_time")
        return extract_normalized_event(
            shop_id=str(row.get("shop_id") or self.shop_id),
            event_name=event_name,
            raw_user_id=uid,
            timestamp=ts,
            properties=props,
            mapping=self.cfg.mapping,
        )

    def fetch_events(self) -> list[NormalizedEvent]:
        if not self.cfg.events_export_path:
            raise RuntimeError("provider='file' requires connector.events_export_path")
        path = Path(self.cfg.events_export_path)
        events: list[NormalizedEvent] = []
        if path.suffix.lower() == ".csv":
            with path.open("r", encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    ev = self._row_to_event(row)
                    if ev is not None:
                        events.append(ev)
        else:
            for row in _load_json_or_ndjson(path):
                ev = self._row_to_event(row)
                if ev is not None:
                    events.append(ev)
        return events

    def fetch_experiments(self) -> list[ExperimentOutcome]:
        if not self.cfg.experiments_export_path:
            return []
        path = Path(self.cfg.experiments_export_path)
        outcomes: list[ExperimentOutcome] = []
        if path.suffix.lower() == ".csv":
            with path.open("r", encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    r_c = float(row["rate_control"]) if row.get("rate_control") else 0.0
                    r_t = float(row["rate_treatment"]) if row.get("rate_treatment") else 0.0
                    n_c = int(row["n_control"]) if row.get("n_control") else 0
                    k_c = int(row["k_control"]) if row.get("k_control") else round(r_c * n_c)
                    n_t = int(row["n_treatment"]) if row.get("n_treatment") else 0
                    k_t = int(row["k_treatment"]) if row.get("k_treatment") else round(r_t * n_t)
                    if n_c > 0 and not row.get("rate_control"):
                        r_c = k_c / n_c
                    if n_t > 0 and not row.get("rate_treatment"):
                        r_t = k_t / n_t
                    delta = float(row["human_delta"]) if row.get("human_delta") else (r_t - r_c)
                    outcomes.append(
                        ExperimentOutcome(
                            shop_id=str(row.get("shop_id") or self.shop_id),
                            experiment_id=str(row.get("experiment_id") or row.get("shop_id") or "exp"),
                            experiment_name=str(row.get("experiment_name") or row.get("experiment_id") or "exp"),
                            control_key=str(row.get("control_key") or "control"),
                            treatment_key=str(row.get("treatment_key") or "treatment"),
                            n_control=n_c,
                            k_control=k_c,
                            n_treatment=n_t,
                            k_treatment=k_t,
                            rate_control=r_c,
                            rate_treatment=r_t,
                            human_delta=delta,
                            start_date=row.get("start_date") or None,
                            end_date=row.get("end_date") or None,
                            metric_name=str(row.get("metric_name") or "conversion"),
                        )
                    )
            return outcomes

        for item in _load_json_or_ndjson(path):
            out = _extract_posthog_experiment_outcome(item, default_shop_id=self.shop_id)
            if out is not None:
                outcomes.append(out)
        return outcomes
