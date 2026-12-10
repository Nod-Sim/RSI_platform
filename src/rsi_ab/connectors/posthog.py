"""PostHog read-only analytics & experiments connector.

Supports:
- Live PostHog API (HogQL `/api/projects/{id}/query/` for pre-experiment events
  and `/api/projects/{id}/experiments/` for historical human A/B outcomes), and
- Offline JSON / NDJSON / CSV exports from PostHog with zero API credentials.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any

from .base import (
    AnalyticsConnector,
    ExperimentOutcome,
    NormalizedEvent,
    extract_normalized_event,
)

_SAFE_ISO_RE = re.compile(r"^[0-9T:\-+.Z ]+$")


def _parse_properties(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            return {}
    return {}


def _load_json_or_ndjson(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if path.suffix.lower() in {".jsonl", ".ndjson"} or not text.startswith(("{", "[")):
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    data = json.loads(text)
    if isinstance(data, list):
        return [r for r in data if isinstance(r, dict)]
    if isinstance(data, dict):
        for key in ("results", "events", "data"):
            if isinstance(data.get(key), list):
                return [r for r in data[key] if isinstance(r, dict)]
    return []


def _extract_posthog_experiment_outcome(
    exp: dict[str, Any],
    *,
    default_shop_id: str,
) -> ExperimentOutcome | None:
    """Parse a PostHog experiment object (with variant counts/rates) into ExperimentOutcome."""
    exp_id = str(exp.get("id") or exp.get("feature_flag_key") or exp.get("key") or "")
    exp_name = str(exp.get("name") or exp_id or "posthog_experiment")
    shop_id = str(exp.get("shop_id") or default_shop_id)

    # Support either explicit `variants` dict/list or PostHog `results.variants` / `insight` structure
    variants_raw = exp.get("variants")
    if variants_raw is None and isinstance(exp.get("results"), dict):
        variants_raw = exp["results"].get("variants") or exp["results"].get("insight")

    control: dict[str, Any] | None = None
    treatment: dict[str, Any] | None = None

    if isinstance(variants_raw, dict):
        for k, v in variants_raw.items():
            if not isinstance(v, dict):
                continue
            item = {"key": k, **v}
            if str(k).lower() in {"control", "baseline", "a"} and control is None:
                control = item
            elif treatment is None:
                treatment = item
    elif isinstance(variants_raw, list):
        for v in variants_raw:
            if not isinstance(v, dict):
                continue
            key = str(v.get("key") or v.get("variant") or v.get("name") or "")
            if key.lower() in {"control", "baseline", "a"} and control is None:
                control = {"key": key, **v}
            elif treatment is None:
                treatment = {"key": key or "test", **v}
        if control is None and len(variants_raw) >= 2 and isinstance(variants_raw[0], dict):
            control = {"key": str(variants_raw[0].get("key", "control")), **variants_raw[0]}
            treatment = {"key": str(variants_raw[1].get("key", "test")), **variants_raw[1]}

    if not control or not treatment:
        return None

    def _counts_and_rate(v: dict[str, Any]) -> tuple[int, int, float] | None:
        n = v.get("exposure") or v.get("exposures") or v.get("n") or v.get("count") or v.get("participants")
        k = v.get("conversions") or v.get("k") or v.get("success_count") or v.get("converted")
        rate = v.get("conversion_rate") or v.get("rate")
        if n is not None and k is not None and int(n) > 0:
            n_i, k_i = int(n), int(k)
            return n_i, k_i, k_i / n_i
        if rate is not None:
            n_i = int(n) if n is not None else 0
            r_f = float(rate)
            return n_i, round(r_f * n_i), r_f
        return None

    c_stats = _counts_and_rate(control)
    t_stats = _counts_and_rate(treatment)
    if c_stats is None or t_stats is None:
        return None

    n_c, k_c, r_c = c_stats
    n_t, k_t, r_t = t_stats
    return ExperimentOutcome(
        shop_id=shop_id,
        experiment_id=exp_id or exp_name,
        experiment_name=exp_name,
        control_key=str(control.get("key", "control")),
        treatment_key=str(treatment.get("key", "test")),
        n_control=n_c,
        k_control=k_c,
        n_treatment=n_t,
        k_treatment=k_t,
        rate_control=r_c,
        rate_treatment=r_t,
        human_delta=r_t - r_c,
        start_date=str(exp.get("start_date") or "") or None,
        end_date=str(exp.get("end_date") or "") or None,
        metric_name=str(exp.get("metric_name") or "conversion"),
    )


class PostHogConnector(AnalyticsConnector):
    """Connects to PostHog (live HogQL + Experiments API or local exports)."""

    provider_name = "posthog"
    default_host = "https://us.posthog.com"
    default_api_key_env = "POSTHOG_API_KEY"

    def _headers(self) -> dict[str, str]:
        token = self._require_env(self.cfg.api_key_env or self.default_api_key_env)
        return {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

    def _base_url(self) -> str:
        host = (self.cfg.host or self.default_host).rstrip("/")
        if not self.cfg.project_id:
            raise RuntimeError("PostHog live API requires connector.project_id")
        return f"{host}/api/projects/{self.cfg.project_id}"

    def _record_to_event(self, row: dict[str, Any]) -> NormalizedEvent | None:
        props = _parse_properties(row.get("properties"))
        # Merge top-level fields if present in flattened CSV exports
        for k, v in row.items():
            if k not in {"event", "distinct_id", "timestamp", "properties"} and k not in props:
                props[k] = v
        return extract_normalized_event(
            shop_id=str(row.get("shop_id") or self.shop_id),
            event_name=str(row.get("event") or ""),
            raw_user_id=row.get("distinct_id") or props.get("distinct_id"),
            timestamp=row.get("timestamp"),
            properties=props,
            mapping=self.cfg.mapping,
        )

    def _fetch_events_from_file(self, path: Path) -> list[NormalizedEvent]:
        events: list[NormalizedEvent] = []
        if path.suffix.lower() == ".csv":
            with path.open("r", encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    ev = self._record_to_event(row)
                    if ev is not None:
                        events.append(ev)
        else:
            for row in _load_json_or_ndjson(path):
                ev = self._record_to_event(row)
                if ev is not None:
                    events.append(ev)
        return events

    def fetch_events(self) -> list[NormalizedEvent]:
        if self.cfg.events_export_path:
            return self._fetch_events_from_file(Path(self.cfg.events_export_path))

        # Build HogQL query with strict ISO timestamp validation to prevent injection
        where_clauses: list[str] = []
        if self.cfg.start_date:
            if not _SAFE_ISO_RE.match(self.cfg.start_date):
                raise ValueError(f"Invalid start_date format: {self.cfg.start_date!r}")
            where_clauses.append(f"timestamp >= parseDateTimeBestEffort('{self.cfg.start_date}')")
        if self.cfg.end_date:
            if not _SAFE_ISO_RE.match(self.cfg.end_date):
                raise ValueError(f"Invalid end_date format: {self.cfg.end_date!r}")
            where_clauses.append(f"timestamp < parseDateTimeBestEffort('{self.cfg.end_date}')")
        where_sql = f" WHERE {' AND '.join(where_clauses)}" if where_clauses else ""
        hogql = (
            "SELECT event, distinct_id, timestamp, properties "
            f"FROM events{where_sql} "
            "ORDER BY timestamp ASC "
            f"LIMIT {int(self.cfg.max_events)}"
        )

        payload = json.dumps({"query": {"kind": "HogQLQuery", "query": hogql}}).encode("utf-8")
        _, raw_bytes = self.transport("POST", f"{self._base_url()}/query/", self._headers(), payload, 60)
        data = json.loads(raw_bytes.decode("utf-8"))
        cols = data.get("columns") or ["event", "distinct_id", "timestamp", "properties"]
        rows = data.get("results") or []

        events: list[NormalizedEvent] = []
        for row in rows:
            rec = dict(zip(cols, row, strict=False)) if isinstance(row, list) else row
            if isinstance(rec, dict):
                ev = self._record_to_event(rec)
                if ev is not None:
                    events.append(ev)
        return events

    def fetch_experiments(self) -> list[ExperimentOutcome]:
        if self.cfg.experiments_export_path:
            raw_list = _load_json_or_ndjson(Path(self.cfg.experiments_export_path))
        elif self.cfg.events_export_path:
            # Offline event-only mode without an experiments export file
            return []
        else:
            _, raw_bytes = self.transport("GET", f"{self._base_url()}/experiments/", self._headers(), None, 30)
            payload = json.loads(raw_bytes.decode("utf-8"))
            raw_list = payload.get("results", payload) if isinstance(payload, dict) else payload
            if not isinstance(raw_list, list):
                raw_list = []

        filter_ids = {str(x) for x in self.cfg.experiment_ids}
        outcomes: list[ExperimentOutcome] = []
        for item in raw_list:
            if not isinstance(item, dict):
                continue
            eid = str(item.get("id") or item.get("feature_flag_key") or item.get("key") or "")
            if filter_ids and eid not in filter_ids:
                continue
            outcome = _extract_posthog_experiment_outcome(item, default_shop_id=self.shop_id)
            if outcome is not None:
                outcomes.append(outcome)
        return outcomes
