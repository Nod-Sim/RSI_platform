"""Mixpanel read-only raw event export connector.

Supports:
- Live Mixpanel Raw Event Export API (`https://data.mixpanel.com/api/2.0/export`, NDJSON), and
- Offline Mixpanel NDJSON / JSON event exports.
"""

from __future__ import annotations

import base64
import json
import urllib.parse
from pathlib import Path
from typing import Any

from .base import (
    AnalyticsConnector,
    ExperimentOutcome,
    NormalizedEvent,
    extract_normalized_event,
    parse_iso_timestamp,
)
from .posthog import _extract_posthog_experiment_outcome, _load_json_or_ndjson


def _to_mixpanel_date(iso_str: str) -> str:
    dt = parse_iso_timestamp(iso_str)
    if dt is None:
        raise ValueError(f"Invalid date for Mixpanel export: {iso_str!r}")
    return dt.strftime("%Y-%m-%d")


class MixpanelConnector(AnalyticsConnector):
    """Connects to Mixpanel Raw Event Export API or local NDJSON/JSON exports."""

    provider_name = "mixpanel"
    default_host = "https://data.mixpanel.com"
    default_api_key_env = "MIXPANEL_API_SECRET"

    def _auth_headers(self) -> dict[str, str]:
        secret = self._require_env(self.cfg.api_key_env or self.default_api_key_env)
        # Supports either "service_user:service_secret" or legacy "api_secret"
        creds = secret if ":" in secret else f"{secret}:"
        token = base64.b64encode(creds.encode("utf-8")).decode("ascii")
        return {"Authorization": f"Basic {token}", "Accept": "text/plain"}

    def _record_to_event(self, row: dict[str, Any]) -> NormalizedEvent | None:
        props = dict(row.get("properties") or {}) if isinstance(row.get("properties"), dict) else {}
        uid = props.get("distinct_id") or row.get("distinct_id") or props.get("$user_id")
        ts = props.get("time") or row.get("time") or row.get("timestamp")
        return extract_normalized_event(
            shop_id=str(props.get("shop_id") or row.get("shop_id") or self.shop_id),
            event_name=str(row.get("event") or ""),
            raw_user_id=uid,
            timestamp=ts,
            properties=props,
            mapping=self.cfg.mapping,
        )

    def fetch_events(self) -> list[NormalizedEvent]:
        if self.cfg.events_export_path:
            rows = _load_json_or_ndjson(Path(self.cfg.events_export_path))
        else:
            if not self.cfg.start_date or not self.cfg.end_date:
                raise RuntimeError("Mixpanel live Export API requires connector.start_date and connector.end_date")
            host = (self.cfg.host or self.default_host).rstrip("/")
            params: dict[str, str] = {
                "from_date": _to_mixpanel_date(self.cfg.start_date),
                "to_date": _to_mixpanel_date(self.cfg.end_date),
            }
            if self.cfg.project_id:
                params["project_id"] = self.cfg.project_id
            qs = urllib.parse.urlencode(params)
            _, raw = self.transport("GET", f"{host}/api/2.0/export?{qs}", self._auth_headers(), None, 60)
            text = raw.decode("utf-8").strip()
            rows = [json.loads(line) for line in text.splitlines() if line.strip()] if text else []

        events: list[NormalizedEvent] = []
        for rec in rows:
            ev = self._record_to_event(rec)
            if ev is not None:
                events.append(ev)
        return events

    def fetch_experiments(self) -> list[ExperimentOutcome]:
        if not self.cfg.experiments_export_path:
            return []
        raw_list = _load_json_or_ndjson(Path(self.cfg.experiments_export_path))
        filter_ids = {str(x) for x in self.cfg.experiment_ids}
        outcomes: list[ExperimentOutcome] = []
        for item in raw_list:
            eid = str(item.get("id") or item.get("key") or "")
            if filter_ids and eid not in filter_ids:
                continue
            outcome = _extract_posthog_experiment_outcome(item, default_shop_id=self.shop_id)
            if outcome is not None:
                outcomes.append(outcome)
        return outcomes
