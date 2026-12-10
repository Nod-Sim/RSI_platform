"""Amplitude read-only analytics & experiments connector.

Supports:
- Live Amplitude Export API (`/api/2/export`, returning `.zip` of `.json.gz` NDJSON chunks), and
- Offline `.zip`, `.gz`, `.jsonl`/`.ndjson`, or `.json` Amplitude exports.
"""

from __future__ import annotations

import base64
import gzip
import io
import json
import urllib.parse
import zipfile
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


def _iter_amplitude_bytes(raw: bytes) -> list[dict[str, Any]]:
    """Decode Amplitude Export API payload: zip of gzipped NDJSON, raw gzip, JSON array, or NDJSON."""
    records: list[dict[str, Any]] = []
    if not raw:
        return records

    # ZIP archive (standard Amplitude Export API format)
    if raw[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            for name in zf.namelist():
                chunk = zf.read(name)
                records.extend(_iter_amplitude_bytes(chunk))
        return records

    # GZIP stream
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)

    text = raw.decode("utf-8").strip()
    if not text:
        return records
    if text.startswith("["):
        data = json.loads(text)
        return [r for r in data if isinstance(r, dict)]
    for line in text.splitlines():
        line = line.strip()
        if line:
            obj = json.loads(line)
            if isinstance(obj, dict):
                records.append(obj)
    return records


def _to_amplitude_hour(iso_str: str) -> str:
    dt = parse_iso_timestamp(iso_str)
    if dt is None:
        raise ValueError(f"Invalid date for Amplitude export: {iso_str!r}")
    return dt.strftime("%Y%m%dT%H")


class AmplitudeConnector(AnalyticsConnector):
    """Connects to Amplitude Export API or local Amplitude export archives."""

    provider_name = "amplitude"
    default_host = "https://amplitude.com"
    default_api_key_env = "AMPLITUDE_API_KEY"
    default_api_secret_env = "AMPLITUDE_SECRET_KEY"

    def _auth_headers(self) -> dict[str, str]:
        api_key = self._require_env(self.cfg.api_key_env or self.default_api_key_env)
        secret = self._require_env(self.cfg.api_secret_env or self.default_api_secret_env)
        token = base64.b64encode(f"{api_key}:{secret}".encode()).decode("ascii")
        return {"Authorization": f"Basic {token}", "Accept": "*/*"}

    def _record_to_event(self, row: dict[str, Any]) -> NormalizedEvent | None:
        props: dict[str, Any] = {}
        if isinstance(row.get("event_properties"), dict):
            props.update(row["event_properties"])
        if row.get("session_id") not in (None, "", -1):
            props.setdefault("session_id", str(row["session_id"]))
        if row.get("price") is not None and "price" not in props:
            props["price"] = row["price"]
        if row.get("revenue") is not None and "revenue" not in props:
            props["revenue"] = row["revenue"]
        if row.get("quantity") is not None and "quantity" not in props:
            props["quantity"] = row["quantity"]

        uid = row.get("user_id") or row.get("amplitude_id") or row.get("device_id")
        ts = row.get("event_time") or row.get("client_event_time") or row.get("server_upload_time")
        return extract_normalized_event(
            shop_id=str(row.get("shop_id") or self.shop_id),
            event_name=str(row.get("event_type") or row.get("event") or ""),
            raw_user_id=uid,
            timestamp=ts,
            properties=props,
            mapping=self.cfg.mapping,
        )

    def fetch_events(self) -> list[NormalizedEvent]:
        if self.cfg.events_export_path:
            raw = Path(self.cfg.events_export_path).read_bytes()
        else:
            if not self.cfg.start_date or not self.cfg.end_date:
                raise RuntimeError("Amplitude live Export API requires connector.start_date and connector.end_date")
            host = (self.cfg.host or self.default_host).rstrip("/")
            qs = urllib.parse.urlencode(
                {"start": _to_amplitude_hour(self.cfg.start_date), "end": _to_amplitude_hour(self.cfg.end_date)}
            )
            _, raw = self.transport("GET", f"{host}/api/2/export?{qs}", self._auth_headers(), None, 60)

        events: list[NormalizedEvent] = []
        for rec in _iter_amplitude_bytes(raw):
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
