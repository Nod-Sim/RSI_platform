"""Core abstractions for product analytics & A/B experimentation connectors.

Every connector normalizes raw platform events into the exact canonical SimGym
schema (`sessions.csv` + `events.csv`) with strict pseudonymization and
pre-experiment causal time-window filtering, and extracts historical human A/B
outcomes into `human_shifts.csv` for Stage 8 calibration.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from ..config import AnalyticsConnectorConfig, EventMappingConfig

# Standard PII property keys stripped before any record is kept or serialized.
PII_KEYS = frozenset(
    {
        "email",
        "$email",
        "user_email",
        "phone",
        "$phone",
        "name",
        "full_name",
        "first_name",
        "last_name",
        "ip",
        "$ip",
        "ip_address",
        "address",
        "street",
        "ssn",
    }
)

HttpTransport = Callable[[str, str, dict[str, str], bytes | None, int], tuple[int, bytes]]


def default_http_transport(
    method: str,
    url: str,
    headers: dict[str, str],
    body: bytes | None = None,
    timeout_s: int = 30,
) -> tuple[int, bytes]:
    """Minimal stdlib HTTP transport with zero third-party dependencies."""
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return int(resp.status), resp.read()
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"HTTP {exc.code} from {url}: {detail}") from exc


def parse_iso_timestamp(value: Any) -> datetime | None:
    """Parse ISO-8601 strings or Unix epoch seconds/ms into UTC datetimes."""
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        ts = float(value)
        if ts > 1e12:  # epoch milliseconds
            ts /= 1000.0
        return datetime.fromtimestamp(ts, tz=UTC)
    s = str(value).strip()
    if not s:
        return None
    if s.isdigit():
        return parse_iso_timestamp(float(s))
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        try:
            dt = datetime.strptime(s[:19], "%Y-%m-%d %H:%M:%S")
        except ValueError:
            return None
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)


def strip_pii(props: dict[str, Any]) -> dict[str, Any]:
    """Remove direct PII keys from a property dict (case-insensitive)."""
    return {k: v for k, v in props.items() if k.lower() not in PII_KEYS}


class Pseudonymizer:
    """Deterministic HMAC-SHA256 pseudonymizer for buyer and session identifiers."""

    def __init__(self, *, enabled: bool = True, salt: str | None = None, salt_env: str = "RSI_AB_PSEUDONYM_SALT") -> None:
        self.enabled = enabled
        resolved = salt if salt is not None else os.environ.get(salt_env, "rsi-ab-default-pseudonym-salt")
        self._key = resolved.encode("utf-8")

    def buyer_token(self, raw_id: str) -> str:
        clean = str(raw_id).strip()
        if not self.enabled:
            return clean
        digest = hmac.new(self._key, clean.encode("utf-8"), hashlib.sha256).hexdigest()[:16]
        return f"buyer_{digest}"

    def session_token(self, raw_session_id: str) -> str:
        clean = str(raw_session_id).strip()
        if not self.enabled:
            return clean
        digest = hmac.new(self._key, f"sess:{clean}".encode(), hashlib.sha256).hexdigest()[:16]
        return f"sess_{digest}"


@dataclass(slots=True)
class NormalizedEvent:
    """Provider-agnostic single user interaction before sessionization."""

    shop_id: str
    raw_user_id: str
    timestamp: datetime
    action: str  # view | search | a2c | checkout | purchase | pageview | other
    raw_session_id: str | None = None
    item_id: str = ""
    category: str = ""
    title: str = ""
    price: float | None = None
    description: str = ""
    quantity: int = 1


@dataclass(slots=True)
class ExperimentOutcome:
    """Canonical historical human A/B experiment outcome for Stage 8 calibration."""

    shop_id: str
    experiment_id: str
    experiment_name: str
    control_key: str
    treatment_key: str
    n_control: int
    k_control: int
    n_treatment: int
    k_treatment: int
    rate_control: float
    rate_treatment: float
    human_delta: float
    start_date: str | None = None
    end_date: str | None = None
    metric_name: str = "add_to_cart"

    def to_row(self) -> dict[str, Any]:
        return {
            "shop_id": self.shop_id,
            "experiment_id": self.experiment_id,
            "experiment_name": self.experiment_name,
            "control_key": self.control_key,
            "treatment_key": self.treatment_key,
            "n_control": self.n_control,
            "k_control": self.k_control,
            "n_treatment": self.n_treatment,
            "k_treatment": self.k_treatment,
            "rate_control": round(self.rate_control, 6),
            "rate_treatment": round(self.rate_treatment, 6),
            "human_delta": round(self.human_delta, 6),
            "start_date": self.start_date or "",
            "end_date": self.end_date or "",
            "metric_name": self.metric_name,
        }


@dataclass(slots=True)
class IngestResult:
    """Paths and summary statistics produced by an analytics ingestion run."""

    provider: str
    sessions_path: Path
    events_path: Path
    human_shifts_path: Path | None
    summary_path: Path
    n_raw_events: int
    n_sessions: int
    n_buyers: int
    n_experiments: int
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "sessions_path": str(self.sessions_path),
            "events_path": str(self.events_path),
            "human_shifts_path": str(self.human_shifts_path) if self.human_shifts_path else None,
            "summary_path": str(self.summary_path),
            "n_raw_events": self.n_raw_events,
            "n_sessions": self.n_sessions,
            "n_buyers": self.n_buyers,
            "n_experiments": self.n_experiments,
            "metadata": self.metadata,
        }


def _first_present(props: dict[str, Any], keys: list[str]) -> Any:
    for k in keys:
        if k in props and props[k] not in (None, ""):
            return props[k]
    return None


def _to_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    if isinstance(val, (int, float)):
        return float(val)
    cleaned = re.sub(r"[^0-9.\-]", "", str(val))
    try:
        return float(cleaned) if cleaned else None
    except ValueError:
        return None


def classify_event_action(event_name: str, props: dict[str, Any], mapping: EventMappingConfig) -> str:
    """Map a provider-specific event name (and optional URL) to a canonical SimGym action."""
    norm = event_name.strip().lower()
    if norm in {e.lower() for e in mapping.purchase_events}:
        return "purchase"
    if norm in {e.lower() for e in mapping.checkout_events}:
        return "checkout"
    if norm in {e.lower() for e in mapping.a2c_events}:
        return "a2c"
    if norm in {e.lower() for e in mapping.search_events}:
        return "search"
    if norm in {e.lower() for e in mapping.view_events}:
        return "view"
    if norm in {"$pageview", "pageview", "page_view", "page viewed"}:
        url = str(_first_present(props, mapping.url_keys) or "")
        if url and mapping.product_url_regex and re.search(mapping.product_url_regex, url):
            return "view"
        return "pageview"
    return "other"


def extract_normalized_event(
    *,
    shop_id: str,
    event_name: str,
    raw_user_id: Any,
    timestamp: Any,
    properties: dict[str, Any],
    mapping: EventMappingConfig,
) -> NormalizedEvent | None:
    """Build a NormalizedEvent from a raw record after stripping direct PII."""
    ts = parse_iso_timestamp(timestamp)
    if ts is None:
        return None
    # Read user_id BEFORE stripping PII just in case distinct_id wasn't passed separately
    uid = raw_user_id if raw_user_id not in (None, "") else _first_present(properties, mapping.user_id_keys)
    if uid in (None, ""):
        return None

    clean_props = strip_pii(properties)
    action = classify_event_action(event_name, clean_props, mapping)

    raw_sid = _first_present(clean_props, mapping.session_id_keys)
    item_id = str(_first_present(clean_props, mapping.item_id_keys) or "")
    title = str(_first_present(clean_props, mapping.title_keys) or "")
    category = str(_first_present(clean_props, mapping.category_keys) or "")
    price = _to_float(_first_present(clean_props, mapping.price_keys))
    description = str(_first_present(clean_props, mapping.description_keys) or "")

    # Infer item slug/title from product URL if pageview-derived view lacked explicit title
    if action == "view" and not title and not item_id:
        url = str(_first_present(clean_props, mapping.url_keys) or "")
        m = re.search(mapping.product_url_regex, url) if (url and mapping.product_url_regex) else None
        if m:
            slug = m.group(1)
            item_id = slug
            title = slug.replace("-", " ").replace("_", " ").strip().title()

    qty_raw = clean_props.get("quantity", 1)
    try:
        qty = max(1, int(qty_raw))
    except (TypeError, ValueError):
        qty = 1

    return NormalizedEvent(
        shop_id=shop_id,
        raw_user_id=str(uid),
        timestamp=ts,
        action=action,
        raw_session_id=str(raw_sid) if raw_sid not in (None, "") else None,
        item_id=item_id,
        category=category,
        title=title,
        price=price,
        description=description,
        quantity=qty,
    )


def filter_causal_window(
    events: list[NormalizedEvent],
    *,
    start_date: str | None = None,
    end_date: str | None = None,
) -> list[NormalizedEvent]:
    """Enforce pre-experiment causal window [start_date, end_date) so personas never leak treatment."""
    start_dt = parse_iso_timestamp(start_date) if start_date else None
    end_dt = parse_iso_timestamp(end_date) if end_date else None
    out: list[NormalizedEvent] = []
    for ev in events:
        if start_dt and ev.timestamp < start_dt:
            continue
        if end_dt and ev.timestamp >= end_dt:
            continue
        out.append(ev)
    return out


def sessionize_events(
    events: list[NormalizedEvent],
    *,
    pseudonymizer: Pseudonymizer,
    session_timeout_s: int = 1800,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Convert normalized events into canonical SimGym (sessions_df, events_df).

    - Uses platform-provided `raw_session_id` when present; otherwise groups per-user
      events separated by `<= session_timeout_s` into derived sessions.
    - Computes all 10 `DEFAULT_SESSION_FEATURES` expected by Stage 1 segmentation.
    - Emits pseudonymized `buyer_token` and `session_id` with zero raw PII.
    """
    session_cols = [
        "shop_id",
        "session_id",
        "buyer_token",
        "started_at",
        "duration_s",
        "n_events",
        "product_views",
        "distinct_items",
        "searches",
        "a2c",
        "checkout",
        "purchase",
        "cart_value",
        "order_value",
    ]
    event_cols = [
        "shop_id",
        "session_id",
        "buyer_token",
        "timestamp",
        "action",
        "item_id",
        "category",
        "title",
        "price",
        "description",
    ]
    if not events:
        return pd.DataFrame(columns=session_cols), pd.DataFrame(columns=event_cols)

    # Sort deterministically by (shop, user, timestamp)
    ordered = sorted(events, key=lambda e: (e.shop_id, e.raw_user_id, e.timestamp))

    # Assign raw session keys
    assigned: list[tuple[str, NormalizedEvent]] = []
    last_ts_by_user: dict[tuple[str, str], datetime] = {}
    seq_by_user: dict[tuple[str, str], int] = {}

    for ev in ordered:
        ukey = (ev.shop_id, ev.raw_user_id)
        if ev.raw_session_id:
            skey = f"{ev.shop_id}:{ev.raw_user_id}:{ev.raw_session_id}"
        else:
            prev_ts = last_ts_by_user.get(ukey)
            if prev_ts is None or (ev.timestamp - prev_ts).total_seconds() > session_timeout_s:
                seq_by_user[ukey] = seq_by_user.get(ukey, 0) + 1
            last_ts_by_user[ukey] = ev.timestamp
            skey = f"{ev.shop_id}:{ev.raw_user_id}:auto-{seq_by_user[ukey]}"
        assigned.append((skey, ev))

    # Group by session key
    grouped: dict[str, list[NormalizedEvent]] = {}
    for skey, ev in assigned:
        grouped.setdefault(skey, []).append(ev)

    session_rows: list[dict[str, Any]] = []
    event_rows: list[dict[str, Any]] = []

    for skey, evs in grouped.items():
        evs.sort(key=lambda e: e.timestamp)
        first = evs[0]
        buyer_tok = pseudonymizer.buyer_token(first.raw_user_id)
        sess_tok = pseudonymizer.session_token(skey)

        duration_s = max(0.0, (evs[-1].timestamp - evs[0].timestamp).total_seconds())
        product_views = sum(1 for e in evs if e.action == "view")
        distinct_items = len(
            {
                (e.item_id or e.title).strip().lower()
                for e in evs
                if e.action in ("view", "a2c", "purchase") and (e.item_id or e.title)
            }
        )
        searches = sum(1 for e in evs if e.action == "search")
        a2c_count = sum(1 for e in evs if e.action == "a2c")
        checkout_count = sum(1 for e in evs if e.action == "checkout")
        purchase_count = sum(1 for e in evs if e.action == "purchase")
        cart_value = sum((e.price or 0.0) * e.quantity for e in evs if e.action == "a2c")
        order_value = sum((e.price or 0.0) * e.quantity for e in evs if e.action == "purchase")

        session_rows.append(
            {
                "shop_id": first.shop_id,
                "session_id": sess_tok,
                "buyer_token": buyer_tok,
                "started_at": first.timestamp.isoformat(),
                "duration_s": round(duration_s, 2),
                "n_events": len(evs),
                "product_views": product_views,
                "distinct_items": distinct_items,
                "searches": searches,
                "a2c": a2c_count,
                "checkout": checkout_count,
                "purchase": purchase_count,
                "cart_value": round(cart_value, 2),
                "order_value": round(order_value, 2),
            }
        )

        for e in evs:
            event_rows.append(
                {
                    "shop_id": e.shop_id,
                    "session_id": sess_tok,
                    "buyer_token": buyer_tok,
                    "timestamp": e.timestamp.isoformat(),
                    "action": e.action,
                    "item_id": e.item_id,
                    "category": e.category,
                    "title": e.title,
                    "price": e.price,
                    "description": e.description,
                }
            )

    return pd.DataFrame(session_rows, columns=session_cols), pd.DataFrame(event_rows, columns=event_cols)


class AnalyticsConnector(ABC):
    """Base contract for all product analytics & A/B experimentation connectors."""

    provider_name: str = "base"

    def __init__(
        self,
        cfg: AnalyticsConnectorConfig,
        *,
        shop_id: str,
        transport: HttpTransport | None = None,
    ) -> None:
        self.cfg = cfg
        self.shop_id = shop_id
        self.transport: HttpTransport = transport or default_http_transport

    def _require_env(self, env_name: str) -> str:
        val = os.environ.get(env_name, "").strip()
        if not val:
            raise RuntimeError(
                f"{self.provider_name} live API requires environment variable '{env_name}' "
                f"(or supply events_export_path / experiments_export_path for offline ingestion)."
            )
        return val

    @abstractmethod
    def fetch_events(self) -> list[NormalizedEvent]:
        """Fetch raw user events (from live API or offline export) as NormalizedEvents."""

    def fetch_experiments(self) -> list[ExperimentOutcome]:
        """Fetch historical human A/B outcomes for Stage 8 calibration (optional per provider)."""
        return []

    def ingest(self, out_dir: str | Path) -> IngestResult:
        """Run full read-only ingestion: fetch -> causal window -> pseudonymize -> sessionize -> write CSVs."""
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)

        raw_events = self.fetch_events()
        filtered = filter_causal_window(raw_events, start_date=self.cfg.start_date, end_date=self.cfg.end_date)
        if len(filtered) > self.cfg.max_events:
            filtered = filtered[: self.cfg.max_events]

        pseudo = Pseudonymizer(enabled=self.cfg.pseudonymize, salt_env=self.cfg.salt_env)
        sessions_df, events_df = sessionize_events(
            filtered,
            pseudonymizer=pseudo,
            session_timeout_s=self.cfg.session_timeout_s,
        )

        sessions_path = out / "sessions.csv"
        events_path = out / "events.csv"
        sessions_df.to_csv(sessions_path, index=False)
        events_df.to_csv(events_path, index=False)

        outcomes = self.fetch_experiments() if self.cfg.fetch_experiments else []
        human_shifts_path: Path | None = None
        if outcomes:
            human_shifts_path = out / "human_shifts.csv"
            pd.DataFrame([o.to_row() for o in outcomes]).to_csv(human_shifts_path, index=False)

        summary_path = out / "ingest_summary.json"
        res = IngestResult(
            provider=self.provider_name,
            sessions_path=sessions_path,
            events_path=events_path,
            human_shifts_path=human_shifts_path,
            summary_path=summary_path,
            n_raw_events=len(filtered),
            n_sessions=len(sessions_df),
            n_buyers=int(sessions_df["buyer_token"].nunique()) if not sessions_df.empty else 0,
            n_experiments=len(outcomes),
            metadata={
                "shop_id": self.shop_id,
                "start_date": self.cfg.start_date,
                "end_date": self.cfg.end_date,
                "pseudonymized": self.cfg.pseudonymize,
                "session_timeout_s": self.cfg.session_timeout_s,
            },
        )
        summary_path.write_text(json.dumps(res.to_dict(), indent=2), encoding="utf-8")
        return res
