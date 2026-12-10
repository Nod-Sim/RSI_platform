"""Factory & top-level entry point for product analytics connectors."""

from __future__ import annotations

from pathlib import Path

from ..config import AnalyticsConnectorConfig
from .amplitude import AmplitudeConnector
from .base import AnalyticsConnector, HttpTransport, IngestResult
from .file_export import FileConnector
from .mixpanel import MixpanelConnector
from .posthog import PostHogConnector
from .statsig import StatsigConnector


def build_connector(
    cfg: AnalyticsConnectorConfig,
    *,
    shop_id: str,
    transport: HttpTransport | None = None,
) -> AnalyticsConnector:
    """Instantiate the configured read-only analytics connector."""
    if cfg.provider == "posthog":
        return PostHogConnector(cfg, shop_id=shop_id, transport=transport)
    if cfg.provider == "amplitude":
        return AmplitudeConnector(cfg, shop_id=shop_id, transport=transport)
    if cfg.provider == "mixpanel":
        return MixpanelConnector(cfg, shop_id=shop_id, transport=transport)
    if cfg.provider == "statsig":
        return StatsigConnector(cfg, shop_id=shop_id, transport=transport)
    if cfg.provider == "file":
        return FileConnector(cfg, shop_id=shop_id, transport=transport)
    raise ValueError(f"Unsupported analytics connector provider: {cfg.provider}")


def ingest_analytics(
    cfg: AnalyticsConnectorConfig,
    *,
    shop_id: str,
    out_dir: str | Path,
    transport: HttpTransport | None = None,
) -> IngestResult:
    """Run read-only analytics ingestion and emit canonical SimGym CSVs."""
    connector = build_connector(cfg, shop_id=shop_id, transport=transport)
    return connector.ingest(out_dir)
