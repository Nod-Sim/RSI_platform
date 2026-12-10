"""Declarative Pydantic configuration for config-driven e-commerce A/B simulations.

Every stage of the pipeline (segmentation, persona construction, browser simulation,
LLM/Agent SDK backend, and evaluation) is configured from YAML and validated here.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, model_validator

DEFAULT_SESSION_FEATURES = [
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


class StoreTargetConfig(BaseModel):
    """E-commerce storefront arms (Control A vs Treatment B) and A2C detection rules."""

    shop_id: str = "default-shop"
    shop_name: str = "Online Store"
    industry: str = "E-Commerce"
    control_url: str
    treatment_url: str
    checkout_stop_paths: list[str] = Field(default_factory=lambda: ["/checkout", "/checkouts/"])
    a2c_path_hints: list[str] = Field(default_factory=lambda: ["/cart/add", "/cart"])
    a2c_body_hints: list[str] = Field(default_factory=lambda: ["intent=add", "cartLinesAdd", "cartCreate"])


class SegmentationConfig(BaseModel):
    """Stage 1: Pluggable statistical segmentation over historical session features."""

    method: Literal["kmeans", "gmm", "agglomerative", "rules"] = "kmeans"
    k: int = Field(default=5, ge=2, le=20)
    scaling: Literal["zscore", "robust", "log1p_zscore", "none"] = "zscore"
    features: list[str] = Field(default_factory=lambda: list(DEFAULT_SESSION_FEATURES))
    exclude_cohorts: list[str] = Field(default_factory=lambda: ["immediate_bouncers"])
    max_iter: int = 300
    n_init: int = 10
    params: dict[str, Any] = Field(default_factory=dict)


class ColdStartConfig(BaseModel):
    """Zero-clickstream e-commerce prior persona configuration."""

    categories: list[str] = Field(
        default_factory=lambda: ["hoodies and sweatshirts", "t-shirts", "jeans", "joggers", "jackets"]
    )
    price_tier_shares: dict[Literal["budget", "mid-range", "premium"], float] = Field(
        default_factory=lambda: {"budget": 0.40, "mid-range": 0.45, "premium": 0.15}
    )
    cohort_shares: dict[Literal["skimmers", "engaged_browsers", "deep_researchers"], float] = Field(
        default_factory=lambda: {"skimmers": 0.45, "engaged_browsers": 0.35, "deep_researchers": 0.20}
    )
    include_apparel_sizes: bool = False


class EventMappingConfig(BaseModel):
    """Maps raw analytics event names and property keys into canonical SimGym actions."""

    view_events: list[str] = Field(
        default_factory=lambda: [
            "Product Viewed",
            "product_viewed",
            "view_item",
            "viewed_product",
            "product_view",
        ]
    )
    search_events: list[str] = Field(
        default_factory=lambda: [
            "Products Searched",
            "products_searched",
            "search",
            "product_search",
            "site_search",
        ]
    )
    a2c_events: list[str] = Field(
        default_factory=lambda: [
            "Product Added",
            "product_added",
            "add_to_cart",
            "added_to_cart",
            "cart_add",
        ]
    )
    checkout_events: list[str] = Field(
        default_factory=lambda: [
            "Checkout Started",
            "checkout_started",
            "begin_checkout",
            "started_checkout",
        ]
    )
    purchase_events: list[str] = Field(
        default_factory=lambda: [
            "Order Completed",
            "order_completed",
            "purchase",
            "completed_order",
            "checkout_completed",
        ]
    )
    product_url_regex: str = r"/products?/([^/?#]+)"
    user_id_keys: list[str] = Field(
        default_factory=lambda: ["distinct_id", "user_id", "amplitude_id", "buyer_id", "anonymous_id"]
    )
    session_id_keys: list[str] = Field(default_factory=lambda: ["$session_id", "session_id", "sessionId"])
    item_id_keys: list[str] = Field(default_factory=lambda: ["product_id", "item_id", "sku", "id"])
    title_keys: list[str] = Field(default_factory=lambda: ["name", "product_name", "title", "item_name"])
    category_keys: list[str] = Field(
        default_factory=lambda: ["category", "product_category", "item_category", "collection"]
    )
    price_keys: list[str] = Field(
        default_factory=lambda: ["price", "value", "revenue", "amount", "order_value", "total"]
    )
    description_keys: list[str] = Field(default_factory=lambda: ["description", "product_description"])
    url_keys: list[str] = Field(default_factory=lambda: ["$current_url", "url", "page_url", "$pathname", "path"])


class AnalyticsConnectorConfig(BaseModel):
    """Authorized read-only connector to product analytics & A/B testing platforms."""

    provider: Literal["posthog", "amplitude", "mixpanel", "statsig", "file"] = "posthog"
    # Optional offline export paths (reads locally with zero network/API keys)
    events_export_path: str | None = None
    experiments_export_path: str | None = None

    # Live API settings (credentials are read from env vars, never stored in YAML)
    host: str | None = None
    project_id: str | None = None
    api_key_env: str | None = None
    api_secret_env: str | None = None

    # Pre-experiment causal time window (ISO-8601 date or datetime)
    start_date: str | None = None
    end_date: str | None = None
    max_events: int = Field(default=100_000, ge=1)

    # Sessionization & pseudonymization
    session_timeout_s: int = Field(default=1800, ge=60)
    pseudonymize: bool = True
    salt_env: str = "RSI_AB_PSEUDONYM_SALT"

    # Historical experiment outcome ingestion (emits human_shifts.csv for Stage 8 calibration)
    experiment_ids: list[str] = Field(default_factory=list)
    fetch_experiments: bool = True

    # Event/property schema mapping
    mapping: EventMappingConfig = Field(default_factory=EventMappingConfig)


class PopulationConfig(BaseModel):
    """Stages 1–6: How shopper personas and intents are constructed or loaded."""

    mode: Literal["traffic_grounded", "connector", "cold_start", "byop"] = "traffic_grounded"
    paper_version: Literal["v1_feb", "v2_may"] = "v2_may"
    n_agents: int = Field(default=60, ge=2)

    # Mode = traffic_grounded
    sessions_path: str | None = None
    events_path: str | None = None
    shops_path: str | None = None
    use_generic_donors: bool = False
    segmentation: SegmentationConfig = Field(default_factory=SegmentationConfig)
    llm_profile: str | None = None  # optional LLM for Stage 2 & Stage 5; None -> deterministic fallback
    llm_cache_dir: str | None = None

    # Mode = cold_start
    cold_start: ColdStartConfig = Field(default_factory=ColdStartConfig)

    # Mode = byop (Bring Your Own Personas JSON/JSONL)
    agents_file: str | None = None

    # Ablations (matches SimGym v1 & v2)
    persona_mode: Literal["full", "intent_only", "shopping_intent_only", "product_only"] = "full"

    @model_validator(mode="after")
    def _validate_mode_inputs(self) -> PopulationConfig:
        if self.mode == "traffic_grounded":
            if not self.sessions_path or not self.events_path:
                raise ValueError("population.mode='traffic_grounded' requires sessions_path and events_path")
        elif self.mode == "byop" and not self.agents_file:
            raise ValueError("population.mode='byop' requires agents_file")
        return self


class LLMProfileConfig(BaseModel):
    """Named model + auth profile usable by structured stages, browser runners, or analyst."""

    backend: Literal["litellm", "google_genai", "gemini_cli", "claude_sdk", "google_adk", "mock"] = "mock"
    model: str = "gemini/gemini-2.5-flash"

    # Auth modes:
    # - oauth_subscription: Claude Code CLI login / Gemini CLI OAuth login / Google Cloud ADC
    # - api_key: GEMINI_API_KEY / GOOGLE_API_KEY / ANTHROPIC_API_KEY (or provider-specific env var)
    # - vertex_adc: Google Cloud Vertex AI using `gcloud auth application-default login`
    # - auto: infer from environment
    auth_mode: Literal["auto", "oauth_subscription", "api_key", "vertex_adc"] = "auto"
    vertex_project: str | None = None
    vertex_location: str = "us-central1"

    temperature: float | None = None
    effort: Literal["low", "medium", "high", "xhigh", "max"] = "low"
    max_tokens: int = 4000
    budget_usd: float = Field(default=5.0, ge=0.0)
    max_retries: int = Field(default=3, ge=0)
    extra: dict[str, Any] = Field(default_factory=dict)


class BrowserConfig(BaseModel):
    viewport_width: int = 1280
    viewport_height: int = 900
    headless: bool = True
    executable_path: str | None = None
    settle_ms: int = 600
    nav_timeout_ms: int = 20000
    action_timeout_ms: int = 8000


class SimulationConfig(BaseModel):
    """Stage 7: Live-browser A/B simulation settings."""

    runner: Literal["structured_loop", "claude_sdk", "google_adk"] = "structured_loop"
    llm_profile: str = "shopper"
    perception: Literal["text", "multimodal"] = "multimodal"
    memory: Literal["episodic_full", "none"] = "episodic_full"
    trials: int = Field(default=2, ge=1)
    concurrency: int = Field(default=4, ge=1)
    limit_agents: int = Field(default=0, ge=0, description="0 = run all agents in population")
    max_steps: int = Field(default=25, ge=1)
    time_limit_s: int = Field(default=300, ge=10)
    loop_repeats: int = Field(default=3, ge=2)
    resume: bool = True
    browser: BrowserConfig = Field(default_factory=BrowserConfig)


class EvaluationConfig(BaseModel):
    """Stage 8: Statistical evaluation and report generation."""

    mode: Literal["single_ab", "multi_shop"] = "single_ab"
    human_shifts_path: str | None = None
    target_cohort: str | None = None  # e.g. "skimmers" for SimGym v2 multi-shop
    bootstrap_resamples: int = Field(default=10_000, ge=100)
    write_report_md: bool = True
    llm_trace_audit: bool = False
    analyst_llm_profile: str | None = None


class ExperimentConfig(BaseModel):
    """Top-level declarative experiment specification."""

    name: str
    seed: int = 42
    output_dir: str = "runs/default"
    target: StoreTargetConfig
    connector: AnalyticsConnectorConfig | None = None
    population: PopulationConfig = Field(default_factory=PopulationConfig)
    simulation: SimulationConfig = Field(default_factory=SimulationConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    llm_profiles: dict[str, LLMProfileConfig] = Field(
        default_factory=lambda: {"shopper": LLMProfileConfig(backend="mock", model="mock")}
    )

    @model_validator(mode="after")
    def _validate_profile_refs(self) -> ExperimentConfig:
        if self.population.mode == "connector" and self.connector is None:
            raise ValueError("population.mode='connector' requires top-level 'connector' configuration")
        if self.simulation.llm_profile not in self.llm_profiles:
            raise ValueError(
                f"simulation.llm_profile='{self.simulation.llm_profile}' not found in llm_profiles "
                f"({sorted(self.llm_profiles)})"
            )
        if self.population.llm_profile and self.population.llm_profile not in self.llm_profiles:
            raise ValueError(
                f"population.llm_profile='{self.population.llm_profile}' not found in llm_profiles"
            )
        if self.evaluation.analyst_llm_profile and self.evaluation.analyst_llm_profile not in self.llm_profiles:
            raise ValueError(
                f"evaluation.analyst_llm_profile='{self.evaluation.analyst_llm_profile}' not found in llm_profiles"
            )
        return self

    def profile(self, name: str) -> LLMProfileConfig:
        return self.llm_profiles[name]


def load_config(path: str | Path) -> ExperimentConfig:
    """Load and validate an ExperimentConfig from a YAML file."""
    p = Path(path)
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TypeError(f"Expected YAML mapping in {p}, got {type(raw).__name__}")
    return ExperimentConfig.model_validate(raw)
