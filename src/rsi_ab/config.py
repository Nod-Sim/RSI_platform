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


class PopulationConfig(BaseModel):
    """Stages 1–6: How shopper personas and intents are constructed or loaded."""

    mode: Literal["traffic_grounded", "cold_start", "byop"] = "traffic_grounded"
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
    population: PopulationConfig = Field(default_factory=PopulationConfig)
    simulation: SimulationConfig = Field(default_factory=SimulationConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    llm_profiles: dict[str, LLMProfileConfig] = Field(
        default_factory=lambda: {"shopper": LLMProfileConfig(backend="mock", model="mock")}
    )

    @model_validator(mode="after")
    def _validate_profile_refs(self) -> ExperimentConfig:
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
