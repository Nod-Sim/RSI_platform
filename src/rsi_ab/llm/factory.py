"""Factory to construct an LLMProvider from a named LLMProfileConfig."""

from __future__ import annotations

from ..config import LLMProfileConfig
from .base import LLMProvider
from .claude_sdk_provider import ClaudeSDKLLMProvider
from .gemini_cli_provider import GeminiCLIProvider
from .google_provider import GoogleGenAIProvider
from .litellm_provider import LiteLLMProvider
from .mock_provider import MockLLMProvider


def build_llm_provider(
    profile: LLMProfileConfig,
    *,
    seed: int = 0,
    cache_dir: str | None = None,
) -> LLMProvider:
    if profile.backend == "mock":
        return MockLLMProvider(seed=seed)
    if profile.backend == "litellm":
        return LiteLLMProvider(profile, cache_dir=cache_dir)
    if profile.backend in ("google_genai", "google_adk"):
        return GoogleGenAIProvider(profile, cache_dir=cache_dir)
    if profile.backend == "gemini_cli":
        return GeminiCLIProvider(profile, cache_dir=cache_dir)
    if profile.backend == "claude_sdk":
        return ClaudeSDKLLMProvider(profile, cache_dir=cache_dir)
    raise ValueError(f"Unsupported LLM backend: {profile.backend}")
