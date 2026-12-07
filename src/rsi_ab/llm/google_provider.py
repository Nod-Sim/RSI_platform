"""Native Google GenAI provider supporting Google Cloud OAuth/ADC (Vertex AI) and Gemini API keys."""

from __future__ import annotations

import json
import os
import random
import time
from collections.abc import Sequence
from typing import Any

from ..config import LLMProfileConfig
from .base import BudgetTracker, LLMUsage, load_dotenv_file

# Approximate $/Mtok fallback when API does not return USD directly.
_GEMINI_PRICES_PER_MTOK: dict[str, tuple[float, float]] = {
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-3-flash-preview": (0.50, 3.00),
    "gemini-3.1-pro-preview": (2.00, 12.00),
}


def _strip_provider_prefix(model: str) -> str:
    for prefix in ("gemini/", "vertex_ai/", "google/"):
        if model.startswith(prefix):
            return model[len(prefix) :]
    return model


class GoogleGenAIProvider:
    """Direct Google GenAI SDK client with native multimodal vision, JSON schema, and OAuth/ADC support."""

    def __init__(self, profile: LLMProfileConfig, cache_dir: str | None = None) -> None:
        load_dotenv_file()
        try:
            from google import genai  # type: ignore[import-not-found]
            from google.genai import types  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "google_genai backend requires 'google-genai'. Install with: pip install -e '.[google-adk]'"
            ) from exc

        self._types = types
        self.profile = profile
        self.model = _strip_provider_prefix(profile.model)
        self.tracker = BudgetTracker(profile.budget_usd, cache_dir=cache_dir)

        use_vertex = profile.auth_mode in ("vertex_adc", "oauth_subscription") or os.environ.get(
            "GOOGLE_GENAI_USE_VERTEXAI", ""
        ).lower() in ("1", "true", "yes")
        if use_vertex:
            project = profile.vertex_project or os.environ.get("GOOGLE_CLOUD_PROJECT")
            location = profile.vertex_location or os.environ.get("GOOGLE_CLOUD_LOCATION", "us-central1")
            self._client = genai.Client(vertexai=True, project=project, location=location)
        else:
            api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
            if not api_key:
                raise RuntimeError(
                    "Set GEMINI_API_KEY (or GOOGLE_API_KEY), or set auth_mode: vertex_adc and run "
                    "`gcloud auth application-default login`."
                )
            self._client = genai.Client(api_key=api_key)

    def _estimate_cost(self, pt: int, ct: int) -> float:
        for key, (pin, pout) in _GEMINI_PRICES_PER_MTOK.items():
            if key in self.model:
                return (pt * pin + ct * pout) / 1_000_000.0
        return 0.0

    def _build_contents(self, user: str, images: Sequence[bytes]) -> list[Any]:
        parts: list[Any] = [self._types.Part.from_text(text=user)]
        for img in images:
            parts.append(self._types.Part.from_bytes(data=img, mime_type="image/jpeg"))
        return parts

    def _generate(self, system: str, user: str, images: Sequence[bytes], schema: dict[str, Any] | None) -> tuple[str, LLMUsage]:
        self.tracker.check_budget()
        cfg_kwargs: dict[str, Any] = {
            "system_instruction": system,
            "max_output_tokens": self.profile.max_tokens,
        }
        if self.profile.temperature is not None:
            cfg_kwargs["temperature"] = self.profile.temperature
        if schema is not None:
            cfg_kwargs["response_mime_type"] = "application/json"
            cfg_kwargs["response_json_schema"] = schema
        config = self._types.GenerateContentConfig(**cfg_kwargs)

        last_err: Exception | None = None
        for attempt in range(self.profile.max_retries + 1):
            try:
                resp = self._client.models.generate_content(
                    model=self.model,
                    contents=self._build_contents(user, images),
                    config=config,
                )
                um = getattr(resp, "usage_metadata", None)
                pt = int(getattr(um, "prompt_token_count", 0) or 0)
                ct = int(getattr(um, "candidates_token_count", 0) or 0)
                usage = LLMUsage(prompt_tokens=pt, completion_tokens=ct, cost_usd=self._estimate_cost(pt, ct))
                self.tracker.record(usage)
                return str(resp.text or ""), usage
            except Exception as exc:
                last_err = exc
                if attempt >= self.profile.max_retries:
                    raise
                time.sleep((2**attempt) + random.random())
        assert last_err is not None
        raise last_err

    def complete_json(
        self,
        system: str,
        user: str,
        schema: dict[str, Any],
        images: Sequence[bytes] = (),
        name: str = "output",
    ) -> tuple[dict[str, Any], LLMUsage]:
        cache_payload = None
        if not images and self.tracker.cache_dir:
            cache_payload = {
                "backend": "google_genai",
                "model": self.model,
                "system": system,
                "user": user,
                "schema": schema,
            }
            hit = self.tracker.cache_get(cache_payload)
            if hit is not None:
                return hit

        text, usage = self._generate(system, user, images, schema)
        parsed = json.loads(text)
        if cache_payload is not None:
            self.tracker.cache_set(cache_payload, parsed, usage)
        return parsed, usage

    def complete_text(
        self,
        system: str,
        user: str,
        images: Sequence[bytes] = (),
    ) -> tuple[str, LLMUsage]:
        return self._generate(system, user, images, None)
