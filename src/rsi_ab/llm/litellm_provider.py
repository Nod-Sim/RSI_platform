"""LiteLLM provider supporting Google Gemini, Anthropic Claude, and any LiteLLM-compatible API."""

from __future__ import annotations

import base64
import json
import random
import time
from collections.abc import Sequence
from typing import Any

from ..config import LLMProfileConfig
from .base import BudgetTracker, LLMUsage, load_dotenv_file


def _strip_json_fences(text: str) -> str:
    s = text.strip()
    if s.startswith("```"):
        lines = s.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        return "\n".join(lines).strip()
    return s


class LiteLLMProvider:
    """Routes structured JSON + multimodal calls through LiteLLM (Gemini, Anthropic, Vertex, etc.)."""

    def __init__(self, profile: LLMProfileConfig, cache_dir: str | None = None) -> None:
        load_dotenv_file()
        try:
            import litellm  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "LiteLLM backend requires the 'litellm' optional dependency. "
                "Install with: pip install -e '.[litellm]'"
            ) from exc
        self._litellm = litellm
        self.profile = profile
        self.tracker = BudgetTracker(profile.budget_usd, cache_dir=cache_dir)

    def _build_messages(self, system: str, user: str, images: Sequence[bytes]) -> list[dict[str, Any]]:
        if images:
            content: Any = [{"type": "text", "text": user}] + [
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(b).decode("ascii")},
                }
                for b in images
            ]
        else:
            content = user
        return [{"role": "system", "content": system}, {"role": "user", "content": content}]

    def _call(self, kwargs: dict[str, Any]) -> Any:
        self.tracker.check_budget()
        last_err: Exception | None = None
        for attempt in range(self.profile.max_retries + 1):
            try:
                return self._litellm.completion(**kwargs)
            except Exception as exc:
                last_err = exc
                if attempt >= self.profile.max_retries:
                    raise
                time.sleep((2**attempt) + random.random())
        assert last_err is not None
        raise last_err

    def _usage(self, resp: Any) -> LLMUsage:
        u = getattr(resp, "usage", None)
        pt = int(getattr(u, "prompt_tokens", 0) or 0)
        ct = int(getattr(u, "completion_tokens", 0) or 0)
        try:
            cost = float(self._litellm.completion_cost(completion_response=resp) or 0.0)
        except Exception:  # noqa: BLE001
            cost = 0.0
        return LLMUsage(prompt_tokens=pt, completion_tokens=ct, cost_usd=cost)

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
                "backend": "litellm",
                "model": self.profile.model,
                "system": system,
                "user": user,
                "schema": schema,
            }
            hit = self.tracker.cache_get(cache_payload)
            if hit is not None:
                return hit

        kwargs: dict[str, Any] = {
            "model": self.profile.model,
            "messages": self._build_messages(system, user, images),
            "max_tokens": self.profile.max_tokens,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": name, "strict": True, "schema": schema},
            },
        }
        if self.profile.temperature is not None:
            kwargs["temperature"] = self.profile.temperature
        if self.profile.auth_mode == "vertex_adc" and self.profile.vertex_project:
            kwargs["vertex_project"] = self.profile.vertex_project
            kwargs["vertex_location"] = self.profile.vertex_location

        resp = self._call(kwargs)
        usage = self._usage(resp)
        self.tracker.record(usage)
        content = resp.choices[0].message.content or "{}"
        parsed = json.loads(_strip_json_fences(content))
        if cache_payload is not None:
            self.tracker.cache_set(cache_payload, parsed, usage)
        return parsed, usage

    def complete_text(
        self,
        system: str,
        user: str,
        images: Sequence[bytes] = (),
    ) -> tuple[str, LLMUsage]:
        kwargs: dict[str, Any] = {
            "model": self.profile.model,
            "messages": self._build_messages(system, user, images),
            "max_tokens": self.profile.max_tokens,
        }
        if self.profile.temperature is not None:
            kwargs["temperature"] = self.profile.temperature
        resp = self._call(kwargs)
        usage = self._usage(resp)
        self.tracker.record(usage)
        return str(resp.choices[0].message.content or ""), usage
