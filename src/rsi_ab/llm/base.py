"""Provider-agnostic LLM interfaces, budget guards, and disk caching."""

from __future__ import annotations

import hashlib
import json
import os
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable


class BudgetExceeded(RuntimeError):
    """Raised when a profile's USD budget cap is reached."""


@dataclass
class LLMUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    raw: dict[str, Any] = field(default_factory=dict)


def load_dotenv_file(path: str | Path = ".env") -> None:
    """Minimal zero-dependency .env loader (does not overwrite existing env vars)."""
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        k, v = stripped.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


class BudgetTracker:
    """Thread-safe USD spend + call counter with optional JSON response caching."""

    def __init__(self, budget_usd: float, cache_dir: str | Path | None = None) -> None:
        self.budget_usd = float(budget_usd)
        self.spent_usd = 0.0
        self.calls = 0
        self._lock = threading.Lock()
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def check_budget(self) -> None:
        with self._lock:
            if self.budget_usd > 0 and self.spent_usd >= self.budget_usd:
                raise BudgetExceeded(f"LLM budget cap ${self.budget_usd:.4f} reached (spent ${self.spent_usd:.4f})")

    def record(self, usage: LLMUsage) -> None:
        with self._lock:
            self.spent_usd += float(usage.cost_usd or 0.0)
            self.calls += 1

    def cache_get(self, payload: dict[str, Any]) -> tuple[dict[str, Any], LLMUsage] | None:
        if not self.cache_dir:
            return None
        key = self._cache_key(payload)
        if not key.exists():
            return None
        data = json.loads(key.read_text(encoding="utf-8"))
        u = data.get("usage", {})
        return data["out"], LLMUsage(
            prompt_tokens=int(u.get("prompt_tokens", 0)),
            completion_tokens=int(u.get("completion_tokens", 0)),
            cost_usd=0.0,  # cache hit costs $0
            raw=u,
        )

    def cache_set(self, payload: dict[str, Any], out: dict[str, Any], usage: LLMUsage) -> None:
        if not self.cache_dir:
            return
        key = self._cache_key(payload)
        key.write_text(
            json.dumps(
                {
                    "out": out,
                    "usage": {
                        "prompt_tokens": usage.prompt_tokens,
                        "completion_tokens": usage.completion_tokens,
                        "cost_usd": usage.cost_usd,
                    },
                },
                indent=1,
            ),
            encoding="utf-8",
        )

    def _cache_key(self, payload: dict[str, Any]) -> Path:
        assert self.cache_dir is not None
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:32]
        return self.cache_dir / f"{digest}.json"


@runtime_checkable
class LLMProvider(Protocol):
    """Unified interface for structured JSON and plain text generation."""

    tracker: BudgetTracker

    def complete_json(
        self,
        system: str,
        user: str,
        schema: dict[str, Any],
        images: Sequence[bytes] = (),
        name: str = "output",
    ) -> tuple[dict[str, Any], LLMUsage]: ...

    def complete_text(
        self,
        system: str,
        user: str,
        images: Sequence[bytes] = (),
    ) -> tuple[str, LLMUsage]: ...
