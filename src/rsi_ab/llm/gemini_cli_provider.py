"""Gemini CLI headless OAuth provider — uses your Google AI account login without an API key."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from collections.abc import Sequence
from typing import Any

from ..config import LLMProfileConfig
from .base import BudgetTracker, LLMUsage
from .litellm_provider import _strip_json_fences


class GeminiCLIProvider:
    """Runs `gemini -p ... --output-format json` using the user's OAuth login (`gemini login`)."""

    def __init__(self, profile: LLMProfileConfig, cache_dir: str | None = None) -> None:
        self.profile = profile
        self.tracker = BudgetTracker(profile.budget_usd, cache_dir=cache_dir)
        self.binary = shutil.which("gemini")
        if not self.binary:
            raise RuntimeError(
                "gemini_cli backend requires the `gemini` CLI on PATH (install `@google/gemini-cli` and run `gemini`)."
            )

    def _env(self) -> dict[str, str]:
        env = dict(os.environ)
        if self.profile.auth_mode == "oauth_subscription":
            # Strip API keys so Gemini CLI uses the logged-in Google OAuth subscription.
            env.pop("GEMINI_API_KEY", None)
            env.pop("GOOGLE_API_KEY", None)
        return env

    def _run_cli(self, prompt: str) -> tuple[str, LLMUsage]:
        self.tracker.check_budget()
        model = self.profile.model.removeprefix("gemini/")
        cmd = [self.binary, "-p", prompt, "--output-format", "json"]
        if model and model != "default":
            cmd += ["-m", model]
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=180,
            env=self._env(),
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"gemini CLI exited {proc.returncode}: {proc.stderr[:300]}")
        payload = json.loads(proc.stdout)
        text = str(payload.get("response", ""))
        stats = payload.get("stats", {})
        usage = LLMUsage(
            prompt_tokens=int(stats.get("promptTokens", 0) or 0),
            completion_tokens=int(stats.get("responseTokens", 0) or 0),
            cost_usd=0.0,
            raw=stats,
        )
        self.tracker.record(usage)
        return text, usage

    def complete_json(
        self,
        system: str,
        user: str,
        schema: dict[str, Any],
        images: Sequence[bytes] = (),
        name: str = "output",
    ) -> tuple[dict[str, Any], LLMUsage]:
        if images:
            raise NotImplementedError(
                "gemini_cli headless mode is text-only; use `google_adk`, `google_genai`, or `litellm` for multimodal vision."
            )
        prompt = (
            f"{system}\n\n"
            f"{user}\n\n"
            f"Respond ONLY with valid JSON matching this JSON Schema (no markdown fences, no commentary):\n"
            f"{json.dumps(schema)}"
        )
        text, usage = self._run_cli(prompt)
        return json.loads(_strip_json_fences(text)), usage

    def complete_text(
        self,
        system: str,
        user: str,
        images: Sequence[bytes] = (),
    ) -> tuple[str, LLMUsage]:
        return self._run_cli(f"{system}\n\n{user}")
