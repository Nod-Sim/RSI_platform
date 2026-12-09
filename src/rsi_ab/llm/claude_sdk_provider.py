"""Claude Agent SDK structured LLM provider — powers StructuredLoopRunner via Claude OAuth subscription."""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import Sequence
from typing import Any

from ..config import LLMProfileConfig
from .base import BudgetTracker, LLMUsage, load_dotenv_file
from .litellm_provider import _strip_json_fences


class ClaudeSDKLLMProvider:
    """Single-step structured JSON / text calls via `claude-agent-sdk` (supports OAuth subscription login)."""

    def __init__(self, profile: LLMProfileConfig, cache_dir: str | None = None) -> None:
        load_dotenv_file()
        try:
            import claude_agent_sdk  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "backend='claude_sdk' requires 'claude-agent-sdk'. Install with: pip install -e '.[claude-sdk]'"
            ) from exc

        if profile.auth_mode == "oauth_subscription" and os.environ.get("ANTHROPIC_API_KEY"):
            raise RuntimeError(
                "auth_mode='oauth_subscription' refuses to run while ANTHROPIC_API_KEY is set "
                "(unset ANTHROPIC_API_KEY to use your Claude subscription login)."
            )
        if profile.auth_mode == "api_key" and not os.environ.get("ANTHROPIC_API_KEY"):
            raise RuntimeError("auth_mode='api_key' requires ANTHROPIC_API_KEY.")

        self._sdk = claude_agent_sdk
        self.profile = profile
        self.tracker = BudgetTracker(profile.budget_usd, cache_dir=cache_dir)

    async def _query_once(
        self,
        system: str,
        user: str,
        schema: dict[str, Any] | None = None,
    ) -> tuple[Any, LLMUsage]:
        self.tracker.check_budget()
        opts_kwargs: dict[str, Any] = {
            "tools": [],
            "allowed_tools": [],
            "setting_sources": [],
            "system_prompt": system,
            "model": self.profile.model,
            "effort": self.profile.effort,
            "max_turns": 3 if schema else 1,
        }
        cli_path = os.environ.get("CLAUDE_CLI_PATH")
        if cli_path:
            opts_kwargs["cli_path"] = cli_path
        if schema is not None:
            opts_kwargs["output_format"] = {"type": "json_schema", "schema": schema}

        opts = self._sdk.ClaudeAgentOptions(**opts_kwargs)
        result_msg = None
        text_chunks: list[str] = []
        async for msg in self._sdk.query(prompt=user, options=opts):
            if isinstance(msg, self._sdk.AssistantMessage):
                text_chunks.extend(
                    b.text for b in msg.content if isinstance(b, self._sdk.TextBlock) and b.text.strip()
                )
            elif isinstance(msg, self._sdk.ResultMessage):
                result_msg = msg

        if result_msg is None:
            raise RuntimeError("claude-agent-sdk returned no ResultMessage")
        if result_msg.is_error:
            err = (result_msg.errors or [result_msg.subtype])[0]
            raise RuntimeError(f"claude-agent-sdk error: {err}")

        u = result_msg.usage or {}
        pt = int(
            u.get("input_tokens", 0)
            + u.get("cache_read_input_tokens", 0)
            + u.get("cache_creation_input_tokens", 0)
        )
        ct = int(u.get("output_tokens", 0))
        cost = float(result_msg.total_cost_usd or 0.0)
        usage = LLMUsage(prompt_tokens=pt, completion_tokens=ct, cost_usd=cost, raw=u)
        self.tracker.record(usage)

        if schema is not None:
            if result_msg.structured_output is not None:
                return result_msg.structured_output, usage
            raw_text = result_msg.result or "\n".join(text_chunks)
            return json.loads(_strip_json_fences(raw_text)), usage
        return result_msg.result or "\n".join(text_chunks), usage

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
                "ClaudeSDKLLMProvider structured_loop mode is text-only; use runner='claude_sdk' for multimodal MCP."
            )
        return asyncio.run(self._query_once(system, user, schema))

    def complete_text(
        self,
        system: str,
        user: str,
        images: Sequence[bytes] = (),
    ) -> tuple[str, LLMUsage]:
        return asyncio.run(self._query_once(system, user, None))
