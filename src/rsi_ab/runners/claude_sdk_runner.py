"""Claude Agent SDK shopper runner — supports Claude OAuth/subscription login AND API key auth.

Improvements over the earlier prototype:
- Parameterized for any e-commerce store (not hardcoded to apparel).
- Enforces LoopGuard, step budget, and wall-clock timeout.
- Supports multimodal screenshots (base64 JPEG in MCP tool results) when perception='multimodal'.
- Supports both `oauth_subscription` (uses Claude CLI OAuth login, blocks accidental API billing)
  and `api_key` auth modes via config.
"""

from __future__ import annotations

import base64
import json
import os
import time
from pathlib import Path
from typing import Any

from ..browser import StoreBrowserSession
from ..config import ExperimentConfig
from ..llm import load_dotenv_file
from .base import TERMINATION_REASONS, BaseAgentRunner, LoopGuard, render_agent_prompt

SYSTEM_TEMPLATE = """You are simulating a real shopper browsing {shop_name} ({industry}) in a live web browser.
Act strictly as the person described in your persona, pursuing your shopping intent.

You interact with the store via tools. Every action returns the current page as an accessibility tree where usable elements have numeric IDs like `[12] button "Add to cart"`{vision_note}.

Rules:
- Add a product to the cart ONLY if this persona, on this visit, would genuinely choose it at this price.
- Never enter personal, shipping, or payment details. Reaching checkout is the furthest you may go.
- You may leave at any time without adding anything.
- When you are finished for any reason, call `leave_store` with a reason and short explanation."""


class _ClaudeSessionState:
    def __init__(
        self,
        store: StoreBrowserSession,
        max_steps: int,
        time_limit_s: int,
        loop_repeats: int,
    ) -> None:
        self.store = store
        self.max_steps = max_steps
        self.time_limit_s = time_limit_s
        self.guard = LoopGuard(loop_repeats)
        self.t0 = time.time()
        self.trace: list[dict[str, Any]] = []
        self.reason = ""
        self.explanation = ""
        self.left = False
        self.forced_end: str | None = None

    def _pack_observation(self, obs: Any, prefix: str = "") -> dict[str, Any]:
        head = f"{prefix}URL: {obs.url}\nTitle: {obs.title}\n"
        if obs.at_checkout:
            body = head + "You have reached checkout. This is as far as you go: call leave_store now."
        elif self.forced_end == "loop":
            body = head + "Repeated identical action loop detected: call leave_store now."
        elif len(self.trace) >= self.max_steps or (time.time() - self.t0) > self.time_limit_s:
            body = head + "You have reached the visit limit: call leave_store now."
        else:
            body = head + "Accessibility tree:\n" + obs.tree

        content: list[dict[str, Any]] = [{"type": "text", "text": body}]
        if obs.screenshot_jpeg and not obs.at_checkout:
            content.append(
                {
                    "type": "image",
                    "data": base64.b64encode(obs.screenshot_jpeg).decode("ascii"),
                    "mimeType": "image/jpeg",
                }
            )
        return {"content": content}

    async def act(self, action_type: str, **kwargs: Any) -> dict[str, Any]:
        if self.left:
            return {"content": [{"type": "text", "text": "You have already left the store."}], "is_error": True}
        if len(self.trace) >= self.max_steps:
            self.forced_end = "step_limit"
            return {"content": [{"type": "text", "text": "Step limit reached: call leave_store."}], "is_error": True}
        if (time.time() - self.t0) > self.time_limit_s:
            self.forced_end = "time_limit"
            return {"content": [{"type": "text", "text": "Time limit reached: call leave_store."}], "is_error": True}

        before_url = self.store.page.url
        try:
            outcome = await self.store.execute_action(action_type, **kwargs)
        except Exception as exc:  # noqa: BLE001
            outcome = f"ERROR: {type(exc).__name__}: {str(exc).splitlines()[0][:200]}"

        self.trace.append(
            {"step": len(self.trace), "url": before_url, "action": {"type": action_type, **kwargs}, "outcome": outcome}
        )
        if self.guard.record_and_check(before_url, action_type, kwargs):
            self.forced_end = "loop"

        obs = await self.store.observe()
        prefix = f"Action note: {outcome}\n\n" if outcome.startswith("ERROR:") else ""
        return self._pack_observation(obs, prefix=prefix)


class ClaudeSDKRunner(BaseAgentRunner):
    """Runs shoppers via `claude-agent-sdk` with OAuth subscription or API key auth."""

    def __init__(self, cfg: ExperimentConfig) -> None:
        super().__init__(cfg)
        load_dotenv_file()
        try:
            import claude_agent_sdk  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "runner='claude_sdk' requires 'claude-agent-sdk'. Install with: pip install -e '.[claude-sdk]'"
            ) from exc
        self._sdk = claude_agent_sdk
        profile = cfg.profile(cfg.simulation.llm_profile)
        if profile.auth_mode == "oauth_subscription" and os.environ.get("ANTHROPIC_API_KEY"):
            raise RuntimeError(
                "auth_mode='oauth_subscription' refuses to run while ANTHROPIC_API_KEY is set "
                "(unset ANTHROPIC_API_KEY to use your Claude CLI OAuth login, or switch auth_mode to 'api_key')."
            )
        if profile.auth_mode == "api_key" and not os.environ.get("ANTHROPIC_API_KEY"):
            raise RuntimeError("auth_mode='api_key' requires ANTHROPIC_API_KEY in your environment or .env.")

    def _build_tools(self, state: _ClaudeSessionState) -> list[Any]:
        tool = self._sdk.tool

        @tool("look", "Observe the current store page again.", {})
        async def look(_args: dict[str, Any]) -> dict[str, Any]:
            obs = await state.store.observe()
            return state._pack_observation(obs)

        @tool("click", "Click the interactive element with this numeric id.", {"element_id": int})
        async def click(args: dict[str, Any]) -> dict[str, Any]:
            return await state.act("click", element_id=int(args["element_id"]))

        @tool("type_text", "Type text into the field with this id and press Enter.", {"element_id": int, "text": str})
        async def type_text(args: dict[str, Any]) -> dict[str, Any]:
            return await state.act("type", element_id=int(args["element_id"]), text=str(args["text"]))

        @tool("scroll", "Scroll the page up or down.", {"direction": str})
        async def scroll(args: dict[str, Any]) -> dict[str, Any]:
            return await state.act("scroll", direction=str(args["direction"]))

        @tool("go_back", "Go back to the previous page.", {})
        async def go_back(_args: dict[str, Any]) -> dict[str, Any]:
            return await state.act("back")

        @tool("open_page", "Open a relative path on this store, e.g. /collections/all.", {"path": str})
        async def open_page(args: dict[str, Any]) -> dict[str, Any]:
            return await state.act("navigate", url=str(args["path"]))

        @tool(
            "leave_store",
            f"End your visit. reason must be one of: {', '.join(TERMINATION_REASONS)}. explanation: 1-2 sentences why.",
            {"reason": str, "explanation": str},
        )
        async def leave_store(args: dict[str, Any]) -> dict[str, Any]:
            r = str(args["reason"])
            state.reason = r if r in TERMINATION_REASONS else f"other: {r[:60]}"
            state.explanation = str(args["explanation"])[:600]
            state.left = True
            return {"content": [{"type": "text", "text": "Visit ended."}]}

        return [look, click, type_text, scroll, go_back, open_page, leave_store]

    async def run_one_session(
        self,
        browser: Any,
        agent: dict[str, Any],
        arm: str,
        base_url: str,
        trial: int,
        trace_dir: Path,
    ) -> dict[str, Any]:
        sim = self.cfg.simulation
        profile = self.cfg.profile(sim.llm_profile)
        use_vision = sim.perception == "multimodal"
        persona_text = render_agent_prompt(agent, self.cfg.population.persona_mode)

        ctx = await browser.new_context(
            viewport={"width": sim.browser.viewport_width, "height": sim.browser.viewport_height}
        )
        page = await ctx.new_page()
        store = StoreBrowserSession(
            page=page,
            base_url=base_url,
            target=self.cfg.target,
            browser_cfg=sim.browser,
            capture_screenshots=use_vision,
        )
        state = _ClaudeSessionState(store, sim.max_steps, sim.time_limit_s, sim.loop_repeats)

        t0 = time.time()
        end = "agent_terminated"
        usage: dict[str, Any] = {}
        cost = 0.0
        notes: list[str] = []

        try:
            await store.open_home()
            first_obs = await store.observe()
            tools = self._build_tools(state)
            system_prompt = SYSTEM_TEMPLATE.format(
                shop_name=self.cfg.target.shop_name,
                industry=self.cfg.target.industry,
                vision_note=" along with a viewport screenshot" if use_vision else "",
            )
            opts = self._sdk.ClaudeAgentOptions(
                tools=[],
                mcp_servers={"store": self._sdk.create_sdk_mcp_server("store", tools=tools)},
                strict_mcp_config=True,
                allowed_tools=[f"mcp__store__{t.name}" for t in tools],
                setting_sources=[],
                system_prompt=system_prompt,
                model=profile.model,
                effort=profile.effort,
                max_turns=sim.max_steps + 6,
                cwd=str(trace_dir),
            )
            prompt = (
                f"PERSONA\n{persona_text}\n\n"
                f"You have just opened the store home page.\n"
                f"URL: {first_obs.url}\nTitle: {first_obs.title}\n"
                f"Accessibility tree:\n{first_obs.tree}"
                + ("\n\nCall `look` if you need a fresh screenshot." if use_vision else "")
            )
            async for msg in self._sdk.query(prompt=prompt, options=opts):
                if isinstance(msg, self._sdk.AssistantMessage):
                    notes.extend(
                        b.text
                        for b in msg.content
                        if isinstance(b, self._sdk.TextBlock) and b.text.strip()
                    )
                elif isinstance(msg, self._sdk.ResultMessage):
                    usage = msg.usage or {}
                    cost = float(msg.total_cost_usd or 0.0)
                    if msg.is_error:
                        err_msg = (msg.errors or [""])[0][:120]
                        end = f"error: {msg.subtype} {msg.api_error_status or ''} {err_msg}".strip()
            if state.forced_end and end == "agent_terminated" and not state.left:
                end = state.forced_end
            elif end == "agent_terminated" and not state.left:
                end = "no_leave_call"
        except Exception as exc:  # noqa: BLE001
            end = f"error: {type(exc).__name__}: {str(exc)[:150]}"
        finally:
            await ctx.close()

        tokens_in = int(
            usage.get("input_tokens", 0)
            + usage.get("cache_read_input_tokens", 0)
            + usage.get("cache_creation_input_tokens", 0)
        )
        tokens_out = int(usage.get("output_tokens", 0))
        row = {
            "shop_id": agent.get("shop_id", self.cfg.target.shop_id),
            "trial": trial,
            "arm": arm,
            "agent_id": str(agent["agent_id"]),
            "cluster": agent.get("cluster", "default"),
            "cohort": str(agent.get("cohort", "default")),
            "runner": "claude_sdk",
            "model": profile.model,
            "persona_mode": self.cfg.population.persona_mode,
            "memory": True,
            "perception": sim.perception,
            "a2c": bool(store.adds),
            "n_add": len(store.adds),
            "steps": len(state.trace),
            "end": end,
            "termination_reason": state.reason,
            "goal_reached": end == "agent_terminated" and state.left,
            "seconds": round(time.time() - t0, 1),
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "cost_usd": round(cost, 6),
            "explanation": state.explanation,
        }
        (trace_dir / f"t{trial}_{arm}_{agent['agent_id']}.json").write_text(
            json.dumps(
                {"session": row, "persona": persona_text, "trace": state.trace, "notes": notes, "adds": store.adds},
                indent=1,
            ),
            encoding="utf-8",
        )
        return row
