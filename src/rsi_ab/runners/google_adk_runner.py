"""Google Agent Development Kit (`google-adk`) shopper runner.

Supports:
- Google Cloud OAuth / ADC (`auth_mode='vertex_adc'` or `'oauth_subscription'` via `gcloud auth application-default login`)
- Google AI Studio API key (`auth_mode='api_key'` via `GEMINI_API_KEY` or `GOOGLE_API_KEY`)
- Multimodal initial & step viewport screenshots + accessibility tree
- Full LoopGuard, step cap, and wall-clock time limit
"""

from __future__ import annotations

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

Use the provided browser tools to browse the store. Each action returns the updated page URL, title, and accessibility tree with numeric element IDs like `[12] button "Add to cart"`.

Rules:
- Add a product to the cart ONLY if this persona, on this visit, would genuinely choose it at this price.
- Never enter personal, shipping, or payment details. Reaching checkout is the furthest you may go.
- You may leave at any time without adding anything.
- When you are done, always call `leave_store(reason, explanation)` before your final message.
Valid reasons: {reasons}."""


def _strip_gemini_prefix(model: str) -> str:
    for prefix in ("gemini/", "vertex_ai/", "google/"):
        if model.startswith(prefix):
            return model[len(prefix) :]
    return model


class _ADKSessionState:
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

    def format_obs(self, obs: Any, note: str = "") -> str:
        prefix = f"{note}\n\n" if note else ""
        head = f"{prefix}URL: {obs.url}\nTitle: {obs.title}\n"
        if obs.at_checkout:
            return head + "You have reached checkout. This is as far as you go: call leave_store now."
        if self.forced_end == "loop":
            return head + "Loop detected (repeated identical actions): call leave_store now."
        if len(self.trace) >= self.max_steps or (time.time() - self.t0) > self.time_limit_s:
            return head + "Visit limit reached: call leave_store now."
        return head + "Accessibility tree:\n" + obs.tree

    async def act(self, action_type: str, **kwargs: Any) -> str:
        if self.left:
            return "Visit already ended."
        if len(self.trace) >= self.max_steps:
            self.forced_end = "step_limit"
            return "Step limit reached: call leave_store now."
        if (time.time() - self.t0) > self.time_limit_s:
            self.forced_end = "time_limit"
            return "Time limit reached: call leave_store now."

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
        return self.format_obs(obs, note=outcome if outcome.startswith("ERROR:") else "")


class GoogleADKRunner(BaseAgentRunner):
    """Runs shoppers via Google's official Agent Development Kit (`google-adk`)."""

    def __init__(self, cfg: ExperimentConfig) -> None:
        super().__init__(cfg)
        load_dotenv_file()
        try:
            from google.adk.agents import LlmAgent  # type: ignore[import-not-found]
            from google.adk.runners import Runner  # type: ignore[import-not-found]
            from google.adk.sessions import InMemorySessionService  # type: ignore[import-not-found]
            from google.genai import types as genai_types  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "runner='google_adk' requires 'google-adk' and 'google-genai'. "
                "Install with: pip install -e '.[google-adk]'"
            ) from exc

        self._LlmAgent = LlmAgent
        self._Runner = Runner
        self._InMemorySessionService = InMemorySessionService
        self._genai_types = genai_types

        profile = cfg.profile(cfg.simulation.llm_profile)
        if profile.auth_mode in ("vertex_adc", "oauth_subscription"):
            os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "TRUE"
            if profile.vertex_project:
                os.environ["GOOGLE_CLOUD_PROJECT"] = profile.vertex_project
            if profile.vertex_location:
                os.environ["GOOGLE_CLOUD_LOCATION"] = profile.vertex_location
        elif profile.auth_mode == "api_key":
            os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "FALSE"
            api_key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
            if not api_key:
                raise RuntimeError("Set GOOGLE_API_KEY or GEMINI_API_KEY for Google ADK api_key auth.")
            os.environ.setdefault("GOOGLE_API_KEY", api_key)

    def _build_tools(self, state: _ADKSessionState) -> list[Any]:
        async def look() -> str:
            """Inspect the current store page and return its accessibility tree."""
            obs = await state.store.observe()
            return state.format_obs(obs)

        async def click(element_id: int) -> str:
            """Click the interactive element with the given numeric element_id."""
            return await state.act("click", element_id=int(element_id))

        async def type_text(element_id: int, text: str) -> str:
            """Type text into the input element with element_id and press Enter."""
            return await state.act("type", element_id=int(element_id), text=str(text))

        async def scroll(direction: str) -> str:
            """Scroll the page 'up' or 'down'."""
            return await state.act("scroll", direction=str(direction))

        async def go_back() -> str:
            """Navigate back to the previous page."""
            return await state.act("back")

        async def open_page(path: str) -> str:
            """Open a relative path on this store, e.g. /collections/all."""
            return await state.act("navigate", url=str(path))

        async def leave_store(reason: str, explanation: str) -> str:
            """End the shopping visit with a structured reason and 1-2 sentence explanation."""
            state.reason = reason if reason in TERMINATION_REASONS else f"other: {reason[:60]}"
            state.explanation = str(explanation)[:600]
            state.left = True
            return "Visit ended."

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
        state = _ADKSessionState(store, sim.max_steps, sim.time_limit_s, sim.loop_repeats)

        t0 = time.time()
        end = "agent_terminated"
        notes: list[str] = []
        tokens_in, tokens_out = 0, 0

        try:
            await store.open_home()
            first_obs = await store.observe()
            instruction = SYSTEM_TEMPLATE.format(
                shop_name=self.cfg.target.shop_name,
                industry=self.cfg.target.industry,
                reasons=", ".join(TERMINATION_REASONS),
            )
            adk_agent = self._LlmAgent(
                name="rsi_ab_shopper",
                model=_strip_gemini_prefix(profile.model),
                instruction=instruction,
                tools=self._build_tools(state),
            )
            session_service = self._InMemorySessionService()
            app_name = "rsi_ab"
            user_id = str(agent["agent_id"])
            session_id = f"t{trial}_{arm}_{user_id}"
            await session_service.create_session(app_name=app_name, user_id=user_id, session_id=session_id)
            runner = self._Runner(app_name=app_name, agent=adk_agent, session_service=session_service)

            parts = [
                self._genai_types.Part.from_text(
                    text=f"PERSONA\n{persona_text}\n\nYou have opened the store home page.\n\n{state.format_obs(first_obs)}"
                )
            ]
            if use_vision and first_obs.screenshot_jpeg:
                parts.append(self._genai_types.Part.from_bytes(data=first_obs.screenshot_jpeg, mime_type="image/jpeg"))
            message = self._genai_types.Content(role="user", parts=parts)

            async for event in runner.run_async(user_id=user_id, session_id=session_id, new_message=message):
                um = getattr(event, "usage_metadata", None)
                if um is not None:
                    tokens_in += int(getattr(um, "prompt_token_count", 0) or 0)
                    tokens_out += int(getattr(um, "candidates_token_count", 0) or 0)
                content = getattr(event, "content", None)
                if content and getattr(content, "parts", None):
                    for part in content.parts:
                        txt = getattr(part, "text", None)
                        if txt and txt.strip():
                            notes.append(txt.strip())
                if state.left or state.forced_end:
                    break

            if state.forced_end and not state.left:
                end = state.forced_end
            elif not state.left:
                end = "no_leave_call"
        except Exception as exc:  # noqa: BLE001
            end = f"error: {type(exc).__name__}: {str(exc)[:150]}"
        finally:
            await ctx.close()

        row = {
            "shop_id": agent.get("shop_id", self.cfg.target.shop_id),
            "trial": trial,
            "arm": arm,
            "agent_id": str(agent["agent_id"]),
            "cluster": agent.get("cluster", "default"),
            "cohort": str(agent.get("cohort", "default")),
            "runner": "google_adk",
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
            "cost_usd": 0.0,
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
