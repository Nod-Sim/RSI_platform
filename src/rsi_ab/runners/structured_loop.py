"""SimGym Observe -> Plan -> Act -> Episodic Memory structured loop runner.

Works with any LLMProvider (LiteLLM for Gemini/Anthropic, native Google GenAI, Gemini CLI OAuth, or Mock).
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

from ..browser import StoreBrowserSession
from ..config import ExperimentConfig
from ..llm import BudgetExceeded, LLMProvider
from .base import TERMINATION_REASONS, BaseAgentRunner, LoopGuard, render_agent_prompt

STEP_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["reasoning", "terminate", "termination_reason", "action"],
    "properties": {
        "reasoning": {"type": "string"},
        "terminate": {"type": "boolean"},
        "termination_reason": {"type": "string", "enum": [""] + TERMINATION_REASONS},
        "action": {
            "type": "object",
            "additionalProperties": False,
            "required": ["type", "element_id", "text", "url", "direction"],
            "properties": {
                "type": {"type": "string", "enum": ["click", "type", "scroll", "navigate", "back", "none"]},
                "element_id": {"type": "integer"},
                "text": {"type": "string"},
                "url": {"type": "string"},
                "direction": {"type": "string", "enum": ["", "up", "down"]},
            },
        },
    },
}

SYSTEM_TEMPLATE = """You are simulating a real shopper browsing {shop_name} ({industry}) in a live web browser.
Act strictly as the person described in your persona, pursuing your shopping intent.

Each step you receive your persona and intent, your full session memory of earlier steps, and the current page ({modality}).
Decide whether to leave the store; if not, choose exactly one browser action.

Available actions:
- click: click the interactive element with [element_id]
- type: type `text` into input [element_id] and submit with Enter
- scroll: scroll `direction` ("up" or "down")
- navigate: navigate to a relative `url` on this store
- back: go back one page

Rules:
- Add a product to the cart ONLY if this persona, on this visit, would genuinely want this exact item at this price.
- Never enter personal, shipping, or payment details. Reaching checkout is the furthest you may go.
- You may leave at any time without adding anything by setting terminate=true with a termination_reason."""


def _format_memory(memory: list[dict[str, Any]]) -> str:
    if not memory:
        return "(start of session)"
    return "\n".join(
        f"{i + 1}. at {m['url']}\n   thought: {m['reasoning']}\n   did: {m['did']}\n   result: {m['outcome']}"
        for i, m in enumerate(memory)
    )


class StructuredLoopRunner(BaseAgentRunner):
    """Exact SimGym v1/v2 step-by-step schema-constrained browser loop."""

    def __init__(self, cfg: ExperimentConfig, llm: LLMProvider) -> None:
        super().__init__(cfg)
        self.llm = llm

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
        use_memory = sim.memory == "episodic_full"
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
        guard = LoopGuard(sim.loop_repeats)

        memory: list[dict[str, Any]] = []
        trace: list[dict[str, Any]] = []
        end = "step_limit"
        reason = ""
        tokens_in, tokens_out, cost_usd = 0, 0, 0.0
        t0 = time.time()

        modality = "accessibility tree + viewport screenshot" if use_vision else "accessibility tree"
        system_prompt = SYSTEM_TEMPLATE.format(
            shop_name=self.cfg.target.shop_name,
            industry=self.cfg.target.industry,
            modality=modality,
        )

        try:
            await store.open_home()
            memory.append(
                {"url": base_url, "reasoning": "-", "did": f"opened {base_url}", "outcome": "landing page loaded"}
            )
            for step in range(sim.max_steps):
                if time.time() - t0 > sim.time_limit_s:
                    end = "time_limit"
                    break
                obs = await store.observe()
                if obs.at_checkout:
                    end, reason = "agent_terminated", "reached_checkout"
                    break

                images = [obs.screenshot_jpeg] if (use_vision and obs.screenshot_jpeg) else []
                mem_block = _format_memory(memory) if use_memory else "(memory disabled)"
                user_prompt = (
                    f"PERSONA\n{persona_text}\n\n"
                    f"SESSION MEMORY\n{mem_block}\n\n"
                    f"CURRENT PAGE (step {step + 1} of {sim.max_steps})\n"
                    f"URL: {obs.url}\nTitle: {obs.title}\n"
                    f"Accessibility tree:\n{obs.tree}"
                    + ("\n\nA screenshot of the current viewport is attached." if images else "")
                )

                out: dict[str, Any] | None = None
                err_ctx = ""
                for _attempt in range(max(1, profile.max_retries)):
                    try:
                        prompt_with_err = (
                            user_prompt + f"\n\nYour previous response failed validation: {err_ctx}. Reply again."
                            if err_ctx
                            else user_prompt
                        )
                        out, usage = await asyncio.to_thread(
                            self.llm.complete_json,
                            system_prompt,
                            prompt_with_err,
                            STEP_SCHEMA,
                            images,
                            "agent_step",
                        )
                        tokens_in += usage.prompt_tokens
                        tokens_out += usage.completion_tokens
                        cost_usd += usage.cost_usd
                        break
                    except BudgetExceeded:
                        raise
                    except Exception as exc:  # noqa: BLE001
                        err_ctx = f"{type(exc).__name__}: {exc}"[:250]

                if out is None:
                    end = "model_error"
                    break

                rec: dict[str, Any] = {
                    "step": step,
                    "url": obs.url,
                    "reasoning": out.get("reasoning", ""),
                    "action": out.get("action", {}),
                    "terminate": bool(out.get("terminate")),
                    "termination_reason": out.get("termination_reason", ""),
                }

                if rec["terminate"]:
                    end, reason = "agent_terminated", rec["termination_reason"] or "stopped"
                    trace.append(rec)
                    break

                act = rec["action"]
                act_type = act.get("type", "none")
                did = f"{act_type} {act.get('element_id', '') if act_type in ('click', 'type') else ''} {act.get('text') or act.get('url') or act.get('direction') or ''}".strip()

                try:
                    outcome = await store.execute_action(
                        act_type,
                        element_id=int(act.get("element_id", -1)),
                        text=str(act.get("text", "")),
                        url=str(act.get("url", "")),
                        direction=str(act.get("direction", "down")),
                    )
                except Exception as exc:  # noqa: BLE001 — error propagation back to the shopper
                    outcome = f"ERROR: {type(exc).__name__}: {str(exc).splitlines()[0][:200]}"

                rec["outcome"] = outcome
                trace.append(rec)
                memory.append({"url": obs.url, "reasoning": rec["reasoning"], "did": did, "outcome": outcome})

                if guard.record_and_check(obs.url, act_type, act):
                    end = "loop"
                    break
        except BudgetExceeded:
            end = "budget"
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
            "runner": "structured_loop",
            "model": profile.model,
            "persona_mode": self.cfg.population.persona_mode,
            "memory": use_memory,
            "perception": sim.perception,
            "a2c": bool(store.adds),
            "n_add": len(store.adds),
            "steps": len(trace),
            "end": end,
            "termination_reason": reason,
            "goal_reached": end == "agent_terminated",
            "seconds": round(time.time() - t0, 1),
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "cost_usd": round(cost_usd, 6),
            "explanation": trace[-1]["reasoning"][:500] if trace else "",
        }
        (trace_dir / f"t{trial}_{arm}_{agent['agent_id']}.json").write_text(
            json.dumps({"session": row, "persona": persona_text, "trace": trace, "adds": store.adds}, indent=1),
            encoding="utf-8",
        )
        return row
