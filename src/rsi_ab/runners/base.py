"""Shared runner abstractions: LoopGuard, resumable Playwright batch execution, and unified SessionRecord."""

from __future__ import annotations

import asyncio
import json
import os
import random
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from ..config import ExperimentConfig

TERMINATION_REASONS = [
    "added_to_cart_goal_met",
    "product_not_found",
    "not_convinced",
    "price_too_high",
    "store_experience_put_me_off",
    "cannot_proceed",
]


class LoopGuard:
    """Detects repeated identical non-scroll actions at the same URL."""

    def __init__(self, repeats: int = 3) -> None:
        self.repeats = max(2, repeats)
        self._recent: list[str] = []

    def record_and_check(self, url: str, action_type: str, detail: dict[str, Any]) -> bool:
        if action_type == "scroll":
            # Scrolling down a long catalog page is not a navigation loop.
            self._recent.clear()
            return False
        sig = json.dumps({"url": url, "type": action_type, "detail": detail}, sort_keys=True, default=str)
        self._recent.append(sig)
        if len(self._recent) > self.repeats:
            self._recent = self._recent[-self.repeats :]
        return len(self._recent) == self.repeats and len(set(self._recent)) == 1


def load_completed_keys(sessions_path: Path) -> dict[tuple[int, str, str], dict[str, Any]]:
    """Load non-errored completed sessions so interrupted runs can resume cleanly."""
    if not sessions_path.exists():
        return {}
    done: dict[tuple[int, str, str], dict[str, Any]] = {}
    for line in sessions_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if not str(row.get("end", "")).startswith(("error", "model_error", "budget")):
            done[(int(row["trial"]), str(row["arm"]), str(row["agent_id"]))] = row
    return done


def render_agent_prompt(agent: dict[str, Any], persona_mode: str) -> str:
    """Render agent prompt for full SimGym or standard ablations."""
    if persona_mode == "full":
        return str(agent["prompt"])
    intent = agent.get("intent") or {}
    if persona_mode in ("intent_only", "shopping_intent_only"):
        return "INTENT\n" + str(intent.get("text") or f"You are looking for {intent.get('category', 'products')}.")
    if persona_mode == "product_only":
        return f"INTENT\nYou are looking for {intent.get('category', 'products')}."
    raise ValueError(f"Unknown persona_mode: {persona_mode}")


class BaseAgentRunner(ABC):
    """Runs paired control/treatment live-browser sessions for a population of agents."""

    def __init__(self, cfg: ExperimentConfig) -> None:
        self.cfg = cfg

    @abstractmethod
    async def run_one_session(
        self,
        browser: Any,
        agent: dict[str, Any],
        arm: str,
        base_url: str,
        trial: int,
        trace_dir: Path,
    ) -> dict[str, Any]:
        """Run one shopper session on one arm and write its detailed trace JSON."""

    async def run_population(
        self,
        agents: list[dict[str, Any]],
        out_dir: str | Path,
    ) -> list[dict[str, Any]]:
        """Execute all (trial, arm, agent) jobs with interleaved randomization and resumable JSONL."""
        from playwright.async_api import async_playwright

        sim = self.cfg.simulation
        if sim.limit_agents and sim.limit_agents < len(agents):
            agents = random.Random(self.cfg.seed).sample(agents, sim.limit_agents)

        out = Path(out_dir)
        trace_dir = out / "traces"
        trace_dir.mkdir(parents=True, exist_ok=True)
        sessions_path = out / "sessions.jsonl"

        done = load_completed_keys(sessions_path) if sim.resume else {}
        sessions_path.write_text(
            "".join(json.dumps(r) + "\n" for r in done.values()),
            encoding="utf-8",
        )

        arms = [("control", self.cfg.target.control_url), ("treatment", self.cfg.target.treatment_url)]
        sem = asyncio.Semaphore(sim.concurrency)
        write_lock = asyncio.Lock()
        all_rows: list[dict[str, Any]] = list(done.values())

        async with async_playwright() as pw:
            launch_kwargs: dict[str, Any] = {"headless": sim.browser.headless}
            exe = sim.browser.executable_path or os.environ.get("PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH")
            if exe:
                launch_kwargs["executable_path"] = exe
            browser = await pw.chromium.launch(**launch_kwargs)
            try:
                for trial in range(1, sim.trials + 1):
                    jobs = [
                        (agent, arm, url)
                        for agent in agents
                        for arm, url in arms
                        if (trial, arm, str(agent["agent_id"])) not in done
                    ]
                    random.Random(self.cfg.seed + trial).shuffle(jobs)

                    async def _worker(agent: dict[str, Any], arm: str, url: str, trial: int = trial) -> None:
                        async with sem:
                            row = await self.run_one_session(browser, agent, arm, url, trial, trace_dir)
                            async with write_lock:
                                all_rows.append(row)
                                with sessions_path.open("a", encoding="utf-8") as fh:
                                    fh.write(json.dumps(row) + "\n")
                            print(
                                f"t{trial} {arm:9s} {row['agent_id']} {row['cohort']:18s} "
                                f"a2c={int(row['a2c'])} steps={row['steps']:2d} "
                                f"{row['termination_reason'] or row['end']} ({row['seconds']}s)",
                                flush=True,
                            )

                    await asyncio.gather(*[_worker(*job) for job in jobs])
            finally:
                await browser.close()

        all_rows.sort(key=lambda r: (int(r["trial"]), str(r["arm"]), str(r["agent_id"])))
        sessions_path.write_text("".join(json.dumps(r) + "\n" for r in all_rows), encoding="utf-8")
        return all_rows
