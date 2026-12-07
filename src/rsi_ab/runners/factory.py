"""Factory to instantiate the configured live-browser AgentRunner."""

from __future__ import annotations

from ..config import ExperimentConfig
from ..llm import build_llm_provider
from .base import BaseAgentRunner
from .claude_sdk_runner import ClaudeSDKRunner
from .google_adk_runner import GoogleADKRunner
from .structured_loop import StructuredLoopRunner


def build_agent_runner(cfg: ExperimentConfig) -> BaseAgentRunner:
    runner_name = cfg.simulation.runner
    if runner_name == "structured_loop":
        profile = cfg.profile(cfg.simulation.llm_profile)
        llm = build_llm_provider(profile, seed=cfg.seed)
        return StructuredLoopRunner(cfg, llm)
    if runner_name == "claude_sdk":
        return ClaudeSDKRunner(cfg)
    if runner_name == "google_adk":
        return GoogleADKRunner(cfg)
    raise ValueError(f"Unsupported simulation.runner: {runner_name}")
