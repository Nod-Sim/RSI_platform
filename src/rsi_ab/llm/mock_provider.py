"""Deterministic zero-cost MockLLMProvider for unit tests and plumbing checks."""

from __future__ import annotations

import random
import re
from collections.abc import Sequence
from typing import Any

from .base import BudgetTracker, LLMUsage


class MockLLMProvider:
    """Fills any JSON schema deterministically and drives realistic mock browsing on e-commerce pages."""

    def __init__(self, seed: int = 0) -> None:
        self.rng = random.Random(seed)
        self.tracker = BudgetTracker(budget_usd=0.0)

    def complete_json(
        self,
        system: str,
        user: str,
        schema: dict[str, Any],
        images: Sequence[bytes] = (),
        name: str = "output",
    ) -> tuple[dict[str, Any], LLMUsage]:
        usage = LLMUsage(prompt_tokens=len(user) // 4, completion_tokens=40, cost_usd=0.0)
        self.tracker.record(usage)

        if name == "agent_step":
            return self._mock_agent_step(user), usage
        return self._fill(schema), usage

    def complete_text(
        self,
        system: str,
        user: str,
        images: Sequence[bytes] = (),
    ) -> tuple[str, LLMUsage]:
        usage = LLMUsage(prompt_tokens=len(user) // 4, completion_tokens=30, cost_usd=0.0)
        self.tracker.record(usage)
        return "Mock analytical summary based on simulated A/B traces.", usage

    def _mock_agent_step(self, user: str) -> dict[str, Any]:
        # Parse `[id] role "label"` from the accessibility tree.
        els = [
            (int(m.group(1)), m.group(2), m.group(3))
            for m in re.finditer(r"\[(\d+)\]\s+(\S+)\s+\"(.*?)\"", user)
        ]
        already_added = "an item was added to the cart" in user

        if already_added:
            return {
                "reasoning": "I added a matching item to the cart, so I am done.",
                "terminate": True,
                "termination_reason": "added_to_cart_goal_met",
                "action": {"type": "none", "element_id": -1, "text": "", "url": "", "direction": ""},
            }

        # Look for an Add to cart button on product pages.
        atc = next((i for i, _, label in els if "add to cart" in label.lower()), None)
        if atc is not None:
            # Deterministic purchase probability influenced subtly by page cues (e.g. fit guide / badge)
            prob = 0.55 if ("size chart" in user.lower() or "fit guide" in user.lower() or "sale" in user.lower()) else 0.35
            if self.rng.random() < prob:
                return {
                    "reasoning": "This product looks like a good match; adding to cart.",
                    "terminate": False,
                    "termination_reason": "",
                    "action": {"type": "click", "element_id": atc, "text": "", "url": "", "direction": ""},
                }
            return {
                "reasoning": "Not convinced enough to add this item.",
                "terminate": True,
                "termination_reason": "not_convinced",
                "action": {"type": "none", "element_id": -1, "text": "", "url": "", "direction": ""},
            }

        # Otherwise click a link/button if available, else stop.
        links = [i for i, role, _ in els if role in ("link", "button")]
        if not links or self.rng.random() < 0.15:
            return {
                "reasoning": "No suitable product found.",
                "terminate": True,
                "termination_reason": "product_not_found",
                "action": {"type": "none", "element_id": -1, "text": "", "url": "", "direction": ""},
            }
        chosen = self.rng.choice(links)
        return {
            "reasoning": "Opening a store link to browse products.",
            "terminate": False,
            "termination_reason": "",
            "action": {"type": "click", "element_id": chosen, "text": "", "url": "", "direction": ""},
        }

    def _fill(self, schema: dict[str, Any]) -> Any:
        t = schema.get("type")
        if "enum" in schema:
            return self.rng.choice(schema["enum"])
        if t == "object":
            return {k: self._fill(v) for k, v in schema.get("properties", {}).items()}
        if t == "array":
            return [self._fill(schema["items"]) for _ in range(3)]
        if t == "number":
            return round(self.rng.random(), 2)
        if t == "integer":
            return self.rng.randint(0, 3)
        if t == "boolean":
            return self.rng.random() < 0.5
        return "mock_value"
