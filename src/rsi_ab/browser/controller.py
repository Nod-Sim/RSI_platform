"""Playwright browser controller and network-verified e-commerce Add-to-Cart detector."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from urllib.parse import urljoin, urlparse

from ..config import BrowserConfig, StoreTargetConfig
from .a11y import TREE_JS


def is_add_to_cart_response(resp: Any, target: StoreTargetConfig) -> bool:
    """Measure add-to-cart strictly from successful browser POST cart requests, never model self-report."""
    req = resp.request
    if req.method != "POST" or resp.status >= 400:
        return False
    path = urlparse(req.url).path
    body = req.post_data or ""
    compact_body = body.replace(" ", "")

    # Shopify standard themes + Storefront API + ShopGym / custom e-commerce endpoints
    if "/cart/add" in path:
        return True
    if "cartLinesAdd" in body:
        return True
    if "cartCreate" in body and '"lines"' in body and '"lines":[]' not in compact_body:
        return True
    return any(path.rstrip("/").endswith(h.rstrip("/")) for h in target.a2c_path_hints) and (
        not target.a2c_body_hints or any(h in body for h in target.a2c_body_hints)
    )


def is_checkout_url(url: str, target: StoreTargetConfig) -> bool:
    path = urlparse(url).path.lower()
    return any(hint.lower() in path for hint in target.checkout_stop_paths)


@dataclass
class PageObservation:
    url: str
    title: str
    tree: str
    at_checkout: bool
    screenshot_jpeg: bytes | None = None


class StoreBrowserSession:
    """Wraps a Playwright page for a single shopper session with unified actions and A2C tracking."""

    def __init__(
        self,
        page: Any,
        base_url: str,
        target: StoreTargetConfig,
        browser_cfg: BrowserConfig,
        capture_screenshots: bool = False,
    ) -> None:
        self.page = page
        self.base_url = base_url
        self.target = target
        self.browser_cfg = browser_cfg
        self.capture_screenshots = capture_screenshots
        self.adds: list[str] = []
        self.page.on("response", self._on_response)

    def _on_response(self, resp: Any) -> None:
        try:
            if is_add_to_cart_response(resp, self.target):
                self.adds.append(resp.url)
        except Exception:  # noqa: BLE001, S110
            pass

    async def open_home(self) -> None:
        await self.page.goto(self.base_url, timeout=self.browser_cfg.nav_timeout_ms)
        await self.settle()

    async def settle(self) -> None:
        try:
            await self.page.wait_for_load_state("domcontentloaded", timeout=8000)
        except Exception:  # noqa: BLE001, S110
            pass
        await self.page.wait_for_timeout(self.browser_cfg.settle_ms)

    async def observe(self) -> PageObservation:
        raw = await self.page.evaluate(TREE_JS)
        at_checkout = is_checkout_url(raw["url"], self.target)
        shot: bytes | None = None
        if self.capture_screenshots and not at_checkout:
            shot = await self.page.screenshot(type="jpeg", quality=60)
        return PageObservation(
            url=raw["url"],
            title=raw["title"],
            tree=raw["tree"][:30000],
            at_checkout=at_checkout,
            screenshot_jpeg=shot,
        )

    async def execute_action(
        self,
        action_type: str,
        *,
        element_id: int = -1,
        text: str = "",
        url: str = "",
        direction: str = "down",
    ) -> str:
        """Execute one browser action and return a human-readable outcome string."""
        before_adds = len(self.adds)
        timeout = self.browser_cfg.action_timeout_ms
        if action_type == "click":
            loc = self.page.locator(f'[data-rsi-id="{int(element_id)}"]')
            if await loc.count() == 0:
                raise RuntimeError(f"element {element_id} is not on the page")
            await loc.first.click(timeout=timeout)
        elif action_type == "type":
            loc = self.page.locator(f'[data-rsi-id="{int(element_id)}"]')
            if await loc.count() == 0:
                raise RuntimeError(f"element {element_id} is not on the page")
            await loc.first.fill(text, timeout=timeout)
            await loc.first.press("Enter")
        elif action_type == "scroll":
            delta = -700 if str(direction).lower().startswith("u") else 700
            await self.page.mouse.wheel(0, delta)
        elif action_type == "navigate":
            target_url = urljoin(self.page.url, url)
            if urlparse(target_url).netloc != urlparse(self.base_url).netloc:
                raise RuntimeError("navigation outside this store is not allowed")
            await self.page.goto(target_url, timeout=self.browser_cfg.nav_timeout_ms)
        elif action_type == "back":
            await self.page.go_back(timeout=self.browser_cfg.nav_timeout_ms)
        elif action_type == "none":
            return "no action"
        else:
            raise RuntimeError(f"unknown action type: {action_type}")

        await self.settle()
        added_note = " (an item was added to the cart)" if len(self.adds) > before_adds else ""
        return f"now at {self.page.url}{added_note}"
