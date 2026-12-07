"""Built-in lightweight two-arm e-commerce demo store for instant zero-cost testing."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Self

PRODUCTS = [
    {
        "slug": "heavyweight-hoodie",
        "title": "Harbor Heavyweight Hoodie",
        "category": "hoodies and sweatshirts",
        "price": 68.00,
        "desc": "420gsm organic cotton fleece, pre-washed, relaxed fit.",
        "size_chart": "S: Chest 40in | M: Chest 42in | L: Chest 45in | XL: Chest 48in",
    },
    {
        "slug": "relaxed-denim-jeans",
        "title": "Pine Relaxed Fit Jeans",
        "category": "jeans",
        "price": 79.00,
        "desc": "13oz selvedge denim, straight leg, durable reinforced seams.",
        "size_chart": "30: Waist 30in / Inseam 30in | 32: Waist 32in / Inseam 31in | 34: Waist 34in / Inseam 32in",
    },
    {
        "slug": "essential-cotton-tee",
        "title": "Boxy Essential T-Shirt",
        "category": "t-shirts",
        "price": 28.00,
        "desc": "240gsm ring-spun cotton, breathable everyday tee.",
        "size_chart": "S: Chest 38in | M: Chest 41in | L: Chest 44in | XL: Chest 47in",
    },
]


def _make_handler(variant: str) -> type[BaseHTTPRequestHandler]:
    is_treatment = variant == "treatment"

    class DemoStoreHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_html(self, html: str, status: int = 200) -> None:
            data = html.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_html("ok")
                return
            if self.path in ("/", "/collections/all"):
                cards = "".join(
                    f'<article><h2><a href="/products/{p["slug"]}">{p["title"]}</a></h2>'
                    f'<p>${p["price"]:.2f} — {p["category"]}</p>'
                    + ('<p><strong>SALE -15% · Free 30-day returns</strong></p>' if is_treatment else "")
                    + "</article>"
                    for p in PRODUCTS
                )
                self._send_html(
                    f"<!doctype html><html data-ab-arm='{variant}'><head><title>Demo Store ({variant})</title></head>"
                    f"<body><header><h1>Demo Apparel Store</h1><nav><a href='/'>Home</a> <a href='/cart'>Cart</a></nav></header>"
                    f"<main>{cards}</main></body></html>"
                )
                return
            if self.path.startswith("/products/"):
                slug = self.path.split("/products/", 1)[1].split("?")[0]
                prod = next((p for p in PRODUCTS if p["slug"] == slug), None)
                if prod is None:
                    self._send_html("Not found", 404)
                    return
                extra = (
                    f"<section aria-label='Fit Guide'><h3>Fit Guide &amp; Size Chart</h3><p>{prod['size_chart']}</p>"
                    f"<p>30-day free returns on unworn items.</p></section>"
                    if is_treatment
                    else ""
                )
                self._send_html(
                    f"<!doctype html><html data-ab-arm='{variant}'><head><title>{prod['title']}</title></head>"
                    f"<body><header><a href='/'>Home</a> <a href='/cart'>Cart</a></header>"
                    f"<main><h1>{prod['title']}</h1><p>${prod['price']:.2f}</p><p>{prod['desc']}</p>{extra}"
                    f"<form method='POST' action='/cart/add'>"
                    f"<input type='hidden' name='slug' value='{prod['slug']}'/>"
                    f"<button type='submit'>Add to cart</button></form></main></body></html>"
                )
                return
            if self.path == "/cart":
                self._send_html(
                    f"<!doctype html><html data-ab-arm='{variant}'><head><title>Cart</title></head>"
                    f"<body><main><h1>Your Cart</h1><a href='/'>Continue shopping</a> "
                    f"<a href='/checkout'>Proceed to checkout</a></main></body></html>"
                )
                return
            if self.path == "/checkout":
                self._send_html("<!doctype html><html><head><title>Checkout</title></head><body><h1>Checkout</h1></body></html>")
                return
            self._send_html("Not found", 404)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            if length > 0:
                _ = self.rfile.read(length)
            if self.path in ("/cart/add", "/cart"):
                body = json.dumps({"ok": True, "variant": variant}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self._send_html("Not found", 404)

    return DemoStoreHandler


class DemoStorePair:
    """Context manager running both control and treatment demo storefronts on ephemeral localhost ports."""

    def __init__(self, control_port: int = 0, treatment_port: int = 0) -> None:
        self._ctrl_server = ThreadingHTTPServer(("127.0.0.1", control_port), _make_handler("control"))
        self._treat_server = ThreadingHTTPServer(("127.0.0.1", treatment_port), _make_handler("treatment"))
        self.control_url = f"http://127.0.0.1:{self._ctrl_server.server_port}"
        self.treatment_url = f"http://127.0.0.1:{self._treat_server.server_port}"
        self._threads: list[threading.Thread] = []

    def start(self) -> DemoStorePair:
        for srv in (self._ctrl_server, self._treat_server):
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            self._threads.append(t)
        return self

    def stop(self) -> None:
        for srv in (self._ctrl_server, self._treat_server):
            srv.shutdown()
            srv.server_close()

    def __enter__(self) -> Self:
        return self.start()

    def __exit__(self, *args: object) -> None:
        self.stop()
