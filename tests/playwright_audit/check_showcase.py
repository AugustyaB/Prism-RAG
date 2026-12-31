"""Run after node scripts/build-showcase.cjs from the repository root."""

import argparse
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from playwright.sync_api import sync_playwright


def serve(directory):
    server = ThreadingHTTPServer(
        ("127.0.0.1", 0), partial(SimpleHTTPRequestHandler, directory=directory)
    )
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def check(browser, capture):
    static = serve("dist")
    backend = serve("src/api/static")
    page = browser.new_page(viewport={"width": 1600, "height": 1500})
    page.set_default_timeout(8000)
    page.route("https://**/*", lambda route: route.abort())
    requests = []
    page.on("request", lambda request: requests.append(request.url))
    try:
        page.goto(f"http://127.0.0.1:{static.server_port}/")
        page.get_by_text("3 benchmark PDFs active", exact=False).first.wait_for()
        page.get_by_text("Compare quorum & split-brain protection").click()
        page.locator(".reasoning-toggle-btn").last.click()
        page.locator(".reasoning-content").last.wait_for()
        assert "tech_manual.pdf" in page.locator(".citations").last.inner_text()
        assert not any("/api/" in url for url in requests), requests
        if capture:
            path = Path("docs/images/cited-answer.png")
            path.parent.mkdir(parents=True, exist_ok=True)
            page.screenshot(path=path, animations="disabled")

        for status in (401, 503, 200):
            requests.clear()
            page.route("**/api/capabilities", lambda route: route.fulfill(
                status=status, json={"mode": "full_stack", "auth_enabled": True}
            ))
            page.route("**/api/auth/me", lambda route: route.fulfill(status=401))
            page.goto(f"http://127.0.0.1:{backend.server_port}/")
            if status == 200:
                page.locator("#login-gate-overlay").wait_for()
            else:
                page.get_by_text("Unable to connect to the server.", exact=False).wait_for()
            assert any(url.endswith("/api/capabilities") for url in requests)
            assert not any("demo_benchmark_index" in url for url in requests)
            page.unroute("**/api/capabilities")
    finally:
        page.close()
        for server in (static, backend):
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--capture", action="store_true")
    parser.add_argument("--chromium")
    args = parser.parse_args()
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=args.chromium)
        try:
            check(browser, args.capture)
            print("Static query, citations, trace, backend authentication and error cases passed.")
        finally:
            browser.close()
