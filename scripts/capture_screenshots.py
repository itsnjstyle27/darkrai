"""Capture dashboard screenshots for the README with headless Edge or Chrome.

Drives the browser over the Chrome DevTools Protocol (using the ``websockets``
package that uvicorn[standard] already installs), so no browser-automation
dependency is needed. The API (port 8000) and the dev server (port 5173) must
be running, with the files in examples/ uploaded.

    python scripts/capture_screenshots.py --browser "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import shutil
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict

import websockets

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT = PROJECT_ROOT / "docs" / "assets" / "screenshots"
APP = "http://localhost:5173"
HERO_GOAL = (
    "What is the total revenue by region in the sales dataset; "
    "how many days of paid annual leave do employees get; then save a report of the results"
)
CLARIFY_GOAL = "What is the average revenu per region in the sales dataset?"


class Page:
    def __init__(self, socket):
        self.socket = socket
        self.next_id = 0

    async def send(self, method: str, params: Dict[str, Any] | None = None) -> Dict[str, Any]:
        self.next_id += 1
        request_id = self.next_id
        await self.socket.send(json.dumps({"id": request_id, "method": method, "params": params or {}}))
        while True:
            message = json.loads(await self.socket.recv())
            if message.get("id") == request_id:
                if "error" in message:
                    raise RuntimeError(f"{method}: {message['error']}")
                return message.get("result", {})

    async def evaluate(self, expression: str) -> Any:
        result = await self.send(
            "Runtime.evaluate", {"expression": expression, "awaitPromise": True, "returnByValue": True}
        )
        return result.get("result", {}).get("value")

    async def wait_for(self, expression: str, timeout: float = 60.0) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if await self.evaluate(expression):
                return
            await asyncio.sleep(0.5)
        raise TimeoutError(expression)

    async def viewport(self, height: int = 800) -> None:
        await self.send(
            "Emulation.setDeviceMetricsOverride",
            {"width": 1280, "height": height, "deviceScaleFactor": 1.5, "mobile": False},
        )

    async def goto(self, route: str) -> None:
        await self.send("Page.navigate", {"url": f"{APP}/#/{route}"})
        await self.wait_for("document.readyState === 'complete' && !!document.querySelector('main')")

    async def shot(self, name: str) -> None:
        await asyncio.sleep(1.2)  # let charts finish their entry animation
        data = await self.send("Page.captureScreenshot", {"format": "png"})
        path = OUTPUT / f"{name}.png"
        path.write_bytes(base64.b64decode(data["data"]))
        print(f"saved {path.relative_to(PROJECT_ROOT)} ({path.stat().st_size // 1024} KB)")


def text_present(text: str) -> str:
    return f"document.body.innerText.includes({json.dumps(text)})"


def click_button(label: str) -> str:
    return (
        "(() => { const b = [...document.querySelectorAll('button')]"
        f".find((el) => el.innerText.trim() === {json.dumps(label)} && !el.disabled); if (b) b.click(); return !!b; }})()"
    )


async def capture(browser: str) -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    profile = tempfile.mkdtemp(prefix="darkrai-shots-")
    process = subprocess.Popen(
        [
            browser,
            "--headless=new",
            "--remote-debugging-port=9333",
            f"--user-data-dir={profile}",
            "--hide-scrollbars",
            "about:blank",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        for _ in range(50):
            try:
                targets = json.load(urllib.request.urlopen("http://127.0.0.1:9333/json"))
                break
            except OSError:
                time.sleep(0.2)
        target = next(t for t in targets if t["type"] == "page")
        async with websockets.connect(target["webSocketDebuggerUrl"], max_size=64 * 1024 * 1024) as socket:
            page = Page(socket)
            await page.viewport()
            await page.send(
                "Emulation.setEmulatedMedia", {"features": [{"name": "prefers-color-scheme", "value": "dark"}]}
            )
            await page.send("Page.navigate", {"url": APP})
            await page.wait_for("document.readyState === 'complete'")
            await page.evaluate("localStorage.setItem('darkrai.theme', 'dark')")

            # Run page: plan, approval gate, then the cited answer.
            await page.goto("run")
            await page.evaluate(
                "(() => { const t = document.getElementById('goal');"
                " Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, 'value').set.call(t, "
                f"{json.dumps(HERO_GOAL)}); t.dispatchEvent(new Event('input', {{ bubbles: true }})); }})()"
            )
            await page.wait_for(click_button("Run agent"))
            await page.wait_for(text_present("Approve"), timeout=120)
            await page.shot("run-approval")
            await page.wait_for(click_button("Approve"))
            await page.wait_for(text_present("Run complete") + " || " + text_present("tasks verified"), timeout=120)
            await page.shot("run-answer")

            # Ask instead of failing: a misspelled column becomes a question.
            await page.goto("run")
            await page.evaluate(
                "(() => { const t = document.getElementById('goal');"
                " Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, 'value').set.call(t, "
                f"{json.dumps(CLARIFY_GOAL)}); t.dispatchEvent(new Event('input', {{ bubbles: true }})); }})()"
            )
            await page.wait_for(click_button("Run agent"))
            await page.wait_for(text_present("None of these"), timeout=120)
            await page.shot("run-clarification")
            await page.wait_for(click_button("revenue"))
            await page.wait_for(text_present("Run complete"), timeout=120)

            for route, ready, height in (
                ("evaluation", "Hand-written prompts", 1000),  # the whole language comparison table
                ("learning", "Contextual bandit", 800),
                ("data", "Datasets", 800),
            ):
                await page.viewport(height)
                await page.goto(route)
                await page.wait_for(text_present(ready), timeout=60)
                await page.shot(route)
    finally:
        process.terminate()
        process.wait(timeout=10)
        shutil.rmtree(profile, ignore_errors=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--browser", required=True, help="path to msedge.exe / chrome.exe")
    asyncio.run(capture(parser.parse_args().browser))
