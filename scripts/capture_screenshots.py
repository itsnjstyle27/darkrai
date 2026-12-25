"""Capture dashboard screenshots for the README with headless Edge or Chrome.

Drives the browser over the Chrome DevTools Protocol (using the ``websockets``
package that uvicorn[standard] already installs), so no browser-automation
dependency is needed. The API and the dev server must be running, with the files
in examples/ uploaded. Point DARKRAI_DATA_DIR at an empty folder first, so your
own conversations do not end up in the pictures.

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
CONVERSATION = ("revenue by region", "and south?", "learning budget")
APPROVAL_QUESTION = "total revenue by region and save it as a report"
CLARIFY_QUESTION = "best product"


class Page:
    def __init__(self, socket, app: str):
        self.socket = socket
        self.app = app.rstrip("/")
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
        await self.send("Page.navigate", {"url": f"{self.app}/#/{route}"})
        await self.wait_for("document.readyState === 'complete' && !!document.querySelector('main')")

    async def ask(self, question: str) -> None:
        """Type a question and press Enter, then wait until its answer (or a question back) is on the page."""
        turns = await self.evaluate("document.querySelectorAll('article').length")
        await self.evaluate("document.getElementById('question').focus()")
        await self.send("Input.insertText", {"text": question})
        for kind in ("keyDown", "keyUp"):
            await self.send(
                "Input.dispatchKeyEvent", {"type": kind, "key": "Enter", "code": "Enter", "windowsVirtualKeyCode": 13}
            )
        turn = f"document.querySelectorAll('article')[{turns}]"
        await self.wait_for(f"!!{turn} && (/How I got this|Approve|None of these/.test({turn}.innerText))", timeout=120)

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


async def capture(browser: str, app: str) -> None:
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
            page = Page(socket, app)
            await page.viewport()
            await page.goto("ask")
            await page.wait_for("!!document.querySelector('[aria-label=\"Questions to try\"]')", timeout=60)
            await page.shot("ask-start")

            # A short conversation: a chart, a follow-up that leans on it, and a cited passage.
            await page.viewport(1000)
            for question in CONVERSATION:
                await page.ask(question)
            await page.shot("run-answer")

            # Writing a file waits for permission.
            await page.viewport()
            await page.wait_for(click_button("New question"))
            await page.ask(APPROVAL_QUESTION)
            await page.wait_for(text_present("Approve"), timeout=120)
            await page.shot("run-approval")
            await page.wait_for(click_button("Approve"))
            await page.wait_for(text_present("How I got this"), timeout=120)

            # A question with two readings becomes a choice instead of a guess.
            await page.wait_for(click_button("New question"))
            await page.ask(CLARIFY_QUESTION)
            await page.shot("run-clarification")
            await page.wait_for(click_button("None of these"))

            for route, ready, height in (
                ("evaluation", "Hand-written prompts", 1000),  # the whole language comparison table
                ("learning", "Contextual bandit", 800),
                ("data", "Your files", 800),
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
    parser.add_argument("--app", default="http://localhost:5173", help="address of the running dev server")
    options = parser.parse_args()
    asyncio.run(capture(options.browser, options.app))
