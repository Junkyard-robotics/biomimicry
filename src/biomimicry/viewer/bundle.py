"""Inlining of three.js so a page needs no network request and no build server (V5)."""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

VENDOR = Path(__file__).parent / "vendor"
THREE_VERSION = "0.170.0"


@lru_cache(maxsize=1)
def three_script() -> str:
    """three.js as a classic script that defines ``window.THREE``.

    The vendored file is the unmodified release build (an ES module). Its final ``export``
    statement is turned into an assignment, so the page can use it without an import.
    """
    src = (VENDOR / "three.module.min.js").read_text()
    match = re.search(r"export\s*\{([^}]*)\}\s*;?\s*$", src)
    if not match:
        raise RuntimeError("unexpected three.js build: no trailing export list")
    pairs = []
    for item in match.group(1).split(","):
        local, _, public = item.strip().partition(" as ")
        pairs.append(f"{public or local}:{local}")
    body = src[: match.start()] + "window.THREE={" + ",".join(pairs) + "};"
    return "(function(){" + body + "})();"


def headless_page(playwright, width: int, height: int):
    """A headless Chromium page with software WebGL, for renders, checks and films."""
    browser = playwright.chromium.launch(
        args=[
            "--use-gl=angle",
            "--use-angle=swiftshader",
            "--enable-unsafe-swiftshader",
            "--ignore-gpu-blocklist",
        ]
    )
    page = browser.new_page(viewport={"width": width, "height": height}, device_scale_factor=1)
    return browser, page
