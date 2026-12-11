"""Headless checks of a showcase page, its screenshots and the film of the tour."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from biomimicry.project import Project, io
from biomimicry.viewer.bundle import headless_page

SIZE = (1440, 900)
SHOTS = [
    (
        "stage1_shell_on",
        {
            "stage": 1,
            "shell": "on",
            "layers": {"shell": True, "skeleton": False, "body": False, "kinematic": False},
        },
    ),
    ("stage1_body", {"stage": 1, "shell": "hidden", "layers": {"body": True, "skeleton": True}}),
    (
        "stage2_skeleton",
        {"stage": 2, "shell": "ghost", "layers": {"shell": True, "skeleton": True, "body": False}},
    ),
    (
        "stage3_shell_on",
        {
            "stage": 3,
            "shell": "on",
            "layers": {"shell": True, "skeleton": False, "kinematic": False},
        },
    ),
    (
        "stage3_shell_hidden",
        {
            "stage": 3,
            "shell": "hidden",
            "layers": {
                "skeleton": True,
                "kinematic": True,
                "axes": True,
                "ranges": True,
                "paths": True,
                "contacts": True,
            },
        },
    ),
    (
        "stage3_shell_ghost",
        {
            "stage": 3,
            "shell": "ghost",
            "layers": {"shell": True, "skeleton": True, "kinematic": True},
        },
    ),
    (
        "stage3_shell_exploded",
        {
            "stage": 3,
            "shell": "exploded",
            "explode": 0.7,
            "layers": {"shell": True, "skeleton": True, "kinematic": False},
        },
    ),
    (
        "stage3_compare_2",
        {
            "stage": 3,
            "shell": "ghost",
            "compare": True,
            "compareStage": 2,
            "layers": {"shell": True, "skeleton": True, "kinematic": True},
        },
    ),
]


def _lookup(project: Project, src: str) -> Any:
    name, _, path = src.partition("#")
    data = (
        io.read_yaml(project.path(name))
        if name.endswith(".yaml")
        else io.read_json(project.path(name))
    )
    for part in path.split("."):
        data = data[int(part)] if isinstance(data, list) else data[part]
    return data


def _open(pw, page_path: Path):
    browser, page = headless_page(pw, *SIZE)
    errors: list[str] = []
    requests: list[str] = []
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on(
        "request",
        lambda r: (
            requests.append(r.url) if not r.url.startswith(("file:", "data:", "blob:")) else None
        ),
    )
    page.context.set_offline(True)
    page.add_init_script("window.__noIdleTour = true")
    page.goto(page_path.as_uri())
    page.wait_for_function("window.viewer && window.viewer.ready", timeout=60000)
    return browser, page, errors, requests


def run(project: Project, page_path: Path, shots_dir: Path) -> dict[str, Any]:
    from playwright.sync_api import sync_playwright

    shots_dir.mkdir(parents=True, exist_ok=True)
    checks, artefacts, warnings = [], [], []

    def add(check_id: str, ok: bool, detail: str = "") -> None:
        checks.append({"id": check_id, "ok": bool(ok), "detail": detail})

    before = project.hash()
    with sync_playwright() as pw:
        browser, page, errors, requests = _open(pw, page_path)
        ids = page.evaluate("window.viewer.ids")
        has = {"2": page.evaluate("!document.querySelector('#stages button[data-stage=\"2\"]').disabled"),
               "3": page.evaluate("!document.querySelector('#stages button[data-stage=\"3\"]').disabled")}  # fmt: skip
        for name, state in SHOTS:
            if str(state["stage"]) in has and not has[str(state["stage"])]:
                continue
            page.evaluate(
                "s => window.viewer.setState(Object.assign({playing:false, phase:0.3, selected:null, caption:''}, s))",
                state,
            )
            page.wait_for_timeout(250)
            path = shots_dir / f"{name}.png"
            page.screenshot(path=str(path))
            artefacts.append(str(path))
        page.evaluate(
            "window.viewer.setState({compare:false, stage: document.querySelector('#stages button[data-stage=\"3\"]').disabled ? 1 : 3, shell:'on', explode:0})"
        )
        # every number on a panel equals the value in the project files
        wrong, seen, unbadged = [], 0, 0
        targets = (
            [(None, None)]
            + [("joint", j) for j in ids["joints"]]
            + [("link", l) for l in ids["links"]]
            + [("cover", c) for c in ids["covers"][:6]]
            + [("keypoint", k) for k in ids["keypoints"][:4]]
        )
        for kind, ident in targets:
            page.evaluate("([k, i]) => window.viewer.select(k, i)", [kind, ident])
            rows = page.evaluate(
                """() => [...document.querySelectorAll('.num')].map(e => ({src: e.dataset.src, raw: e.dataset.raw, scale: e.dataset.scale, digits: e.dataset.digits, text: e.textContent}))"""
            )
            for r in rows:
                seen += 1
                try:
                    value = float(_lookup(project, r["src"]))
                except (KeyError, IndexError, TypeError, ValueError):
                    wrong.append(f"{r['src']}: not in the project files")
                    continue
                # the text is the file value rounded to the digits shown (either way at an exact half)
                off = abs(float(r["text"]) - value * float(r["scale"]))
                if (
                    abs(float(r["raw"]) - value) > 1e-9
                    or off > 0.5 * 10 ** -int(r["digits"]) + 1e-9
                ):
                    wrong.append(f"{r['src']}: page shows {r['text']}, file holds {value}")
            if kind in ("joint", "link", "cover", "keypoint"):
                unbadged += int(
                    page.evaluate("document.querySelectorAll('#selection .badge').length") == 0
                )
        add(
            "panel_numbers",
            not wrong and seen > 0,
            f"{seen} numbers compared" + (f"; wrong: {wrong[:5]}" if wrong else ""),
        )
        add(
            "provenance_badges",
            unbadged == 0,
            f"{len(targets) - 1} parts selected, {unbadged} without a badge",
        )
        capture = (
            io.read_json(project.path("capture.json"))
            if project.path("capture.json").exists()
            else {"views": []}
        )
        synthetic_views = [v["view"] for v in capture["views"] if v["provenance"] == "synthetic"]
        tile_badges = page.evaluate(
            "[...document.querySelectorAll('.tile .badge')].map(e => e.dataset.prov)"
        )
        add(
            "synthetic_marked",
            tile_badges.count("synthetic") == len(synthetic_views),
            f"{len(synthetic_views)} synthetic views, {tile_badges.count('synthetic')} marked on the page",
        )
        # shell modes and exploding change nothing in the project
        for mode in ("hidden", "ghost", "exploded", "on"):
            page.evaluate(
                "m => window.viewer.setState({shell: m, explode: m === 'exploded' ? 1 : 0, isolate: m === 'ghost'})",
                mode,
            )
        page.evaluate("window.viewer.setState({orbit: {az: 1.0, el: 0.5}})")
        add(
            "hash_unchanged",
            project.hash() == before and page.evaluate("window.viewer.hash") == before,
            before,
        )
        # the tour runs to the end
        duration = float(page.evaluate("window.viewer.tourDuration"))
        for t in [duration * i / 12 for i in range(13)]:
            page.evaluate("t => window.viewer.tourSeek(t)", t)
        page.evaluate("document.getElementById('btn-tour').click()")
        page.wait_for_timeout(600)
        tour_on = page.evaluate("document.getElementById('btn-tour').classList.contains('on')")
        add("tour_runs", tour_on and not errors, f"{duration:.0f} s, stepped through and started")
        add("no_console_error", not errors, "; ".join(errors[:5]))
        add("no_network_request", not requests, "; ".join(requests[:5]))
        browser.close()
    return {
        "checks": checks,
        "artefacts": artefacts,
        "warnings": warnings
        + [f"viewer check failed: {c['id']} ({c['detail']})" for c in checks if not c["ok"]],
    }


def film(page_path: Path, out: Path, progress=lambda _m: None, fps: int = 20) -> Path:
    """Capture the guided tour frame by frame and encode it."""
    from playwright.sync_api import sync_playwright

    from biomimicry.synth.render import ffmpeg_encode

    def frames():
        with sync_playwright() as pw:
            browser, page, _, _ = _open(pw, page_path)
            duration = float(page.evaluate("window.viewer.tourDuration"))
            total = int(duration * fps)
            for i in range(total):
                page.evaluate("t => window.viewer.tourSeek(t)", i / fps)
                if i % (fps * 4) == 0:
                    progress(f"film: {i}/{total} frames")
                yield page.screenshot(type="jpeg", quality=88)
            browser.close()

    ffmpeg_encode(frames(), out, fps)
    return out
