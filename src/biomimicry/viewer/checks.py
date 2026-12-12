"""Headless checks of a showcase page, its screenshots and the film of the tour."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from biomimicry.project import Project, io
from biomimicry.viewer.bundle import headless_page

SIZE = (1440, 900)
SHOTS = [
    ("stage1_skeleton", {"stage": 1, "layers": {"skeleton": True, "body": False}}),
    ("stage1_body", {"stage": 1, "layers": {"body": True, "skeleton": True}}),
    ("stage2_skeleton", {"stage": 2, "layers": {"skeleton": True, "body": False}}),
    (
        "stage3_model",
        {
            "stage": 3,
            "model": "solid",
            "layers": {
                "model": True,
                "skeleton": False,
                "kinematic": True,
                "axes": False,
                "ranges": False,
            },
        },
    ),
    (
        "stage3_model_side",
        {
            "stage": 3,
            "model": "solid",
            "orbit": {"az": 1.5708, "el": 0.04},
            "layers": {"model": True, "kinematic": True, "axes": False, "ranges": True},
        },
    ),
    (
        "stage3_model_ghost",
        {
            "stage": 3,
            "model": "ghost",
            "orbit": {"az": 2.2, "el": 0.22},
            "layers": {
                "model": True,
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
        "stage3_model_hidden",
        {"stage": 3, "model": "hidden", "layers": {"skeleton": True, "kinematic": True}},
    ),
    (
        "stage3_compare_2",
        {
            "stage": 3,
            "model": "solid",
            "compare": True,
            "compareStage": 2,
            "layers": {"model": True, "skeleton": True, "kinematic": True},
        },
    ),
]


def _lookup(project: Project, src: str, cache: dict[str, Any] | None = None) -> Any:
    name, _, path = src.partition("#")
    cache = {} if cache is None else cache
    if name not in cache:
        cache[name] = (
            io.read_yaml(project.path(name))
            if name.endswith(".yaml")
            else io.read_json(project.path(name))
        )
    data = cache[name]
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
            "window.viewer.setState({compare:false, stage: document.querySelector('#stages button[data-stage=\"3\"]').disabled ? 1 : 3, model:'solid'})"
        )
        # every number on a panel equals the value in the project files
        wrong, seen, unbadged = [], 0, 0
        held: dict[str, Any] = {}  # project files read once for the comparison
        targets = (
            [(None, None)]
            + [("joint", j) for j in ids["joints"]]
            + [("link", l) for l in ids["links"]]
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
                    value = float(_lookup(project, r["src"], held))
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
            if kind in ("joint", "link", "keypoint"):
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
        # drawing modes change nothing in the project
        for mode in ("hidden", "ghost", "solid"):
            page.evaluate(
                "m => window.viewer.setState({model: m, isolate: m === 'ghost'})",
                mode,
            )
        page.evaluate("window.viewer.setState({orbit: {az: 1.0, el: 0.5}})")
        add(
            "hash_unchanged",
            project.hash() == before and page.evaluate("window.viewer.hash") == before,
            before,
        )
        _dof_lock(project, page, before, shots_dir, artefacts, add)
        _model_drawn(project, page, add)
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


def _dof_lock(project: Project, page, before: str, shots_dir: Path, artefacts: list, add) -> None:
    """Lock one coordinate, step the phase: it holds, another one moves, the project is untouched."""
    if not page.evaluate("window.viewer.ids.coordinates.length"):
        add("dof_lock", True, "not applicable: this project has no kinematic model to lock")
        return
    phases = [0.2, 0.35, 0.6, 0.85]

    def angles(phase: float) -> dict[str, float]:
        page.evaluate("p => window.viewer.setState({phase: p})", phase)
        return page.evaluate("window.viewer.coordinates()")

    page.evaluate("window.viewer.setState({stage: 3, playing: false, selected: null, locks: {}})")
    free = [angles(p) for p in phases]
    moving = [c for c in free[0] if max(f[c] for f in free) - min(f[c] for f in free) > 0.5]
    if len(moving) < 2:
        add("dof_lock", False, f"{len(moving)} coordinates move over the cycle, two are needed")
        return
    locked, other = moving[0], moving[1]
    page.evaluate("([p, c]) => window.viewer.setState({phase: p, locks: {[c]: true}})", [phases[0], locked])  # fmt: skip
    joint = locked.rsplit(":", 1)[0]
    page.evaluate("j => window.viewer.select('joint', j)", joint)
    stated = page.evaluate("window.viewer.getState().locks")
    marked = page.evaluate(
        "c => !!document.querySelector(`[data-lock=\"${c}\"]:checked`) && !!document.querySelector('#locks #release')"
        " && /not the model/.test(document.getElementById('selection').textContent)",
        locked,
    )
    path = shots_dir / "stage3_dof_lock.png"
    page.evaluate("window.viewer.setState({phase: 0.6, model: 'ghost'})")
    page.evaluate("document.querySelector('[data-lock]').scrollIntoView({block: 'center'})")
    page.wait_for_timeout(250)
    page.screenshot(path=str(path))
    artefacts.append(str(path))
    during = [angles(p) for p in phases]
    drift = max(abs(d[locked] - free[0][locked]) for d in during)
    moved = max(abs(d[other] - during[0][other]) for d in during)
    same = max(abs(d[other] - f[other]) for d, f in zip(during, free, strict=True))
    page.evaluate("document.querySelector('#locks #release').click()")
    after = angles(phases[2])
    released = not page.evaluate("Object.keys(window.viewer.getState().locks).length") and (
        abs(after[locked] - free[2][locked]) < 1e-9
    )
    unchanged = project.hash() == before and page.evaluate("window.viewer.hash") == before
    page.evaluate("window.viewer.setState({selected: null, model: 'solid'})")
    ok = (
        list(stated) == [locked]
        and marked
        and drift < 1e-9
        and moved > 0.5
        and same < 1e-9
        and released
        and unchanged
    )
    add(
        "dof_lock",
        ok,
        f"{locked} held within {drift:.2g} deg over {len(phases)} phases while {other} moved {moved:.1f} deg"
        f" as fitted (difference {same:.2g}); shown on the panel: {marked}; released: {released};"
        f" hash unchanged: {unchanged}",
    )


def _model_drawn(project: Project, page, add) -> None:
    """The drawing is the model: every bar is as long as its link, every bearing lies on a fitted axis."""
    path = project.path("kinematic_graph.json")
    if not path.exists():
        add("model_drawn", True, "not applicable: this project has no kinematic model to draw")
        return
    graph = io.read_json(path)
    drawn = page.evaluate("window.viewer.drawn()")
    lengths = {l["id"]: l["length_m"] for l in graph["links"] if l["length_m"] is not None}
    bars = {b["link"]: b["length_m"] for b in drawn["bars"] if b["link"] in lengths}
    worst = max((abs(bars.get(k, 0.0) - v) for k, v in lengths.items()), default=0.0)
    axes = {c["id"]: c["axis_child"] for j in graph["joints"] for c in j["coordinates"]}
    shown = {b["coordinate"]: b["axis_child"] for b in drawn["bearings"]}
    off = max(
        (
            abs(a - b)
            for k, v in axes.items()
            for a, b in zip(v, shown.get(k, [9, 9, 9]), strict=True)
        ),
        default=0.0,
    )
    add(
        "model_drawn",
        set(bars) == set(lengths) and worst < 1e-5 and set(shown) == set(axes) and off < 1e-9,
        f"{len(bars)} bars within {worst:.1g} m of the link lengths in the file, "
        f"{len(shown)} bearings on the {len(axes)} fitted axes",
    )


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
