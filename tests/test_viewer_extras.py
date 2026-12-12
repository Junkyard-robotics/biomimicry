"""Viewer extras: locked coordinates, the looping tour, the parts list, live angles and keys."""

from __future__ import annotations

import json

import pytest

from biomimicry import api
from biomimicry.project import Project
from biomimicry.viewer import checks


@pytest.fixture(scope="module")
def view(project_c, tmp_path_factory):
    pytest.importorskip("playwright")
    out = tmp_path_factory.mktemp("view_extras")
    try:
        result = api.view(project_c, out=out, check=True)
    except Exception as exc:  # no browser installed on this machine
        if "Executable doesn't exist" in str(exc):
            pytest.skip("headless browser not installed: run `playwright install chromium`")
        raise
    return project_c, out, result


@pytest.fixture()
def page(view):
    from playwright.sync_api import sync_playwright

    _project, out, _result = view
    with sync_playwright() as pw:
        browser, page, errors, _requests = checks._open(pw, out / "index.html")
        yield page
        browser.close()
        assert not errors, errors


def test_every_check_passes_with_the_lock_check(view):
    project, out, result = view
    by_id = {c["id"]: c for c in result["checks"]}
    assert "dof_lock" in by_id and "held within" in by_id["dof_lock"]["detail"]
    assert all(c["ok"] for c in result["checks"]), [c for c in result["checks"] if not c["ok"]]
    assert (out / "screenshots" / "stage3_dof_lock.png").exists()


def test_lock_holds_a_coordinate_and_leaves_the_project_alone(view, page):
    project, _out, _result = view
    before = Project(project).hash()
    page.evaluate("window.viewer.setState({stage: 3, playing: false, phase: 0.1})")
    coordinate = page.evaluate("window.viewer.ids.coordinates[0]")
    low, high = json.loads((project / "kinematic_graph.json").read_text())["joints"][0][
        "coordinates"
    ][0]["observed_range_deg"]
    # a number is kept inside the observed range; an unknown id is ignored
    page.evaluate("c => window.viewer.setState({locks: {[c]: 1e6, nothing: 3}})", coordinate)
    assert page.evaluate("window.viewer.getState().locks") == {coordinate: high}
    page.evaluate("window.viewer.setState({phase: 0.7})")
    assert page.evaluate("c => window.viewer.coordinates()[c]", coordinate) == high >= low
    # from the panel: the box is ticked, unticking it returns the coordinate to the fitted angle
    page.evaluate("c => window.viewer.select('joint', c.split(':')[0])", coordinate)
    assert "not the model" in page.inner_text("#selection")
    page.click(f'[data-lock="{coordinate}"]')
    assert page.evaluate("window.viewer.getState().locks") == {}
    page.click(f'[data-lock="{coordinate}"]')
    assert list(page.evaluate("window.viewer.getState().locks")) == [coordinate]
    page.evaluate("window.viewer.release()")
    assert page.evaluate("window.viewer.getState().locks") == {}
    assert page.evaluate("window.viewer.hash") == before == Project(project).hash()


def test_selected_joint_shows_the_sample_under_the_cursor(view, page):
    project, _out, _result = view
    graph = json.loads((project / "kinematic_graph.json").read_text())
    joint = graph["joints"][0]
    page.evaluate("j => window.viewer.select('joint', j)", joint["id"])
    for phase in (0.0, 0.26, 0.9):
        page.evaluate("p => window.viewer.setState({playing: false, phase: p})", phase)
        cell = page.evaluate(
            "(() => { const e = document.querySelector('[data-live] .num'); return {src: e.dataset.src, text: e.textContent}; })()"
        )
        value = checks._lookup(Project(project), cell["src"])
        assert ".trajectory_deg." in cell["src"]
        assert abs(float(cell["text"]) - value) <= 0.05 + 1e-9
        assert value in joint["coordinates"][0]["trajectory_deg"]


def test_parts_list_selects_without_the_3d_view(page):
    ids = page.evaluate("window.viewer.ids")
    options = page.evaluate("[...document.querySelectorAll('#pick option')].map(o => o.value)")
    assert f"joint|{ids['joints'][0]}" in options and f"link|{ids['links'][0]}" in options
    page.select_option("#pick", f"link|{ids['links'][1]}")
    assert page.evaluate("window.viewer.getState().selected") == {
        "kind": "link",
        "id": ids["links"][1],
    }
    assert ids["links"][1] in page.inner_text("#sel-body")


def test_keys_and_tour_take_over(page):
    state = "window.viewer.getState()"
    page.evaluate("window.viewer.setState({playing: false, stage: 3, shell: 'on'})")
    page.keyboard.press("Space")
    assert page.evaluate(state)["playing"] is True
    page.keyboard.press("2")
    assert page.evaluate(state)["stage"] == 2
    for key, mode in (("h", "hidden"), ("g", "ghost"), ("e", "exploded"), ("o", "on")):
        page.keyboard.press(key)
        assert page.evaluate(state)["shell"] == mode
    assert "space" in page.inner_text("#keys")
    # the tour loops past its end, shows its chip and yields to a click, a wheel or a key;
    # the chip then stays and offers to resume
    tour_on = "document.getElementById('btn-tour').classList.contains('on')"
    chip = "!document.getElementById('tour-chip').classList.contains('idle')"
    for take_over in (
        lambda: page.mouse.click(700, 300),
        lambda: page.mouse.wheel(0, 40),
        lambda: page.keyboard.press("Shift"),
    ):
        page.click("#btn-tour")
        page.wait_for_function(f"{tour_on} && {chip}", timeout=5000)
        take_over()
        page.wait_for_function(
            f"!({tour_on}) && !({chip})", timeout=5000
        )  # no fixed wait: slow machines
        assert "resume" in page.inner_text("#tour-chip").lower()
    page.click("#tour-chip")  # the chip itself starts the tour again
    page.wait_for_function(f"{tour_on} && {chip}", timeout=5000)
    page.keyboard.press("Shift")
    # one beat of the tour inspects a joint of the kinematic graph, the others select nothing
    duration = page.evaluate("window.viewer.tourDuration")
    picked = set()
    for i in range(int(duration * 2) + 1):
        page.evaluate("t => window.viewer.tourSeek(t)", i / 2)
        selected = page.evaluate(state)["selected"]
        picked.add(selected["id"] if selected else None)
    assert None in picked and len(picked) == 2
    assert (picked - {None}).pop() in page.evaluate("window.viewer.ids.joints")
