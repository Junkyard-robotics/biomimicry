"""The end-to-end run: every example in ``examples/``, every capture set, steps 0-3, the report and
the showcase. ``make e2e`` calls this; so does the workflow that publishes the site.

An example whose media has not arrived runs too: it ends with status ``missing_data``, which is
reported and is not a failure. A blocking gate that fails on a ready example is a failure.
"""

from __future__ import annotations

import argparse
import html
import json
import sys
import time
from importlib.util import find_spec
from pathlib import Path
from typing import Any

from biomimicry import api
from biomimicry.project import io


def examples(folder: Path) -> list[Path]:
    return sorted(p.parent for p in folder.glob("*/example.yaml"))


def run_example(
    example: Path, out: Path, check: bool, film: bool, say=print
) -> list[dict[str, Any]]:
    info = io.read_yaml(example / "example.yaml")
    sets = [s["id"] for s in info.get("capture_sets", [])] or [None]
    rows = []
    for capture_set in sets:
        name = info["name"] + (f"-{capture_set}" if capture_set else "")
        project = out / name
        primary = capture_set == info.get("primary") or capture_set is None
        row: dict[str, Any] = {"example": info["name"], "title": info.get("title", info["name"]), "set": capture_set, "project": str(project),
                               "primary": primary, "set_title": next((s.get("title") for s in info.get("capture_sets", []) if s["id"] == capture_set), None),
                               "description": info.get("description", "").strip()}  # fmt: skip
        start = time.time()
        api.init(
            project,
            subject=info["subject_class"],
            media=example,
            capture_set=capture_set,
            force=True,
        )
        # An example with a known answer must pass its blocking gates. Filmed footage has none to be
        # scored against: it is run to the end, and every gate it misses is listed.
        filmed = not (example / "truth").exists()
        ran = api.run(project, past_gates=filmed)
        if ran["status"] == "missing_data":
            row.update(status="missing_data", blocking=[], missed=[], view=None, seconds=round(time.time() - start, 1),
                       note=info.get("waiting_for") or "this example is waiting for capture inputs", run_status=ran["status"])  # fmt: skip
            rows.append(row)
            say(f"{name}: missing_data ({row['note']})")
            continue
        api.verify(project)
        report = io.read_json(project / "report.json")
        steps = {s["step"]: s for s in report["steps"]}
        row.update(
            status=report["status"] if ran["status"] == "ok" else ran["status"],
            blocking=report["blocking_failures"],
            missed=report["missed"],
            mode=report.get("mode"),
            seconds=round(time.time() - start, 1),
            step_seconds={k: v.get("seconds") for k, v in steps.items() if v.get("seconds")},
            research_only=[c["component"] for c in report["research_only_components"]],
            view=None,
            view_status="not_built",
            filmed=filmed,
            run_crashed=any(
                n.startswith("error:") for s in report["steps"] for n in s.get("notes", [])
            ),
        )
        if filmed and primary:
            row["look"], row["look_note"] = looked(example, project)
        if find_spec("biomimicry.viewer.build"):
            view = api.view(project, check=check and primary, film=film and primary)
            row.update(
                view=view["page"],
                view_status=view["status"],
                size_mb=view.get("size_mb"),
                checks=view.get("checks"),
                artefacts=view.get("artefacts", []),
            )
        rows.append(row)
        say(f"{name}: report {row['status']}, viewer {row['view_status']}, {row['seconds']} s"
            + (f", blocking gates missed: {', '.join(row['blocking'])}" if row["blocking"] else "")
            + (f", other gates missed: {', '.join(row['missed'])}" if row["missed"] else ""))  # fmt: skip
    return rows


def looked(example: Path, project: Path) -> tuple[str, str]:
    """Whether a person or an agent looked at this walk before it is published (docs/method.md, 11).

    ``look.yaml`` of the example records a comparison of the stick-figure renders with the previous
    version and the clip: a verdict and the signature of the walk that was looked at. A walk that
    changed since needs a new look.
    """
    from biomimicry.viewer import sticks

    record = example / "look.yaml"
    if not record.exists():
        return (
            "missing",
            "nobody has compared the rendered walk with the previous version and the clip",
        )
    data = io.read_yaml(record)
    try:
        walk = sticks.load(project, "this run")
    except Exception as exc:  # no motion to look at
        return "missing", f"no walk to look at ({exc})"
    if not sticks.same_walk(walk, data.get("signature") or []):
        return "stale", "the walk changed since it was last looked at"
    if data.get("verdict") != "not_worse":
        return "worse", str(data.get("notes") or "looks worse than the previous version").strip()
    return "ok", str(data.get("notes") or "").strip()


def failed(row: dict[str, Any]) -> bool:
    if row["status"] == "missing_data":
        return False
    if row.get("view_status") not in ("ok", "not_built"):
        return True
    if row.get(
        "filmed"
    ):  # no known answer: missed gates are listed, a crash or a missing page fails
        return row.get("run_crashed", False)
    return bool(row["blocking"]) or row["status"] != "ok"


INDEX = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Junkyard Biomimicry: showcase</title>
<style>
body{margin:0;background:#0e1013;color:#e8eaed;font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:980px;margin:0 auto;padding:40px 20px 80px}
h1{font-size:26px;margin:0 0 6px} h2{font-size:18px;margin:0 0 4px}
p{color:#aab1bd;margin:6px 0} a{color:#ff7a1a;text-decoration:none} a:hover{text-decoration:underline}
.card{border:1px solid #2a2f38;border-radius:10px;padding:18px 20px;margin:18px 0;background:#15181d}
.sets{display:flex;flex-wrap:wrap;gap:10px;margin-top:12px}
.sets a,.sets span{border:1px solid #2a2f38;border-radius:8px;padding:8px 12px;font-size:13px;display:block}
.sets a.primary{border-color:#ff7a1a}
small{color:#8b93a1;display:block}
.wait{color:#f2b53a}
footer{margin-top:40px;color:#8b93a1;font-size:13px}
</style></head><body><main>
<h1>Junkyard Biomimicry</h1>
<p>From videos of a moving subject to a queryable kinematic model. Each showcase below is one offline page built
from the files of a project: nothing on it is computed by a server.</p>
<p>All numbers are estimated, fitted or computed from video. The pages draw the kinematic model itself; the robot
shell is a later stage.</p>
__CARDS__
<footer>Code Apache-2.0, data and documentation CC BY 4.0 ·
<a href="https://github.com/Junkyard-robotics/biomimicry">source</a></footer>
</main></body></html>
"""


def write_site(rows: list[dict[str, Any]], site: Path) -> Path:
    from biomimicry.viewer.build import publish

    site.mkdir(parents=True, exist_ok=True)
    cards = []

    def in_progress(name: str) -> list[str]:
        """Why a filmed example is not finished: a missed blocking gate, or no look before publishing."""
        why = []
        for r in rows:
            if r["example"] != name or not r.get("filmed") or not r.get("primary"):
                continue
            if r.get("blocking"):
                why.append("blocking gates missed: " + ", ".join(r["blocking"]))
            if r.get("look", "ok") != "ok":
                why.append(r.get("look_note", "not looked at"))
        return why

    names = list(dict.fromkeys(r["example"] for r in rows))
    for name in sorted(names, key=lambda n: bool(in_progress(n))):  # finished examples first
        mine = [r for r in rows if r["example"] == name]
        why = in_progress(name)
        links = []
        for r in sorted(mine, key=lambda r: not r["primary"]):
            if r["view"] is None:
                links.append(
                    f'<span class="wait">waiting for media<small>{html.escape(r["note"])}</small></span>'
                )
                continue
            folder = r["example"] + (f"-{r['set']}" if r["set"] else "")
            if r.get("look") == "worse":  # looks worse than what is published: withheld
                links.append(
                    f'<span class="wait">withheld<small>{html.escape(r.get("look_note", ""))}</small></span>'
                )
                continue
            publish(Path(r["view"]).parent, site, folder)
            gates = (
                "all blocking gates pass"
                if not r["blocking"]
                else "blocking gates missed: " + ", ".join(r["blocking"])
            )
            if r["missed"]:
                gates += f"; {len(r['missed'])} other gate(s) missed"
            links.append(f'<a class="{"primary" if r["primary"] else ""}" href="{folder}/index.html">{html.escape(r["set_title"] or folder)}'
                         f"<small>mode {r.get('mode') or '?'} · {html.escape(gates)}</small></a>")  # fmt: skip
        label = ' <span class="wait">· work in progress</span>' if why else ""
        reason = f'<p class="wait">{html.escape("; ".join(why))}</p>' if why else ""
        cards.append(f'<div class="card"><h2>{html.escape(mine[0]["title"])}{label}</h2><p>{html.escape(mine[0]["description"])}</p>{reason}'
                     f'<div class="sets">{"".join(links)}</div></div>')  # fmt: skip
    (site / "index.html").write_text(INDEX.replace("__CARDS__", "\n".join(cards)))
    (site / ".nojekyll").write_text("")
    return site / "index.html"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--examples", default="examples")
    ap.add_argument("--out", default="build/e2e")
    ap.add_argument("--only", action="append", help="example name; may be repeated")
    ap.add_argument(
        "--check",
        action="store_true",
        help="run the headless viewer checks on the primary set of each example",
    )
    ap.add_argument("--film", action="store_true", help="also capture the tour of each primary set")
    ap.add_argument("--site", help="folder to fill with the index and one showcase per project")
    args = ap.parse_args(argv)
    out = Path(args.out)
    rows: list[dict[str, Any]] = []
    for example in examples(Path(args.examples)):
        if args.only and example.name not in args.only:
            continue
        rows += run_example(example, out, args.check, args.film)
    out.mkdir(parents=True, exist_ok=True)
    io.write_json(out / "summary.json", {"projects": rows})
    if args.site:
        print("site:", write_site(rows, Path(args.site)))
    bad = [r for r in rows if failed(r)]
    print(json.dumps({"projects": len(rows), "failed": [f"{r['example']}-{r['set']}" for r in bad],
                      "filmed_with_missed_gates": {f"{r['example']}-{r['set']}": r["blocking"] + r["missed"] for r in rows
                                                   if r.get("filmed") and (r["blocking"] or r["missed"])},
                      "missing_data": [r["example"] for r in rows if r["status"] == "missing_data"]}))  # fmt: skip
    return 1 if bad or not rows else 0


if __name__ == "__main__":
    sys.exit(main())
