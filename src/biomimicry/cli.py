"""``jy-bio``: the command line. Every command calls the Python API and accepts ``--json``."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Annotated, Any

import typer

from biomimicry import api
from biomimicry.project import ProjectError

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Junkyard Biomimicry: from media of an animal to a kinematic model.",
)
Json = Annotated[bool, typer.Option("--json", help="Print the result as JSON.")]
ProjectArg = Annotated[Path, typer.Argument(help="Project folder.")]
EXIT = {"ok": 0, "failed_validation": 2, "missing_data": 3, "not_run": 4, "not_available": 0}


def _value(text: str) -> Any:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def _finish(result: dict[str, Any], as_json: bool, human) -> None:
    if as_json:
        typer.echo(json.dumps(result, indent=2, default=str))
    else:
        human(result)
        for w in result.get("warnings", []):
            typer.echo(f"  ! {w}", err=True)
    raise typer.Exit(EXIT.get(str(result.get("status", "ok")), 0))


def _guard(fn, as_json: bool):
    try:
        return fn()
    except (ProjectError, FileNotFoundError, ValueError) as exc:
        result = {
            "status": "failed_validation",
            "error": f"{type(exc).__name__}: {exc}",
            "warnings": [],
        }
        if as_json:
            typer.echo(json.dumps(result, indent=2))
        else:
            typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc


def _progress(as_json: bool):
    return (lambda _m: None) if as_json else (lambda m: typer.echo(f"  {m}", err=True))


def _steps(result: dict[str, Any]) -> None:
    typer.echo(f"{result['project']}  ({result['path']})")
    for sid, s in result["steps"].items():
        gates = result["gates"].get(sid, [])
        missed = [g["id"] for g in gates if g["status"] != "ok"]
        extra = f"  missed: {', '.join(missed)}" if missed else ""
        typer.echo(f"  {sid:6s} {s['status']:18s} {s.get('title', '')}{extra}")
    typer.echo(f"report: {result['report']}")


@app.command()
def init(name: Annotated[Path, typer.Argument(help="Folder of the new project.")], subject: Annotated[str, typer.Option(help="Subject class.")] = "quadruped",
         media: Annotated[Path | None, typer.Option(help="Example folder or folder of clips (default: <name>/media).")] = None,
         capture_set: Annotated[str | None, typer.Option("--set", help="Capture set of an example.")] = None,
         mode: Annotated[str, typer.Option(help="auto, A, B or C.")] = "auto", force: Annotated[bool, typer.Option(help="Replace an existing project.")] = False,
         as_json: Json = False) -> None:  # fmt: skip
    """Create a project from a media folder."""
    r = _guard(lambda: api.init(name, subject, media, capture_set, mode, force), as_json)
    _finish(
        r,
        as_json,
        lambda r: typer.echo(
            f"{r['status']}: {r['project']}  views: {', '.join(r['views']) or 'none'}"
        ),
    )


@app.command()
def clips(
    project: ProjectArg,
    raw: Annotated[list[Path], typer.Option("--raw", help="Raw input videos.")],
    more_raw: Annotated[list[Path] | None, typer.Argument(help="Additional raw videos.")] = None,
    as_json: Json = False,
) -> None:
    """Extract steady walking passes and mask the handler in shareable copies."""
    from biomimicry.capture import clips as workflow

    result = _guard(
        lambda: workflow.run(project, [*raw, *(more_raw or [])], _progress(as_json)), as_json
    )
    _finish(
        result,
        as_json,
        lambda r: typer.echo(
            f"side_left: {r['counts']['side_left']}; side_right: {r['counts']['side_right']}; "
            f"review clips: {r['review_clips']}\n{r['report']}"
        ),
    )


@app.command()
def run(project: ProjectArg, until: Annotated[str | None, typer.Option(help="Last step to run, e.g. s3.")] = None,
        mode: Annotated[str | None, typer.Option(help="Set the capture mode first: auto, A, B or C.")] = None,
        force: Annotated[bool, typer.Option(help="Rerun steps even when their inputs did not change.")] = False,
        past_gates: Annotated[bool, typer.Option("--past-gates", help="Go on after a missed blocking gate; the miss stays reported and the status stays failed_validation.")] = False,
        as_json: Json = False) -> None:  # fmt: skip
    """Run the dependency graph; only stale steps rerun."""

    def go():
        if mode:
            api.set_value(project, "capture_mode", mode)
        return api.run(project, until, force, _progress(as_json), past_gates)

    _finish(_guard(go, as_json), as_json, _steps)


@app.command()
def status(project: ProjectArg, as_json: Json = False) -> None:
    """Step and gate status."""
    r = _guard(lambda: {"status": "ok", **api.status(project)}, as_json)
    _finish(r, as_json, _steps)


@app.command()
def query(project: ProjectArg, what: Annotated[str, typer.Argument(help="joints | joint | trajectory | gait | ambiguities | signatures")],
          item: Annotated[str | None, typer.Argument(help="Joint, coordinate or keypoint id.")] = None, as_json: Json = False) -> None:  # fmt: skip
    """Read results from the project files."""

    def human(r: dict[str, Any]) -> None:
        if what == "joints":
            for j in r["joints"]:
                flag = "  (ambiguous)" if j["ambiguous"] else ""
                typer.echo(
                    f"  {j['id']:20s} {j['type']:10s} conf {j['confidence']:.2f}  {j['provenance']:9s} observed range {j['observed_range_deg']} deg{flag}"
                )
            typer.echo(f"  degrees of freedom: {r['dof']}")
        elif what == "ambiguities":
            for a in r["ambiguities"]:
                typer.echo(
                    f"  {a['joint']:20s} {a['parameter']:8s} {a['reason']:18s} {a['detail']}"
                )
        else:
            typer.echo(json.dumps({k: v for k, v in r.items() if k != "status"}, indent=2))

    _finish(_guard(lambda: api.query(project, what, item), as_json), as_json, human)


@app.command("set")
def set_(
    project: ProjectArg,
    path: Annotated[str, typer.Argument(help="e.g. params.kinematics.noise_floor_deg")],
    value: str,
    as_json: Json = False,
) -> None:
    """Edit a parameter; dependants are invalidated."""
    r = _guard(lambda: api.set_value(project, path, _value(value)), as_json)
    _finish(
        r,
        as_json,
        lambda r: typer.echo(
            f"set {path} = {value}; stale now: {', '.join(r['invalidated']) or 'nothing'}"
        ),
    )


@app.command()
def fk(project: ProjectArg, angles: Annotated[list[str] | None, typer.Option("--angles", help="coordinate=degrees, repeatable.")] = None,
       phase: Annotated[float, typer.Option(help="Phase of the cycle (0..1) for everything not given.")] = 0.0, as_json: Json = False) -> None:  # fmt: skip
    """Forward kinematics of the fitted model."""
    pairs = dict(a.split("=", 1) for item in (angles or []) for a in item.split(",") if a)
    r = _guard(lambda: api.fk(project, {k: float(v) for k, v in pairs.items()}, phase), as_json)
    _finish(r, as_json, lambda r: [typer.echo(f"  {k:14s} {v}") for k, v in r["positions"].items()])


@app.command()
def ik(project: ProjectArg, foot: Annotated[str, typer.Option(help="End effector id.")], target: Annotated[tuple[float, float, float], typer.Option(help="x y z in metres.")],
       phase: Annotated[float, typer.Option(help="Phase of the cycle (0..1) that fixes the trunk.")] = 0.0, as_json: Json = False) -> None:  # fmt: skip
    """Inverse kinematics of one leg."""
    r = _guard(lambda: api.ik(project, foot, list(target), phase), as_json)
    _finish(
        r,
        as_json,
        lambda r: typer.echo(
            f"  residual {r['residual_m'] * 1000:.2f} mm  angles {r['angles_deg']}"
        ),
    )


@app.command()
def compare(
    project: ProjectArg,
    alt: Annotated[list[str], typer.Option("--alt", help="joint=model, repeatable.")],
    as_json: Json = False,
) -> None:
    """Compare a joint with an alternative model (fixed, hinge, universal, ball). Writes nothing."""
    r = _guard(lambda: api.compare(project, dict(a.split("=", 1) for a in alt)), as_json)

    def human(r: dict[str, Any]) -> None:
        for c in r["comparisons"]:
            for side in ("current", "alternative"):
                s = c[side]
                typer.echo(
                    f"  {c['joint']:20s} {side:11s} {s['model']:10s} residual {s['residual_deg']:.2f} deg  score {s['score']:.1f}  downstream {s['downstream_rms_m'] * 1000:.1f} mm"
                )
        typer.echo(f"  to adopt: {r['adopt']}")

    _finish(r, as_json, human)


@app.command()
def export(project: ProjectArg, kind: Annotated[str, typer.Argument(help="mjcf | urdf | bvh | glb | signatures")],
           out: Annotated[Path | None, typer.Option(help="Copy the files to this folder.")] = None, as_json: Json = False) -> None:  # fmt: skip
    """Paths of the exported files."""
    r = _guard(lambda: api.export(project, kind, out), as_json)
    _finish(r, as_json, lambda r: [typer.echo(a) for a in r["artefacts"]])


@app.command()
def view(project: ProjectArg, out: Annotated[Path | None, typer.Option(help="Folder for the showcase (default: <project>/view).")] = None,
         film: Annotated[bool, typer.Option("--film", help="Also capture the guided tour to tour.mp4.")] = False,
         check: Annotated[bool, typer.Option("--check", help="Open the page headlessly, run the viewer checks, take screenshots.")] = False,
         as_json: Json = False) -> None:  # fmt: skip
    """Build the offline HTML showcase."""
    r = _guard(lambda: api.view(project, out, film, check, _progress(as_json)), as_json)
    _finish(r, as_json, lambda r: [typer.echo(a) for a in r["artefacts"]])


@app.command()
def verify(project: ProjectArg, as_json: Json = False) -> None:
    """Run all gates and write the report."""
    r = _guard(lambda: api.verify(project), as_json)

    def human(r: dict[str, Any]) -> None:
        for g in r["gates"]:
            mark = {"ok": "pass  ", "failed_validation": "MISSED", "missing_data": "no data"}.get(
                g["status"], g["status"]
            )
            typer.echo(
                f"  {mark} {g['id']:28s} {g['value'] if g['value'] is not None else '':>10} {g['threshold'] or '':12s} {'blocking' if g['blocking'] else ''}"
            )
        typer.echo(
            f"status: {r['status']}   blocking gates missed: {', '.join(r['blocking_failures']) or 'none'}   others missed: {', '.join(r['missed']) or 'none'}"
        )

    _finish(r, as_json, human)


@app.command()
def synth(template: Annotated[Path, typer.Argument(help="Recipe (synth.yaml) or its folder.")],
          views: Annotated[str | None, typer.Option("--views", help="Capture sets to build, comma separated (default: all).")] = None,
          out: Annotated[Path | None, typer.Option(help="Output folder (default: next to the recipe).")] = None,
          no_render: Annotated[bool, typer.Option("--no-render", help="Write the known answer only, no video.")] = False, as_json: Json = False) -> None:  # fmt: skip
    """Render a synthetic example with its known answer."""
    r = _guard(
        lambda: api.synth(
            template, out, views.split(",") if views else None, not no_render, _progress(as_json)
        ),
        as_json,
    )
    _finish(r, as_json, lambda r: typer.echo(f"ok: {r.get('out', out or template)}"))


@app.command()
def schemas(check: Annotated[bool, typer.Option("--check", help="Fail if the committed schemas are out of date.")] = False,
            folder: Path = Path("schemas"), as_json: Json = False) -> None:  # fmt: skip
    """Write the JSON Schemas of the project files, or check the committed copies."""
    from biomimicry.contracts import schema

    if check:
        stale = schema.stale(folder)
        _finish({"status": "failed_validation" if stale else "ok", "stale": stale, "warnings": [f"out of date: {s}" for s in stale]}, as_json,
                lambda r: typer.echo("schemas are current" if not stale else "schemas are out of date: run `jy-bio schemas`"))  # fmt: skip
    written = schema.write(folder)
    _finish(
        {"status": "ok", "artefacts": [str(folder / w) for w in written], "warnings": []},
        as_json,
        lambda r: typer.echo(f"{len(written)} schemas written to {folder}"),
    )


@app.command("privacy-check")
def privacy_check(root: Path = Path("."), as_json: Json = False) -> None:
    """Fail if a file holds private wording or a path into the private repository."""
    from biomimicry import privacy

    hits = privacy.scan(root)
    _finish({"status": "failed_validation" if hits else "ok", "hits": hits, "warnings": [f"{h['file']}:{h['line']}: {h['what']}" for h in hits]}, as_json,
            lambda r: typer.echo("privacy check passed" if not hits else f"privacy check FAILED: {len(hits)} hit(s)"))  # fmt: skip


data_app = typer.Typer(
    no_args_is_help=True, help="Restricted benchmark sets (kept outside the repository)."
)
app.add_typer(data_app, name="data")


@data_app.command("fetch")
def data_fetch(name: Annotated[str, typer.Argument(help="mvsydog | 3ddogs")],
               accept_terms: Annotated[bool, typer.Option("--accept-terms", help="State that the terms printed by this command are accepted.")] = False,
               record: Annotated[Path | None, typer.Option(help="File that receives the dated acceptance line.")] = None,
               max_gb: Annotated[float, typer.Option(help="Stop keeping files beyond this size.")] = 40.0, as_json: Json = False) -> None:  # fmt: skip
    """Print the terms of a restricted set; with --accept-terms, stream a sample of it to the data root."""
    from biomimicry.datasets import restricted

    if name not in restricted.SETS:
        raise typer.BadParameter(f"unknown set; one of {', '.join(restricted.SETS)}")
    say = (lambda _m: None) if as_json else (lambda m: typer.echo(m, err=True))
    r = _guard(lambda: restricted.fetch(name, accept_terms, record, max_gb * 1e9, say), as_json)
    _finish(r, as_json, lambda r: typer.echo(f"{r['set']}: {r.get('files', 0)} files kept in {r.get('folder', '-')}"))  # fmt: skip


bench_app = typer.Typer(
    help="Bake-off of motion backbones against reference motion.", no_args_is_help=True
)
app.add_typer(bench_app, name="bench")


@bench_app.command("run")
def bench_run(
    sets: str = typer.Option("synthetic,mvsydog,3ddogs", help="Comma-separated sets."),
    limit: int = typer.Option(
        0, help="Most clips per restricted set; 0 for all that are on this machine."
    ),
    examples: str = typer.Option("examples", help="Folder of examples (for the synthetic clips)."),
    out: str = typer.Option("", help="Write the aggregate scores to this JSON file."),
    refresh: bool = typer.Option(
        False, help="Score again from the cached detector and backbone outputs."
    ),
) -> None:
    """Run candidates A, B and C on every clip and print aggregate scores (nothing per clip leaves the data root)."""
    import json as _json

    from biomimicry.bench import run as bench

    result = bench.run(
        [s.strip() for s in sets.split(",") if s.strip()],
        Path(examples),
        limit or None,
        typer.echo,
        refresh,
    )
    text = _json.dumps(result, indent=1)
    typer.echo(text)
    if out:
        Path(out).write_text(text + "\n")


@data_app.command("leak-check")
def data_leak_check(root: Path = Path("."), update: Annotated[bool, typer.Option("--update", help="First add the hashes of the local restricted files to the committed list.")] = False,
                    as_json: Json = False) -> None:  # fmt: skip
    """Fail if a file of this repository is a file of a restricted set, or was made from one."""
    from biomimicry.datasets import restricted

    if update:
        restricted.update_public_hashes()
    hits = restricted.leak_check(root)
    _finish({"status": "failed_validation" if hits else "ok", "hits": hits, "warnings": [f"{h['file']}: {h['what']}" for h in hits]}, as_json,
            lambda r: typer.echo("leak check passed" if not hits else f"leak check FAILED: {len(hits)} file(s)"))  # fmt: skip


def main() -> None:
    app()


if __name__ == "__main__":
    sys.exit(main())
