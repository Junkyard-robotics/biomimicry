"""``report.json`` and ``report.md``: every gate with its status, value and threshold (V13)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from biomimicry.contracts import SCHEMA_VERSION, Status
from biomimicry.contracts.models import Report, StepReport
from biomimicry.project import io
from biomimicry.project.store import Project

if TYPE_CHECKING:
    from biomimicry.project.runner import Runner

WORDING = (
    "All numbers are estimated, fitted or computed from video. Nothing here is a physical "
    "measurement unless its provenance says so."
)
RESEARCH_ONLY = {
    "superanimal_quadruped": {
        "component": "DeepLabCut SuperAnimal-Quadruped weights",
        "role": "2D keypoints",
        "constraint": "weights for research use only; code LGPL-3.0",
    },
}
_MARK = {"ok": "pass", "failed_validation": "MISSED", "missing_data": "no data", "not_run": "not run", "not_available": "n/a"}  # fmt: skip


def step_reports(project: Project, runner: Runner) -> list[StepReport]:
    out = []
    current = runner.status()
    for sid in runner.order:
        step = runner.steps[sid]
        path = project.path(f"reports/{sid}.json")
        if not step.available:
            out.append(
                StepReport(
                    step=sid, title=step.title, status=Status.not_available, notes=[step.note]
                )
            )
        elif (path.exists() and current[sid]["status"] != "not_run") or (
            path.exists() and io.read_json(path)["status"] == "not_run"
        ):
            out.append(StepReport.model_validate(io.read_json(path)))
        else:
            out.append(StepReport(step=sid, title=step.title, status=Status.not_run))
    verify = project.path("reports/verify.json")
    if verify.exists():
        out.append(StepReport.model_validate(io.read_json(verify)))
    return out


def compose(project: Project, runner: Runner) -> Report:
    steps = step_reports(project, runner)
    blocking, missed, used = [], [], {}
    for s in steps:
        for g in s.gates:
            if g.status != Status.ok:
                (blocking if g.blocking else missed).append(f"{s.step}/{g.id}")
        for key in s.research_only:
            used[key] = RESEARCH_ONLY.get(
                key, {"component": key, "role": "", "constraint": "research only"}
            )
    core = [s for s in steps if s.status not in (Status.not_available,)]
    if any(s.status == Status.missing_data for s in core):
        status = Status.missing_data
    elif blocking or any(s.status == Status.failed_validation for s in core):
        status = Status.failed_validation
    elif any(s.status == Status.not_run for s in core):
        status = Status.not_run
    else:
        status = Status.ok
    mode = None
    if project.path("cameras.json").exists():
        mode = io.read_json(project.path("cameras.json")).get("mode")
    report = Report(
        schema_version=SCHEMA_VERSION,
        project=project.file.name,
        mode=mode,
        status=status,
        steps=steps,
        blocking_failures=blocking,
        missed=missed,
        research_only_components=[used[k] for k in sorted(used)],
        wording=WORDING,
    )
    io.write_json(project.path("report.json"), report.model_dump(mode="json"))
    project.path("report.md").write_text(markdown(report, project))
    return report


def _fmt(v) -> str:
    if v is None:
        return "–"
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v)


def markdown(report: Report, project: Project) -> str:
    lines = [
        f"# Report: {report.project}",
        "",
        f"Status: **{report.status}** · capture mode: {report.mode or 'not set'} · "
        f"subject: {project.file.subject_class}",
        "",
        report.wording,
        "",
    ]
    if report.blocking_failures:
        lines += ["**Blocking gates missed:** " + ", ".join(report.blocking_failures), ""]
    if report.missed:
        lines += [
            "**Other gates missed (reported, not blocking):** " + ", ".join(report.missed),
            "",
        ]
    if report.research_only_components:
        lines += ["## Research-only components used", ""]
        lines += [
            f"- {c['component']} ({c['role']}): {c['constraint']}"
            for c in report.research_only_components
        ]
        lines.append("")
    else:
        lines += ["Research-only components used: none.", ""]
    for s in report.steps:
        lines += [f"## {s.step} · {s.title}", "", f"Status: **{s.status}**", ""]
        if s.gates:
            lines += [
                "| Gate | Result | Value | Threshold | Blocking | Detail |",
                "|---|---|---|---|---|---|",
            ]
            for g in s.gates:
                unit = f" {g.unit}" if g.unit and g.value is not None else ""
                lines.append(
                    f"| {g.title} | {_MARK[g.status]} | {_fmt(g.value)}{unit} | {_fmt(g.threshold)} | "
                    f"{'yes' if g.blocking else 'no'} | {g.detail or ''} |"
                )
            lines.append("")
        lines += [f"- {n}" for n in s.notes]
        if s.notes:
            lines.append("")
    explain = project.path("reports/explain.md")
    if explain.exists():
        lines += [explain.read_text().rstrip(), ""]
    return "\n".join(lines).rstrip() + "\n"
