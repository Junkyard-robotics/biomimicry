"""The dependency graph of steps: hashing, invalidation, cached reruns and run records.

A step is fresh when the hash of its inputs (its parameters, the files it reads and the outputs
of the steps it needs) equals the hash recorded when it last ran, and its outputs are unchanged.
Only stale steps rerun. Editing a parameter therefore invalidates every dependant (V3).
"""

from __future__ import annotations

import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from biomimicry.contracts import SCHEMA_VERSION, Gate, Status
from biomimicry.contracts.models import RunRecord, StepReport
from biomimicry.project import io
from biomimicry.project.store import Project, ProjectError, tool_versions


class MissingData(ProjectError):
    """Input data the step needs is not there (media, calibration, detector)."""


@dataclass
class Ctx:
    """What a step receives: the project, its parameters and a report to fill."""

    project: Project
    params: dict[str, Any]
    step: str
    title: str
    seed: int
    gates: list[Gate] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    numbers: dict[str, Any] = field(default_factory=dict)
    research_only: list[str] = field(default_factory=list)
    written: list[str] = field(default_factory=list)
    progress: Callable[[str], None] = lambda _msg: None

    def gate(
        self,
        gate_id: str,
        title: str,
        ok: bool | None,
        *,
        value: Any = None,
        threshold: Any = None,
        unit: str | None = None,
        blocking: bool = False,
        detail: str | None = None,
        status: Status | None = None,
    ) -> Gate:
        """Record a gate. ``ok=None`` with a ``status`` reports a gate that could not be judged."""
        if status is None:
            status = Status.ok if ok else Status.failed_validation
        if isinstance(value, float):
            value = round(value, 5)
        g = Gate(
            id=gate_id, title=title, status=status, blocking=blocking, value=value,
            threshold=threshold, unit=unit, detail=detail,
        )  # fmt: skip
        self.gates.append(g)
        return g

    def wrote(self, path: Path | str) -> None:
        rel = str(Path(path).resolve().relative_to(self.project.root))
        if rel not in self.written:
            self.written.append(rel)

    def write_model(self, kind: str, model: Any) -> None:
        self.wrote(self.project.write_model(kind, model))

    def write_arrays(self, rel: str, kind: str, arrays: dict) -> None:
        self.wrote(self.project.write_arrays(rel, kind, arrays))

    def write_text(self, rel: str, text: str) -> None:
        path = self.project.path(rel)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        self.wrote(path)

    def write_bytes(self, rel: str, data: bytes) -> None:
        path = self.project.path(rel)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        self.wrote(path)


@dataclass
class StepDef:
    id: str
    title: str
    needs: list[str]
    param_keys: list[str]
    run: Callable[[Ctx], None] | None
    version: str = "1"
    reads: Callable[[Project], list[Path]] = lambda _p: []
    available: bool = True
    note: str = ""


def _status_of(gates: list[Gate]) -> Status:
    blocking = [g for g in gates if g.blocking and g.status != Status.ok]
    if any(g.status == Status.missing_data for g in blocking):
        return Status.missing_data
    return Status.failed_validation if blocking else Status.ok


class Runner:
    def __init__(self, project: Project, steps: list[StepDef]):
        self.project = project
        self.steps = {s.id: s for s in steps}
        self.order = [s.id for s in steps]

    # -- hashing -----------------------------------------------------------------------
    def input_hash(self, step_id: str, state: dict) -> tuple[str, dict[str, str]]:
        step, project = self.steps[step_id], self.project
        pf = project.file
        params = project.params()
        inputs: dict[str, str] = {}
        for path in step.reads(project):
            if path.exists():
                try:
                    rel = str(path.resolve().relative_to(project.root))
                except ValueError:
                    rel = f"media:{path.name}"
                inputs[rel] = io.sha256_file(path)
        for need in step.needs:
            for rel, digest in sorted(state["steps"].get(need, {}).get("outputs", {}).items()):
                inputs[rel] = digest
        basis = {
            "step": step_id,
            "version": step.version,
            "schema": SCHEMA_VERSION,
            "params": {k: params.get(k) for k in step.param_keys},
            "seed": pf.seed,
            "project": [
                pf.subject_class,
                pf.template_id,
                pf.capture_mode,
                pf.capture_set,
                pf.detector,
                pf.example_status,
            ],
            "upstream": {n: state["steps"].get(n, {}).get("input_hash") for n in step.needs},
            "inputs": inputs,
        }
        return io.hash_obj(basis), inputs

    def fresh(self, step_id: str, state: dict) -> bool:
        recorded = state["steps"].get(step_id)
        if not recorded or recorded.get("input_hash") != self.input_hash(step_id, state)[0]:
            return False
        return all(
            (self.project.root / rel).exists() and io.sha256_file(self.project.root / rel) == digest
            for rel, digest in recorded.get("outputs", {}).items()
        )

    def status(self) -> dict[str, dict[str, Any]]:
        """Status of every step; a step whose inputs changed since it ran shows ``not_run``."""
        state = self.project.state()
        out, upstream_stale = {}, set()
        for sid in self.order:
            step = self.steps[sid]
            if not step.available:
                out[sid] = {
                    "title": step.title,
                    "status": Status.not_available.value,
                    "stale": False,
                }
                continue
            recorded = state["steps"].get(sid)
            stale = (
                recorded is None
                or any(n in upstream_stale for n in step.needs)
                or not self.fresh(sid, state)
            )
            if stale:
                upstream_stale.add(sid)
            out[sid] = {
                "title": step.title,
                "status": Status.not_run.value if stale else recorded["status"],
                "stale": bool(stale and recorded is not None),
            }
        return out

    # -- running -----------------------------------------------------------------------
    def run(
        self,
        until: str | None = None,
        force: bool = False,
        progress: Callable[[str], None] = lambda _m: None,
        command: str = "run",
        past_gates: bool = False,
    ) -> RunRecord:
        """Run the steps in order.

        ``past_gates`` lets a step run when a step it needs finished its work but missed a blocking
        gate. Nothing is hidden: the missed gate stays in its report, the later step notes that it
        ran on results that missed a gate, and the overall status stays ``failed_validation``.
        """
        project = self.project
        state = project.state()
        params = project.params()
        record: dict[str, dict[str, Any]] = {}
        stop = self.order.index(until) if until else len(self.order) - 1
        for sid in self.order[: stop + 1]:
            step = self.steps[sid]
            if not step.available:
                record[sid] = {
                    "status": Status.not_available.value,
                    "cached": False,
                    "seconds": 0.0,
                }
                continue
            unmet = [n for n in step.needs if state["steps"].get(n, {}).get("status") != "ok"]
            passable = [n for n in unmet if past_gates and state["steps"].get(n, {}).get("completed")
                        and state["steps"][n]["status"] == Status.failed_validation.value]  # fmt: skip
            blocked = [n for n in unmet if n not in passable]
            input_hash, inputs = self.input_hash(sid, state)
            if not force and not blocked and self.fresh(sid, state):
                record[sid] = {
                    "status": state["steps"][sid]["status"],
                    "cached": True,
                    "seconds": 0.0,
                }
                progress(f"{sid}: cached")
                continue
            for rel in state["steps"].get(sid, {}).get("outputs", {}):
                (project.root / rel).unlink(missing_ok=True)
            ctx = Ctx(project, params, sid, step.title, project.file.seed, progress=progress)
            started = time.perf_counter()
            completed = False
            if passable:
                ctx.notes.append(
                    "ran on results that missed a blocking gate in: " + ", ".join(passable)
                )
            if blocked:
                status = Status.not_run
                ctx.notes.append(f"not run: waiting on {', '.join(blocked)}")
            else:
                progress(f"{sid}: {step.title}")
                project.begin(sid, input_hash, inputs)
                try:
                    step.run(ctx)
                    status = _status_of(ctx.gates)
                    completed = True
                    if passable and status == Status.ok:  # built on a missed gate: never plain ok
                        status = Status.failed_validation
                except MissingData as exc:
                    status = Status.missing_data
                    ctx.notes.append(f"missing data: {exc}")
                except ProjectError as exc:
                    status = Status.failed_validation
                    ctx.notes.append(f"failed: {exc}")
                except Exception as exc:  # a crash is reported, never hidden (V13)
                    status = Status.failed_validation
                    ctx.notes.append(f"error: {type(exc).__name__}: {exc}")
                    frame = traceback.extract_tb(exc.__traceback__)[-1]
                    ctx.notes.append(
                        f"at {Path(frame.filename).name}:{frame.lineno} in {frame.name}"
                    )
            seconds = time.perf_counter() - started
            report = StepReport(
                step=sid, title=step.title, status=status, gates=ctx.gates, notes=ctx.notes,
                numbers=ctx.numbers, research_only=sorted(set(ctx.research_only)),
            )  # fmt: skip
            io.write_json(project.path(f"reports/{sid}.json"), report.model_dump(mode="json"))
            ctx.wrote(project.path(f"reports/{sid}.json"))
            state["steps"][sid] = {
                "input_hash": input_hash,
                "status": status.value,
                "completed": completed,
                "outputs": {rel: io.sha256_file(project.root / rel) for rel in sorted(ctx.written)},
            }
            project.save_state(state)
            record[sid] = {"status": status.value, "cached": False, "seconds": round(seconds, 3)}
        from biomimicry.project.report import compose

        report = compose(project, self)
        runs = sorted(project.path("runs").glob("run-*.json"))
        run = RunRecord(
            schema_version=SCHEMA_VERSION,
            id=f"run-{len(runs) + 1:04d}",
            command=command,
            params=params,
            seed=project.file.seed,
            versions=tool_versions(),
            steps=record,
            status=report.status,
        )
        io.write_json(project.path(f"runs/{run.id}.json"), run.model_dump(mode="json"))
        return run
