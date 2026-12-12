"""Python API. The CLI and the agent skill call these same functions."""

from __future__ import annotations

import re
import shutil
from pathlib import Path
from typing import Any

from biomimicry.capture.cameras import VIEW_LABELS
from biomimicry.contracts import SCHEMA_VERSION
from biomimicry.project import Project, ProjectError, io
from biomimicry.project.params import set_path
from biomimicry.steps.registry import runner
from biomimicry.subjects import load_subject

VIDEO = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"}


def init(path: Path | str, subject: str = "quadruped", media: Path | str | None = None, capture_set: str | None = None,
         mode: str = "auto", force: bool = False) -> dict[str, Any]:  # fmt: skip
    """Create a project folder. ``media`` is an example folder or a folder of clips."""
    root = Path(path).resolve()
    subj = load_subject(subject)
    if (root / "project.yaml").exists() and not force:
        raise ProjectError(f"{root} already holds a project (use force to replace it)")
    if root.exists() and force:
        shutil.rmtree(root)
    root.mkdir(parents=True, exist_ok=True)
    media_dir = Path(media).resolve() if media else root / "media"
    example = (
        io.read_yaml(media_dir / "example.yaml") if (media_dir / "example.yaml").exists() else {}
    )
    warnings: list[str] = []
    sources: list[dict] = []
    calibration = None
    requirements = {
        "schema_version": SCHEMA_VERSION, "intended_function": None, "motion_intent": None, "target_scale": {},
        "known_dimensions": {}, "mass_kg": None, "assumptions": [], "unknowns": ["mass", "joint torque", "joint limits"],
    }  # fmt: skip
    if (media_dir / "sources.yaml").exists():
        listed = io.read_yaml(media_dir / "sources.yaml")["sources"]
        sets = [s["id"] for s in example.get("capture_sets", [])]
        chosen = capture_set or example.get("primary") or (sets[0] if sets else None)
        sources = [s for s in listed if chosen is None or s.get("capture_set") == chosen]
        capture_set = chosen
        for s in example.get("capture_sets", []):
            if s["id"] == chosen:
                calibration = s.get("calibration")
        if (media_dir / "requirements.yaml").exists():
            requirements = io.read_yaml(media_dir / "requirements.yaml")
    elif media_dir.exists():
        for clip in sorted(p for p in media_dir.rglob("*") if p.suffix.lower() in VIDEO):
            if {"raw", "clips", ".clip-cache"} & set(clip.relative_to(media_dir).parts[:-1]):
                continue
            stem = clip.stem.lower()
            label = next(
                (v for v in sorted(VIEW_LABELS, key=len, reverse=True) if v in stem),
                re.sub(r"\W+", "_", stem),
            )
            sources.append({"file": str(clip.relative_to(media_dir)), "view": label, "azimuth_deg": None,
                            "elevation_deg": None, "owner": None, "licence": None, "origin": None})  # fmt: skip
        if sources:
            warnings.append(
                "fill owner, licence and origin of every clip in sources.yaml before running"
            )
    status = "ready" if sources else "missing_data"
    if not sources:
        warnings.append(
            f"no media found in {media_dir}: the project is created with status missing_data"
        )
    try:
        media_rel = str(Path(shutil.os.path.relpath(media_dir, root)))
    except ValueError:
        media_rel = str(media_dir)
    io.write_yaml(root / "project.yaml", {
        "schema_version": SCHEMA_VERSION, "name": example.get("name", root.name) + (f"-{capture_set}" if capture_set and example else ""),
        "subject_class": subj.id, "template_id": subj.template_id, "capture_mode": mode, "capture_set": capture_set,
        "example_status": status, "media_dir": media_rel, "detector": example.get("detector", "auto"), "seed": 0, "params": example.get("params") or {},
    })  # fmt: skip
    io.write_yaml(root / "requirements.yaml", requirements)
    io.write_yaml(
        root / "sources.yaml",
        {"schema_version": SCHEMA_VERSION, "sources": sources, "calibration": calibration},
    )
    return {"status": status, "project": str(root), "views": [s["view"] for s in sources], "capture_set": capture_set,
            "warnings": warnings, "artefacts": [str(root / n) for n in ("project.yaml", "requirements.yaml", "sources.yaml")]}  # fmt: skip


def run(
    path: Path | str, until: str | None = None, force: bool = False, progress=lambda _m: None,
    past_gates: bool = False,
) -> dict[str, Any]:  # fmt: skip
    project = Project(path)
    r = runner(project)
    if until and until not in r.steps:
        raise ProjectError(f"unknown step {until!r}; steps are {', '.join(r.order)}")
    record = r.run(until=until, force=force, progress=progress, past_gates=past_gates)
    return {**status(path), "status": record.status, "run": record.id, "ran": record.steps}


def status(path: Path | str) -> dict[str, Any]:
    project = Project(path)
    r = runner(project)
    steps = r.status()
    gates, warnings = {}, []
    for sid in r.order:
        report = project.path(f"reports/{sid}.json")
        if report.exists() and steps[sid]["status"] != "not_run":
            data = io.read_json(report)
            gates[sid] = [
                {k: g[k] for k in ("id", "status", "value", "threshold", "blocking")}
                for g in data["gates"]
            ]
            warnings += [f"{sid}: {n}" for n in data["notes"]]
        elif report.exists() and io.read_json(report)["status"] in (
            "missing_data",
            "failed_validation",
            "not_run",
        ):
            warnings += [f"{sid}: {n}" for n in io.read_json(report)["notes"]]
    return {"project": project.file.name, "path": str(project.root), "steps": steps, "gates": gates, "warnings": warnings,
            "report": str(project.path("report.md")), "hash": project.hash()}  # fmt: skip


def set_value(path: Path | str, dotted: str, value: Any) -> dict[str, Any]:
    """Edit a parameter (``params.<step>.<name>``), a project field or a requirement. Dependants go stale."""
    project = Project(path)
    before = {k: v["status"] for k, v in runner(project).status().items()}
    head, _, rest = dotted.partition(".")
    if head == "requirements":
        data = io.read_yaml(project.path("requirements.yaml"))
        set_path(data, rest, value)
        from biomimicry.contracts.models import Requirements

        Requirements.model_validate(data)
        io.write_yaml(project.path("requirements.yaml"), data)
    else:
        data = io.read_yaml(project.path("project.yaml"))
        set_path(data, dotted, value)
        from biomimicry.contracts.models import ProjectFile

        ProjectFile.model_validate(data)
        io.write_yaml(project.path("project.yaml"), data)
    after = runner(project).status()
    stale = [
        k
        for k, v in after.items()
        if v["status"] == "not_run" and before[k] not in ("not_run", "not_available")
    ]
    return {"status": "ok", "set": {dotted: value}, "invalidated": stale}


# --- reading results ------------------------------------------------------------------------------
def query(path: Path | str, what: str, item: str | None = None) -> dict[str, Any]:
    """Read results: joints | joint <id> | trajectory <id> | gait | ambiguities | signatures."""
    project = Project(path)
    if what == "gait":
        g = project.load("gait").model_dump(mode="json")
        return {
            "status": "ok",
            "gait": {
                k: g[k]
                for k in ("period_s", "stride_length_m", "speed_m_s", "reference_foot", "feet")
            },
        }
    if what == "signatures":
        return {"status": "ok", "signatures": project.load("signatures").model_dump(mode="json")}
    graph = project.load("kinematic_graph")
    if what == "joints":
        rows = [{"id": j.id, "type": j.type, "parent": j.parent, "child": j.child, "confidence": j.confidence, "provenance": j.provenance,
                 "ambiguous": j.ambiguous, "observed_range_deg": [round(c.observed_range_deg[1] - c.observed_range_deg[0], 2) for c in j.coordinates]}
                for j in graph.joints]  # fmt: skip
        return {"status": "ok", "dof": graph.dof, "joints": rows}
    if what == "ambiguities":
        return {
            "status": "ok",
            "ambiguities": [a.model_dump(mode="json") for a in graph.ambiguities],
        }
    if what in ("joint", "trajectory"):
        if not item:
            raise ProjectError(f"`query {what}` needs an id")
        joint = next((j for j in graph.joints if j.id == item or item.startswith(j.id + ":")), None)
        if what == "joint":
            if joint is None:
                raise ProjectError(
                    f"no joint {item!r}; joints are {', '.join(j.id for j in graph.joints)}"
                )
            data = joint.model_dump(mode="json")
            for c in data["coordinates"]:
                c.pop("trajectory_deg")
            for cand in data["candidates"]:
                cand.pop("coordinates")
            return {
                "status": "ok",
                "joint": data,
                "ambiguities": [
                    a.model_dump(mode="json") for a in graph.ambiguities if a.joint == joint.id
                ],
            }
        if joint is not None:
            return {"status": "ok", "unit": "deg", "samples": len(joint.coordinates[0].trajectory_deg) if joint.coordinates else 0,
                    "trajectory": {c.id: c.trajectory_deg for c in joint.coordinates if item in (joint.id, c.id)}}  # fmt: skip
        arrays = project.load_arrays("kinematics.npz")
        names = [str(n) for n in arrays["names"]]
        if item not in names:
            raise ProjectError(f"no joint coordinate or keypoint {item!r}")
        return {
            "status": "ok",
            "unit": "m",
            "frame": "world, walking in place",
            "trajectory": {item: arrays["positions"][:, names.index(item)].round(5).tolist()},
        }
    raise ProjectError(
        f"unknown query {what!r}: use joints, joint, trajectory, gait, ambiguities or signatures"
    )


def _pose(project: Project, phase: float):
    import numpy as np

    from biomimicry.fit import rotations as rot
    from biomimicry.steps.s3_kinematics import load_model

    model, cyc = load_model(project)
    at = np.array([phase])
    pose = [rot.periodic_interp(cyc[k], at)[0] for k in ("root_position", "root_rotation", "q")]
    return model, pose


def fk(
    path: Path | str, angles: dict[str, float] | None = None, phase: float = 0.0
) -> dict[str, Any]:
    """Forward kinematics of the fitted model. ``angles`` (degrees) override the pose at ``phase``."""
    import numpy as np

    project = Project(path)
    model, (rp, rr, q) = _pose(project, phase)
    names = model.coordinate_names()
    for key, value in (angles or {}).items():
        key = key if ":" in key else f"{key}:0"
        if key not in names:
            raise ProjectError(f"no coordinate {key!r}; coordinates are {', '.join(names)}")
        q[names.index(key)] = np.radians(float(value))
    kps = list(model.points)
    P = model.keypoints(rp, rr, q, kps)
    return {"status": "ok", "phase": phase, "unit": "m", "angles_deg": {n: round(float(np.degrees(v)), 3) for n, v in zip(names, q, strict=True)},
            "positions": {k: P[i].round(5).tolist() for i, k in enumerate(kps)}}  # fmt: skip


def ik(path: Path | str, foot: str, target: list[float], phase: float = 0.0) -> dict[str, Any]:
    """Angles of one leg that bring ``foot`` to ``target`` (m, world), the trunk held at ``phase``."""
    import numpy as np
    from scipy.optimize import least_squares

    project = Project(path)
    model, (rp, rr, q) = _pose(project, phase)
    if foot not in model.points:
        raise ProjectError(f"no keypoint {foot!r}")
    dofs = model.chain_dofs(model.points[foot][0])
    goal = np.array(target, dtype=float)

    def res(x):
        qq = q.copy()
        qq[dofs] = x
        return np.concatenate([model.keypoints(rp, rr, qq, [foot])[0] - goal, 1e-3 * (x - q[dofs])])

    sol = least_squares(res, q[dofs], method="trf", max_nfev=200)
    qq = q.copy()
    qq[dofs] = sol.x
    reached = model.keypoints(rp, rr, qq, [foot])[0]
    names = model.coordinate_names()
    miss = float(np.linalg.norm(reached - goal))
    graph = project.load("kinematic_graph")
    seen = {c.id: c.observed_range_deg for j in graph.joints for c in j.coordinates}
    outside = [
        names[i]
        for i in dofs
        if not seen[names[i]][0] - 1e-6 <= np.degrees(qq[i]) <= seen[names[i]][1] + 1e-6
    ]
    warnings = (
        [f"outside the range observed in the source motion (not a limit): {', '.join(outside)}"]
        if outside
        else []
    )
    if miss > 1e-3:
        warnings.append(f"target not reached: {miss * 1000:.1f} mm away")
    return {"status": "ok" if miss <= 1e-3 else "failed_validation", "foot": foot, "phase": phase, "residual_m": round(miss, 6),
            "angles_deg": {names[i]: round(float(np.degrees(qq[i])), 3) for i in dofs}, "reached_m": reached.round(5).tolist(), "warnings": warnings}  # fmt: skip


def compare(path: Path | str, alternatives: dict[str, str]) -> dict[str, Any]:
    """What changes if a joint is given another model. Nothing is written.

    Reads the candidates already fitted in Step 3 and reports, per joint, the leftover rotation,
    the score, and how far the keypoints downstream of the joint move away from the Step 2 cycle.
    To adopt one: ``jy-bio set <project> params.kinematics.alternatives.<joint> <model>`` then run.
    """
    import numpy as np

    from biomimicry.fit import rotations as rot
    from biomimicry.fit.model import KinematicModel, MJoint
    from biomimicry.steps.s3_kinematics import load_model

    project = Project(path)
    graph = project.load("kinematic_graph")
    model, cyc = load_model(project)
    motion = project.load_arrays("motion.npz")
    names = project.load("motion").joints
    out = []
    for joint_id, wanted in alternatives.items():
        gj = next((j for j in graph.joints if j.id == joint_id), None)
        if gj is None:
            raise ProjectError(f"no joint {joint_id!r}")
        cand = next((c for c in gj.candidates if c.model == wanted), None)
        if cand is None:
            raise ProjectError(
                f"no model {wanted!r}; candidates are {', '.join(c.model for c in gj.candidates)}"
            )
        if cand.degenerate:
            raise ProjectError(
                f"{wanted} is degenerate for {joint_id}: one of its coordinates does not move in this motion, so a simpler model already covers it"
            )
        mj = [MJoint(m.id, m.parent, m.child, wanted, m.origin, rot.exp(np.array(cand.home)), np.array([c.axis_child for c in cand.coordinates]).reshape(-1, 3))
              if m.id == joint_id else m for m in model.joints]  # fmt: skip
        alt = KinematicModel(model.root, mj, model.points)
        q = np.concatenate([np.radians(np.array([c.trajectory_deg for c in cand.coordinates]).T.reshape(len(cyc["q"]), -1)) if m.id == joint_id
                            else cyc["q"][:, model.slices[m.id]] for m in model.joints], axis=1)  # fmt: skip
        below = [
            k
            for k, (owner, _) in model.points.items()
            if joint_id in [model.joints[i].id for i in _joints_above(model, owner)]
        ]
        target = motion["positions"][:, [names.index(k) for k in below]]

        def err(mdl, qq, below=below, target=target) -> float:
            got = mdl.keypoints(cyc["root_position"], cyc["root_rotation"], qq, below)
            return float(np.sqrt(np.mean(np.sum((got - target) ** 2, -1))))

        chosen = next(c for c in gj.candidates if c.model == gj.type)
        out.append({"joint": joint_id, "current": {"model": gj.type, "residual_deg": chosen.residual_deg, "score": chosen.score, "downstream_rms_m": round(err(model, cyc["q"]), 5)},
                    "alternative": {"model": wanted, "residual_deg": cand.residual_deg, "score": cand.score, "downstream_rms_m": round(err(alt, q), 5)},
                    "note": "lower score and lower residual are better; the alternative's angles are its direct fit, not refined by inverse kinematics"})  # fmt: skip
    return {"status": "ok", "comparisons": out,
            "adopt": "jy-bio set <project> params.kinematics.alternatives.<joint> <model>, then jy-bio run <project>"}  # fmt: skip


def _joints_above(model, link: str) -> list[int]:
    by_child = {j.child: i for i, j in enumerate(model.joints)}
    out = []
    while link in by_child:
        out.append(by_child[link])
        link = model.joints[by_child[link]].parent
    return out


EXPORTS = {"mjcf": ["robot.mjcf"], "urdf": ["robot.urdf", "loops.json"], "bvh": ["export/motion.bvh"],
           "glb": ["body.glb", "shell.glb", "export/motion.glb"], "obj": ["export/body.obj"], "csv": ["export/joint_angles.csv"], "signatures": ["signatures.json"]}  # fmt: skip


def export(path: Path | str, kind: str, out: Path | str | None = None) -> dict[str, Any]:
    """Paths of an export (mjcf, urdf, bvh, glb, signatures); copied to ``out`` when given."""
    project = Project(path)
    if kind not in EXPORTS:
        raise ProjectError(f"unknown export {kind!r}: use {', '.join(EXPORTS)}")
    found = [project.path(rel) for rel in EXPORTS[kind] if project.path(rel).exists()]
    if not found:
        return {
            "status": "missing_data",
            "artefacts": [],
            "warnings": [f"nothing to export: run the pipeline first ({', '.join(EXPORTS[kind])})"],
        }
    if out:
        dest = Path(out)
        dest.mkdir(parents=True, exist_ok=True)
        found = [Path(shutil.copy2(f, dest / f.name)) for f in found]
    return {"status": "ok", "artefacts": [str(f) for f in found], "warnings": []}


def verify(path: Path | str) -> dict[str, Any]:
    from biomimicry.verify import verify as run_verify

    return run_verify(path)


def synth(
    recipe: Path | str,
    out: Path | str | None = None,
    sets: list[str] | None = None,
    render: bool = True,
    progress=lambda _m: None,
) -> dict[str, Any]:
    """Build a synthetic example with its known answer from a recipe (``synth.yaml``)."""
    from biomimicry.synth.build import build_example

    recipe = Path(recipe)
    if recipe.is_dir():
        recipe = recipe / "synth.yaml"
    if not recipe.exists():
        raise ProjectError(f"no recipe at {recipe}")
    result = build_example(
        recipe, Path(out) if out else recipe.parent, render=render, only=sets, progress=progress
    )
    return {"status": "ok", **result}


def view(
    path: Path | str,
    out: Path | str | None = None,
    film: bool = False,
    check: bool = False,
    progress=lambda _m: None,
) -> dict[str, Any]:
    """Build the offline HTML showcase of a project; optionally check it headlessly and film the tour."""
    from biomimicry.viewer import build as viewer_build

    return viewer_build.build(
        Project(path), Path(out) if out else None, film=film, check=check, progress=progress
    )
