"""Step 0: requirements capture. Checks the inputs and resolves the capture mode (docs/method.md, 5.1)."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from pydantic import ValidationError

from biomimicry.capture import detectors
from biomimicry.capture.cameras import nominal_angles
from biomimicry.contracts import Origin, Status, weakest
from biomimicry.contracts.models import Capture, CaptureView
from biomimicry.project import Ctx, MissingData, Project, io


def reads(project: Project) -> list[Path]:
    # project.yaml is not hashed as a file: the fields and parameters a step depends on are in
    # its input hash one by one, so editing one parameter makes only its dependants stale
    return [
        project.path("requirements.yaml"),
        project.path("sources.yaml"),
    ]


def _shows_people(base: Path, source) -> bool:
    sidecar = base / source.sidecar
    return sidecar.exists() and any(io.read_json(sidecar).get("person_boxes") or [])


def run(ctx: Ctx) -> None:
    project = ctx.project
    problems = []
    for name in ("requirements", "sources"):
        try:
            getattr(project, name)
        except (ValidationError, FileNotFoundError) as exc:
            problems.append(f"{name}.yaml: {str(exc).splitlines()[0]}")
    ctx.gate(
        "files_validate",
        "Project files validate",
        not problems,
        blocking=True,
        detail="; ".join(problems) or None,
    )
    if problems:
        return
    pf = project.file
    sources = project.active_sources()
    if pf.example_status == "missing_data" or not sources:
        ctx.gate("views_present", "At least one view is present", None, blocking=True, status=Status.missing_data,
                 value=len(sources), threshold=">= 1", detail="no media listed in sources.yaml")  # fmt: skip
        raise MissingData("no media: add clips to the media folder and list them in sources.yaml")
    ctx.gate(
        "views_present",
        "At least one view is present",
        True,
        blocking=True,
        value=len(sources),
        threshold=">= 1",
    )
    grouped = defaultdict(list)
    for source in sources:
        grouped[source.view].append(source)
    prepared = [s for s in sources if s.sidecar]
    if any(s.origin != Origin.filmed or not s.public_safe for s in prepared):
        raise ValueError(
            "walking passes require origin filmed and a file declared safe to publish (public_safe)"
        )
    unstated = [s.file for s in prepared if _shows_people(project.media_dir, s) and not s.consent]
    if unstated:  # declared safe to publish with a person located in it and no consent on record
        ctx.notes.append(
            "a person is located in these passes and no consent is recorded: the published files must be "
            "the masked versions (" + ", ".join(unstated) + ")"
        )
    if any(not (s.owner and s.licence) for s in prepared):
        raise MissingData(
            "declare footage owner and licence in requirements.yaml and regenerate the clips"
        )
    invalid = [
        view
        for view, group in grouped.items()
        if len(group) > 1 and not all(s.sidecar for s in group)
    ]
    incomplete = [s.file for s in sources if not (s.owner and s.licence and s.origin)]
    ctx.gate("media_declared", "Every media file has an owner, a licence and an origin", not incomplete, blocking=True,
             detail=("missing for " + ", ".join(incomplete)) if incomplete else None)  # fmt: skip
    ctx.gate(
        "views_unique",
        "Repeated views consist of declared walking passes",
        not invalid,
        blocking=True,
        detail=", ".join(invalid) or None,
    )
    base = project.media_dir
    detector = pf.detector if prepared else detectors.choose(pf.detector, base, sources[0])
    for s in prepared:
        detectors.masked_video(base, s)
    missing = [s.file for s in sources if not (base / s.file).exists()]
    needs_video = bool(prepared) or detector == "superanimal_quadruped"
    ctx.gate("media_present", "Media files are present", not missing, blocking=needs_video,
             status=None if not missing else (Status.missing_data if needs_video else Status.failed_validation),
             detail=("missing: " + ", ".join(missing)) if missing else None)  # fmt: skip
    if incomplete or invalid or (missing and needs_video):
        return
    calibration = project.sources.calibration
    has_calibration = bool(calibration) and (base / calibration).exists()
    mode = pf.capture_mode
    if mode == "auto":
        mode = (
            "C" if prepared else ("A" if len(sources) == 1 else ("B" if has_calibration else "C"))
        )
    if prepared and mode != "C":
        raise ValueError("walking passes require unsynchronised capture mode C")
    sources = [group[0] for group in grouped.values()]
    if mode == "B" and not has_calibration:
        raise MissingData("mode B needs a calibration file named in sources.yaml")
    if mode == "A" and len(sources) != 1:
        ctx.notes.append(f"mode A uses one view: taking {sources[0].view} and ignoring the others")
        sources = sources[:1]
    factors = ctx.params["fusion"]["provenance_factor"]
    views = []
    for s in sources:
        az = el = None
        try:
            az, el = nominal_angles(s.view, s.azimuth_deg, s.elevation_deg)
        except ValueError as exc:
            if mode != "B":
                ctx.gate(
                    "view_labels",
                    "View labels give a nominal camera",
                    False,
                    blocking=True,
                    detail=str(exc),
                )
                return
        origin = Origin(s.origin)
        views.append(CaptureView(view=s.view, file=s.file, origin=origin, provenance=origin.provenance, azimuth_deg=az,
                                 elevation_deg=el, factor=float(factors[origin.value]), fps=s.fps, t0_s=s.t0_s,
                                 passes=[item.file for item in grouped[s.view]] if s.sidecar else []))  # fmt: skip
    if not any(v.origin == Origin.filmed for v in views):
        ctx.notes.append("no filmed view: every result of this project is tagged synthetic")
    ctx.numbers.update({"mode": mode, "views": [v.view for v in views], "detector": detector})
    ctx.write_model("capture", Capture(meta=project.meta("capture"), mode=mode, detector=detector,
                                       calibration=calibration if mode == "B" else None,
                                       provenance=weakest(*[v.provenance for v in views]), views=views))  # fmt: skip
