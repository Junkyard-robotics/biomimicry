"""Prepare steady fixed-camera passes and person-masked copies for capture."""

from __future__ import annotations

import fcntl
import re
import shutil
import subprocess
import tempfile
from collections import Counter
from contextlib import ExitStack
from dataclasses import asdict, replace
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

from biomimicry.capture.clip_detection import MODEL, Video, detections, frames, probe
from biomimicry.capture.clip_scoring import (
    Pass,
    Thresholds,
    find_passes,
    image_features,
    people_tracks,
    rejection,
    score,
    subject_track,
)
from biomimicry.contracts.models import Requirements, Sources
from biomimicry.project import Project, ProjectError, io
from biomimicry.subjects import load_subject

SIDES = ("side_left", "side_right")
ARTIFACTS = ("clips", "public", "sidecars", "contact_sheets")
LIMITS = {
    "max_height_change": "box-height change",
    "max_length_change": "apparent length change",
    "max_occlusion": "lower-body occlusion",
}


def one_step(candidates: list[Pass], cfg: Thresholds) -> Thresholds:
    if cfg.relaxation <= 0 or any(not rejection(p, cfg) for p in candidates):
        return cfg
    for n in range(1, len(LIMITS) + 1):
        settings = [
            replace(cfg, **{k: getattr(cfg, k) + cfg.relaxation for k in keys})
            for keys in combinations(LIMITS, n)
        ]
        best = max(settings, key=lambda trial: sum(not rejection(p, trial) for p in candidates))
        if any(not rejection(p, best) for p in candidates):
            return best
    return cfg


def changed_limits(cfg: Thresholds, strict: Thresholds) -> str:
    return ", ".join(
        f"{label} {getattr(strict, key):.0%} → {getattr(cfg, key):.0%}"
        for key, label in LIMITS.items()
        if getattr(cfg, key) != getattr(strict, key)
    )


def source_copy(source: Path, dest: Path) -> None:
    if dest.exists():
        if source.resolve() != dest.resolve() and io.sha256_file(source) != io.sha256_file(dest):
            raise ProjectError(f"raw copy {dest.name} already exists with different contents")
        return
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as staging:
        temp = Path(staging.name)
    try:
        shutil.copyfile(source, temp)
        temp.replace(dest)
    finally:
        temp.unlink(missing_ok=True)


def analyze(video: Video, cfg: Thresholds, cache: Path, shoulder, progress, review: dict):
    rows, count, background = detections(
        video, cfg.detector_class, cfg.detect_every, cfg.detector_floor, cache, progress
    )
    fps = float(video.fps)
    track = subject_track(rows, count, fps, cfg)
    people = people_tracks(rows, count, fps, cfg)
    candidates, smooth, velocity = find_passes(track, video.size, fps, cfg)
    pending = [p for p in candidates if not p.reasons]
    if pending:
        first, last = pending[0].trim_start, pending[-1].trim_end
        i = 0
        features = []
        for frame_id, frame in enumerate(frames(video, (first, last)), first):
            p = pending[i]
            if frame_id >= p.trim_start:
                features.append(
                    image_features(
                        frame, background, track[frame_id, :4], p.side, people[frame_id], cfg
                    )
                )
            if frame_id + 1 == p.trim_end:
                score(p, features, track, smooth, people, fps, cfg, shoulder)
                features = []
                i += 1
        if i != len(pending):
            raise ProjectError(f"{video.path.name}: incomplete frame analysis")
    for start, end, reason in review.get("reject", []):
        for p in candidates:
            if min(p.trim_end, end) > max(p.trim_start, start):
                p.reasons.append(reason)

    previews = []
    w, h = video.size
    margin = np.array([w, h]) * cfg.margin
    for item in review.get("previews", []):
        a, b = item["frames"]
        if not 0 <= a < b <= count:
            raise ProjectError(f"{video.path.name}: invalid reviewed frames {a}–{b}")
        boxes = track[a:b, :4]
        if (
            not np.all(boxes[:, :2] >= margin)
            or not np.all(boxes[:, 2:] <= [w, h] - margin)
            or not all(people[a:b])
        ):
            raise ProjectError(
                f"{video.path.name}: reviewed frames {a}–{b} are clipped or lack a handler box"
            )
        speeds = velocity[a:b]
        mid = float(np.median(speeds))
        if not np.isfinite(mid) or not np.all(speeds * mid > 0):
            raise ProjectError(f"{video.path.name}: reviewed frames {a}–{b} change direction")
        side = "side_right" if mid > 0 else "side_left"
        p = Pass(a, b, side, a, b)
        p.scores.update(
            median_speed_px_s=abs(mid),
            speed_steadiness=float(1 - np.mean(np.abs(speeds / mid - 1))),
        )
        features = [
            image_features(frame, background, track[i, :4], side, people[i], cfg)
            for i, frame in enumerate(frames(video, (a, b)), a)
        ]
        if len(features) != b - a:
            raise ProjectError(f"{video.path.name}: incomplete reviewed frames {a}–{b}")
        score(p, features, track, smooth, people, fps, cfg, shoulder)
        previews.append((p, item["note"]))
    return candidates, track, people, previews


def mask_people(frame: np.ndarray, people: list, padding: float) -> np.ndarray:
    """Use opaque masks with a guard band. With no localization, suppress the frame."""
    masked = frame.copy()
    if not people:
        masked[:] = 0
    h, w = frame.shape[:2]
    for person in people:
        pad = (person[2:] - person[:2]) * padding + 3
        x0, y0 = np.maximum(np.floor(person[:2] - pad).astype(int), 0)
        x1, y1 = np.minimum(np.ceil(person[2:] + pad).astype(int), (w, h))
        masked[y0:y1, x0:x1] = 0
    return masked


def encoder(stack: ExitStack, video: Video, out: Path):
    w, h = video.size
    # Odd dimensions need 4:4:4 chroma to retain the full image dimensions.
    pixel_format = "yuv420p" if w % 2 == 0 and h % 2 == 0 else "yuv444p"
    command = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pixel_format",
        "bgr24",
        "-video_size",
        f"{w}x{h}",
        "-framerate",
        str(video.fps),
        "-i",
        "pipe:0",
        "-an",
        "-map_metadata",
        "-1",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "14",
        "-pix_fmt",
        pixel_format,
        "-threads",
        "1",
        "-movflags",
        "+faststart",
        str(out),
    ]
    return stack.enter_context(subprocess.Popen(command, stdin=subprocess.PIPE))


def sheet_cell(frame: np.ndarray, box: np.ndarray, frame_number: int) -> np.ndarray:
    display = frame.copy()
    x0, y0, x1, y1 = np.rint(box).astype(int)
    cv2.rectangle(display, (x0, y0), (x1, y1), (40, 240, 120), 3)
    size = (round(frame.shape[1] * 220 / frame.shape[0]), 220)
    display = cv2.resize(display, size, interpolation=cv2.INTER_AREA)
    cv2.putText(
        display,
        str(frame_number),
        (7, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return display


def export(
    video: Video,
    p: Pass,
    path: Path,
    track,
    people,
    cfg: Thresholds,
    review_note: str | None = None,
) -> None:
    a, b = p.trim_start, p.trim_end
    targets = np.rint(np.linspace(a, b - 1, 8)).astype(int)
    cells = []
    with ExitStack() as stack:
        private = encoder(stack, video, path / "clips" / p.filename)
        public = encoder(stack, video, path / "public" / p.filename)
        count = 0
        assert private.stdin is not None and public.stdin is not None
        for i, frame in enumerate(frames(video, (a, b)), a):
            masked = mask_people(frame, people[i], cfg.privacy_padding)
            private.stdin.write(frame.tobytes())
            public.stdin.write(masked.tobytes())
            cells.extend(sheet_cell(masked, track[i, :4], i) for target in targets if i == target)
            count += 1
        for process in (private, public):
            assert process.stdin is not None
            process.stdin.close()
            if process.wait():
                raise ProjectError(f"ffmpeg failed to encode {p.filename}")
        if count != b - a:
            raise ProjectError(f"{p.filename}: expected {b - a} frames, decoded {count}")
    sheet = np.vstack([np.hstack(cells[:4]), np.hstack(cells[4:])])
    stem = Path(p.filename).stem
    if not cv2.imwrite(str(path / "contact_sheets" / f"{stem}.jpg"), sheet):
        raise ProjectError(f"could not write contact sheet for {p.filename}")
    p.scores["privacy_suppressed_frames"] = sum(not boxes for boxes in people[a:b])
    io.write_json(
        path / "sidecars" / f"{stem}.json",
        {
            "schema_version": "1.0",
            "source_file": f"raw/{video.path.name}",
            "start_frame": a,
            "end_frame": b,
            "frame_convention": "zero-based, end exclusive",
            "side": p.side,
            "origin": "filmed",
            "fps": float(video.fps),
            "size": video.size,
            "rotation_metadata_deg": video.rotation,
            "rotation_override_deg": video.rotation_override,
            "detector": MODEL,
            "box_convention": "x0, y0, x1, y1 in upright video pixels",
            "dog_boxes": track[a:b, :4],
            "person_boxes": people[a:b],
            "flagged_frames": {
                "head_turn": [a + i for i, x in enumerate(p.heads) if x],
                "partial_occlusion": [a + i for i, x in enumerate(p.occluded) if x],
            },
            "rank": p.rank,
            "scores": p.scores,
            **({"capture_eligible": False, "review_note": review_note} if review_note else {}),
            "scale_method": "measured shoulder height / estimated withers height in pixels"
            if p.scores["metres_per_pixel"] is not None
            else None,
        },
    )


def report(path, results, counts, changes, missing):
    lines = ["# Walking clip report", "", *[f"- {s}: {counts[s]} kept" for s in SIDES], ""]
    if min(counts[s] for s in SIDES) < 3:
        lines.extend(
            [
                "The footage yielded fewer than three qualifying passes on at least one side. "
                "The table records the reason for each rejected candidate.",
                "",
            ]
        )
    if missing:
        lines.extend(["Missing from requirements.yaml: " + ", ".join(missing) + ".", ""])
    if changes:
        lines.extend(
            [f"The first evaluation kept zero passes. One relaxation step changed {changes}.", ""]
        )
    lines.extend(
        [
            "Box height and apparent torso length use the 10th to 90th percentile after smoothing. "
            "Apparent torso length, gait cycles and head turns use foreground features until keypoints are available.",
            "",
            "| Sequence | Frames | Trimmed | Side | Result | Rank | Seconds | Cycles | Periodicity | Height change | Length change | Speed steadiness | Occlusion | Head turn | Confidence |",
            "|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for name, (_, candidates, _, _, _) in results.items():
        if not candidates:
            lines.append(
                f"| {name} | — | — | — | No in-frame directional pass | — | — | — | — | — | — | — | — | — | — |"
            )
        for p in candidates:
            s = p.scores
            fields = [
                name,
                f"{p.start}–{p.end}",
                f"{p.trim_start}–{p.trim_end}" if s else "—",
                p.side,
                "Kept" if p.rank else "; ".join(p.reasons),
                str(p.rank or "—"),
                *[
                    f"{s[k]:.2f}" if k in s else "—"
                    for k in ("duration_s", "estimated_cycles", "periodicity")
                ],
                *[
                    f"{s[k]:.1%}" if k in s else "—"
                    for k in (
                        "height_change",
                        "length_change",
                        "speed_steadiness",
                        "occlusion",
                        "head_turn_fraction",
                        "detection_confidence",
                    )
                ],
            ]
            lines.append("| " + " | ".join(fields) + " |")
    lines.extend(["", "## Source videos", ""])
    for name, (v, _, _, _, _) in results.items():
        w, h = v.size
        correction = (
            f", applied {v.rotation_override}° counterclockwise"
            if v.rotation_override is not None
            else ""
        )
        lines.append(
            f"- {name} · {float(v.fps):g} fps · {v.width}×{v.height} stored · "
            f"{w}×{h} upright · {v.duration:.2f} s · rotation metadata {v.rotation}°{correction}"
        )
    kept = [p for _, candidates, _, _, _ in results.values() for p in candidates if p.rank]
    if kept:
        lines.extend(["", "## Contact sheets", ""])
        for p in kept:
            stem = Path(p.filename).stem
            lines.extend([f"### {stem}", "", f"![{stem}](contact_sheets/{stem}.jpg)", ""])
    previews = [(p, note) for _, _, _, _, review in results.values() for p, note in review]
    if previews:
        lines.extend(
            [
                "",
                "## Visually reviewed excerpts",
                "",
                "These shorter excerpts show clearer forward head position and paw motion. "
                "They have fewer than two verified full gait cycles and are excluded from mode C.",
                "",
                "| Excerpt | Source frames | Side | Duration | Review |",
                "|---|---|---|---:|---|",
            ]
        )
        for p, note in previews:
            stem = Path(p.filename).stem
            lines.append(
                f"| [{stem}](public/review/{p.filename}) | {p.start}–{p.end} | {p.side} | "
                f"{p.scores['duration_s']:.2f} s | {note} |"
            )
        for p, _ in previews:
            stem = Path(p.filename).stem
            lines.extend(["", f"![{stem}](contact_sheets/review/{stem}.jpg)"])
    path.write_text("\n".join(lines) + "\n")


def ranking(p: Pass) -> float:
    s = p.scores
    return (
        s["estimated_cycles"]
        * s["periodicity"]
        * s["speed_steadiness"]
        * s["detection_confidence"]
        * (1 - s["occlusion"])
        * (1 - s["height_change"])
        * (1 - s["length_change"])
    )


def record_relaxation(root: Path, changes: str) -> None:
    repo = next((p for p in (root, *root.parents) if (p / ".git").exists()), root)
    path = repo / "docs" / "decisions" / "auto.md"
    body = path.read_text() if path.exists() else "# Automatic decisions\n"
    marker = f"Clip thresholds for `{root.relative_to(repo)}`"
    note = (
        f"**{marker}.** {changes}. | "
        "The strict evaluation kept zero passes. The command relaxes the smallest set of limits that admits a pass. | "
        "Set the subject clip relaxation to zero. |"
    )
    previous = next((line for line in body.splitlines() if marker in line), None)
    if previous:
        number = int(previous.split("|")[1])
        body = body.replace(previous, f"| {number} | {note}")
    else:
        number = max([int(n) for n in re.findall(r"^\| (\d+) \|", body, re.M)], default=0) + 1
        body = body.rstrip() + f"\n| {number} | {note}\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.read_text() != body:
        path.write_text(body)


def install_previews(staging: Path, media: Path) -> None:
    review = staging / "review"
    stems = {path.stem for path in (review / "sidecars").glob("*.json")}
    previous = {
        path.stem
        for path in (media / "sidecars" / "review").glob("*.json")
        if io.read_json(path).get("capture_eligible") is False
    }
    for kind, suffix in zip(ARTIFACTS, (".mp4", ".mp4", ".json", ".jpg"), strict=True):
        dest = media / kind / "review"
        if stems:
            dest.mkdir(exist_ok=True)
            for path in (review / kind).iterdir():
                path.replace(dest / path.name)
        for stem in previous - stems:
            (dest / (stem + suffix)).unlink(missing_ok=True)


def prepare(
    root: Path, raw: list[Path], staging: Path, media: Path, base: Path, info: dict, progress
):
    subject = load_subject(info["subject_class"])
    cfg = Thresholds(**subject.clips)
    req = Requirements.model_validate(io.read_yaml(root / "requirements.yaml"))
    height = req.known_dimensions.get("shoulder_height_m") or req.known_dimensions.get(
        "shoulder_height"
    )
    scale = None
    if (
        height is not None
        and height.provenance == "measured"
        and isinstance(height.value, (float, int))
        and height.value > 0
    ):
        scale = (height.value, float(subject.clips_shoulder_height_fraction))
    rights = req.media_rights
    missing = [
        name
        for name, value in [
            ("media_rights.owner", rights.owner),
            ("media_rights.licence", rights.licence),
            ("measured shoulder height", scale),
        ]
        if not value
    ]
    config = info.get("clip_inputs") or {}
    reviews = info.get("clip_reviews") or {}
    sources_path = root / "sources.yaml"
    old = (
        io.read_yaml(sources_path)
        if sources_path.exists()
        else {"schema_version": "1.0", "sources": []}
    )
    results = {}
    for source in raw:
        setting = config.get(source.name, {})
        sequence = setting.get("sequence") or re.sub(r"[^a-zA-Z0-9_-]+", "_", source.stem).strip(
            "_"
        )
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", sequence) or sequence in results:
            raise ProjectError(f"duplicate or invalid sequence name {sequence!r} for {source.name}")
        dest = media / "raw" / (sequence + source.suffix.lower())
        source_copy(source, dest)
        rotate = setting.get("rotation_ccw")
        if rotate is not None and rotate % 90:
            raise ProjectError(f"{sequence}: rotation must be a multiple of 90 degrees")
        video = probe(dest, rotate)
        progress(f"Analyzing {sequence} at {float(video.fps):g} fps")
        results[sequence] = (
            video,
            *analyze(
                video,
                cfg,
                media / ".clip-cache",
                scale,
                progress,
                reviews.get(sequence, {}),
            ),
        )

    candidates = [p for _, passes, _, _, _ in results.values() for p in passes]
    strict = cfg
    cfg = one_step(candidates, strict)
    changes = changed_limits(cfg, strict)
    counts: Counter = Counter()
    for p in candidates:
        p.reasons = rejection(p, cfg)
        if not p.reasons:
            p.scores["ranking_score"] = ranking(p)
    for side in SIDES:
        kept = sorted(
            [p for p in candidates if p.side == side and not p.reasons],
            key=lambda p: -p.scores["ranking_score"],
        )
        for i, p in enumerate(kept, 1):
            p.rank = i
        counts[side] = len(kept)

    generated = []
    preview_count = 0
    for sequence, (video, passes, track, people, previews) in results.items():
        for p, note in previews:
            p.filename = f"{sequence}_review_{p.start}-{p.end}_{p.side}.mp4"
            progress(f"Exporting reviewed excerpt {p.filename}")
            export(video, p, staging / "review", track, people, cfg, review_note=note)
            preview_count += 1

        for i, p in enumerate(passes, 1):
            if p.rank is None:
                continue
            p.filename = f"{sequence}_pass{i:02d}_{p.side}.mp4"
            progress(f"Exporting {p.filename}")
            export(video, p, staging, track, people, cfg)
            prefix = media.relative_to(base)
            stem = Path(p.filename).stem
            generated.append(
                {
                    "file": str(prefix / "public" / p.filename),
                    "view": p.side,
                    "owner": rights.owner,
                    "licence": rights.licence,
                    "origin": "filmed",
                    "fps": float(video.fps),
                    "sidecar": str(prefix / "sidecars" / f"{stem}.json"),
                    "public_safe": True,
                }
            )
    previous = [s for s in old["sources"] if s.get("sidecar") and s.get("public_safe")]
    old["sources"] = [s for s in old["sources"] if s not in previous] + generated
    Sources.model_validate(old)
    io.write_yaml(staging / "sources.yaml", old)
    report(staging / "clips_report.md", results, counts, changes, missing)
    if changes:
        record_relaxation(root, changes)

    # Install staged files only after all inputs have completed successfully.
    for kind in ARTIFACTS:
        (media / kind).mkdir(exist_ok=True)
        for file in (staging / kind).iterdir():
            file.replace(media / kind / file.name)
    install_previews(staging, media)
    (staging / "sources.yaml").replace(sources_path)
    (staging / "clips_report.md").replace(media / "clips_report.md")
    manifest = root / "project.yaml"
    if manifest.exists() and old["sources"] and info.get("example_status") == "missing_data":
        config = io.read_yaml(manifest)
        config["example_status"] = "ready"
        io.write_yaml(manifest, config)
    current = {Path(s["file"]).stem for s in generated}
    for old_source in previous:
        stem = Path(old_source["file"]).stem
        if stem not in current:
            for kind, suffix in zip(ARTIFACTS, (".mp4", ".mp4", ".json", ".jpg"), strict=True):
                (media / kind / (stem + suffix)).unlink(missing_ok=True)

    return {
        "status": "ok",
        "counts": dict(counts),
        "review_clips": preview_count,
        "report": str(media / "clips_report.md"),
        "thresholds": asdict(cfg),
        "relaxed": bool(changes),
        "warnings": missing,
    }


def run(project: Path, raw: list[Path], progress=lambda _message: None):
    root = project.resolve()
    if not raw:
        raise ProjectError("provide at least one raw video")
    if not all(shutil.which(program) for program in ("ffmpeg", "ffprobe")):
        raise ProjectError("the clips command requires ffmpeg and ffprobe")
    if (root / "example.yaml").is_file():
        info = io.read_yaml(root / "example.yaml")
        base, media = root, root / "media"
    else:
        opened = Project(root)
        info = opened.file.model_dump()
        base = opened.media_dir
        example = base / "example.yaml"
        media = base / "media" if example.exists() else base
        if example.exists():
            example_config = io.read_yaml(example)
            info.update({key: example_config.get(key) for key in ("clip_inputs", "clip_reviews")})
    for source in raw:
        if not source.is_file():
            raise ProjectError(f"raw video does not exist: {source}")
    (media / "raw").mkdir(parents=True, exist_ok=True)
    (media / ".clip-cache").mkdir(exist_ok=True)
    with (media / ".clip-cache" / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with tempfile.TemporaryDirectory(prefix=".clip-work-", dir=media) as temp:
            staging = Path(temp)
            for kind in ARTIFACTS:
                (staging / kind).mkdir()
                (staging / "review" / kind).mkdir(parents=True)
            return prepare(root, raw, staging, media, base, info, progress)
