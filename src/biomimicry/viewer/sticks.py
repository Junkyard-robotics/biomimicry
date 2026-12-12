"""Plain stick-figure renders of a fitted walk, for looking before publishing (docs/method.md, 11).

One film and one sheet per comparison: the source clip next to the skeleton of one or more projects
seen from the side, the front and the top, at normal speed and then slowed down. Nothing is styled:
the point is to see whether legs stay under the body, whether planted feet stay on the moving ground
marks, and whether a joint snaps. Drawn from ``motion.npz`` only.
"""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from biomimicry.project import Project
from biomimicry.steps.common import skeleton_subject

VIEWS = {"side": (0, 2), "front": (1, 2), "top": (0, 1)}  # world axes drawn right and up
NEAR, FAR, MID, GHOST = (40, 90, 230), (200, 140, 60), (60, 60, 60), (190, 190, 190)
CELL = (360, 250)


@dataclass
class Walk:
    label: str
    positions: np.ndarray  # (K, J, 3) m, walking in place, ground at z = 0
    bones: list[tuple[int, int, tuple[int, int, int]]]
    stride_m: float
    period_s: float
    contact: np.ndarray  # (K, E) bool
    feet: list[int]
    clip: Path | None
    clip_start_s: float
    clip_period_s: float


def save(walk: Walk, path: Path) -> None:
    """A walk as one small file: what a later version is compared with once this one is published."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path, positions=walk.positions.astype(np.float32), bones=np.array([[a, b] for a, b, _ in walk.bones]),
        colours=np.array([c for _, _, c in walk.bones]), stride_m=walk.stride_m, period_s=walk.period_s,
        contact=walk.contact, feet=np.array(walk.feet),
    )  # fmt: skip


def signature(walk: Walk) -> list[list[list[float]]]:
    """Eight phases of the walk in millimetres: enough to tell whether a look still applies."""
    K = len(walk.positions)
    return (
        np.round(np.nan_to_num(walk.positions[:: max(K // 8, 1)][:8]) * 1000).astype(int).tolist()
    )


def same_walk(walk: Walk, looked: list, tolerance_mm: float = 5.0) -> bool:
    mine = np.array(signature(walk), dtype=float)
    theirs = np.array(looked, dtype=float)
    return mine.shape == theirs.shape and float(np.max(np.abs(mine - theirs))) <= tolerance_mm


def load(path: Path, label: str) -> Walk:
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as d:
            bones = [(int(a), int(b), tuple(int(c) for c in colour))
                     for (a, b), colour in zip(d["bones"], d["colours"], strict=True)]  # fmt: skip
            return Walk(label, d["positions"].astype(float), bones, float(d["stride_m"]), float(d["period_s"]),
                        d["contact"].astype(bool), [int(i) for i in d["feet"]], None, 0.0, 1.0)  # fmt: skip
    project = Project(path)
    sk = project.load("skeleton")
    gait = project.load("gait")
    meta = project.load("motion")
    subject, _, names = skeleton_subject(sk)
    motion = project.load_arrays("motion.npz")
    graph = (
        project.load("kinematic_graph") if project.path("kinematic_graph.json").exists() else None
    )
    hidden = {j.child for j in graph.joints if not getattr(j, "observed", True)} if graph else set()
    bones = []
    for link, a, b in subject.bones():
        side = subject.rest[b][1]
        colour = GHOST if link in hidden else MID if abs(side) < 1e-6 else FAR if side > 0 else NEAR
        bones.append((names.index(a), names.index(b), colour))
    for seg in sk.segments:
        a, b = seg.between
        if a in names and b in names:
            bones.append((names.index(a), names.index(b), MID))
    if not sk.segments:  # older projects: a line along the back
        pairs = [(subject.reference[0], subject.reference[1])]
        for front, rear in pairs:
            for a, b in zip(front, rear, strict=False):
                bones.append((names.index(a), names.index(b), MID))
    view = meta.views[0] if meta.views else None
    clip = project.media_dir / view.file if view else None
    effectors = list(subject.end_effectors)
    return Walk(
        label=label,
        positions=motion["positions"],
        bones=bones,
        stride_m=float(gait.stride_length_m.value),
        period_s=float(gait.period_s.value),
        contact=np.array([gait.contact[e] for e in effectors], dtype=bool).T,
        feet=[names.index(e) for e in effectors],
        clip=clip if clip and clip.exists() else None,
        clip_start_s=float(view.cycle_start_s) if view else 0.0,
        clip_period_s=float(view.period_s) if view else 1.0,
    )


def at_phase(walk: Walk, phase: float) -> np.ndarray:
    K = len(walk.positions)
    x = (phase % 1.0) * K
    i = int(np.floor(x)) % K
    f = x - np.floor(x)
    return walk.positions[i] * (1 - f) + walk.positions[(i + 1) % K] * f


def cell(walk: Walk, view: str, phase: float, travelled: float, px_per_m: float) -> np.ndarray:
    w, h = CELL
    img = np.full((h, w, 3), 255, np.uint8)
    a, b = VIEWS[view]
    P = at_phase(walk, phase)
    centre = np.nanmean(walk.positions[..., a])
    base = h - 30 if view != "top" else h // 2

    def px(p):
        up = p[b] if view != "top" else p[b] - np.nanmean(walk.positions[..., b])
        return int(round(w / 2 + (p[a] - centre) * px_per_m)), int(round(base - up * px_per_m))

    if view != "top":
        cv2.line(img, (0, base), (w, base), (150, 150, 150), 1)
    if view == "side":  # marks fixed to the ground: a planted foot must travel with them
        step = 0.1
        offset = (-travelled) % step
        for k in range(-20, 21):
            x = int(round(w / 2 + (k * step + offset) * px_per_m))
            cv2.line(img, (x, base), (x, base + 6), (150, 150, 150), 1)
    for i, j, colour in sorted(walk.bones, key=lambda t: t[2] != FAR):
        if np.all(np.isfinite(P[[i, j]])):
            cv2.line(img, px(P[i]), px(P[j]), colour, 3, cv2.LINE_AA)
            cv2.circle(img, px(P[j]), 3, (20, 20, 20), -1, cv2.LINE_AA)
    k = int((phase % 1.0) * len(walk.contact)) % len(walk.contact)
    for e, j in enumerate(walk.feet):
        if walk.contact[k, e] and np.all(np.isfinite(P[j])):
            cv2.circle(img, px(P[j]), 6, (0, 140, 255), 2, cv2.LINE_AA)
    cv2.putText(img, f"{walk.label} - {view}", (8, 18), 0, 0.48, (0, 0, 0), 1, cv2.LINE_AA)
    return img


def clip_frames(walk: Walk) -> tuple[list[np.ndarray], float]:
    if walk.clip is None:
        return [], 30.0
    cap = cv2.VideoCapture(str(walk.clip))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    return frames, float(fps)


def frame(
    walks: list[Walk], source, phase: float, travelled: list[float], px_per_m: float, note: str
):
    columns = []
    for walk, moved in zip(walks, travelled, strict=True):
        columns.append(np.vstack([cell(walk, v, phase, moved, px_per_m) for v in VIEWS]))
    grid = np.hstack(columns)
    if source is not None:
        frames, fps, walk = source
        t = walk.clip_start_s + (phase % 1.0) * walk.clip_period_s
        picture = frames[min(int(round(t * fps)), len(frames) - 1)]
        height = grid.shape[0]
        width = int(round(picture.shape[1] * (height / 2) / picture.shape[0]))
        panel = np.full((height, width, 3), 255, np.uint8)
        panel[: height // 2] = cv2.resize(
            picture, (width, height // 2), interpolation=cv2.INTER_AREA
        )
        lines = ["source clip, one cycle looped", "red: near side  blue: far side", "grey: not observed (static)",
                 "orange ring: foot in contact", "ticks: 10 cm marks fixed to the ground", note]  # fmt: skip
        for i, text in enumerate(lines):
            cv2.putText(
                panel, text, (8, height // 2 + 26 + 22 * i), 0, 0.45, (0, 0, 0), 1, cv2.LINE_AA
            )
        grid = np.hstack([panel, grid])
    return grid


def render(
    projects: list[tuple[str, Path]], out: Path, cycles: int = 3, slow: int = 4, fps: int = 30
) -> dict:
    """Film (normal speed, then ``slow`` times slower) and sheet (eight phases) of the walks."""
    walks = [load(Path(path), label) for label, path in projects]
    reach = max(float(np.nanmax(np.ptp(np.nan_to_num(w.positions[..., 0]), axis=1))) for w in walks)
    px_per_m = (CELL[0] - 40) / max(reach, 1e-6)
    source = None
    for walk in walks:
        frames, clip_fps = clip_frames(walk)
        if frames:
            source = (frames, clip_fps, walk)
            break
    out.parent.mkdir(parents=True, exist_ok=True)
    period = float(np.mean([w.period_s for w in walks]))
    pictures = []
    for speed, note in ((1.0, "normal speed"), (1.0 / slow, f"{slow} times slower")):
        n = (
            int(round(cycles * period / speed * fps))
            if speed == 1.0
            else int(round(period / speed * fps))
        )
        for i in range(n):
            phase = i / fps * speed / period
            moved = [phase * w.stride_m for w in walks]
            pictures.append(frame(walks, source, phase, moved, px_per_m, note))
    h, w = pictures[0].shape[:2]
    h, w = h - h % 2, w - w % 2
    raw = out.with_suffix(".raw.mp4")
    writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for picture in pictures:
        writer.write(picture[:h, :w])
    writer.release()
    if shutil.which("ffmpeg"):
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(raw), "-c:v", "libx264", "-crf", "24",
                        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)], check=True)  # fmt: skip
        raw.unlink()
    else:
        raw.replace(out)
    rows = []
    for walk in walks:
        for view in VIEWS:
            rows.append(
                np.hstack(
                    [cell(walk, view, k / 8, k / 8 * walk.stride_m, px_per_m) for k in range(8)]
                )
            )
    sheet = out.with_suffix(".jpg")
    cv2.imwrite(str(sheet), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return {"film": str(out), "sheet": str(sheet), "walks": [w.label for w in walks]}
