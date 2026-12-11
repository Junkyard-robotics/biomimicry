"""Builder of the offline showcase: one HTML file per project, rendering only what the project
files hold. The page gets three.js, the geometry and the data inline; the
source videos are downscaled next to it and linked relative to the page.
"""

from __future__ import annotations

import base64
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from biomimicry.project import Project, io
from biomimicry.viewer.bundle import THREE_VERSION, three_script

HERE = Path(__file__).parent
VIDEO_HEIGHT = 270
FILES = [
    "skeleton.json",
    "motion.json",
    "gait.json",
    "kinematic_graph.json",
    "shell.json",
    "cameras.json",
    "capture.json",
    "signatures.json",
    "report.json",
]


def _b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode()


def _round(a: np.ndarray, digits: int) -> list:
    return np.round(np.nan_to_num(np.asarray(a, dtype=float)), digits).tolist()


def videos(project: Project, out: Path, progress) -> list[dict[str, Any]]:
    """Downscaled copies of the source clips next to the page, with their keypoints for the overlay."""
    if not project.path("motion.json").exists():
        return []
    motion = io.read_json(project.path("motion.json"))
    from biomimicry.capture.detectors import showcase_video

    sources = {s.file: s for s in project.active_sources()}
    tiles = []
    (out / "media").mkdir(parents=True, exist_ok=True)
    for v in motion["views"]:
        src = showcase_video(project.media_dir, sources[v["file"]])
        capture_cycle = (
            project.load_arrays(f"cycles/{v['view']}.npz") if sources[v["file"]].sidecar else {}
        )
        kp = project.load_arrays(str(capture_cycle.get("keypoints", f"keypoints/{v['view']}.npz")))
        size = [int(x) for x in kp["image_size"]]
        entry = {"view": v["view"], "fps": v["fps"], "cycle_start_s": v["cycle_start_s"], "period_s": v["period_s"], "provenance": v["provenance"],
                 "size": size, "file": None, "source": v["file"],
                 "keypoints": np.round(np.nan_to_num(kp["xy"], nan=-1.0)).astype(int).tolist(),
                 "confidence": np.round(np.nan_to_num(kp["confidence"]) * 9).astype(int).tolist()}  # fmt: skip
        dest = out / "media" / f"{v['view']}.mp4"
        if src is not None and src.exists():
            if (
                sources[v["file"]].sidecar
                or not dest.exists()
                or dest.stat().st_mtime < src.stat().st_mtime
            ):
                progress(f"downscaling {src.name}")
                subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-vf", f"scale=-2:{VIDEO_HEIGHT}", "-an", "-c:v", "libx264",
                                "-preset", "veryfast", "-crf", "26", "-pix_fmt", "yuv420p", "-g", "6", "-movflags", "+faststart", str(dest)], check=True)  # fmt: skip
            entry["file"] = f"media/{dest.name}"
        else:
            dest.unlink(missing_ok=True)
        tiles.append(entry)
    return tiles


def payload(project: Project, out: Path, progress=lambda _m: None) -> dict[str, Any]:
    """Everything the page shows, read from the project files."""
    files = {
        name: io.read_json(project.path(name)) for name in FILES if project.path(name).exists()
    }
    data: dict[str, Any] = {
        "project": project.file.name, "subject": project.file.subject_class, "hash": project.hash(), "files": files,
        "requirements": io.read_yaml(project.path("requirements.yaml")), "three": THREE_VERSION,
        "explain": project.path("reports/explain.md").read_text() if project.path("reports/explain.md").exists() else "",
        "glb": {name: _b64(project.path(f"{name}.glb")) for name in ("body", "shell") if project.path(f"{name}.glb").exists()},
        "videos": videos(project, out, progress),
    }  # fmt: skip
    if project.path("motion.npz").exists():
        m = project.load_arrays("motion.npz")
        data["motion"] = {"positions": _round(m["positions"], 4), "link_rotation": _round(m["link_rotation"], 4), "confidence": _round(m["confidence"].mean(0), 3),
                          "provenance": m["provenance"][0].tolist(), "stride": _round(m["stride"], 5)}  # fmt: skip
    return data


def build(
    project: Project,
    out: Path | None = None,
    film: bool = False,
    check: bool = False,
    progress=lambda _m: None,
) -> dict[str, Any]:
    out = (out or project.path("view")).resolve()
    out.mkdir(parents=True, exist_ok=True)
    warnings: list[str] = []
    if not project.path("skeleton.json").exists():
        return {
            "status": "missing_data",
            "artefacts": [],
            "warnings": ["nothing to show yet: run the pipeline first (at least to step s1)"],
        }
    data = payload(project, out, progress)
    html = (HERE / "template.html").read_text()
    html = html.replace("/*__CSS__*/", (HERE / "app.css").read_text())
    html = html.replace("/*__THREE__*/", three_script())
    html = html.replace("/*__APP__*/", (HERE / "app.js").read_text())
    html = html.replace("__TITLE__", project.file.name)
    html = html.replace(
        "/*__DATA__*/", json.dumps(io.clean(data, 6), separators=(",", ":")).replace("</", "<\\/")
    )
    page = out / "index.html"
    page.write_text(html)
    size_mb = page.stat().st_size / 1e6
    if size_mb > 15:
        warnings.append(f"index.html is {size_mb:.1f} MB, over the 15 MB target")
    artefacts = [str(page)]
    from biomimicry.viewer.sheet import sheet

    made = sheet(project, out / "contact_sheet.jpg")
    if made:
        artefacts.append(str(made))
    result: dict[str, Any] = {
        "status": "ok",
        "page": str(page),
        "size_mb": round(size_mb, 2),
        "artefacts": artefacts,
        "warnings": warnings,
    }
    if check or film:
        from biomimicry.viewer import checks

        if check:
            progress("checking the page headlessly")
            outcome = checks.run(project, page, out / "screenshots")
            result["checks"] = outcome["checks"]
            artefacts += outcome["artefacts"]
            warnings += outcome["warnings"]
            io.write_json(out / "checks.json", outcome)
            if not all(c["ok"] for c in outcome["checks"]):
                result["status"] = "failed_validation"
        if film:
            progress("filming the tour")
            artefacts.append(str(checks.film(page, out / "tour.mp4", progress)))
    return result


def publish(view_dir: Path, site_dir: Path, name: str) -> Path:
    """Copy a built showcase into ``site/<name>/`` for GitHub Pages."""
    dest = site_dir / name
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(
        view_dir,
        dest,
        ignore=shutil.ignore_patterns(
            "checks.json", "frames", "raw", "clips", ".clip-cache", ".clip-work-*"
        ),
    )
    return dest
