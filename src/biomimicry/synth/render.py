"""Rendering of a synthetic clip: three.js in headless Chromium, frames encoded by ffmpeg."""

from __future__ import annotations

import base64
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np

from biomimicry.subjects import Subject
from biomimicry.viewer.bundle import headless_page, three_script

HERE = Path(__file__).parent


def segments(subject: Subject, names: list[str], extra: dict[str, int]) -> list[dict]:
    """Capsules to draw: one per link, plus the trunk between the shoulder and hip lines."""
    out = []
    unit = subject.reference_length()
    for link in subject.links:
        if link.origin and link.tip:
            out.append({"a": names.index(link.origin), "b": names.index(link.tip), "radius": link.radius * unit,
                        "dark": link.id.endswith("_r")})  # fmt: skip
    out.append(
        {
            "a": extra["front"],
            "b": extra["back"],
            "radius": subject.root.radius * unit,
            "dark": False,
        }
    )
    return out


def ffmpeg_encode(frames, path: Path, fps: float) -> None:
    """Encode an iterable of JPEG byte strings to H.264 with reproducible settings."""
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg is needed to encode clips")
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-loglevel", "error", "-y", "-f", "image2pipe", "-framerate", f"{fps}", "-c:v", "mjpeg",
           "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "27", "-preset", "medium", "-threads", "1",
           "-fflags", "+bitexact", "-flags:v", "+bitexact", "-movflags", "+faststart", "-an", str(path)]  # fmt: skip
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for jpeg in frames:
        proc.stdin.write(jpeg)
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg failed for {path}")


def render_clip(
    subject: Subject,
    names: list[str],
    keypoints: np.ndarray,
    eye: np.ndarray,
    target: np.ndarray,
    up: np.ndarray,
    fov_y_deg: float,
    size: tuple[int, int],
    fps: float,
    path: Path,
    page=None,
) -> None:
    """Render ``keypoints`` (N, J, 3) seen from per-frame ``eye``/``target`` to an mp4."""
    root = subject.root
    front = keypoints[:, [names.index(k) for k in subject.reference[0]]].mean(1)
    back = keypoints[:, [names.index(k) for k in subject.reference[1]]].mean(1)
    pts = np.concatenate([keypoints, front[:, None], back[:, None]], 1)
    extra = {"front": len(names), "back": len(names) + 1}
    del root
    scene = {
        "width": size[0], "height": size[1], "fov": fov_y_deg, "up": [float(v) for v in up],
        "segments": segments(subject, names, extra),
        "frames": [
            {"p": np.round(pts[i], 5).reshape(-1).tolist(), "eye": np.round(eye[i], 5).tolist(),
             "target": np.round(target[i], 5).tolist()}
            for i in range(len(pts))
        ],
    }  # fmt: skip
    html = (HERE / "scene.html").read_text().replace("/*THREE*/", three_script())
    html = html.replace(
        "<script>\n// Renders",
        f"<script>window.SCENE={json.dumps(scene)};</script>\n<script>\n// Renders",
        1,
    )

    def run(pg) -> None:
        pg.set_viewport_size({"width": size[0], "height": size[1]})
        pg.set_content(html)
        pg.wait_for_function("window.frameCount > 0")

        def frames():
            n = len(pts)
            for start in range(0, n, 24):
                batch = pg.evaluate(
                    "([a, b]) => { const out = []; for (let i = a; i < b; i++) out.push(renderFrame(i)); return out; }",
                    [start, min(n, start + 24)],
                )
                for url in batch:
                    yield base64.b64decode(url.split(",", 1)[1])

        ffmpeg_encode(frames(), path, fps)

    if page is not None:
        run(page)
        return
    from playwright.sync_api import sync_playwright

    with sync_playwright() as pw:
        browser, pg = headless_page(pw, *size)
        try:
            run(pg)
        finally:
            browser.close()
