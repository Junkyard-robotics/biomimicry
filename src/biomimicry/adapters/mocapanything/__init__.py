"""Adapter for MoCapAnything V2 (monocular video to 3D joint positions of a reference skeleton).

The model runs in its own interpreter, outside this package: ``JY_BIO_MOCAPANYTHING`` names a folder
holding ``venv/`` (an interpreter with its requirements) and ``repo/`` (a clone at :data:`COMMIT`
with ``mac_port.patch`` of this folder applied). ``runner.py`` is our own driver around the clone's
public functions. No weight, reference skeleton or output of the model is stored in this repository.

Terms (``docs/rights_register.md``): code and V2 weights MIT; the matting network it calls is
non-commercial; the bundled reference skeletons come from a commercial asset pack and are not
redistributable. Every report that used this adapter lists it as research-only.
"""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from biomimicry.project import io

COMMIT = "c99fb22c"
RESEARCH_ONLY = "mocapanything_v2"
RUNNER = Path(__file__).with_name("runner.py")


class NotInstalled(RuntimeError):
    pass


def home() -> Path:
    path = Path(
        os.environ.get("JY_BIO_MOCAPANYTHING", Path.home() / "junkyard-study" / "mocapanything")
    )
    if not (path / "venv" / "bin" / "python").exists() or not (path / "repo").exists():
        raise NotInstalled(
            "MoCapAnything is not installed: set JY_BIO_MOCAPANYTHING to a folder with venv/ and repo/ "
            "(see src/biomimicry/adapters/mocapanything/__init__.py)"
        )
    return path


@dataclass
class Motion:
    pose: np.ndarray  # (F, J, 3) root-relative; x image right, y up, z towards the camera
    names: list[str]
    frames: list[int]  # source frame behind each output frame
    fps: float
    seconds: float
    device: str


def run(video: Path, cache: Path, species: str = "Dog", device: str = "mps", fps: float = 30.0,
        boxes: Path | None = None, box_margin: float = 0.3) -> Motion:  # fmt: skip
    """Run the model on one clip; results are cached by the hash of the clip and of the settings."""
    key = io.hash_obj([io.sha256_file(video), COMMIT, species, fps, io.sha256_file(boxes) if boxes else None,
                       box_margin, io.sha256_file(RUNNER)])[:16]  # fmt: skip
    out = cache / key
    if not (out / "meta.json").exists():
        root = home()
        cmd = [str(root / "venv" / "bin" / "python"), "-I", str(RUNNER), "--video", str(video), "--species", species,
               "--out", str(out), "--device", device, "--fps", str(fps), "--repo", str(root / "repo")]  # fmt: skip
        if boxes:
            cmd += ["--boxes", str(boxes), "--box-margin", str(box_margin)]
        env = dict(os.environ, HF_HUB_DISABLE_XET="1", PYTORCH_ENABLE_MPS_FALLBACK="1")
        done = subprocess.run(cmd, capture_output=True, text=True, env=env)
        if done.returncode or not (out / "meta.json").exists():
            raise RuntimeError(
                f"MoCapAnything failed on {video.name}: {(done.stderr or done.stdout)[-600:]}"
            )
    meta = json.loads((out / "meta.json").read_text())
    return Motion(
        pose=np.load(out / "pose.npy").astype(float),
        names=[str(n) for n in meta["joint_names"]],
        frames=[int(i) for i in json.loads((out / "frames_used.json").read_text())],
        fps=float(meta["output_fps"]),
        seconds=float(meta["seconds"]["total"]),
        device=str(meta["device"]),
    )
