"""Restricted benchmark sets: fetched to a folder outside every repository, never published (V16).

A restricted set may be used for private development and scoring only. Its files live under the data
root (``JY_BIO_DATA``, default ``~/junkyard-data``). This module holds the terms of each set, a fetch
command that prints them and refuses to run until they are accepted, and the leak check that compares
every file of this repository with the hashes of the restricted files.

The archives are far larger than a laptop disk (about 120 GB each), so the fetch reads the archive as a
stream and keeps a sample: the ground truth and the frames of a bounded number of sequences.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import os
import re
import tarfile
import time
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

MANIFEST = "manifest.sha256"
PUBLIC_MANIFEST = Path(__file__).with_name("restricted_hashes.txt")
PREFIX = 20  # hex characters of a SHA-256 kept in the public list: enough to match, no content


def data_root() -> Path:
    return Path(os.environ.get("JY_BIO_DATA", "~/junkyard-data")).expanduser()


class RestrictedDataMissing(FileNotFoundError):
    def __init__(self, name: str):
        super().__init__(
            f"restricted set '{name}' is not in {data_root()}. Read its terms, then run "
            f"`jy-bio data fetch {name} --accept-terms` (or set JY_BIO_DATA)."
        )


@dataclass(frozen=True)
class Restricted:
    name: str
    title: str
    page: str
    archive: str
    terms: str
    acknowledgement: str
    keep: Callable[[str, int, dict], bool] = field(
        repr=False, compare=False, default=lambda *_: False
    )


_TERMS = (
    "All original images and associated data provided may be used for non-commercial research purposes "
    "only. The source of the datasets must be acknowledged in all publications where they are used. "
    "The data may not be redistributed."
)
_IMAGE = (".png", ".jpg", ".jpeg", ".exr", ".mp4", ".avi")


def _keep_mvsydog(path: str, size: int, state: dict) -> bool:
    """Ground truth of every sequence; frames of a few sequences per dog and action; no depth maps."""
    if path.endswith(".exr"):
        return False
    m = re.match(r"(?:MVSyDog/)?([^/]+)/(sequence\.\d+)/", path)
    if not m:
        return size < 300e6  # motion files, annotations, readme, licence
    folder, seq = m.group(1), m.group(2)
    gait = any(w in folder.lower() for w in ("walk", "trot"))
    kept = state.setdefault(folder, [])
    if seq not in kept:
        if len(kept) >= (10 if gait else 2):
            return False
        kept.append(seq)
    return True


def _keep_3ddogs(path: str, size: int, state: dict) -> bool:
    """Optical ground truth and small files; frames of at most four trials per dog, forty in all."""
    if not path.lower().endswith(_IMAGE):
        return size < 300e6
    m = re.search(r"(d\d+)_(t?\d+\w*)/", path)
    if not m:
        return False
    dog, trial = m.group(1), m.group(0)
    trials = state.setdefault("trials", {})
    mine = trials.setdefault(dog, [])
    if trial not in mine:
        if len(mine) >= 4 or sum(len(v) for v in trials.values()) >= 40:
            return False
        mine.append(trial)
    return True


SETS = {
    s.name: s
    for s in [
        Restricted(
            "mvsydog",
            "MV-SyDog: A Multi-View Synthetic Dog Dataset",
            "https://cvssp.org/data/MVSyDog/",
            "https://cvssp.org/data/MVSyDog/MVSyDog_full.tar.gz",
            _TERMS,
            "Shooter, Malleson, Hilton: MV-SyDog: A Multi-View 3D Dog Pose Dataset for Advancing 3D Pose "
            "Estimation. ACM SIGGRAPH European Conference on Visual Media Production (CVMP), 2023.",
            _keep_mvsydog,
        ),
        Restricted(
            "3ddogs",
            "3DDogs-Lab: dogs on a walkway with optical motion capture",
            "https://cvssp.org/data/3DDogs/",
            "https://cvssp.org/data/3DDogs/3DDogsLab2024.tar.gz",
            _TERMS,
            "Shooter, Malleson, Hilton: Benchmarking Monocular 3D Dog Pose Estimation Using In-The-Wild "
            "Motion Capture Data. CVPR Workshops (CV4Animals), 2024.",
            _keep_3ddogs,
        ),
    ]
}


def require(name: str) -> Path:
    """Folder of a fetched set, or a clear error when it is absent (as on the build server)."""
    folder = data_root() / name
    if not (folder / MANIFEST).is_file():
        raise RestrictedDataMissing(name)
    return folder


class _Stream:
    """An HTTP body read as one stream, reconnecting with a range request when the connection drops."""

    def __init__(self, url: str):
        self.url, self.pos, self.body, self.total = url, 0, None, None
        self._open()

    def _open(self) -> None:
        req = urllib.request.Request(
            self.url, headers={"User-Agent": "jy-bio-data", "Range": f"bytes={self.pos}-"}
        )
        self.body = urllib.request.urlopen(req, timeout=120)
        if self.total is None:
            length = self.body.headers.get("Content-Length")
            self.total = int(length) + self.pos if length else None

    def read(self, n: int = -1) -> bytes:
        for attempt in range(30):
            try:
                chunk = self.body.read(n)
                if chunk or self.total is None or self.pos >= self.total:
                    self.pos += len(chunk)
                    return chunk
            except OSError:
                pass
            time.sleep(min(60, 2 * (attempt + 1)))
            try:
                self._open()
            except OSError:
                continue
        raise OSError(f"stream of {self.url} stopped at byte {self.pos}")


def fetch(
    name: str,
    accept_terms: bool,
    record: Path | None = None,
    max_bytes: float = 40e9,
    say: Callable[[str], None] = print,
) -> dict:
    """Print the terms; with ``accept_terms`` record the acceptance and stream a sample to the data root."""
    spec = SETS[name]
    say(f"{spec.title}\n{spec.page}\nTerms: {spec.terms}\nAcknowledge: {spec.acknowledgement}")
    if not accept_terms:
        return {
            "status": "missing_data",
            "set": name,
            "warnings": ["terms not accepted; nothing fetched"],
        }
    folder = data_root() / name
    folder.mkdir(parents=True, exist_ok=True)
    record = record or data_root() / "data_terms.md"
    with record.open("a") as f:
        f.write(
            f"- {dt.datetime.now().astimezone().isoformat(timespec='seconds')}: terms of {spec.title} "
            f'({spec.page}) accepted before download. "{spec.terms}"\n'
        )
    stream = _Stream(spec.archive)
    state: dict = {}
    kept = skipped = size = 0
    lines = []
    last = time.time()
    with tarfile.open(fileobj=stream, mode="r|gz") as tar:
        for member in tar:
            if not member.isfile():
                continue
            rel = os.path.normpath(member.name)
            if rel.startswith(("..", "/")):
                continue
            if size >= max_bytes or not spec.keep(rel, member.size, state):
                skipped += 1
                continue
            target = folder / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256()
            src = tar.extractfile(member)
            with target.open("wb") as out:
                while block := src.read(1 << 20):
                    out.write(block)
                    digest.update(block)
            lines.append(f"{digest.hexdigest()}  {rel}")
            kept, size = kept + 1, size + member.size
            if time.time() - last > 300:
                last = time.time()
                (folder / (MANIFEST + ".partial")).write_text("\n".join(lines) + "\n")
                done = (
                    f"{stream.pos / stream.total:.0%}"
                    if stream.total
                    else f"{stream.pos / 1e9:.1f} GB"
                )
                say(f"{name}: {done} of the archive read, {kept} files kept ({size / 1e9:.1f} GB)")
    (folder / MANIFEST).write_text("\n".join(lines) + "\n")
    (folder / (MANIFEST + ".partial")).unlink(missing_ok=True)
    return {
        "status": "ok",
        "set": name,
        "folder": str(folder),
        "files": kept,
        "skipped": skipped,
        "bytes": size,
        "warnings": [],
    }


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def register_derived(paths: list[Path]) -> None:
    """Add files made from restricted data (clips, model outputs) to the local manifest of derived files."""
    out = data_root() / "derived" / MANIFEST
    out.parent.mkdir(parents=True, exist_ok=True)
    known = set(out.read_text().splitlines()) if out.is_file() else set()
    known |= {f"{sha256(p)}  {p.name}" for p in paths}
    out.write_text("\n".join(sorted(known)) + "\n")


def local_hashes() -> set[str]:
    """Hash prefixes of every restricted or derived file on this machine."""
    found = set()
    root = data_root()
    if root.is_dir():
        for manifest in [*root.glob(f"*/{MANIFEST}"), *root.glob(f"*/{MANIFEST}.partial")]:
            found |= {line[:PREFIX] for line in manifest.read_text().splitlines() if line.strip()}
    return found


def public_hashes() -> set[str]:
    if not PUBLIC_MANIFEST.is_file():
        return set()
    return {
        line.strip()
        for line in PUBLIC_MANIFEST.read_text().splitlines()
        if line.strip() and not line.startswith("#")
    }


def update_public_hashes() -> int:
    """Write the hash prefixes of the local restricted files into the list this repository carries."""
    merged = sorted(public_hashes() | local_hashes())
    head = (
        "# SHA-256 prefixes of files of restricted benchmark sets and of files made from them.\n"
        "# The leak check fails when a file of this repository matches one. Hashes only, no content.\n"
    )
    PUBLIC_MANIFEST.write_text(head + "\n".join(merged) + "\n")
    return len(merged)


def leak_check(root: Path | str) -> list[dict]:
    """Files of the repository whose hash is in the restricted list (the committed one and the local one)."""
    from biomimicry.privacy import files

    root = Path(root).resolve()
    listed = public_hashes() | local_hashes()
    if not listed:
        return []
    return [
        {"file": path.relative_to(root).as_posix(), "what": "restricted file"}
        for path in files(root)
        if sha256(path)[:PREFIX] in listed
    ]
