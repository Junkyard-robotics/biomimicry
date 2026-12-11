"""The privacy check: nothing private reaches this public repository (V9).

It fails on three words and on any path into the private sibling repository. The words are
spelled here in pieces so that this file passes its own check.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

WORDS = ["strat" + "egy", "fellow" + "ship", "L" + "OI"]
_PRIVATE = "res" + "earch"
PATTERNS = [
    (re.compile(r"\b" + WORDS[0] + r"\b", re.IGNORECASE), "private word"),
    (re.compile(r"\b" + WORDS[1] + r"\b", re.IGNORECASE), "private word"),
    (re.compile(r"\b" + WORDS[2] + r"\b"), "private word"),
    (
        re.compile(r"(?:\.\./|[\w~.-]*/)" + _PRIVATE + r"/[\w.-]+"),
        "path into the private repository",
    ),
]
SKIP_DIRS = {
    ".git",
    ".venv",
    "build",
    "node_modules",
    "__pycache__",
    ".ruff_cache",
    ".pytest_cache",
}
SKIP_FILES = {"uv.lock"}
FIXTURE = "tests/fixtures/privacy"  # planted on purpose; scanned only by its own test
BINARY = {".mp4", ".png", ".jpg", ".jpeg", ".glb", ".npz", ".gif", ".ico", ".woff2", ".pdf"}


def files(root: Path) -> list[Path]:
    """Tracked and untracked-but-not-ignored files; every file when ``root`` is not a git checkout."""
    try:
        out = subprocess.run(
            ["git", "-C", str(root), "ls-files", "-co", "--exclude-standard"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        listed = [root / line for line in out.splitlines() if line]
    except (subprocess.CalledProcessError, FileNotFoundError):
        listed = [p for p in root.rglob("*") if p.is_file()]
    return sorted(
        p
        for p in listed
        if p.is_file()
        and not (set(p.relative_to(root).parts) & SKIP_DIRS)
        and p.name not in SKIP_FILES
    )


def scan_text(text: str) -> list[tuple[int, str, str]]:
    hits = []
    for n, line in enumerate(text.splitlines(), 1):
        for pattern, what in PATTERNS:
            m = pattern.search(line)
            if m:
                hits.append((n, what, m.group(0)))
    return hits


def scan(root: Path | str, include_fixture: bool = False) -> list[dict]:
    root = Path(root).resolve()
    hits = []
    for path in files(root):
        rel = path.relative_to(root).as_posix()
        if path.suffix.lower() in BINARY or (rel.startswith(FIXTURE) and not include_fixture):
            continue
        try:
            text = path.read_text()
        except UnicodeDecodeError:
            continue
        hits += [
            {"file": rel, "line": n, "what": what, "match": match}
            for n, what, match in scan_text(text)
        ]
    return hits
