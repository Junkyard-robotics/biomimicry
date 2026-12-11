"""The project folder: paths, checked reads and writes, hashes, the run state.

Every file a step writes carries a ``meta`` block (schema version, step, input hash, input file
hashes, tool versions). A read through :meth:`Project.load` refuses a file whose schema version
or input hash does not match the run state (V3).
"""

from __future__ import annotations

import platform
from pathlib import Path
from typing import Any

import numpy as np

from biomimicry import __version__
from biomimicry.contracts import SCHEMA_VERSION, Meta
from biomimicry.contracts.models import FILE_MODELS, ProjectFile, Requirements, Sources
from biomimicry.project import io
from biomimicry.project.params import DEFAULTS, merge


class ProjectError(Exception):
    """A problem with the project that a person or agent has to resolve."""


class StaleInput(ProjectError):
    """A step tried to read a file that does not belong to the current run state."""


#: file kind -> (relative path, producing step)
FILES: dict[str, tuple[str, str]] = {
    "capture": ("capture.json", "s0"),
    "cameras": ("cameras.json", "s2c"),
    "skeleton": ("skeleton.json", "s1"),
    "motion": ("motion.json", "s2d"),
    "gait": ("gait.json", "s2d"),
    "kinematic_graph": ("kinematic_graph.json", "s3"),
    "loops": ("loops.json", "s3"),
    "signatures": ("signatures.json", "s3"),
    "shell": ("shell.json", "shell"),
}
STATE = "runs/state.json"


def tool_versions() -> dict[str, str]:
    import scipy

    return {
        "biomimicry": __version__,
        "python": platform.python_version().rsplit(".", 1)[0],
        "numpy": np.__version__.rsplit(".", 1)[0],
        "scipy": scipy.__version__.rsplit(".", 1)[0],
    }


class Project:
    def __init__(self, root: Path | str):
        self.root = Path(root).resolve()
        if not (self.root / "project.yaml").exists():
            raise ProjectError(f"no project.yaml in {self.root}")
        self._current: tuple[str, str, dict[str, str]] | None = None

    # -- plain files a person or agent edits ----------------------------------------------
    @property
    def file(self) -> ProjectFile:
        return ProjectFile.model_validate(io.read_yaml(self.root / "project.yaml"))

    @property
    def requirements(self) -> Requirements:
        return Requirements.model_validate(io.read_yaml(self.root / "requirements.yaml"))

    @property
    def sources(self) -> Sources:
        return Sources.model_validate(io.read_yaml(self.root / "sources.yaml"))

    def active_sources(self) -> list:
        chosen = self.file.capture_set
        return [s for s in self.sources.sources if chosen is None or s.capture_set == chosen]

    @property
    def media_dir(self) -> Path:
        rel = self.file.media_dir or "media"
        return (self.root / rel).resolve()

    def params(self) -> dict[str, Any]:
        from biomimicry.subjects import load_subject

        subject = load_subject(self.file.subject_class)
        return merge(merge(DEFAULTS, subject.defaults), self.file.params)

    def path(self, rel: str) -> Path:
        return self.root / rel

    # -- run state -------------------------------------------------------------------------
    def state(self) -> dict[str, Any]:
        p = self.root / STATE
        return io.read_json(p) if p.exists() else {"steps": {}}

    def save_state(self, state: dict[str, Any]) -> None:
        io.write_json(self.root / STATE, state)

    # -- checked writes and reads ----------------------------------------------------------
    def begin(self, step: str, input_hash: str, inputs: dict[str, str]) -> None:
        self._current = (step, input_hash, inputs)

    def meta(self, kind: str) -> Meta:
        if self._current is None:
            raise ProjectError("write outside a step")
        step, input_hash, inputs = self._current
        return Meta(
            kind=kind, step=step, input_hash=input_hash, inputs=inputs, tools=tool_versions()
        )

    def write_model(self, kind: str, model: Any) -> Path:
        rel, _ = FILES[kind]
        io.write_json(self.root / rel, model.model_dump(mode="json"))
        return self.root / rel

    def write_arrays(self, rel: str, kind: str, arrays: dict[str, np.ndarray]) -> Path:
        io.write_npz(self.root / rel, arrays, self.meta(kind).model_dump(mode="json"))
        return self.root / rel

    def _check_meta(self, rel: str, meta: dict | None) -> None:
        if not meta:
            raise StaleInput(f"{rel} carries no meta block")
        if meta.get("schema_version") != SCHEMA_VERSION:
            raise StaleInput(f"{rel}: schema {meta.get('schema_version')} is not {SCHEMA_VERSION}")
        recorded = self.state()["steps"].get(meta["step"], {})
        if recorded.get("input_hash") != meta["input_hash"]:
            raise StaleInput(f"{rel} was written by an earlier run of step {meta['step']}")
        if recorded.get("outputs", {}).get(rel) != io.sha256_file(self.root / rel):
            raise StaleInput(f"{rel} changed after step {meta['step']} wrote it")

    def load(self, kind: str) -> Any:
        rel, _ = FILES[kind]
        if not (self.root / rel).exists():
            raise ProjectError(f"{rel} is missing: run the pipeline first")
        data = io.read_json(self.root / rel)
        self._check_meta(rel, data.get("meta"))
        return FILE_MODELS[kind].model_validate(data)

    def load_arrays(self, rel: str) -> dict[str, np.ndarray]:
        if not (self.root / rel).exists():
            raise ProjectError(f"{rel} is missing: run the pipeline first")
        arrays, meta = io.read_npz(self.root / rel)
        self._check_meta(rel, meta)
        return arrays

    def exists(self, kind: str) -> bool:
        return (self.root / FILES[kind][0]).exists()

    # -- hashes ----------------------------------------------------------------------------
    def files(self) -> list[Path]:
        skip = {"runs", "cache", "view", "media"}
        return sorted(
            p
            for p in self.root.rglob("*")
            if p.is_file()
            and p.relative_to(self.root).parts[0] not in skip
            and not p.name.startswith(".")
        )

    def hash(self) -> str:
        """Hash of every project file except run records, caches and viewer output."""
        return io.hash_obj({str(p.relative_to(self.root)): io.sha256_file(p) for p in self.files()})
