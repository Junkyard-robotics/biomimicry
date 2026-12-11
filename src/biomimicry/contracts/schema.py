"""Export of JSON Schemas from the models, and the check that the committed copies are current."""

from __future__ import annotations

import json
from pathlib import Path

from biomimicry.contracts.models import FILE_MODELS


def render() -> dict[str, str]:
    out = {}
    for name, model in sorted(FILE_MODELS.items()):
        schema = model.model_json_schema()
        schema["$id"] = f"https://junkyard-robotics.github.io/biomimicry/schemas/{name}.schema.json"
        out[f"{name}.schema.json"] = json.dumps(schema, indent=2, sort_keys=True) + "\n"
    return out


def write(folder: Path) -> list[str]:
    folder.mkdir(parents=True, exist_ok=True)
    for name, text in render().items():
        (folder / name).write_text(text)
    return sorted(render())


def stale(folder: Path) -> list[str]:
    """Names of schema files that are missing or differ from the models."""
    return [
        name
        for name, text in render().items()
        if not (folder / name).exists() or (folder / name).read_text() != text
    ]
