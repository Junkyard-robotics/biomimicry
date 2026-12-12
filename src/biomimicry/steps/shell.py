"""Shell layer: kept in the project files, empty.

A robot shell is a later stage. Generating one from the skeleton with the kit in
``biomimicry.shell`` is abandoned: the showcase draws the kinematic model itself (bars, bearings,
observed ranges, foot paths). The step still writes ``shell.json`` so that the schema and the
dependency graph keep their place for a designed shell; it holds no part.
"""

from __future__ import annotations

from biomimicry.contracts.models import Shell
from biomimicry.project import Ctx

NOTE = (
    "No shell: the robot shell is a later stage. The showcase draws the kinematic model itself; "
    "this layer is kept in the schema and holds no part."
)


def run(ctx: Ctx) -> None:
    project = ctx.project
    project.load("kinematic_graph")  # the layer stays downstream of the fitted model
    ctx.write_model("shell", Shell(meta=project.meta("shell"), note=NOTE, covers=[]))
    ctx.numbers.update({"parts": 0})
