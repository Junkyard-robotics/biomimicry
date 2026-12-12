"""The steps of the pipeline, in running order, with what each one needs.

A step whose module is not part of this build stays out of the graph; steps 4 to 8 belong to later
Junkyard modules and are registered as not available.
"""

from __future__ import annotations

from importlib import import_module

from biomimicry.project import Project, Runner, StepDef

# id, module, title, needs, parameter groups
BUILT = [
    ("s0", "s0_requirements", "Requirements capture", [], ["fusion"]),
    ("s2a", "s2a_keypoints", "Keypoints per view", ["s0"], ["keypoints"]),
    ("s2b", "s2b_cycles", "Cycle extraction and phase alignment", ["s2a"], ["cycle", "keypoints"]),
    (
        "s2c",
        "s2c_triangulate",
        "Cameras and triangulation",
        ["s0", "s2a", "s2b"],
        ["fusion", "cycle", "motion", "keypoints"],
    ),
    ("s1", "s1_skeleton", "Geometry and skeleton", ["s0", "s2c"], ["skeleton"]),
    (
        "s2d",
        "s2d_motion",
        "Motion on the skeleton",
        ["s0", "s2b", "s2c", "s1"],
        ["motion", "cycle"],
    ),
    (
        "s3",
        "s3_kinematics",
        "Kinematic identification",
        ["s0", "s2c", "s1", "s2d"],
        ["kinematics", "motion", "cycle"],
    ),
    ("shell", "shell", "Robot shell (later stage, empty)", ["s1", "s2d", "s3"], ["shell"]),
]
FUTURE = [
    ("s4", "Mechanism selection and motor-count reduction"),
    ("s5", "Bricks and CAD"),
    ("s6", "Structural mechanics and dynamics"),
    ("s7", "Electronics and control"),
    ("s8", "Manufacturing"),
]


def _module(name: str):
    full = f"biomimicry.steps.{name}"
    try:
        return import_module(full)
    except ModuleNotFoundError as exc:
        if exc.name != full:
            raise  # the step exists and something it needs is missing: that is an error
        return None


def steps() -> list[StepDef]:
    out = []
    for step_id, name, title, needs, params in BUILT:
        module = _module(name)
        if module is None:
            continue
        kwargs = {"reads": module.reads} if hasattr(module, "reads") else {}
        out.append(StepDef(step_id, title, needs, params, module.run, **kwargs))
    built = {s.id for s in out}
    for step in out:
        step.needs = [n for n in step.needs if n in built]
    out += [
        StepDef(
            sid,
            title,
            [],
            [],
            None,
            available=False,
            note="Registered for a later Junkyard module; not part of v1.",
        )
        for sid, title in FUTURE
    ]
    return out


def runner(project: Project) -> Runner:
    return Runner(project, steps())
