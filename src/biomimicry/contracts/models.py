"""Pydantic models of the project files. JSON Schemas are generated from them."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field, model_validator

from biomimicry.contracts.base import Gate, Meta, Model, Origin, Provenance, Q, Status

JointType = Literal["fixed", "hinge", "universal", "ball", "free"]
CaptureMode = Literal["A", "B", "C", "auto"]


# --- project.yaml -----------------------------------------------------------------------------
class ProjectFile(Model):
    schema_version: str
    name: str
    subject_class: str
    template_id: str
    capture_mode: CaptureMode = "auto"
    capture_set: str | None = Field(default=None, description="Subset of sources.yaml to use")
    example_status: Literal["ready", "missing_data"] = "ready"
    media_dir: str | None = Field(default=None, description="Folder holding media and truth files")
    detector: str = "auto"
    seed: int = 0
    params: dict[str, Any] = Field(default_factory=dict, description="Overrides of step parameters")


# --- requirements.yaml ------------------------------------------------------------------------
class MediaRights(Model):
    owner: str | None = None
    licence: str | None = None
    consent: str | None = Field(
        default=None,
        description="Statement of the person visible in the footage agreeing to appear in published clips",
    )


class Requirements(Model):
    schema_version: str
    intended_function: str | None = None
    motion_intent: str | None = None
    target_scale: dict[str, Q] = Field(
        default_factory=dict, description="Named target dimensions of the robot"
    )
    known_dimensions: dict[str, Q] = Field(
        default_factory=dict, description="Dimensions of the subject, by hand or declared"
    )
    standing_landmarks: dict[str, Q] = Field(
        default_factory=dict,
        description="Landmarks of the subject standing, side on: [forward_m, height_m] each, from one source",
    )
    mass_kg: Q | None = None
    # Design targets recorded before step 1. Steps 1 to 3 do not use them; they are kept for the
    # later steps of the pipeline. Unknown stays null, never zero.
    payload_kg: Q | None = None
    desired_speed_m_s: Q | None = None
    environment: str | None = Field(default=None, description="Where the robot is meant to work")
    permitted_dof: int | None = Field(
        default=None, description="Most actuated degrees of freedom allowed"
    )
    manufacturing_method: str | None = None
    cost_budget: str | None = Field(default=None, description="Amount and currency")
    available_hardware: list[str] = Field(default_factory=list)
    acceptance_criteria: list[str] = Field(default_factory=list)
    media_rights: MediaRights = Field(default_factory=MediaRights)
    assumptions: list[str] = Field(default_factory=list)
    unknowns: list[str] = Field(default_factory=list)


# --- sources.yaml -----------------------------------------------------------------------------
class Source(Model):
    file: str
    view: str = Field(description="View label: side_left, front, top, ... or free text")
    azimuth_deg: float | None = Field(default=None, description="Nominal, for free-text labels")
    elevation_deg: float | None = None
    owner: str | None
    licence: str | None
    origin: Origin | None
    capture_set: str | None = None
    tool: str | None = Field(default=None, description="Generator and model version, if AI-made")
    tool_terms: str | None = None
    prompt: str | None = None
    fps: float | None = None
    t0_s: float | None = Field(default=None, description="Start time on the shared timeline")
    notes: str | None = None
    sidecar: str | None = None
    public_safe: bool = Field(
        default=False,
        description="The file may be published as it is: nobody is visible, or everyone visible is masked or has agreed",
    )
    consent: str | None = Field(
        default=None,
        description="Who is visible in the published file and their agreement to appear",
    )


class Sources(Model):
    schema_version: str
    sources: list[Source]
    calibration: str | None = Field(default=None, description="Calibration file for mode B")


# --- capture.json -----------------------------------------------------------------------------
class CaptureView(Model):
    view: str
    file: str
    origin: Origin
    provenance: Provenance
    azimuth_deg: float | None
    elevation_deg: float | None
    factor: float = Field(description="Provenance factor used as fusion weight")
    fps: float | None
    t0_s: float | None
    passes: list[str] = Field(default_factory=list)


class Capture(Model):
    meta: Meta
    mode: Literal["A", "B", "C"]
    detector: str
    calibration: str | None
    provenance: Provenance = Field(description="Weakest provenance among the views")
    views: list[CaptureView]


# --- cameras.json -----------------------------------------------------------------------------
class CameraRecord(Model):
    view: str
    model: Literal["scaled_orthographic", "pinhole"]
    how: Literal["calibrated", "given", "nominal", "refined"]
    rotation: list[list[float]] = Field(description="World to camera, rows right/down/forward")
    translation_m: list[float] | None = None
    focal_px: float | None = None
    principal_px: list[float] | None = None
    scale: float | None = Field(default=None, description="Image units per model unit")
    offset: list[float] | None = None
    azimuth_deg: float
    elevation_deg: float
    phase_shift_cycle: float | None = None
    weight: float = Field(description="Fusion weight factor after provenance and gates")
    provenance: Provenance
    confidence: float
    reprojection_rms: float | None = Field(default=None, description="Share of body length")
    flags: list[str] = Field(default_factory=list)


class Cameras(Model):
    meta: Meta
    mode: Literal["A", "B", "C"]
    unit: str
    cameras: list[CameraRecord]


# --- skeleton.json ----------------------------------------------------------------------------
class SkeletonJoint(Model):
    id: str
    link: str = Field(description="Link the keypoint is rigidly attached to")
    present: bool
    rest_position_m: Q = Field(description="Rest pose in the root frame")


class SkeletonLink(Model):
    id: str
    parent: str | None
    origin: str | None = Field(description="Keypoint where the link meets its parent")
    tip: str | None
    points: list[str] = Field(default_factory=list)
    joint: str | None = Field(default=None, description="Id of the joint to the parent")
    expected_type: JointType | None = None
    merged_from: list[str] = Field(default_factory=list)
    length_m: Q | None = None
    radius_m: Q | None = None


class SkeletonSegment(Model):
    id: str
    link: str = Field(description="Link this bar is rigid with")
    between: list[str] = Field(description="The two keypoints it joins")
    length_m: Q


class TopologyAlternative(Model):
    id: str
    description: str
    prior: float
    selected: bool


class Skeleton(Model):
    meta: Meta
    subject_class: str
    template_id: str
    unit: str = "m"
    scale: Q = Field(description="Metres per body length")
    scale_source: str
    reference_length_m: Q
    joints: list[SkeletonJoint]
    links: list[SkeletonLink]
    absent: list[str] = Field(default_factory=list)
    segments: list[SkeletonSegment] = Field(
        default_factory=list, description="Rigid bars inside a link (shoulder blade, pelvis, spine)"
    )
    rest_source: str | None = Field(
        default=None, description="Where the standing pose comes from when it was measured"
    )
    symmetry: list[dict[str, Any]] = Field(default_factory=list)
    alternatives: list[TopologyAlternative] = Field(default_factory=list)


# --- motion.json / gait.json ------------------------------------------------------------------
class ViewTiming(Model):
    view: str
    file: str
    fps: float
    cycle_start_s: float
    period_s: float
    cycles: float
    phase_shift_cycle: float
    provenance: Provenance


class MotionMeta(Model):
    meta: Meta
    mode: Literal["A", "B", "C"]
    samples: int
    unit: str = "m"
    joints: list[str]
    links: list[str]
    arrays: dict[str, str] = Field(description="Array name in motion.npz -> meaning and shape")
    provenance_codes: dict[str, int]
    components: dict[str, dict[str, Any]] = Field(
        description="Per joint: provenance of x/y/z, confidence, contributing views"
    )
    views: list[ViewTiming]
    ik_residual_m: Q
    has_time_series: bool
    not_observed: list[str] = Field(
        default_factory=list,
        description="Links held in the standing pose: not fitted, not animated",
    )
    not_observed_reasons: dict[str, str] = Field(default_factory=dict)


class FootGait(Model):
    duty_factor: Q
    touchdown_cycle: Q
    liftoff_cycle: Q
    phase_offset_cycle: Q
    slip_m: Q


class Gait(Model):
    meta: Meta
    period_s: Q
    stride_length_m: Q
    speed_m_s: Q
    reference_foot: str
    feet: dict[str, FootGait]
    samples: int
    contact: dict[str, list[int]] = Field(description="Per foot, 1 while in stance, per sample")
    contact_confidence: dict[str, list[float]]


# --- kinematic_graph.json ---------------------------------------------------------------------
class Coordinate(Model):
    id: str
    axis_parent: list[float] = Field(description="Unit axis in the parent link frame")
    axis_child: list[float] = Field(description="Unit axis in the child link frame")
    observed_range_deg: list[float] = Field(description="Lowest and highest angle seen")
    trajectory_deg: list[float]
    confidence: float
    provenance: Provenance
    axis_spread_deg: float | None = None
    neutral_deg: float | None = Field(
        default=None, description="Angle held when the joint is not observed"
    )


class Candidate(Model):
    model: JointType
    dof: int
    residual_deg: float
    score: float
    prior: float
    coordinates: list[Coordinate] = Field(default_factory=list)
    home: list[float] | None = Field(default=None, description="Fixed child rotation (rotvec)")
    degenerate: bool = Field(
        default=False,
        description="One coordinate does not move: a simpler model covers this one, and its spare "
        "axis is arbitrary, so no parameters are stored",
    )


class GraphJoint(Model):
    id: str
    parent: str
    child: str
    type: JointType
    origin_m: list[float] = Field(description="Position in the parent link frame, rest pose")
    home: list[float] = Field(description="Child rotation at zero coordinates (rotvec)")
    coordinates: list[Coordinate]
    confidence: float
    provenance: Provenance
    residual_deg: float
    margin: float | None = Field(description="Score gap to the runner-up")
    reason: str
    candidates: list[Candidate]
    ambiguous: bool
    observed: bool = Field(
        default=True, description="False: not fitted and not animated, held in the standing pose"
    )
    observed_note: str | None = None


class GraphLink(Model):
    id: str
    parent: str | None
    tip_m: list[float] | None = Field(description="Tip position in the link frame")
    points_m: dict[str, list[float]] = Field(default_factory=dict)
    length_m: float | None
    radius_m: float | None
    provenance: Provenance
    confidence: float
    credibility: float = Field(description="Share of its quantities that are observed or measured")


class Ambiguity(Model):
    joint: str
    parameter: str
    reason: Literal[
        "small_range",
        "synthetic_only",
        "bootstrap_spread",
        "close_alternative",
        "unobserved_axis",
        "unstable_type",
    ]
    detail: str


class KinematicGraph(Model):
    meta: Meta
    unit: str = "m"
    root: str
    root_trajectory: dict[str, list[list[float]]] = Field(
        description="Root position (m) and rotation vector per sample; stride added per cycle"
    )
    stride_m: list[float]
    links: list[GraphLink]
    joints: list[GraphJoint]
    dof: int
    ambiguities: list[Ambiguity]
    validation: dict[str, Any]
    workspace: dict[str, Any]


class Loops(Model):
    meta: Meta
    loops: list[dict[str, Any]] = Field(default_factory=list)
    note: str


# --- signatures.json --------------------------------------------------------------------------
class PathSignature(Model):
    kind: Literal["path_3d"] = "path_3d"
    plane_origin_m: list[float]
    plane_u: list[float]
    plane_v: list[float]
    plane_normal: list[float]
    planarity: float = Field(description="Out-of-plane RMS over in-plane size")
    size_m: float
    descriptor: list[float]
    provenance: Provenance
    confidence: float


class ProfileSignature(Model):
    kind: Literal["profile_1d"] = "profile_1d"
    range_deg: float
    descriptor: list[float]
    provenance: Provenance
    confidence: float


class Signatures(Model):
    meta: Meta
    library: dict[str, str] = Field(description="Package, version and commit of the format")
    paths: dict[str, PathSignature]
    profiles: dict[str, ProfileSignature]
    motion_signature: dict[str, Any] = Field(description="The same content in the library layout")


# --- shell.json -------------------------------------------------------------------------------
class Cover(Model):
    id: str
    link: str
    kind: Literal[
        "head",
        "trunk",
        "limb",
        "segment",
        "housing",
        "gimbal",
        "axis_mark",
        "actuator",
        "sensor",
        "foot_pad",
    ]
    part: str = Field(description="Kit part that made it (biomimicry.shell.kit)")
    joint: str | None = Field(
        default=None, description="Joint it is built on, for housings and actuators"
    )
    effector: str | None = Field(
        default=None, description="End effector it sits under, for foot pads"
    )
    stage: int = Field(default=1, description="Explode stage: 1 covers, 2 housings")
    scale: float = Field(
        default=1.0,
        description="Share of its nominal size left after fitting it into the clearance",
    )
    node: str = Field(description="Mesh node in shell.glb")
    status: Literal["concept"] = "concept"
    mass_role: Literal["none"] = "none"
    collision_role: Literal["none"] = "none"
    provenance: Provenance = Provenance.designed
    confidence: float = 0.0
    explode: list[float] = Field(
        description="View-only offset direction times distance, link frame"
    )
    trimmed_m: list[float] = Field(default_factory=lambda: [0.0, 0.0])
    overlaps: list[str] = Field(default_factory=list)


class Shell(Model):
    meta: Meta
    status: Literal["concept"] = "concept"
    note: str
    covers: list[Cover]
    clearance_m: float | None = Field(
        default=None, description="Clearance asked between parts that are not joined"
    )
    smallest_gap_m: float | None = Field(
        default=None, description="Smallest gap left over the cycle; negative when parts touch"
    )
    overlap_pairs: list[dict[str, Any]] = Field(
        default_factory=list, description="Exceptions: parts that still touch, with the phase"
    )


# --- report.json / runs -----------------------------------------------------------------------
class StepReport(Model):
    step: str
    title: str
    status: Status
    gates: list[Gate] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    numbers: dict[str, Any] = Field(default_factory=dict)
    research_only: list[str] = Field(default_factory=list)
    seconds: float | None = None

    @model_validator(mode="after")
    def _failed_gate_shows(self) -> StepReport:
        return self


class Report(Model):
    schema_version: str
    project: str
    mode: str | None
    status: Status
    steps: list[StepReport]
    blocking_failures: list[str]
    missed: list[str]
    research_only_components: list[dict[str, str]]
    wording: str


class RunRecord(Model):
    schema_version: str
    id: str
    command: str
    params: dict[str, Any]
    seed: int
    versions: dict[str, str]
    steps: dict[str, dict[str, Any]]
    status: Status


FILE_MODELS: dict[str, type[Model]] = {
    "project": ProjectFile,
    "requirements": Requirements,
    "sources": Sources,
    "capture": Capture,
    "cameras": Cameras,
    "skeleton": Skeleton,
    "motion": MotionMeta,
    "gait": Gait,
    "kinematic_graph": KinematicGraph,
    "loops": Loops,
    "signatures": Signatures,
    "shell": Shell,
    "report": Report,
    "run": RunRecord,
}
