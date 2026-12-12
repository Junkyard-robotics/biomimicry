# Method

How videos of a moving subject become a kinematic model. Everything here is written by Junkyard; the
numbers it produces are **estimated, fitted or computed** from video. Nothing is a physical measurement
unless its provenance says `measured`.

## 1. Project folder

A project is a folder of files. Each file carries a schema version, the hashes of its inputs and the
versions of the tools that wrote it. JSON Schemas for every file are in `schemas/`.

| File | Written by | Holds |
|---|---|---|
| `project.yaml` | init | name, subject class, template, capture mode, parameters that differ from the defaults |
| `requirements.yaml` | step 0 | intended function, motion intent, target scale, known dimensions; unknowns as `null` |
| `sources.yaml` | step 0 | each clip: view label, owner, licence, origin (`filmed`, `ai_generated`, `rendered`) |
| `keypoints/<view>.npz` | step 2a | 2D keypoints per frame with confidence |
| `cycles/<view>.npz` | step 2b | one mean cycle per view, its spread, the phase of every frame |
| `cameras.json`, `fused.npz` | step 2c | per view: camera model, pose, scale, how obtained; the fused 3D cycle |
| `skeleton.json`, `body.glb` | step 1 | joint graph, bone lengths, rest pose, segment geometry bound to link ids |
| `motion.npz`, `motion.json`, `gait.json` | step 2d | positions and link rotations over the cycle, velocities, per-value confidence and provenance; period, duty factors, contacts |
| `kinematic_graph.json`, `kinematics.npz` | step 3 | links, joints (type, axes, observed range, confidence), candidates with residuals, ambiguities |
| `robot.mjcf`, `robot.urdf`, `loops.json`, `export/motion.bvh`, `export/motion.glb`, `export/joint_angles.csv` | step 3 | simulation models and the motion of the fitted graph (the glTF plays one looped cycle with the root in place) |
| `export/body.obj` | step 1 | the body segments in the rest pose, one group per link |
| `signatures.json` | step 3 | foot paths and joint profiles in the library's signature format |
| `shell.json` | shell | the shell layer, kept in the schema and empty: a robot shell is a later stage |
| `report.md`, `report.json`, `reports/` | every step | gates, residuals, thresholds, research-only components used |
| `runs/<id>.json` | runner | parameters, seeds, versions, timings, status |

**Provenance.** Every quantity and part carries one of `observed` (from filmed video), `inferred` (fitted
or lifted), `synthetic` (from AI-generated, rendered or template data), `measured` (by hand or instrument),
`designed`, `simulated`, and a confidence in [0, 1]. A value computed from several inputs takes the weakest
provenance among them. Unknown is `null`, never 0.

**Statuses.** Every step and gate is `ok`, `failed_validation`, `missing_data`, `not_run` or
`not_available`. A step runs only when its inputs changed: its input hash covers the files it reads, the
parameters it uses and the code version. Editing a parameter makes exactly its dependants stale.

**Subjects.** `subjects/<class>.yaml` holds everything that depends on the kind of subject: template
skeleton, hierarchy, expected joint types (used as priors), keypoint names per detector, symmetry pairs,
end effectors, the signals that define the motion phase, cover styles. No such value lives in the code.

## 2. Capture modes

| Mode | Input | 3D comes from |
|---|---|---|
| A | one view | the view plane, plus the template for depth |
| B | several synchronised views with known cameras | triangulation frame by frame |
| C | several views filmed or generated separately, cameras unknown | one shared cycle: phase alignment, then cameras and 3D solved together |

Frame: x forward, y to the subject's left, z up. The subject is studied walking in place; the ground moves.

## 3. Step 2a: keypoints

A detector adapter returns 2D points per frame with a confidence. Points under the threshold are dropped,
short gaps are bridged, tracks are smoothed with a short window. Detector output is cached by the hash of
the video. The synthetic examples use projections of the known answer with pixel noise instead.

## 4. Step 2b: one cycle per view

1. Each frame is normalised: the centre of the trunk points is removed and the size divided out, so the
   subject can drift in the frame or change size (as AI-generated clips do).
2. The period is the strongest peak of the autocorrelation of the phase signals named in the subject config,
   refined to a fraction of a frame.
3. Every frame gets a phase from the analytic signal of the phase signals. The phase is then sharpened by
   matching each frame to the cycle template it produced, which absorbs changes of speed within a clip.
4. The mean cycle is resampled at 64 phases; the spread across cycles is kept, and so are the single
   cycles, for the bootstrap of step 3.

## 5. Step 2c: cameras and triangulation

All modes share one core: a linear multi-view triangulation weighted by confidence and by the provenance
of each view (a filmed view counts fully, an AI-generated one less).

**Mode B.** Cameras come from the calibration file. Views are resampled onto a common time line and
triangulated frame by frame; the cycle is then cut out of the 3D series.

**Mode C.** Each view is a scaled-orthographic camera with one perspective term. Its rotation starts from
its view label (`side_left`, `front`, ...). The unknowns are the camera rotations, scales and offsets, a
phase shift per view and the 3D cycle; the solver alternates between triangulating the cycle and refining
the cameras, minimising

- the reprojection error of every view, with a robust loss,
- the change of each bone's length over the cycle,
- the difference between left and right bone lengths,
- a weak pull towards the template proportions and towards each label's nominal direction.

A view whose bone lengths disagree with the others by more than 15 % is down-weighted and named in the
report. The uncertainty of each fused point is the disagreement between views divided by the square root of
the effective number of views.

**Mode A.** The view plane gives two coordinates; the third comes from the template (the lateral offset of
each limb). Everything that depends on the template is tagged `synthetic`, and out-of-plane motion is listed
as not observable.

## 6. Step 1: skeleton and body

Bone lengths are medians over the cycle. Scale comes, in order of preference, from a calibration, from
hand-measured link lengths, from another known dimension in the requirements, or from the template default
(which is then tagged `synthetic`). A link whose length was measured by hand takes that length, tagged
`measured`; the scale is then the median of measured over estimated length across those links, so that the
motion data and the skeleton agree, and any other measured dimension is compared with the estimate in the
report instead of being used.
Segment radii are estimated from the silhouette width across each bone in the videos, with the template as
fallback and the opposite side as a second source. `body.glb` holds one lofted segment per link.

## 7. Step 2d: motion and gait

**Rigid skeleton.** The fused points are tracked by a MuJoCo model of the skeleton (a free root, a ball
joint per link, a site per keypoint) with [mink](https://github.com/kevinzakka/mink): position tasks on the
keypoints, strong position tasks that hold each stance foot on its planted point, and a weak posture task
that keeps the roll about each bone near the rest pose where the points do not show it. The positions
written by this step are those of the rigid skeleton, so bone lengths are constant by construction and a
planted foot does not slide. No joint type is assumed here. The rule of the first release (below) remains
as `params.motion.solver: geometric`, and still gives the two uncertainties of each link frame.

**Link frames (uncertainties, and the `geometric` solver).** The trunk frame is the rigid fit of the
template trunk points to the estimated ones. For a limb link, the bone gives the direction; the roll about
the bone comes from the plane of the limb (the normals of the bends at both ends, weighted by the squared
sine of the bend, since a straight limb defines no plane). Each frame carries two uncertainties: direction
and roll.

**Gait.** A foot is planted while it is low and slow in the world frame, with hysteresis so that a stance
is not broken into pieces. The trunk's forward speed is recovered from the planted feet. Touch-down and
lift-off times are found on the foot's speed ramp at 10 % and 20 % of its peak speed, extrapolated to zero,
which is more stable than thresholding position. From these: period, stride length, speed, duty factors,
phase offsets and the contact timeline.

## 8. Step 3: kinematic identification

**Joint models.** For each joint, the rotation of the child link relative to its parent over the cycle,
`Q(t)`, is fitted by `A · E(q(t)) · B` with fixed rotations `A`, `B` and a model `E` with 0, 1, 2 or 3
coordinates: fixed, hinge, universal (two crossing axes) or ball. Residuals are whitened by the two
uncertainties of the link frame, so a rotation about the bone that the data cannot see does not vote.

**Scores.** Every model is scored by an information criterion: the whitened misfit plus a cost per
parameter, with equal priors. The number of harmonics each coordinate needs is chosen by the same criterion.
A model with a coordinate that does not move is the simpler model in disguise and is marked degenerate.
Every candidate is kept in the file with its residual and score.

**Type: anatomy first.** The joint starts as the type the subject config expects. The single cycles are
resampled (bootstrap) with the cameras held fixed and every model is refitted on each resample. The
expected type is replaced only by a model with more degrees of freedom that has the best score in at least
90 % of the resamples and beats it by a median margin of 20 (`replace_share`, `replace_margin`). A poorer
model that scores better because a coordinate moves little is listed as the runner-up, not chosen. When the
expected type has a coordinate that a single camera cannot see, or that does not move at all, the richest
model below it stands in, and the joint says so.

**Observability and stability.** The spread of each axis over the resamples is its uncertainty. The whole
identification is then rerun 20 times with the fused points perturbed by their own noise: the type rule
applied to those runs must give the same type for every joint (blocking gate), and the axes should move by
no more than three times their reported spread (reported gate). A joint is listed as ambiguous, with the
reason, when the best two models are close, when an axis spreads widely, when a coordinate moves only a few
degrees, when the capture mode cannot see it, when its type changes under noise, or when all its sources
are synthetic.

**Why the two axes of a two-axis joint are hard.** For small angles, a rotation about axis 1 followed by one
about axis 2 is almost a single rotation about a combination of the two. The data then fixes the plane the
two axes span better than each axis in it. The report gives both numbers.

**The model.** The chosen joints form a tree of revolute coordinates under a free root. Inverse kinematics
(mink again, on the exported MuJoCo model) refits the coordinates to the step 2 positions, the result is low-passed, and the foot paths of the model
are compared with those of step 2. Observed ranges are what this cycle shows; they are not joint limits and
are exported as none.

**Exports.** MJCF (checked by loading it in MuJoCo and replaying the motion with position servos; gravity
and contacts off, because this is a kinematic check), URDF with continuous joints (checked in Pinocchio),
BVH, GLB, and motion signatures computed with the library's own functions.

## 9. Shell layer (empty)

A robot shell is a later stage. Generating one from the skeleton (a kit of parts placed on the links and
sized by clearance) is abandoned: it hid the kinematic model without adding information. The `shell` step
still runs and writes `shell.json`, so that the schema and the step graph keep their place for a designed
shell, but the file holds no part and there is no `shell.glb`. The kit code stays in `biomimicry/shell/`,
unused by the pipeline.

## 10. Showcase

One offline HTML file per project. It shows three stages (geometry, motion, kinematics). At the third
stage the drawing is the kinematic model itself:

| Drawn | Read from | Rule |
|---|---|---|
| Bar | `kinematic_graph.json`, link `tip_m` | from the joint that carries the link to its tip, so the bar is as long as the link; the section and the milled pocket are drawing choices |
| Trunk frame | root link `points_m` | a cross-member between each left and right mount, a spine through the midline points and the middles of the cross-members |
| Bearing | joint coordinate `axis_child` | a short cylinder on the fitted axis; the ring carries the colour of the axis provenance; further coordinates of a joint nest inside the first; a joint without a coordinate is a bolted plate |
| Range arc | coordinate `observed_range_deg` | the sector the child bar sweeps over the observed range (never a limit) |
| Foot path, contact pad | fitted model and `gait.json` | the path of each foot over the cycle; the pad lights while the gait file says the foot is on the ground |

The headless check `model_drawn` compares every bar length and bearing axis on the page with the file.

A joint that the model file flags `observed: false` is drawn ghosted and held still at its neutral angle
(`neutral_deg` of the coordinate when given, zero otherwise); its link, its axis marks and its range arc
follow the same rule, and the panel and the part list say "not observed". The page never animates it.

Rules the page keeps:

- every number on a panel is read from the project files when the page is built; the page computes only
  forward kinematics for display;
- every part and quantity shows its provenance badge; a joint's confidence sets the thickness and opacity of
  its axes; an ambiguous joint offers its alternative model in a menu;
- a scale bar and the target robot size are always visible; each link shows the share of its quantities
  that are observed or measured;
- the page states that the robot shell is a later stage;
- the page makes no network request, and nothing done in it changes the project.

The page follows the interface conventions of Teardown (MIT; no Teardown code is included): the 3D stage
fills the window and square hairline panels float over it. On the left, the stage, the drawing mode of the
model (solid, ghost, hidden) and a list of every bar and bearing (a click selects and isolates it). On the
right, live numbers: status (gates missed), gait, model, the selected joint or part, evidence (views,
complete cycles, camera fit). At the bottom, the phase transport, the source videos with their keypoints
and the contact and angle tracks. Lighting is a soft studio set built in the page (a key light with a
ground shadow, and an environment for the metal rendered once from three light panels). The tour starts
when the page opens; a click, a wheel or a key takes over and keeps the state, the chip then offers to
resume, and 25 s without input resumes it. The theme is light, with a dark option; the theme is a view
state.

## 11. Measured standing pose, unobserved links, and looking before publishing

**Standing photo.** `jy-bio measure-photo <landmarks.yaml>` turns landmarks marked on a side photo with a
scale into lengths and heights, and draws an annotated copy for a person to check. One photo gives one
plane: the scale applies at the depth of the stick, and a ground-plane perspective model (assumed horizon
row and focal length, each with a range) corrects for the part of the body that stands nearer or farther.
Every value carries the uncertainty that follows from those ranges and from the landmark placement error.
The values go into `requirements.yaml` as `known_dimensions` and `standing_landmarks`, provenance
`measured`, input `photo`.

**Subject variant.** `quadruped_landmarks` extends `quadruped` with the withers, the front of the chest and
the back of the rump as trunk points, and with the shoulder blade, pelvis and spine as rigid bars of the
trunk (`segments`). With `standing_landmarks`, step 1 takes every link length and the rest pose from the
photo and step 2a places the shoulder and hip joints as fixed points of the trunk frame (tail base to
withers) instead of fitting them. Blocking gate `standing_pose`: withers height, hip joint height and
chest-to-rump length of the skeleton within 3 % of the photo.

**Softer motion fit.** A stance foot is pinned only where its contact confidence reaches
`motion.stance_min_confidence`; `motion.smooth_cost` holds the solve near a low-passed copy of itself
(`motion.smooth_harmonics`). Step 2d reports the residual per keypoint in metres, the share of stance
samples that were pinned, and the reprojection of the fitted model onto the detected keypoints per view.
One view, in any capture mode, uses the single-view lift: depth comes from the template.

**Not observed.** Links listed in `motion.not_observed`, and links whose tip keypoint has a mean
confidence under `motion.observed_min_confidence`, get no weight in the fit, stay in the standing pose,
become fixed joints in the model with `observed: false`, and are drawn ghosted. The data may replace an
anatomical joint type only from `kinematics.type_cycles` pooled cycles.

**Optional backbone.** `fusion.backbone: mocapanything` replaces the lifted cycle with the backbone's 3D
output per pass, pulled toward the detected 2D keypoints, turned into the walking frame and pooled by gait
phase. It is a research-only path: the backbone is non-commercial and its dog reference skeleton cannot be
redistributed, and the report says so.

**Look before publishing.** `jy-bio look <project> --with "<label>=<project or walk file>"` renders the
walk as sticks from the side, front and top, at normal speed and four times slower, next to the source
clip, and writes an eight-phase sheet. `examples/<name>/look.yaml` records who looked, the verdict
(`not_worse` or `worse`) and a signature of the walk; `examples/<name>/published_walk.npz` holds the walk
of the published page for the next comparison. The site build lists a filmed example last and labels it
"work in progress" while it misses a blocking gate or has no current look, and withholds its page when
the verdict is `worse`. A run that passes its gates and looks wrong is a failed run.

## 12. Command line

```text
jy-bio init <project> --media <folder> [--set <id>] [--subject quadruped]
jy-bio run <project> [--until s3] [--past-gates]         only stale steps run
jy-bio status <project>
jy-bio query <project> joints | joint <id> | trajectory <id> | gait | ambiguities | signatures
jy-bio set <project> <path> <value>       dependants go stale
jy-bio fk <project> [--phase p] [--angles id=deg ...]
jy-bio ik <project> --foot <id> --target x y z [--phase p]
jy-bio compare <project> --alt <joint>=<model>
jy-bio look <project> [--with <label>=<project>] [--out file.mp4]
jy-bio measure-photo <landmarks.yaml> [--photo file]
jy-bio export <project> mjcf | urdf | bvh | glb | obj | csv | signatures
jy-bio view <project> [--check] [--film]
jy-bio verify <project>
jy-bio synth <example folder>
```

Every command accepts `--json` and returns status, artefact paths, numbers and warnings. The Python
functions in `biomimicry.api` are the same ones.
