# Roadmap

Each release adds precision or breadth behind the v1 interfaces: the project folder, the step graph and the
command line stay as they are.

| Release | Adds |
|---|---|
| **v1** | Requirements capture and steps 1 to 3; single view, calibrated multi-view and unsynchronised multi-view; the quadruped template; two synthetic examples with a known answer and the dog example folder; the offline showcase |
| **v1.1 Precision** | Filmed multi-view of the dog (two or three phones) replacing AI-generated views; monocular 3D rotations through an adapter; spine, neck and tail as chains; a sliding shoulder-blade model; bootstrap uncertainty drawn in the viewer; our own keypoint model (first rebuild): fine-tuned on 50 to 100 labelled frames of the dog footage, marking shoulder, elbow, carpus and hip, stifle, hock on each leg, so that no leg joint has to be placed by inference |
| **v1.2 More motions and examples** | Trot, turn, sit and non-periodic motions (a time-series path without phase alignment); more dogs and quadruped species; a local interactive workbench; an MCP server over the same functions as the command line |
| **v1.3 Breadth** | Imported character rigs (FBX, GLB); biped and hexapod subject configs; machines with one to three joints from point tracks; a single-image mesh route |
| **Steps 1 to 3, public release** | A published benchmark (synthetic and filmed), a curated gallery, documentation |
| **Step 4 onward** | Motor-count reduction and mechanism selection from the step 3 signatures through the library's motion search; then bricks and CAD, structural mechanics and dynamics, electronics and control, manufacturing |
| **Optimisation** | Fewest actuators for a motion tolerance; link dimensions; mass and load co-optimisation |

Steps 4 to 8 are already registered in the step graph and answer `not_available`.

## Known gaps in v1 (see `docs/REVIEW_PACK.md` for numbers)

- The two axes of a two-axis joint are recovered exactly from exact rotations, but an error of one to two
  degrees in the rotations of step 2 moves them by 7 to 16 degrees when the smaller range is 10 to 15
  degrees (`docs/verification.md`, "Two-axis joints"). The 10 degree target is missed in three of six
  synthetic projects. Closing it means better link rotations (more views, higher resolution, a sliding
  shoulder model), not a different fit.
- On real footage with the current detector, shoulders and hips are placed by inference and the dog misses
  seven gates (`docs/BLOCKED.md`).
- Byte-identical reruns do not hold for the outputs of the kinematics step (`docs/BLOCKED.md`).
- Contact timing in single-view and calibrated modes passes with a thin margin.
- A single side view cannot see abduction; those joints are fitted as hinges and listed as ambiguous.
- Spine, neck and tail are single links.

## Open against the architecture

The architecture document describes more than v1 builds for steps 1 to 3 and the visual layer. What is
still open, with where it is planned:

| Item of the architecture | State in v1 | Planned |
|---|---|---|
| Subjects: "simple articulated mechanisms" beside quadrupeds | quadrupeds only | v1.3 |
| Step 1 by segmentation, depth and shape estimation, with a choice of reconstruction back ends | a template scaled to the observations, radii from silhouettes; one back end | v1.3 (single-image mesh route) |
| Step 1: correct joints and edit the skeleton by hand | alternatives and parameters can be set (`jy-bio set`); joints cannot be moved by hand | v1.2 workbench |
| Step 3 in 3D: move a target and run inverse kinematics in the page | inverse kinematics from the command line (`jy-bio ik`); the page draws forward kinematics only, by design, so that every number shown comes from a file | v1.2 workbench (connected, not the offline page) |
| Project: branch and diff of revisions | parameters are edited in place and dependants invalidated; run records are kept; no branches | v1.2 |
| Split screen against a prior revision | split screen between stages; source videos beside the model | v1.2 |
| Long-running jobs with status and cancellation | a run is one blocking command with per-step progress | v1.2, with the MCP server |
| MCP interface | none | v1.2 |
| Nested explosion of a mechanism | not applicable before step 4 | step 4 |
| Public gallery that visitors can fork | a static index of the examples | public release |

Built since the first v1 pull requests, from the same document: an animated glTF of the fitted cycle
(`export/motion.glb`), the body as OBJ and the joint angles as CSV, locking a degree of freedom in the page,
and the design targets of the requirements capture (payload, speed, environment, permitted degrees of
freedom, manufacturing method, cost, hardware, acceptance criteria).
