# Roadmap

Each release adds precision or breadth behind the v1 interfaces: the project folder, the step graph and the
command line stay as they are.

| Release | Adds |
|---|---|
| **v1** | Requirements capture and steps 1 to 3; single view, calibrated multi-view and unsynchronised multi-view; the quadruped template; two synthetic examples with a known answer and the dog example folder; the offline showcase |
| **v1.1 Precision** | Filmed multi-view of the dog (two or three phones) replacing AI-generated views; monocular 3D rotations through an adapter; spine, neck and tail as chains; a sliding shoulder-blade model; bootstrap uncertainty drawn in the viewer; our own keypoint model (first rebuild) |
| **v1.2 More motions and examples** | Trot, turn, sit and non-periodic motions (a time-series path without phase alignment); more dogs and quadruped species; a local interactive workbench; an MCP server over the same functions as the command line |
| **v1.3 Breadth** | Imported character rigs (FBX, GLB); biped and hexapod subject configs; machines with one to three joints from point tracks; a single-image mesh route |
| **Steps 1 to 3, public release** | A published benchmark (synthetic and filmed), a curated gallery, documentation |
| **Step 4 onward** | Motor-count reduction and mechanism selection from the step 3 signatures through the library's motion search; then bricks and CAD, structural mechanics and dynamics, electronics and control, manufacturing |
| **Optimisation** | Fewest actuators for a motion tolerance; link dimensions; mass and load co-optimisation |

Steps 4 to 8 are already registered in the step graph and answer `not_available`.

## Known gaps in v1 (see `docs/REVIEW_PACK.md` for numbers)

- The two axes of a two-axis joint are individually weakly determined when the second motion is small;
  the model reports this as low confidence and a wide spread, but the 10 degree target is missed in
  calibrated multi-view at low image resolution.
- Contact timing in single-view and calibrated modes passes with a thin margin.
- A single side view cannot see abduction; those joints are fitted as hinges and listed as ambiguous.
- Spine, neck and tail are single links.
