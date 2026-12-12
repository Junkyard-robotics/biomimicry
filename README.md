# Junkyard Biomimicry

From videos of a moving subject to a queryable kinematic model and an interactive showcase.

Give it one or several clips of an animal walking. It returns a project folder with a skeleton, the motion
over one gait cycle, a kinematic graph (joint types, axes, observed ranges, each with a confidence and a
provenance), simulation files (MJCF, URDF), motion signatures, a report of every check, and one offline
HTML page that shows the fitted kinematic model as bars and bearings, in sync with the source videos.

All numbers are **estimated, fitted or computed** from video. Nothing is a physical measurement unless its
provenance says so, and observed ranges are not joint limits.

## Quick start

```sh
uv sync
uv run playwright install chromium        # only for renders, viewer checks and films

uv run jy-bio init build/projects/demo --media examples/synth_dog --set c
uv run jy-bio run build/projects/demo
uv run jy-bio verify build/projects/demo
uv run jy-bio view build/projects/demo    # writes build/projects/demo/view/index.html
```

Then ask it things:

```sh
uv run jy-bio query build/projects/demo joints
uv run jy-bio query build/projects/demo ambiguities
uv run jy-bio compare build/projects/demo --alt shoulder_joint_l=hinge
uv run jy-bio ik build/projects/demo --foot fore_paw_l --target 0.15 0.08 0.02
uv run jy-bio export build/projects/demo mjcf
```

Every command takes `--json`. `make e2e` runs every example end to end.

## Capture modes

| Mode | You have | What you get |
|---|---|---|
| A | one side view | sagittal motion; depth from the template, tagged `synthetic` |
| B | several synchronised, calibrated views | 3D per frame |
| C | several separate views, cameras unknown (including AI-generated views) | one shared 3D cycle; cameras and phase solved together |

## Examples

| Folder | What it is |
|---|---|
| `examples/synth_dog` | rendered quadruped with a known answer, template proportions; sets a, b, c |
| `examples/synth_longleg` | other proportions, gait timing and cameras; same code, same thresholds |
| `examples/dog` | the first real example; waiting for its clips (see `examples/dog/media/README.md`) |

To add your own: a folder with the clips and a `sources.yaml` naming each clip's view, owner, licence and
origin. Nothing else is needed for a subject of an existing class.

## How it works

`docs/method.md` describes each step; `docs/verification.md` the checks and thresholds;
`docs/ROADMAP.md` what comes next; `skill/SKILL.md` teaches an agent the loop.

## Honest limits of v1

- Quadruped walking only; spine, neck and tail are single links.
- A single side view cannot see abduction.
- The two axes of a two-axis joint are individually uncertain when the second motion is small. The model
  says so (confidence, spread, ambiguity list) instead of guessing silently.
- The robot shell is a later stage: the shell layer exists in the files and is empty.
- No mechanism, CAD or physics yet: steps 4 to 8 are registered and answer `not_available`.

## Licence

Code: Apache-2.0 (`LICENSE`). Data, examples and documentation: CC BY 4.0 (`LICENSE-DATA`). Dependencies
and research-only components: `docs/licences.md`, `docs/rights_register.md`. No model weights are stored
in this repository.
