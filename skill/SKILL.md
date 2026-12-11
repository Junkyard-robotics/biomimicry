---
name: junkyard-biomimicry
description: Turn videos of a walking animal into a kinematic model (joint types, axes, ranges, MJCF/URDF) and an offline showcase with the jy-bio command line. Use when asked to analyse gait videos, build or query a kinematic model from media, or compare joint models.
---

# Junkyard Biomimicry: media to kinematics

Every command takes `--json` and returns `status`, `artefacts`, numbers and `warnings`. Statuses are `ok`,
`failed_validation`, `missing_data`, `not_run`, `not_available`. Exit code 0 means `ok`.

## The loop

1. **Init.** `jy-bio init <project> --media <folder>`. The folder holds the clips and, ideally, a
   `sources.yaml`. For an example with several capture sets add `--set <id>`.
2. **Label the views.** Each clip needs a view label in `sources.yaml`: `side_left`, `side_right`, `front`,
   `rear`, `front_quarter_left`, `front_quarter_right`, `rear_quarter_left`, `rear_quarter_right`, `top`.
   Left and right are the subject's own. If a clip was found without a `sources.yaml`, init guesses labels
   from file names and warns: fill `owner`, `licence` and `origin` (`filmed`, `ai_generated`, `rendered`)
   before running. Never guess an origin: AI-generated clips must be marked, because everything derived
   from them is tagged `synthetic`.
3. **Run.** `jy-bio run <project>`. Only stale steps run. Stop early with `--until s2d`. On filmed footage with no known answer, `--past-gates` goes on after a missed blocking gate; the miss stays in every report and the status stays `failed_validation`.
4. **Read the report.** `jy-bio status <project>`, then `report.md`. Look at blocking gates first, then at
   the gates marked MISSED.
5. **Read the ambiguities.** `jy-bio query <project> ambiguities`. Each entry names a joint, a parameter and
   a reason (`close_alternative`, `bootstrap_spread`, `small_range`, `unobserved_axis`, `synthetic_only`).
6. **Try alternatives.** `jy-bio compare <project> --alt <joint>=<hinge|universal|ball|fixed>` returns the
   residual of both models and the downstream error at the feet, without changing the project. To adopt
   one: `jy-bio set <project> params.kinematics.alternatives.<joint> <model>` and run again.
7. **Verify.** `jy-bio verify <project>` runs every gate and rewrites the report.
8. **View.** `jy-bio view <project> --check` builds `view/index.html`, checks it headlessly and writes
   screenshots and a contact sheet. **Look at `view/contact_sheet.jpg` before reporting success**: the
   white (step 2) and green (fitted model) skeletons must sit on the subject in every view.

## Asking questions

```sh
jy-bio query <project> joints                # type, confidence, provenance, observed range per joint
jy-bio query <project> joint <id>            # axes, candidates with residuals, reason
jy-bio query <project> trajectory <id>       # a joint coordinate (degrees) or a keypoint (metres)
jy-bio query <project> gait                  # period, stride, speed, duty factors, contacts
jy-bio query <project> signatures            # foot paths and joint profiles in the library's format
jy-bio fk <project> --phase 0.25 --angles knee_joint_l:0=35
jy-bio ik <project> --foot <end effector> --target x y z
jy-bio export <project> mjcf|urdf|bvh|glb|obj|csv|signatures
```

## When to stop and report

- `missing_data`: clips, calibration or a detector are missing. Say exactly what is missing (the warning
  names it). Do not substitute other data.
- A blocking gate fails after one sensible retry (relabelled view, removed bad clip). Report the gate, its
  value and threshold.
- A view is down-weighted for disagreeing with the others: report it; consider running without it.
- The detector is not installed: set `JY_BIO_DLC_PYTHON` to an interpreter with DeepLabCut 3, or provide
  keypoints in `keypoints_in/<clip>.npz`. The detector's weights are for research use only and every report
  that used them says so.

## Words to use

Say "estimated", "fitted", "computed". Do not say "validated" or "measured" unless the provenance is
`measured`. Do not call an observed range a limit. Always pass on the provenance: a result built on
AI-generated or template data is `synthetic`.
