# Review pack

For the review session. Everything below comes from `make e2e-check` on the two synthetic examples
(numbers from `build/e2e/*/reports/`). All values are estimated, fitted or computed; none is a physical
measurement.

## 1. What exists

- One command per stage (`jy-bio init | run | verify | view`) and `make e2e` for every example.
- Six synthetic projects (two subjects, three capture modes each): **every blocking gate passes on all six**,
  with one code base and one set of thresholds.
- An offline showcase page per project (1.6 to 1.8 MB), with the headless checks passing: no network
  request, no console error, every panel number equal to the project files (430 on `synth_dog-c`), badges on every selected part,
  hash unchanged by shell modes, tour runs.
- 45 tests, including the thirteen invariants (the rerun invariant is relaxed after the motion step, see section 5).
- The dog example on filmed footage: runs to the end and misses seven gates (see section 5).

## 2. Results

Columns are `<subject>-<capture set>`: a = one side view, b = four calibrated views, c = four separate
unsynchronised views. Shares are of body length, stride or cycle as the gate says; angles in degrees.

| Gate | dog-a | dog-b | dog-c | longleg-a | longleg-b | longleg-c | Threshold | Blocking |
|---|---|---|---|---|---|---|---|---|
| Bone length, worst leg bone | 0.019 | 0.005 | 0.024 | 0.025 | 0.004 | 0.037 | 0.10 (A) / 0.05 (B) / 0.08 (C) | yes |
| 3D position error, median | 0.035 | 0.008 | 0.014 | 0.075 | 0.008 | 0.011 | 0.03 (B) / 0.06 (C); reported for A | yes for B |
| Sagittal angle, RMS | 4.0 | 2.6 | 4.8 | 1.7 | 1.3 | 2.8 | 10 | yes |
| Abduction angle, RMS | 4.2 | 1.5 | 0.6 | 2.9 | 1.1 | 0.5 | 8 (B) / 15 (C) | no |
| Gait period, relative | 0.001 | 0.005 | 0.001 | 0.002 | 0.016 | 0.001 | 0.05 | yes |
| Contact timing | 0.028 | 0.025 | 0.017 | 0.023 | 0.026 | 0.011 | 0.03 | yes |
| Phase alignment | – | – | 0.001 | – | – | 0.002 | 0.03 | yes |
| Camera azimuth | – | – | 0.2 | – | – | 0.6 | 10 | no |
| Joint type, share right | 1.00 | 0.92 | 1.00 | 1.00 | 1.00 | 1.00 | 0.90 | yes |
| Joint axis, worst | 6.9 | **16.1 missed** | 7.0 | 10.1 | **27.0 missed** | **31.8 missed** | 10 (B) / 15 (C) | no |
| Bone-length stability | 0.030 | 0.019 | 0.020 | 0.030 | 0.015 | 0.011 | 0.05 | no |
| Foot slip | 0.047 | 0.027 | 0.031 | 0.046 | 0.029 | 0.019 | 0.05 | no |
| Reprojection, worst view | 0.000 | 0.013 | 0.009 | 0.000 | 0.016 | 0.010 | 0.03 | no |
| Scale against the declared dimension | – | 0.001 | – | – | 0.002 | – | 0.05 | no |
| Fitted model against step 2, foot paths | 0.024 | 0.022 | 0.009 | 0.015 | 0.005 | 0.004 | 0.05 | yes |
| MJCF replay, metres | 0.0003 | 0.0003 | 0.0002 | 0.0006 | 0.0005 | 0.0005 | 0.001 | yes |
| MJCF and URDF load; signatures; ambiguity report | pass | pass | pass | pass | pass | pass | exact | yes |

Time per project on the M4 Pro, all steps and the showcase: 7 s (a), 12 s (b), 20 s (c). Keypoint detection
is not in these figures: the synthetic examples do not use the detector.

## 3. Missed thresholds

**Joint axis (not blocking): missed in both calibrated sets and in `longleg-c`.**

- Only two-axis joints miss (shoulders and hips); in the multi-view sets every hinge axis is within 5.3 degrees.
- Cause: when the second motion of a two-axis joint is small, a turn about axis 1 then axis 2 is nearly one
  turn about a mix of both, so the data fixes the pair less well than a hinge axis. In set b the subject is
  also small in the image (about 70 pixels long against 170 in set c), so the same pixel noise weighs 2.5
  times more.
- What the model says about these joints: confidence 0.12 to 0.47 and a bootstrap spread of 9 to 27 degrees
  on the axes that miss by 12 to 32 degrees. The warning is there, though one axis (`hip_joint_r:1` in
  `dog-b`, 15 degrees off) is not flagged: the uncertainty is not fully calibrated.
- The error of the plane spanned by the two axes is reported next to it (2 to 20 degrees): it is better in
  set c and no better in set b, so the weak quantity in set b is the roll of the upper limb about its bone.
- **Decision for the review:** keep the gate as it is and accept the miss for v1; or add a prior from the
  subject config on axis directions; or film closer in calibrated mode. The gate was left untouched.

## 4. Thin margins and things to look at

1. **Contact timing** passes at 0.023 to 0.028 against 0.03 in sets a and b. It is the gate most likely to
   move with real footage.
2. **Foot slip** 0.047 against 0.05 in the single-view sets.
3. **`dog-b` joint types** 11 of 12: one shoulder fitted as a hinge (threshold 0.90, so one more miss fails).
4. **Mode A** position error is 3.5 % and 7.5 % of body length: depth comes from the template. Mode A joint
   types are scored against what a side view can show (see `docs/verification.md`).
5. **Byte-identical reruns.** First, 2 of 6 runs differed in the last digits; pinning linear algebra to one
   thread and dropping the parameters of degenerate candidate models gave 8 of 8 identical. After
   publication one more run differed: an axis and its opposite on a joint that barely moves. The sign of
   the starting directions is now fixed (decision 26); 16 of 16 further reruns were identical and the gate
   values did not move. Identity across machines (macOS against the Linux runner) is not claimed: tests
   compare golden numbers with a tolerance there.

## 5. Blocked or not done

- **Dog example**: three short left-side passes run through step 3 and the showcase with `--past-gates`.
  Seven gates are missed, three of them blocking (rigid-skeleton residual 0.055 against 0.05, foot paths
  0.105 against 0.05, replay 0.0042 against 0.001). Shoulders and hips are placed by inference because
  the detector marks elbow, carpus and paw. Every gate and the causes: `docs/BLOCKED.md`, section 1.
- **Byte-identical reruns** hold up to the motion step only (`docs/BLOCKED.md`, section 4).
- **Two-axis joints**: cause of the missed axis gate in `docs/verification.md`; threshold unchanged.
- **Detector on rendered clips** (second synthetic variant): not in the automatic run; the smoke test on
  Apple Silicon passed on MPS and CPU (`docs/decisions/auto.md`, items 3 and 4).
- **Film of the tour**: `jy-bio view --film` and `make film` exist; no film is committed.
- **Similarity scan (V8)**: not run. Two study sessions took place after the build (a keypoint detector, run but its source not read; a viewer project, read); no code here was written from either before the viewer changes of this round, which were written from a list of differences in behaviour.

## 6. Automatic decisions

All 40 are in `docs/decisions/auto.md` with how to undo each. The ones most worth a second opinion:
8 (mode A scoring), 9 (model-selection settings), 10 (contact timing method), 12 (kinematic replay),
21 (joint-axis gate kept as is), 23 (steps 2 and 3 in one pull request).
