# Reuse decisions

For each algorithmic component: what was searched, what was found, what is used and why. Newest last.
Checked means: the licence file of the named version was read on the date given.

| # | Component | Candidates looked at | Decision | Why |
|---|---|---|---|---|
| 1 | Inverse kinematics on a fixed skeleton | [mink](https://github.com/kevinzakka/mink) 1.4.0 (Apache-2.0, on MuJoCo, released November 2026, pure Python wheels, macOS and Linux); Pinocchio with an own solver loop (BSD-2); [pink](https://github.com/stephane-caron/pink) (Apache-2.0, on Pinocchio) | **mink**, as a dependency, called through `adapters/mink_ik/` | MuJoCo is already the reference model of this package (MJCF first), so one model serves the fit and the replay. Position tasks on stance feet and posture regularisation are tasks of the library. Checked 12 Dec 2026. |
| 2 | Triangulation for calibrated synchronised cameras | [aniposelib](https://github.com/lambdaloop/aniposelib) 0.8.0 (BSD-2-Clause; needs `opencv-contrib-python`, numba, pandas, jax); OpenCV `triangulatePoints`, `calibrateCamera`, `stereoCalibrate` (Apache-2.0) | See entry in build step 1 of this file once tested | aniposelib asks for the contrib build of OpenCV, which cannot be installed next to the headless build this package depends on (both provide `cv2`). |
| 3 | Monocular 3D motion | MoCapAnything V2 (MIT code and weights; reference skeleton required); a 4D reconstruction route (not tried) | Candidate, behind `adapters/mocapanything/`, in its own interpreter; adopted only if the bake-off shows the gain (`docs/bakeoff.md`) | No method is adopted on reputation. |
| 4 | Rotations, filtering, optimisation | SciPy (`spatial.transform.Rotation`, `signal`, `optimize`) | SciPy for new code; the small rotation toolbox of v1 (`fit/rotations.py`, 148 lines) stays where the v1 steps use it | Rewriting working callers to change a helper would add risk and no result. |
| 5 | Subject and person boxes | torchvision detection models (BSD-3-Clause) | Kept from v1 | Already reused. |
| 6 | Small non-linear least squares (joint fit, model inverse kinematics) | SciPy `least_squares` (`lm` and `trf`) | **Own**: `fit/lm.py` (about 80 lines) | SciPy was used in the first release and failed the byte-identity invariant on macOS: its linear algebra gave iterates 1e-14 apart between two processes. The problems have six to a few dozen unknowns, so exactly rounded sums cost nothing. SciPy stays for every other optimisation. |
