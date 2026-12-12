# CLAUDE.md

Guidance for coding agents working in this repository.

## Hard rules

1. **Nothing private here.** This repository is public. The privacy check (`uv run jy-bio privacy-check`,
   also in CI) fails on three words and on any path into the private sibling repository; see
   `src/biomimicry/privacy.py`. Planning documents, funding matters and study notes on third-party code
   never enter this repository.
2. **Reuse first, no copied code.** Before writing an algorithm, look for a maintained permissive
   implementation and use it (`docs/decisions/reuse.md`). Third-party research code may be studied, privately. Code here is written from our
   own specification (`docs/specs/`, protocol in `docs/rights_register.md`).
3. **No model weights committed.** Detectors run behind adapters; every report lists research-only
   components used.
4. **Wording.** "estimated", "fitted", "computed". Never "validated" or "measured" unless a physical
   measurement exists. Observed ranges are never called limits.
5. **Never hide a miss.** A gate that fails or has no data is reported with its status.
6. When a choice is open, take the simplest option that keeps the invariants and record it in
   `docs/decisions/auto.md` (what, why, how to undo).

## Invariants (tests in `tests/invariants/`)

V1 provenance and confidence on everything, unknown is `null` · V2 AI-generated, rendered or template
sources give `synthetic`, weakest provenance wins · V3 stale files are refused, edits invalidate dependants
· V4 the viewer never changes a project · V5 the viewer shows only what the files hold, no network · V6 no
subject-specific constant in `src/` · V7 byte-identical reruns · V8 no copied code, licences listed · V9 no
weights, no private content · V10 research-only components listed · V11 wording · V12 Junkyard modules
through public APIs · V13 failed gates reported · V14 every algorithm in `docs/reuse_inventory.md`, own code
with a recorded reason · V15 third-party code only through `adapters/`, pinned, in `docs/licences.md` and
`NOTICE` · V16 nothing from a restricted set here, only aggregate scores.

## Layout

```text
src/biomimicry/
  contracts/   Pydantic models, provenance, schema export
  project/     project folder, step graph, hashing, invalidation, reports
  subjects/    subject configs (quadruped.yaml, variants that extend it): everything subject-dependent
  capture/     detectors, cycles and phase, cameras, fusion, silhouettes
  steps/       s0, s2a, s2b, s2c, s1, s2d, s3, shell; s4..s8 registered as not_available
  fit/         rotations, link frames, gait, joint models and selection, kinematic model
  export/      mjcf, urdf, bvh, glb, mesh, signatures
  adapters/    third-party code behind one module each (mink; MoCapAnything in its own interpreter)
  shell/       robot shell kit (parametric parts); kept, not called: the shell layer is empty for now
  synth/       synthetic examples with a known answer (three.js through Playwright)
  verify/      gates and thresholds
  viewer/      single-file showcase, checks, contact sheet, film
  compat/      shims for Junkyard modules (empty)
  datasets/    restricted benchmark sets: terms, fetch to a folder outside the repository, leak check
  bench/       bake-off of motion backbones against reference motion (scores only; see docs/bakeoff.md)
  api.py cli.py e2e.py privacy.py
```

## Commands

```sh
uv sync && uv run playwright install chromium
uv run pytest
uv run ruff check . && uv run ruff format --check .
uv run jy-bio schemas [--check]
uv run jy-bio privacy-check
uv run jy-bio data leak-check   # no file of a restricted set, or made from one, in this repository
uv run jy-bio bench run --sets synthetic   # score the backbone candidates (needs the detector and the backbone installed)
make e2e            # every example, steps 0-3, report, showcase
make e2e-check      # the same with the headless viewer checks
make site           # the folder published on GitHub Pages
uv run jy-bio synth examples/synth_dog     # re-render an example and its known answer
uv run jy-bio look <project> --with "published=examples/<name>/published_walk.npz"   # stick renders to compare
```

Before publishing a filmed example: render with `jy-bio look`, compare by eye with the published walk and
the clip in all three views, and record the verdict in `examples/<name>/look.yaml` (`docs/method.md`, 11).
If it looks worse in any view, do not publish: write why in `docs/BLOCKED.md`.

```sh
uv run jy-bio measure-photo examples/dog/measurement/landmarks.yaml
```

## Conventions

- Frame: x forward, y left, z up. Angles in radians inside, degrees in files (`_deg`). Lengths in metres
  (`_m`), times in seconds (`_s`).
- A step reads files only through `Project.load`, which checks schema version and input hash.
- A step reports through `ctx.gate(...)`; thresholds come from parameters or
  `verify/thresholds.yaml`, never from the example.
- `viewer/app.js` computes nothing but forward kinematics. A number on a panel must carry the file and path
  it was read from (`num(...)`), so the checker can compare it.
- After any change to a step: `make e2e`, then look at the contact sheets
  (`build/e2e/<project>/view/contact_sheet.jpg`) before reporting success.
- Tune on `synth_dog` only if `synth_longleg` passes with the same code and thresholds.
