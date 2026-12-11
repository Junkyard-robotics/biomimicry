# Dog walking footage

Install FFmpeg and the optional clip detector, then pass the raw video files to the
project. Use the same inputs to reproduce the clips.

```sh
uv sync --extra clips
uv run --extra clips jy-bio clips examples/dog --raw /path/to/first.mp4 /path/to/second.mp4
```

The command copies the inputs into `raw/` and writes private cuts to `clips/`.
Git ignores both directories. The `public/` copies have opaque handler masks.
The contact sheets in `contact_sheets/` use those same masked frames. The pass
table in [clips_report.md](clips_report.md) records selection, rejection and scores.
Video frame indices in the sidecars are zero-based with exclusive end frames.

Set footage owner and licence under `media_rights` in `../requirements.yaml`.
Set the measured shoulder height under `known_dimensions.shoulder_height_m` as a
quantity in metres with provenance `measured`, then rerun the clip command to
populate source declarations and per-pass pixel scale. Per-file orientation
overrides live under `clip_inputs` in `../example.yaml`. The rotation convention
is degrees counterclockwise.

```sh
uv run jy-bio init build/projects/dog --media examples/dog
uv run jy-bio run build/projects/dog
```

The project uses mode C for the walking passes. If supplying precomputed
keypoints, run the detector on the masked clips from `sources.yaml` and store the
arrays as `examples/dog/keypoints_in/<clip>.npz`. The built-in SuperAnimal adapter
also reads the masked copies. Step 2a writes refined flags and scale to
`clip_sidecars/` in the run project. Step 2b reports phase-aligned complete cycles
per pass and the total per side.

`clip_reviews` in `../example.yaml` records manual rejections and optional
review excerpts. The private excerpts are under `clips/review/` and the
masked copies under `public/review/`. The report links the masked excerpts
and their contact sheets. Review excerpts carry a sidecar and stay out of
`sources.yaml` and the capture pipeline.
