# Media of the dog example

This folder is empty on purpose. Until clips are added, the example runs and reports `missing_data`.

**Filmed side view (the anchor).** Three to five clips of 20 to 40 s, the dog walking at a steady pace along a
straight line, 60 frames per second if the phone allows. Phone fixed, perpendicular to the walking line, at
shoulder height, 3 to 5 m away, whole dog in frame for several cycles. Plain background, even light, a 1 m tape
on the ground along the walking line. By hand: shoulder height, standing elbow and knee heights, body length
(shoulder to hip) and mass. Put the hand measurements in `../requirements.yaml`.

**Extra views.** Filmed or AI-generated clips of the same walk: `front`, `front_quarter_left`, and if possible
`rear` and `top`. Each needs at least three steady cycles, four legs in every frame and a static camera.

**For every clip**, add an entry to `../sources.yaml` with the view label, the owner, the licence and the origin
(`filmed` or `ai_generated`). For AI-generated clips also record the tool, its version, its terms and the prompt.
Anything derived from an AI-generated clip is tagged `synthetic` everywhere downstream.

Then: `uv run jy-bio init build/projects/dog --media examples/dog && uv run jy-bio run build/projects/dog`.
