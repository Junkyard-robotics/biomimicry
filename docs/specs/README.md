# Specifications of rebuilt components

One file per third-party component that Junkyard replaces with its own implementation, written in our own
words before any code (see the protocol in `docs/rebuild_register.md`). A specification holds the purpose,
the inputs and outputs, the algorithm as mathematics and pseudocode, the data needs and the test cases. It
holds no code and no text from the source.

v1 rebuilds nothing, so the only file here is the contract that a future keypoint model must meet:
[`keypoint_detector.md`](keypoint_detector.md).
