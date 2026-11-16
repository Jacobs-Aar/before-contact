# Slide 7: A pose estimator, three ways to get depth, one small streaming model.

**Show**

- `diagram_pipeline.png`

**Say**

- An off-the-shelf whole-body pose estimator runs on every frame: both arms, both hands.
- The keypoints are placed in space in one of three ways: one RGB camera (2D plus a learned lift), one RGB-D camera (depth image), or two RGB cameras (triangulation).
- Simple features per object: where the hand is heading, how far away it is, how fast it moves, hand shape.
- A recurrent model reads every frame from the first one and updates a probability for each object. No hand annotation from the dataset at test time.

**Why here:** The audience now knows the problem the design has to solve, so the design choices make sense.

Full outline: [`../../README.md`](../../README.md)
