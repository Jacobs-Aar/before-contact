# Slide 12: The model reads the whole movement so far. A fixed set of frames is no better.

**Show**

- `journey_history_hard.png`
- `history_study.png`

**Say**

- The recurrent model sees every frame from the first one up to now. We compared it with models given a fixed set of frames: 8 spread over the whole movement, the last 8, or only the current one.
- They come out within a few points of each other. The reason: each frame's features already include the recent velocity and how far the hand has moved since the start.
- The recurrent model is kept: it is the only one that helps the single-RGB input early in the reach.

**Why here:** Answers the natural question 'does it use the history?'. Drop it for a short slot.

Full outline: [`../../README.md`](../../README.md)
