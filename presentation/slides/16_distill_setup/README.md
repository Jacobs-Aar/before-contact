# Slide 16: Part 2: the two-camera model, 377 times smaller, taught by the full model.

**Show**

- `distill_diagram.png`: reveal the training row, then the test row

**Say**

- Part 2 asks how small the model can get. The full two-camera model has 294,786 parameters. We trained the same design with fewer hidden units, from 64 down to 4; the smallest has 782 parameters.
- Distillation: the full model is frozen and acts as a teacher. Besides the usual loss, the small student is rewarded for matching the teacher: its probabilities over the objects (KL), or its hidden state.
- The baseline is the same small model trained exactly like Part 1, with no teacher. Each run uses the same starting weights and data order with and without the teacher, so the only difference is the teacher term.
- At test time the student runs alone: 1.3 ms per reach on one CPU thread, against 11.8 ms for the teacher.

**Why here:** Defines teacher, student and the no-teacher baseline before any result.

Full outline: [`../../README.md`](../../README.md)
