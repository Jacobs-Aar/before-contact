# Slide 5: A model that never sees the person scores 41%.

**Show**

- `bias_layout_only_accuracy.png`: chance 26% against layout-only 41%
- `bias_object_positions.png`: targets sit in a narrower region than the other objects
- `journey_v1_layout_bias.png`: now the right panel: hard samples

**Say**

- We trained a model on the object positions alone. No person. It is right 41% of the time; chance is 26%.
- The dataset places the object to be grasped in typical spots, and a model can learn that instead of the reach.
- From here on we split the test set with that layout-only model. 'Hard' samples are the ones where the table alone points at the wrong object. On those, our first model was at chance until the hand had almost arrived.

**Why here:** Introduces the two terms every later slide uses: layout-only model and hard samples.

Full outline: [`../../README.md`](../../README.md)
