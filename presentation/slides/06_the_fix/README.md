# Slide 6: Train next to a model that only knows the table.

**Show**

- `diagram_layout_in_loss.png`: reveal the training row, then the test row
- `final_predictable_vs_hard.png`: dashed = table helps, solid = table misleads
- `layout_gap.png`: the same as numbers, if a table reads better in the room

**Say**

- Step 1: train the layout-only model and freeze it. It knows the shortcut.
- Step 2: train the real model with the layout model's opinion added to its scores. Whatever the table already explains earns the real model nothing, so it has to learn from the person.
- Step 3: at test time the layout model is thrown away. The real model runs alone, so it does not depend on this dataset's table habits.
- Did it work? Score the same model where the table helps and where it misleads. With no remedy the gap is 34 points at the start of the reach. With the layout model it is about half that at the very start and not detectable from a third of the reach on.
- Say 'reduced', not 'bias-free'. Two other remedies were trained for comparison and came out close (backup).

**Why here:** The method slide for the main idea. It comes before the system slide because it explains why the evaluation looks the way it does.

Full outline: [`../../README.md`](../../README.md)
