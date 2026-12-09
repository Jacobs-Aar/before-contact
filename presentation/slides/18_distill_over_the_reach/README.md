# Slide 18: With the teacher, every small run is right 94-98% of the time near contact; alone, two stall at 63-70%.

**Show**

- `distill_h4_over_reach.png`: left panel first, then the right panel

**Say**

- Same axis as the main result: percent of the reach completed, hard samples, unseen people. Dashed: the full teacher.
- Left, trained alone: two of the five runs never catch up. At 90% of the reach they are right 70% and 63% of the time, where the teacher is at 99%.
- Right, with the teacher: the five runs lie on top of each other and follow the teacher's shape, 94 to 98% at 90% of the reach.
- What being 377 times smaller still costs is mostly mid-reach: at half-reach the student is at 67% (mean of five runs) against 83% for the teacher.

**Why here:** Shows what the failure looks like on the axis the audience already knows, and where the small model still loses.

Full outline: [`../../README.md`](../../README.md)
