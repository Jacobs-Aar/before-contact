# Slide 17: At 782 parameters, a teacher keeps every training run working; without one, 2 of 5 runs fail.

**Show**

- `distill_h4_runs.png`: point at the two grey rows first, then the orange rows
- `distill_h4_runs_table.png`: the same as a table

**Say**

- Conditions: two RGB cameras, unseen people, hard samples. Each dot is one training run, scored as its mean accuracy over 10 to 90% of the reach.
- Without a teacher the 782-parameter model is unreliable: three runs reach 65 to 68%, two get stuck at 52% and 47%. Mean 59.9.
- With the teacher, every run of four of the five teacher losses lands between 65 and 69%: mean 66.7 when matching the probabilities (KL), 67.4 when matching the direction of the hidden state (cosine). The worst run goes from 47 to 65.
- Same starting weights and data order in every row: the two runs that failed alone reach 68% when they learn the teacher's probabilities.
- One caveat: matching the raw hidden state (L2) also failed once, at 30%. Match the probabilities, or the cosine of the hidden state.
- The teacher scores 75.6, so the smallest student stays 8 to 9 points below it, at 1/377 of the size.

**Why here:** The case where distillation clearly works. It is the result of Part 2.

Full outline: [`../../README.md`](../../README.md)
