# Distillation: teacher tri3d (hidden 128, 294,786 parameters), unseen subjects, onset axis

Mean = average over 10-90% of the reach. Gap = predictable minus hard (reliance on the table layout; nearer 0 is better). One seed per row unless stated: differences of a few points are within seed-to-seed noise (the published 5-seed intervals are about +-7 points for one camera, +-9 for two).

Baselines without a teacher: **plain** = raw student training (plain cross-entropy, no layout model in the loss); **label** = raw student with the teacher's recipe (layout model in the loss). Every other row adds a distillation term to *label*.

## Hard-sample mean accuracy (%) by student width and objective

Best value in each column in **bold**, second best <ins>underlined</ins> (ties share the mark; the teacher is not ranked).

| objective | h16 (6,386) | h8 (2,106) | h4 (782) | mean over sizes |
|---|---|---|---|---|
| *teacher (h128, 294,786): 75.6* | | | | |
| no teacher: plain CE (`plain`) | 67.5 ± 1.1 | 64.9 ± 0.8 | 56.2 ± 4.8 | 62.9 |
| no teacher: CE + layout model (`label`) | 71.3 ± 0.7 | <ins>69.9 ± 1.7</ins> | 59.9 ± 8.8 | 67.0 |
| `logit_kl` | 71.2 ± 1.0 | **70.3 ± 1.1** | <ins>66.7 ± 0.9</ins> | <ins>69.4</ins> |
| `logit_l2` | <ins>71.4 ± 1.2</ins> | 69.6 ± 0.9 | 66.2 ± 0.7 | 69.1 |
| `feat_l2` | 71.2 ± 0.7 | **70.3 ± 1.1** | 60.0 ± 15.1 | 67.1 |
| `feat_cos` | <ins>71.4 ± 0.4</ins> | 69.4 ± 0.8 | **67.4 ± 1.3** | <ins>69.4</ins> |
| `logit_kl+feat_l2` | **72.2 ± 0.7** | **70.3 ± 1.7** | <ins>66.7 ± 1.4</ins> | **69.7** |

## Paired against *label* (same seeds: same initialisation and data order)

Mean difference in hard-sample mean accuracy (points) and the number of seeds on which the objective beats *label*.

| objective | h16 | h8 | h4 |
|---|---|---|---|
| plain | -3.8 (0/5) | -5.0 (0/5) | -3.6 (2/5) |
| logit_kl | -0.0 (2/5) | +0.4 (3/5) | +6.9 (3/5) |
| logit_l2 | +0.1 (2/5) | -0.3 (1/5) | +6.3 (3/5) |
| feat_l2 | -0.1 (3/5) | +0.4 (3/5) | +0.1 (2/5) |
| feat_cos | +0.1 (3/5) | -0.5 (1/5) | +7.6 (3/5) |
| logit_kl+feat_l2 | +0.9 (4/5) | +0.4 (2/5) | +6.8 (3/5) |

## All rows

| objective | hidden | params | CPU ms / seq | hard mean | all mean | gap |
|---|---|---|---|---|---|---|
| teacher | 128 | 294,786 | 11.78 | 75.6 | 74.8 | -1.8 |
| plain | 16 | 6,386 | 1.74 | 67.5 | 70.4 | +6.3 |
| label | 16 | 6,386 | 1.76 | 71.3 | 70.6 | -1.6 |
| logit_kl | 16 | 6,386 | 1.72 | 71.2 | 71.3 | +0.1 |
| logit_l2 | 16 | 6,386 | 1.74 | 71.4 | 71.4 | +0.1 |
| feat_l2 | 16 | 6,386 | 1.71 | 71.2 | 71.2 | +0.1 |
| feat_cos | 16 | 6,386 | 1.74 | 71.4 | 70.2 | -2.7 |
| logit_kl+feat_l2 | 16 | 6,386 | 1.78 | 72.2 | 72.0 | -0.5 |
| plain | 8 | 2,106 | 1.49 | 64.9 | 68.3 | +7.6 |
| label | 8 | 2,106 | 1.41 | 69.9 | 67.7 | -4.8 |
| logit_kl | 8 | 2,106 | 1.41 | 70.3 | 70.3 | -0.1 |
| logit_l2 | 8 | 2,106 | 1.4 | 69.6 | 69.9 | +0.8 |
| feat_l2 | 8 | 2,106 | 1.4 | 70.3 | 69.2 | -2.4 |
| feat_cos | 8 | 2,106 | 1.4 | 69.4 | 66.7 | -5.9 |
| logit_kl+feat_l2 | 8 | 2,106 | 1.38 | 70.3 | 70.9 | +1.5 |
| plain | 4 | 782 | 1.25 | 56.2 | 63.2 | +15.6 |
| label | 4 | 782 | 1.26 | 59.9 | 61.2 | +3.0 |
| logit_kl | 4 | 782 | 1.26 | 66.7 | 66.6 | -0.2 |
| logit_l2 | 4 | 782 | 1.25 | 66.2 | 66.3 | +0.3 |
| feat_l2 | 4 | 782 | 1.26 | 60.0 | 61.2 | +2.8 |
| feat_cos | 4 | 782 | 1.5 | 67.4 | 63.5 | -8.8 |
| logit_kl+feat_l2 | 4 | 782 | 1.26 | 66.7 | 67.3 | +1.4 |

## Hard samples over the reach

| objective | hidden | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% |
|---|---|---|---|---|---|---|---|---|---|---|
| teacher | 128 | 42.0 | 47.7 | 59.6 | 68.3 | 83.2 | 87.1 | 94.1 | 99.0 | 99.0 |
| plain | 16 | 27.8 | 36.2 | 48.5 | 56.8 | 72.1 | 82.8 | 90.5 | 97.2 | 95.8 |
| label | 16 | 36.7 | 46.3 | 53.3 | 59.8 | 76.2 | 82.6 | 92.1 | 98.0 | 96.6 |
| logit_kl | 16 | 34.5 | 43.6 | 52.1 | 65.1 | 76.8 | 83.2 | 91.1 | 98.0 | 96.8 |
| logit_l2 | 16 | 34.3 | 47.5 | 53.3 | 63.0 | 75.6 | 84.4 | 90.1 | 97.8 | 96.6 |
| feat_l2 | 16 | 32.9 | 47.5 | 53.3 | 61.0 | 75.8 | 83.8 | 91.7 | 98.0 | 96.8 |
| feat_cos | 16 | 38.7 | 47.7 | 52.3 | 59.4 | 75.4 | 82.8 | 90.7 | 98.0 | 97.4 |
| logit_kl+feat_l2 | 16 | 35.7 | 45.9 | 53.5 | 65.9 | 77.0 | 84.2 | 92.3 | 98.2 | 97.2 |
| plain | 8 | 26.6 | 35.0 | 47.3 | 52.5 | 65.1 | 76.8 | 89.5 | 95.6 | 95.2 |
| label | 8 | 35.8 | 47.5 | 50.9 | 56.6 | 74.1 | 80.2 | 90.1 | 96.8 | 96.8 |
| logit_kl | 8 | 35.9 | 45.7 | 50.9 | 60.8 | 74.1 | 80.2 | 91.1 | 98.0 | 96.2 |
| logit_l2 | 8 | 34.7 | 43.8 | 51.1 | 61.6 | 73.1 | 79.2 | 89.5 | 97.2 | 96.2 |
| feat_l2 | 8 | 36.5 | 47.2 | 51.8 | 57.4 | 73.5 | 81.2 | 91.1 | 97.6 | 96.2 |
| feat_cos | 8 | 35.7 | 46.7 | 49.9 | 54.3 | 72.3 | 81.2 | 90.5 | 97.4 | 96.4 |
| logit_kl+feat_l2 | 8 | 35.7 | 45.4 | 53.1 | 60.4 | 73.3 | 79.6 | 90.9 | 97.6 | 96.4 |
| plain | 4 | 21.9 | 27.9 | 35.6 | 45.5 | 55.5 | 66.1 | 81.0 | 85.5 | 86.7 |
| label | 4 | 34.6 | 36.5 | 43.6 | 48.1 | 60.2 | 70.1 | 77.4 | 83.8 | 84.4 |
| logit_kl | 4 | 34.4 | 40.2 | 48.2 | 52.8 | 67.3 | 77.8 | 87.9 | 96.2 | 95.6 |
| logit_l2 | 4 | 31.7 | 39.6 | 46.9 | 56.0 | 68.5 | 76.6 | 86.7 | 95.2 | 94.1 |
| feat_l2 | 4 | 31.7 | 41.3 | 43.7 | 47.5 | 60.2 | 67.9 | 78.4 | 84.2 | 84.8 |
| feat_cos | 4 | 35.1 | 42.7 | 48.9 | 53.7 | 67.3 | 77.8 | 90.3 | 95.6 | 95.2 |
| logit_kl+feat_l2 | 4 | 34.1 | 40.7 | 48.8 | 53.5 | 66.7 | 77.4 | 88.1 | 95.8 | 94.8 |
