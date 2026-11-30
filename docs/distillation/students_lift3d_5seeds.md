# Distillation: teacher lift3d (hidden 128, 294,786 parameters), unseen subjects, onset axis

Mean = average over 10-90% of the reach. Gap = predictable minus hard (reliance on the table layout; nearer 0 is better). One seed per row unless stated: differences of a few points are within seed-to-seed noise (the published 5-seed intervals are about +-7 points for one camera, +-9 for two).

Baselines without a teacher: **plain** = raw student training (plain cross-entropy, no layout model in the loss); **label** = raw student with the teacher's recipe (layout model in the loss). Every other row adds a distillation term to *label*.

## Hard-sample mean accuracy (%) by student width and objective

Best value in each column in **bold**, second best <ins>underlined</ins> (ties share the mark; the teacher is not ranked).

| objective | h16 (6,386) | h8 (2,106) | h4 (782) | mean over sizes |
|---|---|---|---|---|
| *teacher (h128, 294,786): 67.3* | | | | |
| no teacher: plain CE (`plain`) | 64.1 ± 0.7 | 62.8 ± 0.8 | 58.7 ± 0.7 | 61.9 |
| no teacher: CE + layout model (`label`) | 64.2 ± 0.3 | 62.8 ± 1.5 | 59.4 ± 0.9 | 62.1 |
| `logit_kl` | <ins>65.1 ± 0.8</ins> | **63.4 ± 1.1** | **60.1 ± 0.6** | **62.8** |
| `logit_l2` | **65.5 ± 0.3** | 62.6 ± 0.6 | **60.1 ± 1.2** | <ins>62.7</ins> |
| `feat_l2` | **65.5 ± 0.4** | 63.1 ± 1.5 | 58.9 ± 2.0 | 62.5 |
| `feat_cos` | 64.4 ± 1.0 | 62.9 ± 0.8 | <ins>59.8 ± 1.3</ins> | 62.4 |
| `logit_kl+feat_l2` | <ins>65.1 ± 0.5</ins> | <ins>63.3 ± 1.0</ins> | **60.1 ± 0.8** | **62.8** |

## Paired against *label* (same seeds: same initialisation and data order)

Mean difference in hard-sample mean accuracy (points) and the number of seeds on which the objective beats *label*.

| objective | h16 | h8 | h4 |
|---|---|---|---|
| plain | -0.1 (2/5) | +0.1 (2/5) | -0.8 (1/5) |
| logit_kl | +0.9 (4/5) | +0.6 (4/5) | +0.7 (3/5) |
| logit_l2 | +1.3 (5/5) | -0.2 (2/5) | +0.7 (4/5) |
| feat_l2 | +1.3 (5/5) | +0.3 (3/5) | -0.5 (2/5) |
| feat_cos | +0.2 (3/5) | +0.1 (3/5) | +0.4 (2/5) |
| logit_kl+feat_l2 | +0.9 (4/5) | +0.5 (4/5) | +0.7 (4/5) |

## All rows

| objective | hidden | params | CPU ms / seq | hard mean | all mean | gap |
|---|---|---|---|---|---|---|
| teacher | 128 | 294,786 | 10.74 | 67.3 | 70.5 | +7.8 |
| plain | 16 | 6,386 | 1.67 | 64.1 | 67.4 | +8.1 |
| label | 16 | 6,386 | 1.66 | 64.2 | 65.7 | +3.7 |
| logit_kl | 16 | 6,386 | 1.57 | 65.1 | 66.5 | +3.6 |
| logit_l2 | 16 | 6,386 | 1.65 | 65.5 | 67.4 | +4.7 |
| feat_l2 | 16 | 6,386 | 1.7 | 65.5 | 67.1 | +3.9 |
| feat_cos | 16 | 6,386 | 1.63 | 64.4 | 66.0 | +4.1 |
| logit_kl+feat_l2 | 16 | 6,386 | 1.68 | 65.1 | 66.9 | +4.4 |
| plain | 8 | 2,106 | 1.53 | 62.8 | 66.0 | +7.9 |
| label | 8 | 2,106 | 1.46 | 62.8 | 64.3 | +3.8 |
| logit_kl | 8 | 2,106 | 1.53 | 63.4 | 65.4 | +5.1 |
| logit_l2 | 8 | 2,106 | 1.58 | 62.6 | 64.3 | +4.1 |
| feat_l2 | 8 | 2,106 | 1.56 | 63.1 | 65.0 | +4.6 |
| feat_cos | 8 | 2,106 | 1.52 | 62.9 | 64.2 | +3.2 |
| logit_kl+feat_l2 | 8 | 2,106 | 1.6 | 63.3 | 65.5 | +5.6 |
| plain | 4 | 782 | 1.26 | 58.7 | 62.1 | +8.6 |
| label | 4 | 782 | 1.26 | 59.4 | 61.6 | +5.4 |
| logit_kl | 4 | 782 | 1.26 | 60.1 | 62.3 | +5.5 |
| logit_l2 | 4 | 782 | 1.26 | 60.1 | 61.6 | +3.6 |
| feat_l2 | 4 | 782 | 1.25 | 58.9 | 61.2 | +5.7 |
| feat_cos | 4 | 782 | 1.27 | 59.8 | 61.2 | +3.4 |
| logit_kl+feat_l2 | 4 | 782 | 1.27 | 60.1 | 62.2 | +5.2 |

## Hard samples over the reach

| objective | hidden | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% |
|---|---|---|---|---|---|---|---|---|---|---|
| teacher | 128 | 39.2 | 45.6 | 51.1 | 57.6 | 70.5 | 77.4 | 85.2 | 87.6 | 91.2 |
| plain | 16 | 34.5 | 40.6 | 48.2 | 57.4 | 67.7 | 74.8 | 82.1 | 84.3 | 87.2 |
| label | 16 | 33.6 | 40.5 | 48.8 | 57.0 | 67.6 | 74.2 | 81.7 | 85.5 | 88.7 |
| logit_kl | 16 | 34.9 | 40.9 | 47.6 | 57.6 | 67.8 | 75.6 | 84.1 | 87.0 | 90.0 |
| logit_l2 | 16 | 33.9 | 41.3 | 47.6 | 57.9 | 68.5 | 76.7 | 83.7 | 88.5 | 91.4 |
| feat_l2 | 16 | 35.4 | 42.2 | 48.7 | 59.0 | 68.0 | 76.4 | 83.2 | 86.5 | 90.0 |
| feat_cos | 16 | 35.6 | 40.5 | 47.5 | 57.0 | 67.2 | 74.8 | 82.1 | 85.4 | 89.4 |
| logit_kl+feat_l2 | 16 | 34.9 | 41.9 | 49.6 | 57.9 | 66.7 | 74.8 | 83.2 | 87.3 | 89.3 |
| plain | 8 | 34.2 | 41.5 | 47.1 | 54.8 | 65.4 | 72.5 | 79.7 | 83.2 | 87.0 |
| label | 8 | 31.8 | 39.1 | 47.2 | 56.1 | 65.2 | 72.4 | 80.8 | 84.2 | 88.0 |
| logit_kl | 8 | 32.7 | 40.0 | 47.6 | 55.6 | 65.8 | 71.7 | 81.8 | 85.8 | 89.3 |
| logit_l2 | 8 | 33.5 | 38.8 | 45.9 | 54.1 | 63.5 | 71.1 | 81.8 | 85.6 | 89.0 |
| feat_l2 | 8 | 31.4 | 39.9 | 47.0 | 55.7 | 65.3 | 72.9 | 82.0 | 85.2 | 88.3 |
| feat_cos | 8 | 35.6 | 41.9 | 47.1 | 55.9 | 63.9 | 71.6 | 79.5 | 83.0 | 87.7 |
| logit_kl+feat_l2 | 8 | 32.2 | 39.7 | 46.1 | 56.3 | 65.8 | 73.1 | 82.1 | 85.2 | 88.8 |
| plain | 4 | 30.3 | 37.3 | 43.3 | 49.5 | 58.6 | 69.0 | 75.6 | 79.9 | 84.3 |
| label | 4 | 31.2 | 37.0 | 42.6 | 50.1 | 59.9 | 69.4 | 77.0 | 81.8 | 85.7 |
| logit_kl | 4 | 31.2 | 36.9 | 44.4 | 51.7 | 61.7 | 68.5 | 78.0 | 82.0 | 86.5 |
| logit_l2 | 4 | 29.4 | 35.4 | 45.7 | 51.8 | 61.3 | 68.8 | 77.7 | 83.0 | 87.6 |
| feat_l2 | 4 | 32.5 | 38.2 | 42.6 | 50.9 | 57.6 | 66.5 | 76.1 | 80.9 | 84.7 |
| feat_cos | 4 | 33.1 | 37.5 | 45.4 | 52.6 | 60.7 | 67.4 | 75.9 | 81.1 | 84.9 |
| logit_kl+feat_l2 | 4 | 31.1 | 37.0 | 45.6 | 51.6 | 60.2 | 68.8 | 77.3 | 82.7 | 86.8 |
