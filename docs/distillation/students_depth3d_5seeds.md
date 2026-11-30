# Distillation: teacher depth3d (hidden 128, 294,786 parameters), unseen subjects, onset axis

Mean = average over 10-90% of the reach. Gap = predictable minus hard (reliance on the table layout; nearer 0 is better). One seed per row unless stated: differences of a few points are within seed-to-seed noise (the published 5-seed intervals are about +-7 points for one camera, +-9 for two).

Baselines without a teacher: **plain** = raw student training (plain cross-entropy, no layout model in the loss); **label** = raw student with the teacher's recipe (layout model in the loss). Every other row adds a distillation term to *label*.

## Hard-sample mean accuracy (%) by student width and objective

Best value in each column in **bold**, second best <ins>underlined</ins> (ties share the mark; the teacher is not ranked).

| objective | h16 (6,386) | h8 (2,106) | h4 (782) | mean over sizes |
|---|---|---|---|---|
| *teacher (h128, 294,786): 71.1* | | | | |
| no teacher: plain CE (`plain`) | 65.8 ± 1.0 | 64.4 ± 1.0 | 61.1 ± 1.7 | 63.8 |
| no teacher: CE + layout model (`label`) | **67.4 ± 0.7** | **67.0 ± 0.4** | <ins>64.6 ± 1.5</ins> | **66.3** |
| `logit_kl` | 67.0 ± 0.5 | **67.0 ± 0.8** | 64.4 ± 0.7 | <ins>66.1</ins> |
| `logit_l2` | 66.5 ± 0.9 | 64.9 ± 0.8 | 62.3 ± 0.6 | 64.6 |
| `feat_l2` | <ins>67.3 ± 0.5</ins> | 65.6 ± 1.2 | 63.6 ± 1.7 | 65.5 |
| `feat_cos` | 67.0 ± 0.5 | 65.4 ± 0.9 | **64.7 ± 1.0** | 65.7 |
| `logit_kl+feat_l2` | **67.4 ± 0.6** | <ins>66.2 ± 0.3</ins> | 64.2 ± 0.8 | 65.9 |

## Paired against *label* (same seeds: same initialisation and data order)

Mean difference in hard-sample mean accuracy (points) and the number of seeds on which the objective beats *label*.

| objective | h16 | h8 | h4 |
|---|---|---|---|
| plain | -1.5 (1/5) | -2.6 (0/5) | -3.5 (0/5) |
| logit_kl | -0.3 (1/5) | -0.0 (3/5) | -0.2 (1/5) |
| logit_l2 | -0.8 (1/5) | -2.1 (0/5) | -2.3 (1/5) |
| feat_l2 | -0.0 (3/5) | -1.5 (1/5) | -1.0 (2/5) |
| feat_cos | -0.3 (1/5) | -1.6 (0/5) | +0.1 (2/5) |
| logit_kl+feat_l2 | +0.0 (2/5) | -0.8 (0/5) | -0.4 (2/5) |

## All rows

| objective | hidden | params | CPU ms / seq | hard mean | all mean | gap |
|---|---|---|---|---|---|---|
| teacher | 128 | 294,786 | 10.65 | 71.1 | 71.2 | +0.4 |
| plain | 16 | 6,386 | 1.59 | 65.8 | 66.6 | +2.0 |
| label | 16 | 6,386 | 1.59 | 67.4 | 66.6 | -1.9 |
| logit_kl | 16 | 6,386 | 1.66 | 67.0 | 67.0 | +0.1 |
| logit_l2 | 16 | 6,386 | 1.7 | 66.5 | 67.1 | +1.5 |
| feat_l2 | 16 | 6,386 | 1.73 | 67.3 | 66.9 | -1.0 |
| feat_cos | 16 | 6,386 | 1.57 | 67.0 | 66.8 | -0.6 |
| logit_kl+feat_l2 | 16 | 6,386 | 1.7 | 67.4 | 67.7 | +0.9 |
| plain | 8 | 2,106 | 1.39 | 64.4 | 65.1 | +1.8 |
| label | 8 | 2,106 | 1.39 | 67.0 | 65.9 | -2.8 |
| logit_kl | 8 | 2,106 | 1.64 | 67.0 | 66.7 | -0.6 |
| logit_l2 | 8 | 2,106 | 1.65 | 64.9 | 65.2 | +0.6 |
| feat_l2 | 8 | 2,106 | 1.65 | 65.6 | 65.2 | -0.8 |
| feat_cos | 8 | 2,106 | 1.41 | 65.4 | 65.1 | -0.9 |
| logit_kl+feat_l2 | 8 | 2,106 | 1.42 | 66.2 | 66.3 | +0.3 |
| plain | 4 | 782 | 1.26 | 61.1 | 62.4 | +3.1 |
| label | 4 | 782 | 1.26 | 64.6 | 63.8 | -2.1 |
| logit_kl | 4 | 782 | 1.26 | 64.4 | 64.3 | -0.4 |
| logit_l2 | 4 | 782 | 1.26 | 62.3 | 62.5 | +0.5 |
| feat_l2 | 4 | 782 | 1.26 | 63.6 | 63.8 | +0.3 |
| feat_cos | 4 | 782 | 1.27 | 64.7 | 64.1 | -1.4 |
| logit_kl+feat_l2 | 4 | 782 | 1.27 | 64.2 | 64.3 | +0.2 |

## Hard samples over the reach

| objective | hidden | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% |
|---|---|---|---|---|---|---|---|---|---|---|
| teacher | 128 | 41.0 | 46.1 | 53.5 | 65.0 | 73.7 | 80.7 | 89.4 | 93.1 | 97.2 |
| plain | 16 | 33.0 | 38.2 | 47.4 | 55.9 | 68.7 | 77.0 | 87.0 | 90.9 | 94.5 |
| label | 16 | 37.1 | 41.4 | 49.8 | 57.2 | 69.6 | 77.4 | 87.3 | 90.6 | 95.8 |
| logit_kl | 16 | 35.5 | 40.6 | 49.6 | 56.3 | 68.4 | 76.6 | 87.9 | 91.8 | 96.4 |
| logit_l2 | 16 | 35.1 | 40.4 | 50.8 | 58.0 | 66.6 | 74.8 | 87.0 | 90.6 | 95.6 |
| feat_l2 | 16 | 36.8 | 44.1 | 49.9 | 56.5 | 68.6 | 76.1 | 87.5 | 90.8 | 95.9 |
| feat_cos | 16 | 37.2 | 42.3 | 51.1 | 57.3 | 67.0 | 75.8 | 86.8 | 90.0 | 95.5 |
| logit_kl+feat_l2 | 16 | 36.6 | 42.2 | 50.6 | 56.8 | 67.7 | 76.9 | 87.9 | 91.6 | 96.0 |
| plain | 8 | 31.1 | 36.6 | 47.3 | 54.1 | 66.9 | 74.2 | 85.5 | 89.5 | 94.3 |
| label | 8 | 36.2 | 43.2 | 49.1 | 56.8 | 69.5 | 76.0 | 85.7 | 90.9 | 95.7 |
| logit_kl | 8 | 36.5 | 41.8 | 50.0 | 55.9 | 69.5 | 75.7 | 86.8 | 91.1 | 95.7 |
| logit_l2 | 8 | 35.6 | 39.4 | 48.6 | 53.9 | 64.7 | 73.4 | 84.3 | 89.6 | 94.8 |
| feat_l2 | 8 | 36.0 | 40.6 | 47.2 | 55.1 | 66.5 | 74.3 | 85.1 | 89.8 | 95.4 |
| feat_cos | 8 | 35.5 | 39.9 | 47.6 | 55.9 | 66.9 | 75.4 | 84.1 | 88.9 | 94.7 |
| logit_kl+feat_l2 | 8 | 34.9 | 40.0 | 50.0 | 57.4 | 67.3 | 74.2 | 86.1 | 90.6 | 95.4 |
| plain | 4 | 28.8 | 34.1 | 42.7 | 49.9 | 62.3 | 70.3 | 82.0 | 88.3 | 91.9 |
| label | 4 | 33.7 | 39.9 | 47.0 | 53.9 | 66.1 | 74.1 | 83.2 | 89.6 | 94.3 |
| logit_kl | 4 | 33.7 | 37.0 | 47.6 | 53.9 | 66.4 | 73.2 | 83.8 | 89.3 | 94.9 |
| logit_l2 | 4 | 34.3 | 36.5 | 43.9 | 50.9 | 62.5 | 69.7 | 80.7 | 88.8 | 93.5 |
| feat_l2 | 4 | 31.1 | 38.2 | 46.5 | 54.2 | 66.0 | 72.3 | 82.1 | 88.9 | 93.2 |
| feat_cos | 4 | 35.4 | 40.0 | 46.7 | 53.8 | 66.7 | 73.5 | 82.6 | 89.1 | 94.4 |
| logit_kl+feat_l2 | 4 | 33.4 | 38.6 | 47.4 | 53.3 | 66.6 | 72.5 | 83.0 | 89.0 | 94.3 |
