# Distillation: teacher rgb2d (hidden 128, 291,586 parameters), unseen subjects, onset axis

Mean = average over 10-90% of the reach. Gap = predictable minus hard (reliance on the table layout; nearer 0 is better). One seed per row unless stated: differences of a few points are within seed-to-seed noise (the published 5-seed intervals are about +-7 points for one camera, +-9 for two).

Baselines without a teacher: **plain** = raw student training (plain cross-entropy, no layout model in the loss); **label** = raw student with the teacher's recipe (layout model in the loss). Every other row adds a distillation term to *label*.

## Hard-sample mean accuracy (%) by student width and objective

Best value in each column in **bold**, second best <ins>underlined</ins> (ties share the mark; the teacher is not ranked).

| objective | h16 (5,986) | h8 (1,906) | h4 (682) | mean over sizes |
|---|---|---|---|---|
| *teacher (h128, 291,586): 66.6* | | | | |
| no teacher: plain CE (`plain`) | 60.8 ± 0.6 | 59.1 ± 0.6 | 57.9 ± 1.1 | 59.3 |
| no teacher: CE + layout model (`label`) | **65.0 ± 0.7** | <ins>63.5 ± 0.4</ins> | 61.0 ± 0.9 | **63.2** |
| `logit_kl` | <ins>64.6 ± 1.3</ins> | 62.7 ± 1.6 | <ins>61.7 ± 0.8</ins> | <ins>63.0</ins> |
| `logit_l2` | 64.1 ± 0.8 | 63.1 ± 1.2 | 61.1 ± 0.7 | 62.8 |
| `feat_l2` | 63.9 ± 1.0 | **63.6 ± 1.7** | 61.6 ± 0.6 | <ins>63.0</ins> |
| `feat_cos` | 63.2 ± 0.6 | 63.0 ± 1.0 | 60.9 ± 1.5 | 62.4 |
| `logit_kl+feat_l2` | 63.5 ± 0.8 | 62.4 ± 1.5 | **61.8 ± 0.4** | 62.6 |

## Paired against *label* (same seeds: same initialisation and data order)

Mean difference in hard-sample mean accuracy (points) and the number of seeds on which the objective beats *label*.

| objective | h16 | h8 | h4 |
|---|---|---|---|
| plain | -4.2 (0/5) | -4.4 (0/5) | -3.0 (0/5) |
| logit_kl | -0.4 (2/5) | -0.8 (1/5) | +0.8 (4/5) |
| logit_l2 | -0.9 (1/5) | -0.4 (2/5) | +0.1 (3/5) |
| feat_l2 | -1.1 (1/5) | +0.1 (4/5) | +0.6 (4/5) |
| feat_cos | -1.8 (0/5) | -0.5 (2/5) | -0.1 (1/5) |
| logit_kl+feat_l2 | -1.5 (1/5) | -1.1 (2/5) | +0.8 (3/5) |

## All rows

| objective | hidden | params | CPU ms / seq | hard mean | all mean | gap |
|---|---|---|---|---|---|---|
| teacher | 128 | 291,586 | 11.53 | 66.6 | 68.1 | +3.8 |
| plain | 16 | 5,986 | 1.59 | 60.8 | 65.4 | +11.1 |
| label | 16 | 5,986 | 1.58 | 65.0 | 65.7 | +1.8 |
| logit_kl | 16 | 5,986 | 1.59 | 64.6 | 66.8 | +5.4 |
| logit_l2 | 16 | 5,986 | 1.57 | 64.1 | 66.0 | +4.7 |
| feat_l2 | 16 | 5,986 | 1.56 | 63.9 | 65.4 | +3.6 |
| feat_cos | 16 | 5,986 | 1.56 | 63.2 | 65.0 | +4.3 |
| logit_kl+feat_l2 | 16 | 5,986 | 1.56 | 63.5 | 65.9 | +6.0 |
| plain | 8 | 1,906 | 1.2 | 59.1 | 62.6 | +8.5 |
| label | 8 | 1,906 | 1.26 | 63.5 | 63.1 | -0.9 |
| logit_kl | 8 | 1,906 | 1.18 | 62.7 | 64.1 | +3.5 |
| logit_l2 | 8 | 1,906 | 1.25 | 63.1 | 64.1 | +2.5 |
| feat_l2 | 8 | 1,906 | 1.17 | 63.6 | 63.7 | +0.2 |
| feat_cos | 8 | 1,906 | 1.25 | 63.0 | 63.1 | +0.2 |
| logit_kl+feat_l2 | 8 | 1,906 | 1.27 | 62.4 | 64.2 | +4.4 |
| plain | 4 | 682 | 1.14 | 57.9 | 60.2 | +5.6 |
| label | 4 | 682 | 1.13 | 61.0 | 59.6 | -3.4 |
| logit_kl | 4 | 682 | 1.13 | 61.7 | 61.4 | -0.7 |
| logit_l2 | 4 | 682 | 1.13 | 61.1 | 60.7 | -1.0 |
| feat_l2 | 4 | 682 | 1.14 | 61.6 | 59.7 | -4.5 |
| feat_cos | 4 | 682 | 1.13 | 60.9 | 58.9 | -5.0 |
| logit_kl+feat_l2 | 4 | 682 | 1.13 | 61.8 | 61.0 | -1.8 |

## Hard samples over the reach

| objective | hidden | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% |
|---|---|---|---|---|---|---|---|---|---|---|
| teacher | 128 | 40.1 | 46.5 | 53.9 | 59.9 | 68.2 | 75.1 | 78.8 | 86.6 | 89.9 |
| plain | 16 | 29.6 | 39.1 | 44.3 | 53.1 | 63.8 | 70.0 | 77.5 | 82.2 | 87.8 |
| label | 16 | 30.2 | 43.4 | 48.6 | 58.3 | 68.5 | 75.6 | 82.1 | 86.4 | 92.0 |
| logit_kl | 16 | 32.4 | 44.2 | 48.9 | 57.3 | 67.0 | 74.1 | 80.7 | 85.7 | 90.9 |
| logit_l2 | 16 | 31.1 | 42.9 | 48.1 | 56.8 | 66.5 | 72.2 | 81.8 | 86.4 | 91.3 |
| feat_l2 | 16 | 31.2 | 41.8 | 47.7 | 58.1 | 67.1 | 74.0 | 80.5 | 84.9 | 90.0 |
| feat_cos | 16 | 28.2 | 40.7 | 48.8 | 55.9 | 67.1 | 73.3 | 79.5 | 84.6 | 90.8 |
| logit_kl+feat_l2 | 16 | 30.5 | 41.4 | 47.2 | 56.1 | 66.5 | 72.9 | 81.3 | 85.2 | 90.2 |
| plain | 8 | 27.6 | 37.7 | 43.2 | 52.1 | 59.9 | 67.7 | 75.8 | 80.9 | 87.4 |
| label | 8 | 30.3 | 42.3 | 45.8 | 55.7 | 66.8 | 72.7 | 80.5 | 86.5 | 90.9 |
| logit_kl | 8 | 31.2 | 40.8 | 47.5 | 55.0 | 64.6 | 70.8 | 78.9 | 85.0 | 90.3 |
| logit_l2 | 8 | 31.1 | 41.2 | 46.5 | 54.8 | 64.0 | 71.7 | 80.1 | 86.8 | 91.3 |
| feat_l2 | 8 | 31.2 | 42.1 | 47.1 | 56.9 | 66.1 | 72.7 | 79.1 | 86.3 | 91.2 |
| feat_cos | 8 | 29.0 | 40.2 | 46.3 | 55.7 | 65.5 | 72.6 | 80.5 | 86.7 | 90.9 |
| logit_kl+feat_l2 | 8 | 31.1 | 41.4 | 46.8 | 54.6 | 63.3 | 71.1 | 79.0 | 84.2 | 90.1 |
| plain | 4 | 26.9 | 36.3 | 43.1 | 50.5 | 58.6 | 65.8 | 73.3 | 80.8 | 86.2 |
| label | 4 | 30.6 | 39.6 | 44.4 | 53.5 | 61.8 | 68.3 | 77.0 | 84.3 | 89.2 |
| logit_kl | 4 | 28.8 | 40.6 | 45.8 | 54.9 | 63.5 | 69.4 | 77.9 | 84.7 | 90.0 |
| logit_l2 | 4 | 27.7 | 38.5 | 45.0 | 53.5 | 61.5 | 68.1 | 78.6 | 86.2 | 90.6 |
| feat_l2 | 4 | 31.5 | 41.2 | 44.2 | 53.7 | 63.1 | 68.5 | 76.5 | 84.9 | 90.5 |
| feat_cos | 4 | 31.0 | 40.7 | 42.1 | 51.3 | 61.6 | 69.0 | 77.6 | 85.2 | 89.9 |
| logit_kl+feat_l2 | 4 | 28.5 | 40.5 | 46.1 | 54.6 | 62.7 | 69.9 | 78.2 | 85.8 | 89.9 |
