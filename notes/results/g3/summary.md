# Results: g3

Top-1 accuracy (%) over the candidate objects at each reach completion. Mean ± std over 3 seeds; "combined" rows average the listed models. "Hard" = samples where a layout-only model picks the wrong object, "predictable" = where it picks the right one; a model that reads the person scores alike on both.

Two progress axes: **onset** (0% = the reaching hand starts to move) and **recording** (0% = first recorded frame). Models run causally from the first recorded frame in both cases.

## Unseen subjects - hard samples - onset axis

| sensors | input | n | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| one RGB camera | estimated 2D keypoints | 214 | 29.6 ± 1.2 | 41.9 ± 2.7 | 50.3 ± 2.0 | 56.9 ± 0.8 | 69.9 ± 0.9 | 74.0 ± 1.5 | 82.2 ± 1.9 | 85.8 ± 1.2 | 91.4 ± 1.2 |
| one RGB camera | learned 3D lift of the hand | 214 | 37.2 ± 1.5 | 42.8 ± 0.6 | 48.4 ± 0.2 | 58.7 ± 0.6 | 69.3 ± 0.9 | 76.2 ± 2.0 | 82.6 ± 0.8 | 86.3 ± 0.2 | 88.8 ± 0.4 |
| one RGB camera | 2D + learned 3D lift (combined) | 214 | 32.9 ± 1.2 | 45.2 ± 1.0 | 50.9 ± 0.7 | 60.0 ± 1.5 | 69.5 ± 0.6 | 78.7 ± 0.2 | 83.8 ± 1.0 | 86.4 ± 0.4 | 91.3 ± 0.6 |
| one RGB camera | 2D, trained to imitate the two-camera model | 214 | 30.2 ± 1.5 | 39.1 ± 1.2 | 44.9 ± 1.5 | 51.7 ± 1.9 | 62.3 ± 1.0 | 68.4 ± 0.2 | 76.2 ± 1.7 | 81.8 ± 1.0 | 88.0 ± 1.0 |
| one RGB camera | 2D + learned lift, both imitating the two-camera model (combined) | 214 | 34.4 ± 1.4 | 42.2 ± 0.6 | 46.9 ± 1.1 | 54.7 ± 0.8 | 67.6 ± 1.2 | 72.6 ± 1.0 | 79.1 ± 0.4 | 84.7 ± 0.9 | 88.9 ± 0.2 |
| one RGB-D camera | keypoints lifted with the depth image | 214 | 37.7 ± 0.8 | 46.3 ± 1.7 | 55.5 ± 0.2 | 61.5 ± 2.2 | 67.4 ± 2.5 | 79.4 ± 1.4 | 88.8 ± 1.0 | 92.1 ± 0.4 | 93.8 ± 0.6 |
| one RGB-D camera | depth lift + 2D + learned lift (combined) | 214 | 37.9 ± 0.7 | 46.9 ± 1.2 | 52.6 ± 0.4 | 62.8 ± 1.0 | 72.9 ± 0.7 | 83.0 ± 0.9 | 86.1 ± 1.0 | 91.3 ± 0.6 | 94.5 ± 0.2 |
| two RGB cameras | triangulated 3D keypoints | 100 | 37.1 ± 1.7 | 53.2 ± 0.8 | 63.9 ± 0.5 | 72.7 ± 3.3 | 83.7 ± 0.5 | 90.0 ± 0.0 | 97.3 ± 1.2 | 98.7 ± 0.5 | 98.7 ± 0.5 |
| two RGB cameras | triangulated 3D + both cameras' 2D (combined) | 100 | 35.0 ± 1.4 | 52.0 ± 2.4 | 63.3 ± 1.7 | 76.0 ± 2.2 | 85.0 ± 2.2 | 92.7 ± 0.5 | 96.0 ± 0.8 | 98.7 ± 0.5 | 100.0 ± 0.0 |
| two RGB cameras | triangulated 3D + both cameras' 2D and lifts (combined) | 100 | 35.7 ± 0.5 | 48.3 ± 2.9 | 58.0 ± 0.8 | 65.3 ± 2.4 | 82.0 ± 1.6 | 91.7 ± 0.5 | 94.7 ± 0.5 | 99.3 ± 0.5 | 100.0 ± 0.0 |
| ceiling: dataset hand annotation | 2D | 214 | 37.2 ± 1.3 | 41.4 ± 1.5 | 49.1 ± 1.0 | 59.8 ± 0.7 | 70.8 ± 2.0 | 78.5 ± 0.7 | 88.3 ± 0.7 | 93.8 ± 0.6 | 95.2 ± 0.2 |
| ceiling: dataset hand annotation | 3D | 214 | 42.3 ± 0.2 | 50.1 ± 1.0 | 55.0 ± 0.6 | 71.1 ± 0.6 | 84.5 ± 1.0 | 94.2 ± 0.4 | 98.1 ± 0.4 | 98.8 ± 0.4 | 99.7 ± 0.2 |
| bias study, one RGB camera | no debiasing | 214 | 25.4 ± 0.4 | 32.7 ± 1.9 | 41.1 ± 2.7 | 50.3 ± 1.8 | 59.8 ± 1.7 | 69.3 ± 1.6 | 76.3 ± 1.2 | 82.6 ± 0.6 | 88.8 ± 0.4 |
| bias study, one RGB camera | layout-only model added to the logits in training | 214 | 29.6 ± 1.2 | 41.9 ± 2.7 | 50.3 ± 2.0 | 56.9 ± 0.8 | 69.9 ± 0.9 | 74.0 ± 1.5 | 82.2 ± 1.9 | 85.8 ± 1.2 | 91.4 ± 1.2 |
| bias study, one RGB camera | loss weighted by 1 / layout probability | 214 | 31.2 ± 0.8 | 40.5 ± 1.9 | 49.5 ± 0.4 | 57.3 ± 1.1 | 68.1 ± 1.0 | 75.2 ± 0.7 | 82.4 ± 0.6 | 85.7 ± 0.2 | 90.8 ± 0.8 |
| bias study, one RGB camera | distractors resampled from target positions (no layout model) | 214 | 33.5 ± 2.1 | 45.8 ± 1.0 | 52.8 ± 0.7 | 58.3 ± 1.4 | 68.8 ± 1.2 | 74.5 ± 0.4 | 81.2 ± 1.0 | 84.6 ± 0.4 | 90.0 ± 0.2 |

## Unseen subjects - hard samples - recording axis

| sensors | input | n | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| one RGB camera | estimated 2D keypoints | 214 | 30.1 ± 0.8 | 39.7 ± 2.0 | 47.0 ± 1.2 | 55.0 ± 0.2 | 67.8 ± 1.1 | 73.4 ± 1.7 | 81.8 ± 2.3 | 85.5 ± 1.3 | 91.4 ± 1.2 |
| one RGB camera | learned 3D lift of the hand | 214 | 35.0 ± 1.0 | 41.3 ± 0.6 | 45.0 ± 0.2 | 57.0 ± 1.1 | 67.4 ± 0.8 | 74.3 ± 2.0 | 81.8 ± 0.8 | 86.1 ± 0.4 | 89.1 ± 0.2 |
| one RGB camera | 2D + learned 3D lift (combined) | 214 | 31.8 ± 0.8 | 42.1 ± 0.8 | 48.8 ± 0.4 | 57.8 ± 1.7 | 68.7 ± 0.8 | 77.6 ± 0.4 | 83.2 ± 1.5 | 86.3 ± 0.6 | 91.3 ± 0.6 |
| one RGB camera | 2D, trained to imitate the two-camera model | 214 | 29.2 ± 0.6 | 37.5 ± 1.6 | 41.4 ± 1.9 | 50.5 ± 2.0 | 59.5 ± 1.8 | 67.3 ± 0.4 | 74.8 ± 1.1 | 81.3 ± 1.3 | 88.0 ± 1.0 |
| one RGB camera | 2D + learned lift, both imitating the two-camera model (combined) | 214 | 32.9 ± 1.0 | 40.0 ± 1.2 | 44.7 ± 0.9 | 52.6 ± 0.8 | 65.4 ± 1.0 | 70.9 ± 0.8 | 78.2 ± 0.4 | 84.1 ± 1.0 | 88.9 ± 0.2 |
| one RGB-D camera | keypoints lifted with the depth image | 214 | 37.7 ± 1.2 | 43.6 ± 0.9 | 52.2 ± 1.4 | 59.8 ± 1.7 | 66.0 ± 1.7 | 77.1 ± 1.5 | 88.6 ± 0.9 | 92.2 ± 0.2 | 93.8 ± 0.6 |
| one RGB-D camera | depth lift + 2D + learned lift (combined) | 214 | 35.4 ± 1.0 | 43.5 ± 1.3 | 50.3 ± 0.8 | 61.5 ± 0.9 | 72.0 ± 0.4 | 81.5 ± 0.4 | 86.0 ± 0.8 | 90.8 ± 0.6 | 94.5 ± 0.2 |
| two RGB cameras | triangulated 3D keypoints | 100 | 35.9 ± 0.8 | 53.7 ± 1.4 | 65.5 ± 0.9 | 68.0 ± 4.3 | 79.3 ± 0.9 | 88.3 ± 1.2 | 95.0 ± 1.6 | 98.7 ± 0.5 | 98.7 ± 0.5 |
| two RGB cameras | triangulated 3D + both cameras' 2D (combined) | 100 | 34.3 ± 1.2 | 50.7 ± 1.2 | 62.0 ± 2.2 | 73.0 ± 2.8 | 81.3 ± 2.1 | 92.0 ± 0.8 | 95.0 ± 0.8 | 98.3 ± 0.5 | 100.0 ± 0.0 |
| two RGB cameras | triangulated 3D + both cameras' 2D and lifts (combined) | 100 | 33.7 ± 0.5 | 46.7 ± 3.3 | 57.7 ± 2.1 | 63.0 ± 0.8 | 77.7 ± 1.2 | 90.7 ± 0.5 | 93.7 ± 0.5 | 99.0 ± 0.8 | 100.0 ± 0.0 |
| ceiling: dataset hand annotation | 2D | 214 | 37.0 ± 1.0 | 40.3 ± 1.2 | 47.1 ± 1.1 | 54.5 ± 1.1 | 67.3 ± 2.9 | 78.0 ± 0.8 | 86.4 ± 0.4 | 93.8 ± 0.6 | 95.2 ± 0.2 |
| ceiling: dataset hand annotation | 3D | 214 | 42.2 ± 0.4 | 49.5 ± 1.0 | 53.0 ± 0.4 | 66.3 ± 0.4 | 80.5 ± 0.2 | 90.8 ± 0.4 | 97.3 ± 0.4 | 98.8 ± 0.2 | 99.7 ± 0.2 |
| bias study, one RGB camera | no debiasing | 214 | 25.5 ± 0.2 | 31.5 ± 1.6 | 38.3 ± 1.7 | 48.3 ± 2.1 | 57.5 ± 0.8 | 68.7 ± 2.0 | 75.5 ± 1.1 | 81.9 ± 1.0 | 88.8 ± 0.4 |
| bias study, one RGB camera | layout-only model added to the logits in training | 214 | 30.1 ± 0.8 | 39.7 ± 2.0 | 47.0 ± 1.2 | 55.0 ± 0.2 | 67.8 ± 1.1 | 73.4 ± 1.7 | 81.8 ± 2.3 | 85.5 ± 1.3 | 91.4 ± 1.2 |
| bias study, one RGB camera | loss weighted by 1 / layout probability | 214 | 31.2 ± 0.8 | 39.1 ± 0.8 | 45.6 ± 1.2 | 55.0 ± 0.6 | 66.0 ± 0.8 | 74.5 ± 1.2 | 81.0 ± 0.6 | 85.5 ± 0.4 | 91.0 ± 0.9 |
| bias study, one RGB camera | distractors resampled from target positions (no layout model) | 214 | 32.4 ± 1.0 | 44.9 ± 1.4 | 51.1 ± 0.8 | 56.7 ± 1.3 | 67.3 ± 1.4 | 72.6 ± 0.6 | 79.6 ± 0.8 | 84.4 ± 0.6 | 90.0 ± 0.2 |

## Unseen subjects - predictable vs hard vs all - onset axis

| sensors | input | samples | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| one RGB camera | estimated 2D keypoints | predictable (152) | 45.6 | 51.1 | 56.8 | 60.5 | 66.0 | 79.6 | 83.3 | 87.7 | 91.0 |
| one RGB camera | estimated 2D keypoints | hard (214) | 29.6 | 41.9 | 50.3 | 56.9 | 69.9 | 74.0 | 82.2 | 85.8 | 91.4 |
| one RGB camera | estimated 2D keypoints | all (366) | 36.2 | 45.7 | 53.0 | 58.4 | 68.3 | 76.3 | 82.7 | 86.6 | 91.3 |
| one RGB camera | learned 3D lift of the hand | predictable (152) | 52.4 | 54.2 | 54.6 | 59.9 | 70.0 | 80.3 | 88.2 | 90.4 | 93.0 |
| one RGB camera | learned 3D lift of the hand | hard (214) | 37.2 | 42.8 | 48.4 | 58.7 | 69.3 | 76.2 | 82.6 | 86.3 | 88.8 |
| one RGB camera | learned 3D lift of the hand | all (366) | 43.5 | 47.5 | 51.0 | 59.2 | 69.6 | 77.9 | 84.9 | 88.0 | 90.5 |
| one RGB camera | 2D + learned 3D lift (combined) | predictable (152) | 50.4 | 56.8 | 57.9 | 63.8 | 72.1 | 82.0 | 87.1 | 90.1 | 95.0 |
| one RGB camera | 2D + learned 3D lift (combined) | hard (214) | 32.9 | 45.2 | 50.9 | 60.0 | 69.5 | 78.7 | 83.8 | 86.4 | 91.3 |
| one RGB camera | 2D + learned 3D lift (combined) | all (366) | 40.2 | 50.0 | 53.8 | 61.6 | 70.6 | 80.1 | 85.2 | 88.0 | 92.8 |
| one RGB camera | 2D, trained to imitate the two-camera model | predictable (152) | 45.0 | 50.2 | 57.2 | 60.1 | 66.9 | 79.2 | 84.6 | 88.8 | 91.9 |
| one RGB camera | 2D, trained to imitate the two-camera model | hard (214) | 30.2 | 39.1 | 44.9 | 51.7 | 62.3 | 68.4 | 76.2 | 81.8 | 88.0 |
| one RGB camera | 2D, trained to imitate the two-camera model | all (366) | 36.3 | 43.7 | 50.0 | 55.2 | 64.2 | 72.9 | 79.7 | 84.7 | 89.6 |
| one RGB camera | 2D + learned lift, both imitating the two-camera model (combined) | predictable (152) | 47.4 | 53.3 | 57.7 | 62.3 | 69.5 | 79.4 | 86.0 | 91.2 | 94.5 |
| one RGB camera | 2D + learned lift, both imitating the two-camera model (combined) | hard (214) | 34.4 | 42.2 | 46.9 | 54.7 | 67.6 | 72.6 | 79.1 | 84.7 | 88.9 |
| one RGB camera | 2D + learned lift, both imitating the two-camera model (combined) | all (366) | 39.8 | 46.8 | 51.4 | 57.8 | 68.4 | 75.4 | 82.0 | 87.4 | 91.3 |
| one RGB-D camera | keypoints lifted with the depth image | predictable (152) | 49.1 | 49.8 | 53.3 | 57.9 | 66.0 | 69.7 | 79.8 | 89.7 | 94.5 |
| one RGB-D camera | keypoints lifted with the depth image | hard (214) | 37.7 | 46.3 | 55.5 | 61.5 | 67.4 | 79.4 | 88.8 | 92.1 | 93.8 |
| one RGB-D camera | keypoints lifted with the depth image | all (366) | 42.4 | 47.7 | 54.6 | 60.0 | 66.8 | 75.4 | 85.1 | 91.1 | 94.1 |
| one RGB-D camera | depth lift + 2D + learned lift (combined) | predictable (152) | 55.5 | 56.8 | 58.1 | 61.8 | 73.0 | 80.7 | 88.2 | 91.9 | 96.7 |
| one RGB-D camera | depth lift + 2D + learned lift (combined) | hard (214) | 37.9 | 46.9 | 52.6 | 62.8 | 72.9 | 83.0 | 86.1 | 91.3 | 94.5 |
| one RGB-D camera | depth lift + 2D + learned lift (combined) | all (366) | 45.2 | 51.0 | 54.9 | 62.4 | 73.0 | 82.1 | 87.0 | 91.5 | 95.4 |
| two RGB cameras | triangulated 3D keypoints | predictable (83) | 49.5 | 51.8 | 55.8 | 61.4 | 69.5 | 81.5 | 92.8 | 96.4 | 98.4 |
| two RGB cameras | triangulated 3D keypoints | hard (100) | 37.1 | 53.2 | 63.9 | 72.7 | 83.7 | 90.0 | 97.3 | 98.7 | 98.7 |
| two RGB cameras | triangulated 3D keypoints | all (183) | 42.7 | 52.6 | 60.2 | 67.6 | 77.2 | 86.2 | 95.3 | 97.6 | 98.5 |
| two RGB cameras | triangulated 3D + both cameras' 2D (combined) | predictable (83) | 57.0 | 60.2 | 63.5 | 69.1 | 74.3 | 85.5 | 96.0 | 96.4 | 99.6 |
| two RGB cameras | triangulated 3D + both cameras' 2D (combined) | hard (100) | 35.0 | 52.0 | 63.3 | 76.0 | 85.0 | 92.7 | 96.0 | 98.7 | 100.0 |
| two RGB cameras | triangulated 3D + both cameras' 2D (combined) | all (183) | 45.0 | 55.7 | 63.4 | 72.9 | 80.1 | 89.4 | 96.0 | 97.6 | 99.8 |
| two RGB cameras | triangulated 3D + both cameras' 2D and lifts (combined) | predictable (83) | 58.2 | 58.6 | 65.1 | 69.5 | 75.5 | 85.9 | 94.4 | 95.6 | 98.8 |
| two RGB cameras | triangulated 3D + both cameras' 2D and lifts (combined) | hard (100) | 35.7 | 48.3 | 58.0 | 65.3 | 82.0 | 91.7 | 94.7 | 99.3 | 100.0 |
| two RGB cameras | triangulated 3D + both cameras' 2D and lifts (combined) | all (183) | 45.9 | 53.0 | 61.2 | 67.2 | 79.1 | 89.1 | 94.5 | 97.6 | 99.5 |
| ceiling: dataset hand annotation | 2D | predictable (152) | 35.2 | 44.6 | 48.2 | 52.0 | 65.0 | 78.2 | 85.1 | 91.9 | 95.6 |
| ceiling: dataset hand annotation | 2D | hard (214) | 37.2 | 41.4 | 49.1 | 59.8 | 70.8 | 78.5 | 88.3 | 93.8 | 95.2 |
| ceiling: dataset hand annotation | 2D | all (366) | 36.4 | 42.7 | 48.7 | 56.5 | 68.4 | 78.4 | 87.0 | 93.0 | 95.4 |
| ceiling: dataset hand annotation | 3D | predictable (152) | 44.8 | 49.2 | 53.0 | 56.2 | 73.6 | 88.3 | 98.2 | 98.9 | 99.8 |
| ceiling: dataset hand annotation | 3D | hard (214) | 42.3 | 50.1 | 55.0 | 71.1 | 84.5 | 94.2 | 98.1 | 98.8 | 99.7 |
| ceiling: dataset hand annotation | 3D | all (366) | 43.4 | 49.7 | 54.2 | 64.9 | 79.9 | 91.8 | 98.2 | 98.8 | 99.7 |
| bias study, one RGB camera | no debiasing | predictable (152) | 60.3 | 65.1 | 70.4 | 73.2 | 80.7 | 85.7 | 87.9 | 90.6 | 94.3 |
| bias study, one RGB camera | no debiasing | hard (214) | 25.4 | 32.7 | 41.1 | 50.3 | 59.8 | 69.3 | 76.3 | 82.6 | 88.8 |
| bias study, one RGB camera | no debiasing | all (366) | 39.9 | 46.2 | 53.3 | 59.8 | 68.5 | 76.1 | 81.1 | 85.9 | 91.1 |
| bias study, one RGB camera | layout-only model added to the logits in training | predictable (152) | 45.6 | 51.1 | 56.8 | 60.5 | 66.0 | 79.6 | 83.3 | 87.7 | 91.0 |
| bias study, one RGB camera | layout-only model added to the logits in training | hard (214) | 29.6 | 41.9 | 50.3 | 56.9 | 69.9 | 74.0 | 82.2 | 85.8 | 91.4 |
| bias study, one RGB camera | layout-only model added to the logits in training | all (366) | 36.2 | 45.7 | 53.0 | 58.4 | 68.3 | 76.3 | 82.7 | 86.6 | 91.3 |
| bias study, one RGB camera | loss weighted by 1 / layout probability | predictable (152) | 48.7 | 51.5 | 61.6 | 63.8 | 68.4 | 79.4 | 84.6 | 87.7 | 93.0 |
| bias study, one RGB camera | loss weighted by 1 / layout probability | hard (214) | 31.2 | 40.5 | 49.5 | 57.3 | 68.1 | 75.2 | 82.4 | 85.7 | 90.8 |
| bias study, one RGB camera | loss weighted by 1 / layout probability | all (366) | 38.4 | 45.1 | 54.6 | 60.0 | 68.2 | 77.0 | 83.3 | 86.5 | 91.7 |
| bias study, one RGB camera | distractors resampled from target positions (no layout model) | predictable (152) | 42.1 | 47.8 | 53.9 | 58.8 | 67.1 | 75.9 | 80.5 | 84.9 | 89.7 |
| bias study, one RGB camera | distractors resampled from target positions (no layout model) | hard (214) | 33.5 | 45.8 | 52.8 | 58.3 | 68.8 | 74.5 | 81.2 | 84.6 | 90.0 |
| bias study, one RGB camera | distractors resampled from target positions (no layout model) | all (366) | 37.1 | 46.6 | 53.3 | 58.5 | 68.1 | 75.0 | 80.9 | 84.7 | 89.9 |

## Seen subjects, unseen recordings - hard samples - onset axis

| sensors | input | n | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| one RGB camera | estimated 2D keypoints | 73 | 39.7 ± 1.1 | 48.4 ± 2.3 | 56.2 ± 3.4 | 60.3 ± 4.0 | 72.1 ± 3.9 | 79.9 ± 1.7 | 87.2 ± 0.6 | 91.3 ± 2.3 | 94.5 ± 1.1 |
| one RGB camera | learned 3D lift of the hand | 73 | 37.0 ± 1.1 | 37.4 ± 2.6 | 53.0 ± 3.4 | 64.4 ± 0.0 | 78.1 ± 3.0 | 83.6 ± 1.1 | 89.0 ± 1.1 | 94.1 ± 0.6 | 97.3 ± 1.1 |
| one RGB camera | 2D + learned 3D lift (combined) | 73 | 37.9 ± 1.7 | 50.7 ± 1.1 | 62.6 ± 2.3 | 64.4 ± 1.1 | 73.5 ± 1.7 | 84.5 ± 0.6 | 93.2 ± 1.1 | 93.6 ± 0.6 | 96.8 ± 1.3 |
| one RGB camera | 2D, trained to imitate the two-camera model | 73 | 32.9 ± 1.9 | 41.1 ± 1.9 | 50.7 ± 1.9 | 58.4 ± 4.7 | 73.5 ± 2.8 | 78.1 ± 1.9 | 84.9 ± 1.9 | 87.7 ± 1.1 | 91.3 ± 0.6 |
| one RGB camera | 2D + learned lift, both imitating the two-camera model (combined) | 73 | 32.4 ± 3.9 | 40.2 ± 1.7 | 53.0 ± 0.6 | 62.6 ± 1.3 | 79.0 ± 1.7 | 84.0 ± 0.6 | 91.3 ± 1.7 | 93.6 ± 0.6 | 95.4 ± 0.6 |
| one RGB-D camera | keypoints lifted with the depth image | 73 | 42.5 ± 3.0 | 50.7 ± 1.1 | 60.3 ± 1.9 | 61.6 ± 3.0 | 69.4 ± 0.6 | 83.6 ± 0.0 | 92.7 ± 1.7 | 95.0 ± 0.6 | 97.3 ± 1.1 |
| one RGB-D camera | depth lift + 2D + learned lift (combined) | 73 | 45.2 ± 2.2 | 54.3 ± 0.6 | 59.4 ± 1.3 | 68.9 ± 2.3 | 79.9 ± 1.7 | 87.7 ± 1.1 | 93.6 ± 0.6 | 97.3 ± 1.1 | 99.5 ± 0.6 |
| two RGB cameras | triangulated 3D keypoints | 32 | 37.1 ± 2.9 | 38.5 ± 1.5 | 52.1 ± 3.9 | 63.5 ± 5.3 | 83.3 ± 3.9 | 91.7 ± 3.9 | 88.5 ± 2.9 | 95.8 ± 1.5 | 100.0 ± 0.0 |
| two RGB cameras | triangulated 3D + both cameras' 2D (combined) | 32 | 39.6 ± 3.9 | 47.9 ± 1.5 | 58.3 ± 2.9 | 69.8 ± 2.9 | 85.4 ± 2.9 | 88.5 ± 1.5 | 94.8 ± 1.5 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| two RGB cameras | triangulated 3D + both cameras' 2D and lifts (combined) | 32 | 41.7 ± 1.5 | 42.7 ± 1.5 | 50.0 ± 4.4 | 69.8 ± 1.5 | 83.3 ± 1.5 | 87.5 ± 0.0 | 92.7 ± 1.5 | 99.0 ± 1.5 | 100.0 ± 0.0 |
| ceiling: dataset hand annotation | 2D | 73 | 29.0 ± 1.3 | 34.5 ± 1.9 | 48.7 ± 1.3 | 60.2 ± 1.1 | 69.2 ± 1.3 | 83.3 ± 2.3 | 86.5 ± 0.6 | 91.3 ± 0.6 | 92.7 ± 1.7 |
| ceiling: dataset hand annotation | 3D | 73 | 26.8 ± 0.0 | 35.4 ± 0.6 | 55.0 ± 1.7 | 67.1 ± 1.1 | 79.7 ± 2.3 | 93.8 ± 0.0 | 96.1 ± 0.6 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| bias study, one RGB camera | no debiasing | 73 | 27.4 ± 3.0 | 34.7 ± 2.8 | 40.2 ± 0.6 | 49.3 ± 1.9 | 64.4 ± 3.0 | 73.1 ± 2.3 | 79.9 ± 1.3 | 84.9 ± 1.1 | 89.0 ± 2.2 |
| bias study, one RGB camera | layout-only model added to the logits in training | 73 | 39.7 ± 1.1 | 48.4 ± 2.3 | 56.2 ± 3.4 | 60.3 ± 4.0 | 72.1 ± 3.9 | 79.9 ± 1.7 | 87.2 ± 0.6 | 91.3 ± 2.3 | 94.5 ± 1.1 |
| bias study, one RGB camera | loss weighted by 1 / layout probability | 73 | 39.3 ± 4.2 | 48.4 ± 1.3 | 54.3 ± 1.3 | 59.8 ± 1.3 | 72.1 ± 1.3 | 77.6 ± 2.3 | 83.6 ± 0.0 | 89.5 ± 1.7 | 93.2 ± 1.1 |
| bias study, one RGB camera | distractors resampled from target positions (no layout model) | 73 | 34.2 ± 3.0 | 44.7 ± 2.3 | 52.1 ± 2.2 | 59.8 ± 7.9 | 69.9 ± 1.1 | 78.5 ± 2.8 | 89.0 ± 1.1 | 90.4 ± 3.0 | 95.0 ± 0.6 |

## Seen subjects, unseen recordings - hard samples - recording axis

| sensors | input | n | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| one RGB camera | estimated 2D keypoints | 73 | 40.2 ± 3.4 | 47.0 ± 4.5 | 50.2 ± 1.3 | 57.1 ± 5.0 | 63.0 ± 5.1 | 74.9 ± 2.8 | 85.4 ± 0.6 | 90.4 ± 1.1 | 94.1 ± 1.3 |
| one RGB camera | learned 3D lift of the hand | 73 | 38.8 ± 2.8 | 41.5 ± 2.3 | 48.5 ± 3.0 | 57.4 ± 2.3 | 63.0 ± 1.1 | 79.0 ± 1.3 | 84.9 ± 0.0 | 91.8 ± 0.0 | 97.3 ± 1.1 |
| one RGB camera | 2D + learned 3D lift (combined) | 73 | 38.4 ± 1.9 | 48.9 ± 1.3 | 58.0 ± 0.6 | 58.9 ± 1.9 | 65.8 ± 1.9 | 76.7 ± 2.2 | 89.0 ± 0.0 | 92.2 ± 1.7 | 96.8 ± 1.3 |
| one RGB camera | 2D, trained to imitate the two-camera model | 73 | 35.2 ± 1.7 | 35.6 ± 1.1 | 42.5 ± 1.9 | 53.4 ± 3.9 | 60.3 ± 3.0 | 74.9 ± 0.6 | 82.2 ± 1.9 | 86.3 ± 1.1 | 90.9 ± 1.3 |
| one RGB camera | 2D + learned lift, both imitating the two-camera model (combined) | 73 | 37.0 ± 3.4 | 36.5 ± 0.6 | 42.5 ± 3.0 | 52.5 ± 1.7 | 68.5 ± 3.0 | 78.1 ± 1.1 | 88.1 ± 0.6 | 92.7 ± 1.3 | 95.4 ± 0.6 |
| one RGB-D camera | keypoints lifted with the depth image | 73 | 45.7 ± 1.7 | 53.9 ± 2.3 | 54.8 ± 1.1 | 57.5 ± 1.9 | 64.8 ± 1.7 | 76.3 ± 0.6 | 88.6 ± 2.6 | 95.0 ± 0.6 | 95.9 ± 1.1 |
| one RGB-D camera | depth lift + 2D + learned lift (combined) | 73 | 44.3 ± 1.3 | 53.0 ± 1.7 | 57.1 ± 1.3 | 62.1 ± 2.3 | 68.0 ± 1.7 | 84.0 ± 1.3 | 90.9 ± 0.6 | 96.3 ± 1.3 | 99.5 ± 0.6 |
| two RGB cameras | triangulated 3D keypoints | 32 | 35.0 ± 4.4 | 41.7 ± 1.5 | 52.1 ± 1.5 | 56.2 ± 5.1 | 72.9 ± 1.5 | 88.5 ± 3.9 | 89.6 ± 1.5 | 95.8 ± 1.5 | 100.0 ± 0.0 |
| two RGB cameras | triangulated 3D + both cameras' 2D (combined) | 32 | 38.5 ± 2.9 | 49.0 ± 1.5 | 57.3 ± 2.9 | 64.6 ± 3.9 | 74.0 ± 3.9 | 89.6 ± 1.5 | 92.7 ± 2.9 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| two RGB cameras | triangulated 3D + both cameras' 2D and lifts (combined) | 32 | 41.7 ± 1.5 | 41.7 ± 2.9 | 53.1 ± 2.6 | 60.4 ± 1.5 | 72.9 ± 1.5 | 87.5 ± 2.6 | 90.6 ± 0.0 | 99.0 ± 1.5 | 100.0 ± 0.0 |
| ceiling: dataset hand annotation | 2D | 73 | 30.0 ± 1.1 | 31.1 ± 2.3 | 39.7 ± 0.6 | 45.8 ± 1.1 | 55.7 ± 1.1 | 75.9 ± 3.0 | 87.0 ± 1.9 | 90.0 ± 0.6 | 92.7 ± 1.7 |
| ceiling: dataset hand annotation | 3D | 73 | 27.2 ± 0.0 | 32.9 ± 1.7 | 43.4 ± 1.7 | 56.8 ± 1.9 | 65.7 ± 2.3 | 82.8 ± 0.0 | 94.7 ± 0.6 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| bias study, one RGB camera | no debiasing | 73 | 27.4 ± 1.1 | 37.9 ± 1.7 | 38.4 ± 1.9 | 40.6 ± 3.4 | 49.8 ± 0.6 | 65.3 ± 1.7 | 76.7 ± 3.0 | 83.6 ± 1.1 | 88.6 ± 1.7 |
| bias study, one RGB camera | layout-only model added to the logits in training | 73 | 40.2 ± 3.4 | 47.0 ± 4.5 | 50.2 ± 1.3 | 57.1 ± 5.0 | 63.0 ± 5.1 | 74.9 ± 2.8 | 85.4 ± 0.6 | 90.4 ± 1.1 | 94.1 ± 1.3 |
| bias study, one RGB camera | loss weighted by 1 / layout probability | 73 | 41.6 ± 3.2 | 46.6 ± 1.1 | 49.8 ± 1.7 | 55.7 ± 3.4 | 62.1 ± 1.7 | 73.1 ± 1.3 | 82.2 ± 0.0 | 87.2 ± 2.3 | 92.7 ± 0.6 |
| bias study, one RGB camera | distractors resampled from target positions (no layout model) | 73 | 32.9 ± 1.1 | 41.1 ± 1.9 | 46.6 ± 2.2 | 51.6 ± 5.2 | 60.3 ± 1.1 | 72.6 ± 3.0 | 85.8 ± 0.6 | 89.5 ± 2.8 | 94.5 ± 1.1 |

## Seen subjects, unseen recordings - predictable vs hard vs all - onset axis

| sensors | input | samples | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| one RGB camera | estimated 2D keypoints | predictable (87) | 42.9 | 42.5 | 44.4 | 55.9 | 75.1 | 82.8 | 89.3 | 94.3 | 98.1 |
| one RGB camera | estimated 2D keypoints | hard (73) | 39.7 | 48.4 | 56.2 | 60.3 | 72.1 | 79.9 | 87.2 | 91.3 | 94.5 |
| one RGB camera | estimated 2D keypoints | all (160) | 41.5 | 45.2 | 49.8 | 57.9 | 73.8 | 81.5 | 88.3 | 92.9 | 96.5 |
| one RGB camera | learned 3D lift of the hand | predictable (87) | 39.5 | 36.0 | 48.3 | 64.4 | 82.4 | 86.2 | 92.7 | 95.4 | 97.7 |
| one RGB camera | learned 3D lift of the hand | hard (73) | 37.0 | 37.4 | 53.0 | 64.4 | 78.1 | 83.6 | 89.0 | 94.1 | 97.3 |
| one RGB camera | learned 3D lift of the hand | all (160) | 38.3 | 36.7 | 50.4 | 64.4 | 80.4 | 85.0 | 91.0 | 94.8 | 97.5 |
| one RGB camera | 2D + learned 3D lift (combined) | predictable (87) | 46.4 | 38.7 | 51.3 | 67.4 | 83.1 | 89.3 | 93.9 | 96.9 | 98.9 |
| one RGB camera | 2D + learned 3D lift (combined) | hard (73) | 37.9 | 50.7 | 62.6 | 64.4 | 73.5 | 84.5 | 93.2 | 93.6 | 96.8 |
| one RGB camera | 2D + learned 3D lift (combined) | all (160) | 42.5 | 44.2 | 56.5 | 66.0 | 78.8 | 87.1 | 93.5 | 95.4 | 97.9 |
| one RGB camera | 2D, trained to imitate the two-camera model | predictable (87) | 44.1 | 42.9 | 48.3 | 60.9 | 72.8 | 87.0 | 93.1 | 96.2 | 100.0 |
| one RGB camera | 2D, trained to imitate the two-camera model | hard (73) | 32.9 | 41.1 | 50.7 | 58.4 | 73.5 | 78.1 | 84.9 | 87.7 | 91.3 |
| one RGB camera | 2D, trained to imitate the two-camera model | all (160) | 39.0 | 42.1 | 49.4 | 59.8 | 73.1 | 82.9 | 89.4 | 92.3 | 96.0 |
| one RGB camera | 2D + learned lift, both imitating the two-camera model (combined) | predictable (87) | 41.8 | 42.5 | 52.9 | 66.3 | 77.8 | 88.9 | 96.2 | 98.1 | 99.6 |
| one RGB camera | 2D + learned lift, both imitating the two-camera model (combined) | hard (73) | 32.4 | 40.2 | 53.0 | 62.6 | 79.0 | 84.0 | 91.3 | 93.6 | 95.4 |
| one RGB camera | 2D + learned lift, both imitating the two-camera model (combined) | all (160) | 37.5 | 41.5 | 52.9 | 64.6 | 78.3 | 86.7 | 94.0 | 96.0 | 97.7 |
| one RGB-D camera | keypoints lifted with the depth image | predictable (87) | 29.9 | 37.9 | 54.8 | 67.8 | 78.2 | 84.3 | 94.3 | 97.7 | 98.5 |
| one RGB-D camera | keypoints lifted with the depth image | hard (73) | 42.5 | 50.7 | 60.3 | 61.6 | 69.4 | 83.6 | 92.7 | 95.0 | 97.3 |
| one RGB-D camera | keypoints lifted with the depth image | all (160) | 35.6 | 43.8 | 57.3 | 65.0 | 74.2 | 84.0 | 93.5 | 96.5 | 97.9 |
| one RGB-D camera | depth lift + 2D + learned lift (combined) | predictable (87) | 37.5 | 44.8 | 57.5 | 73.2 | 85.4 | 91.6 | 96.6 | 98.9 | 99.2 |
| one RGB-D camera | depth lift + 2D + learned lift (combined) | hard (73) | 45.2 | 54.3 | 59.4 | 68.9 | 79.9 | 87.7 | 93.6 | 97.3 | 99.5 |
| one RGB-D camera | depth lift + 2D + learned lift (combined) | all (160) | 41.0 | 49.2 | 58.3 | 71.2 | 82.9 | 89.8 | 95.2 | 98.1 | 99.4 |
| two RGB cameras | triangulated 3D keypoints | predictable (48) | 31.9 | 36.1 | 56.2 | 66.7 | 80.6 | 93.1 | 97.9 | 100.0 | 100.0 |
| two RGB cameras | triangulated 3D keypoints | hard (32) | 37.1 | 38.5 | 52.1 | 63.5 | 83.3 | 91.7 | 88.5 | 95.8 | 100.0 |
| two RGB cameras | triangulated 3D keypoints | all (80) | 34.0 | 37.1 | 54.6 | 65.4 | 81.7 | 92.5 | 94.2 | 98.3 | 100.0 |
| two RGB cameras | triangulated 3D + both cameras' 2D (combined) | predictable (48) | 43.1 | 51.4 | 64.6 | 75.0 | 90.3 | 97.9 | 97.9 | 97.9 | 99.3 |
| two RGB cameras | triangulated 3D + both cameras' 2D (combined) | hard (32) | 39.6 | 47.9 | 58.3 | 69.8 | 85.4 | 88.5 | 94.8 | 100.0 | 100.0 |
| two RGB cameras | triangulated 3D + both cameras' 2D (combined) | all (80) | 41.7 | 50.0 | 62.1 | 72.9 | 88.3 | 94.2 | 96.7 | 98.8 | 99.6 |
| two RGB cameras | triangulated 3D + both cameras' 2D and lifts (combined) | predictable (48) | 45.1 | 52.8 | 66.0 | 77.1 | 92.4 | 97.9 | 97.9 | 97.9 | 100.0 |
| two RGB cameras | triangulated 3D + both cameras' 2D and lifts (combined) | hard (32) | 41.7 | 42.7 | 50.0 | 69.8 | 83.3 | 87.5 | 92.7 | 99.0 | 100.0 |
| two RGB cameras | triangulated 3D + both cameras' 2D and lifts (combined) | all (80) | 43.8 | 48.8 | 59.6 | 74.2 | 88.8 | 93.8 | 95.8 | 98.3 | 100.0 |
| ceiling: dataset hand annotation | 2D | predictable (87) | 29.2 | 36.0 | 44.1 | 55.3 | 75.4 | 88.1 | 92.7 | 94.3 | 97.7 |
| ceiling: dataset hand annotation | 2D | hard (73) | 29.0 | 34.5 | 48.7 | 60.2 | 69.2 | 83.3 | 86.5 | 91.3 | 92.7 |
| ceiling: dataset hand annotation | 2D | all (160) | 29.1 | 35.3 | 46.2 | 57.5 | 72.6 | 85.9 | 89.9 | 92.9 | 95.4 |
| ceiling: dataset hand annotation | 3D | predictable (87) | 31.1 | 39.0 | 55.6 | 76.0 | 93.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| ceiling: dataset hand annotation | 3D | hard (73) | 26.8 | 35.4 | 55.0 | 67.1 | 79.7 | 93.8 | 96.1 | 100.0 | 100.0 |
| ceiling: dataset hand annotation | 3D | all (160) | 29.1 | 37.4 | 55.3 | 71.9 | 86.9 | 97.2 | 98.2 | 100.0 | 100.0 |
| bias study, one RGB camera | no debiasing | predictable (87) | 72.0 | 73.6 | 71.6 | 75.9 | 83.5 | 88.5 | 95.0 | 96.6 | 99.2 |
| bias study, one RGB camera | no debiasing | hard (73) | 27.4 | 34.7 | 40.2 | 49.3 | 64.4 | 73.1 | 79.9 | 84.9 | 89.0 |
| bias study, one RGB camera | no debiasing | all (160) | 51.7 | 55.8 | 57.3 | 63.7 | 74.8 | 81.5 | 88.1 | 91.2 | 94.6 |
| bias study, one RGB camera | layout-only model added to the logits in training | predictable (87) | 42.9 | 42.5 | 44.4 | 55.9 | 75.1 | 82.8 | 89.3 | 94.3 | 98.1 |
| bias study, one RGB camera | layout-only model added to the logits in training | hard (73) | 39.7 | 48.4 | 56.2 | 60.3 | 72.1 | 79.9 | 87.2 | 91.3 | 94.5 |
| bias study, one RGB camera | layout-only model added to the logits in training | all (160) | 41.5 | 45.2 | 49.8 | 57.9 | 73.8 | 81.5 | 88.3 | 92.9 | 96.5 |
| bias study, one RGB camera | loss weighted by 1 / layout probability | predictable (87) | 43.3 | 47.1 | 48.7 | 62.1 | 77.0 | 86.6 | 91.2 | 94.6 | 98.5 |
| bias study, one RGB camera | loss weighted by 1 / layout probability | hard (73) | 39.3 | 48.4 | 54.3 | 59.8 | 72.1 | 77.6 | 83.6 | 89.5 | 93.2 |
| bias study, one RGB camera | loss weighted by 1 / layout probability | all (160) | 41.5 | 47.7 | 51.2 | 61.0 | 74.8 | 82.5 | 87.7 | 92.3 | 96.0 |
| bias study, one RGB camera | distractors resampled from target positions (no layout model) | predictable (87) | 40.6 | 39.1 | 44.4 | 47.1 | 64.8 | 83.5 | 87.4 | 93.1 | 98.9 |
| bias study, one RGB camera | distractors resampled from target positions (no layout model) | hard (73) | 34.2 | 44.7 | 52.1 | 59.8 | 69.9 | 78.5 | 89.0 | 90.4 | 95.0 |
| bias study, one RGB camera | distractors resampled from target positions (no layout model) | all (160) | 37.7 | 41.7 | 47.9 | 52.9 | 67.1 | 81.2 | 88.1 | 91.9 | 97.1 |
