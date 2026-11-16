# Final results (final)

**This is the page to quote numbers from.** It is generated from `results/final/summary.json` by `experiments/make_tables.py`; the same numbers as CSV and LaTeX tables are in `docs/figures/tables/`.

## How to read the tables

- **Metric**: top-1 accuracy (%) over the candidate objects on the table (3 to 5 per scene). Mean of 5 training seeds.
- **Brackets**: 95% interval from resampling recordings 2,000 times (the two cameras of a recording are resampled together). It covers which recordings happen to be in the test set, not the choice of the two test subjects.
- **Reach completed**: 0% = the reaching hand starts to move, 100% = first contact with the target (the *onset axis*). Tables on the *recording axis* (0% = first recorded frame) are given further down for comparison with the first version.
- **Hard / predictable**: a model that sees only the object layout (no person) labels each sample. "Predictable" = it picks the target, "hard" = it does not. A model that reads the person scores alike on both.
- **Bias remedy**: main tables use the *layout model in the loss*. A model that sees only the object layout is trained first and frozen. While the main model trains, the layout model's log-probabilities are added to its scores before the loss, so whatever the layout already explains earns the main model nothing and it has to learn from the person. At test time the layout model is removed and the main model runs on its own. The comparison with the other remedies is in its own section.
- **Sensors**: every row states what it needs at test time. Object positions come from the dataset in all rows. No row uses the dataset's hand annotation at test time except the two ceiling rows.
- **Test sets**: unseen subjects = subjects 8 and 9 (never used for training or for any choice); seen subjects = held-out recordings of the training subjects.

## 1. Main result: unseen subjects, hard samples, onset axis

214 hard camera samples for one-camera rows, 100 hard recordings for two-camera rows.

| sensors | input | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% |
|---|---|---|---|---|---|---|---|---|---|---|
| one RGB camera | estimated 2D keypoints | 36.7 [31–43] | 43.0 [37–49] | 51.2 [45–58] | 61.7 [55–68] | 68.8 [62–75] | 75.6 [70–81] | 81.4 [76–86] | 85.3 [80–90] | 90.6 [86–94] |
| one RGB camera | 2D + learned 3D lift (combined) | 39.0 [32–45] | 45.5 [39–52] | 50.7 [43–58] | 62.1 [55–69] | 72.7 [66–79] | 79.9 [74–85] | 84.7 [80–89] | 87.9 [84–92] | 91.7 [88–95] |
| one RGB-D camera | keypoints lifted with the depth image | 39.4 [33–46] | 44.9 [38–52] | 52.9 [46–59] | 62.7 [56–70] | 73.7 [67–80] | 80.3 [75–86] | 91.1 [87–95] | 93.2 [89–96] | 96.3 [93–98] |
| one RGB-D camera | depth lift + 2D + learned lift (combined) | 36.9 [30–44] | 45.5 [38–53] | 52.9 [46–60] | 65.6 [59–72] | 74.5 [68–81] | 84.0 [79–89] | 88.9 [84–93] | 91.5 [88–95] | 95.1 [92–98] |
| two RGB cameras | triangulated 3D keypoints | 38.2 [30–47] | 54.0 [45–63] | 62.8 [54–72] | 72.8 [65–81] | 84.2 [78–90] | 89.4 [84–95] | 97.2 [94–100] | 98.8 [96–100] | 99.0 [97–100] |
| two RGB cameras | triangulated 3D + both cameras' 2D (combined) | 40.6 [32–50] | 51.6 [42–61] | 60.8 [52–70] | 75.6 [67–83] | 84.2 [78–90] | 90.8 [85–96] | 95.4 [92–99] | 99.2 [98–100] | 99.8 [99–100] |
| ceiling: dataset hand annotation | 2D | 37.0 [32–42] | 41.2 [36–47] | 48.7 [42–55] | 59.8 [53–66] | 71.7 [66–78] | 79.0 [74–84] | 88.5 [84–93] | 93.7 [90–97] | 95.1 [92–98] |
| ceiling: dataset hand annotation | 3D | 42.5 [36–49] | 50.1 [43–57] | 54.9 [48–62] | 71.4 [64–78] | 84.2 [78–89] | 93.7 [90–97] | 98.1 [95–100] | 98.5 [96–100] | 99.4 [98–100] |

### Against the project targets (hard samples)

| reach completed | target | one RGB camera | one RGB-D camera | two RGB cameras |
|---|---|---|---|---|
| 20% | 35 | 46 [39–52] ✓ | 46 [38–53] ✓ | 52 [42–61] ✓ |
| 30% | 60 | 51 [43–58] | 53 [46–60] | 61 [52–70] ✓ |
| 50% | 80 | 73 [66–79] | 74 [68–81] | 84 [78–90] ✓ |
| 60% | 100 | 80 [74–85] | 84 [79–89] | 91 [85–96] |

Rows used: one RGB camera = 2D + learned 3D lift (combined); one RGB-D camera = depth lift + 2D + learned lift (combined); two RGB cameras = triangulated 3D + both cameras' 2D (combined).

## 2. Unseen subjects, all samples, onset axis

| sensors | input | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% |
|---|---|---|---|---|---|---|---|---|---|---|
| one RGB camera | estimated 2D keypoints | 41.3 [36–46] | 46.0 [41–51] | 54.0 [48–59] | 60.8 [55–66] | 68.5 [63–73] | 77.5 [73–81] | 82.0 [78–86] | 86.1 [82–90] | 90.9 [88–94] |
| one RGB camera | 2D + learned 3D lift (combined) | 45.5 [40–51] | 50.2 [44–56] | 55.1 [49–61] | 63.6 [58–69] | 73.1 [68–78] | 81.3 [77–85] | 85.4 [82–89] | 89.1 [86–92] | 93.2 [90–95] |
| one RGB-D camera | keypoints lifted with the depth image | 45.5 [40–51] | 48.7 [43–54] | 54.9 [50–60] | 61.7 [56–67] | 70.1 [65–75] | 77.2 [72–82] | 87.3 [84–90] | 92.7 [90–95] | 95.6 [93–97] |
| one RGB-D camera | depth lift + 2D + learned lift (combined) | 45.5 [40–51] | 50.5 [45–56] | 56.3 [50–62] | 65.5 [60–71] | 73.6 [68–79] | 83.8 [80–88] | 88.3 [85–92] | 92.0 [89–95] | 95.8 [94–98] |
| two RGB cameras | triangulated 3D keypoints | 43.4 [37–50] | 53.1 [46–60] | 59.9 [53–67] | 68.2 [62–74] | 78.0 [72–83] | 85.8 [81–90] | 95.5 [93–98] | 97.9 [96–99] | 98.8 [97–100] |
| two RGB cameras | triangulated 3D + both cameras' 2D (combined) | 46.8 [40–53] | 55.0 [48–62] | 62.3 [56–69] | 73.3 [67–79] | 80.3 [75–85] | 89.7 [86–93] | 95.3 [92–98] | 97.9 [96–99] | 99.2 [98–100] |
| ceiling: dataset hand annotation | 2D | 36.4 [33–40] | 42.6 [39–47] | 48.4 [44–53] | 56.4 [51–61] | 68.9 [64–74] | 78.6 [74–83] | 87.3 [84–91] | 93.0 [90–95] | 95.1 [93–97] |
| ceiling: dataset hand annotation | 3D | 43.6 [39–49] | 49.8 [45–55] | 54.0 [49–59] | 65.4 [60–71] | 80.0 [75–85] | 91.5 [88–95] | 97.9 [96–99] | 98.6 [97–100] | 99.5 [99–100] |
| no person | object layout only | 41.4 | 41.3 | 41.3 | 41.4 | 41.3 | 41.2 | 41.3 | 41.6 | 41.7 |

## 3. Did the model learn the layout? Predictable against hard samples (unseen subjects, onset axis, layout model in the loss)

The layout model is not used at test time, so these are the main model's own predictions. If it had learned the layout shortcut it would score higher on predictable samples (where the layout points at the target) than on hard ones. "Gap" = predictable minus hard in points, with the 95% interval; an interval that contains zero means no layout advantage can be shown.

| sensors | input | samples | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| one RGB camera | estimated 2D keypoints | predictable (152) | 47.8 | 50.1 | 57.9 | 59.6 | 68.0 | 80.1 | 82.9 | 87.1 | 91.4 |
| one RGB camera | estimated 2D keypoints | hard (214) | 36.7 | 43.0 | 51.2 | 61.7 | 68.8 | 75.6 | 81.4 | 85.3 | 90.6 |
| one RGB camera | estimated 2D keypoints | all (366) | 41.3 | 46.0 | 54.0 | 60.8 | 68.5 | 77.5 | 82.0 | 86.1 | 90.9 |
| | | **gap** | +11 [+2, +21] | +7 [-3, +17] | +7 [-4, +17] | -2 [-13, +8] | -1 [-10, +9] | +5 [-4, +13] | +1 [-6, +8] | +2 [-5, +8] | +1 [-5, +6] |
| one RGB camera | 2D + learned 3D lift (combined) | predictable (152) | 54.7 | 56.8 | 61.3 | 65.5 | 73.7 | 83.3 | 86.3 | 90.8 | 95.3 |
| one RGB camera | 2D + learned 3D lift (combined) | hard (214) | 39.0 | 45.5 | 50.7 | 62.1 | 72.7 | 79.9 | 84.7 | 87.9 | 91.7 |
| one RGB camera | 2D + learned 3D lift (combined) | all (366) | 45.5 | 50.2 | 55.1 | 63.6 | 73.1 | 81.3 | 85.4 | 89.1 | 93.2 |
| | | **gap** | +16 [+5, +26] | +11 [+1, +23] | +11 [-1, +22] | +3 [-7, +14] | +1 [-9, +10] | +3 [-5, +11] | +2 [-6, +9] | +3 [-3, +8] | +4 [-1, +8] |
| one RGB-D camera | keypoints lifted with the depth image | predictable (152) | 54.1 | 54.2 | 57.6 | 60.4 | 64.9 | 72.8 | 82.0 | 92.0 | 94.7 |
| one RGB-D camera | keypoints lifted with the depth image | hard (214) | 39.4 | 44.9 | 52.9 | 62.7 | 73.7 | 80.3 | 91.1 | 93.2 | 96.3 |
| one RGB-D camera | keypoints lifted with the depth image | all (366) | 45.5 | 48.7 | 54.9 | 61.7 | 70.1 | 77.2 | 87.3 | 92.7 | 95.6 |
| | | **gap** | +15 [+5, +24] | +9 [-1, +20] | +5 [-6, +16] | -2 [-13, +8] | -9 [-19, +1] | -8 [-16, +1] | -9 [-16, -2] | -1 [-7, +4] | -2 [-5, +2] |
| one RGB-D camera | depth lift + 2D + learned lift (combined) | predictable (152) | 57.6 | 57.6 | 61.1 | 65.4 | 72.2 | 83.4 | 87.5 | 92.8 | 96.8 |
| one RGB-D camera | depth lift + 2D + learned lift (combined) | hard (214) | 36.9 | 45.5 | 52.9 | 65.6 | 74.5 | 84.0 | 88.9 | 91.5 | 95.1 |
| one RGB-D camera | depth lift + 2D + learned lift (combined) | all (366) | 45.5 | 50.5 | 56.3 | 65.5 | 73.6 | 83.8 | 88.3 | 92.0 | 95.8 |
| | | **gap** | +21 [+10, +31] | +12 [+1, +23] | +8 [-3, +20] | -0 [-11, +11] | -2 [-12, +8] | -1 [-8, +7] | -1 [-8, +5] | +1 [-4, +6] | +2 [-2, +5] |
| two RGB cameras | triangulated 3D keypoints | predictable (83) | 49.6 | 52.0 | 56.4 | 62.7 | 70.6 | 81.4 | 93.5 | 96.9 | 98.6 |
| two RGB cameras | triangulated 3D keypoints | hard (100) | 38.2 | 54.0 | 62.8 | 72.8 | 84.2 | 89.4 | 97.2 | 98.8 | 99.0 |
| two RGB cameras | triangulated 3D keypoints | all (183) | 43.4 | 53.1 | 59.9 | 68.2 | 78.0 | 85.8 | 95.5 | 97.9 | 98.8 |
| | | **gap** | +11 [-2, +24] | -2 [-16, +11] | -6 [-20, +6] | -10 [-23, +2] | -14 [-25, -3] | -8 [-17, +1] | -4 [-9, +1] | -2 [-6, +2] | -0 [-3, +2] |
| two RGB cameras | triangulated 3D + both cameras' 2D (combined) | predictable (83) | 54.2 | 59.0 | 64.1 | 70.6 | 75.7 | 88.4 | 95.2 | 96.4 | 98.6 |
| two RGB cameras | triangulated 3D + both cameras' 2D (combined) | hard (100) | 40.6 | 51.6 | 60.8 | 75.6 | 84.2 | 90.8 | 95.4 | 99.2 | 99.8 |
| two RGB cameras | triangulated 3D + both cameras' 2D (combined) | all (183) | 46.8 | 55.0 | 62.3 | 73.3 | 80.3 | 89.7 | 95.3 | 97.9 | 99.2 |
| | | **gap** | +14 [+0, +27] | +7 [-7, +21] | +3 [-10, +16] | -5 [-17, +7] | -9 [-19, +1] | -2 [-10, +5] | -0 [-6, +5] | -3 [-7, +0] | -1 [-3, +0] |

For reference, the same inputs trained with no remedy (gap only):

| sensors | input | samples | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| one RGB camera | estimated 2D keypoints | gap, no remedy | +34 | +26 | +21 | +17 | +13 | +13 | +8 | +7 | +6 |
| one RGB camera | learned 3D lift of the hand | gap, no remedy | +28 | +24 | +20 | +16 | +8 | +7 | +4 | +4 | +4 |
| one RGB-D camera | keypoints lifted with the depth image | gap, no remedy | +25 | +17 | +11 | +9 | +2 | -0 | -3 | -0 | +0 |
| two RGB cameras | triangulated 3D keypoints | gap, no remedy | +25 | +13 | +5 | +0 | -6 | -2 | -3 | -3 | -0 |

## 4. Bias remedies compared (unseen subjects, onset axis)

Every single input was trained with each remedy. "Gap" = predictable minus hard, mean over 10–60% of the reach; zero means no layout advantage is left.

| input | remedy | hard 20% | hard 30% | hard 50% | hard 60% | predictable 20% | predictable 30% | predictable 50% | predictable 60% | gap |
|---|---|---|---|---|---|---|---|---|---|---|
| one RGB camera, 2D | no remedy | 38.1 | 47.0 | 66.1 | 72.7 | 64.3 | 68.3 | 79.1 | 85.9 | +20.8 |
| one RGB camera, 2D | inverse-layout weights | 40.2 | 50.9 | 69.0 | 75.8 | 53.3 | 59.9 | 71.8 | 82.6 | +9.4 |
| one RGB camera, 2D | layout model in the loss | 43.0 | 51.2 | 68.8 | 75.6 | 50.1 | 57.9 | 68.0 | 80.1 | +4.4 |
| one RGB camera, 2D | resampled distractors | 49.9 | 56.6 | 71.5 | 78.1 | 45.0 | 55.0 | 65.8 | 76.6 | -2.9 |
| one RGB camera, learned lift | no remedy | 41.9 | 48.0 | 68.6 | 75.5 | 66.2 | 68.2 | 76.7 | 82.6 | +17.4 |
| one RGB camera, learned lift | inverse-layout weights | 41.8 | 49.5 | 69.8 | 76.4 | 57.9 | 60.7 | 73.9 | 81.6 | +9.3 |
| one RGB camera, learned lift | layout model in the loss | 43.1 | 48.6 | 70.5 | 77.4 | 58.9 | 60.1 | 71.4 | 80.7 | +9.5 |
| one RGB camera, learned lift | resampled distractors | 41.1 | 49.7 | 70.0 | 78.4 | 57.1 | 59.7 | 69.9 | 77.8 | +6.9 |
| one RGB-D camera, depth lift | no remedy | 41.1 | 51.4 | 70.6 | 78.7 | 58.3 | 62.1 | 72.9 | 78.6 | +10.7 |
| one RGB-D camera, depth lift | inverse-layout weights | 45.4 | 53.6 | 75.4 | 81.7 | 55.0 | 57.9 | 68.4 | 75.4 | +2.3 |
| one RGB-D camera, depth lift | layout model in the loss | 44.9 | 52.9 | 73.7 | 80.3 | 54.2 | 57.6 | 64.9 | 72.8 | +1.7 |
| one RGB-D camera, depth lift | resampled distractors | 43.7 | 51.5 | 72.8 | 79.6 | 53.2 | 56.4 | 64.3 | 73.7 | +2.1 |
| two RGB cameras, triangulated | no remedy | 47.6 | 58.4 | 80.6 | 88.8 | 60.5 | 63.4 | 74.7 | 87.0 | +6.0 |
| two RGB cameras, triangulated | inverse-layout weights | 53.6 | 62.4 | 84.8 | 88.2 | 49.6 | 53.7 | 67.2 | 81.7 | -5.3 |
| two RGB cameras, triangulated | layout model in the loss | 54.0 | 62.8 | 84.2 | 89.4 | 52.0 | 56.4 | 70.6 | 81.4 | -4.8 |
| two RGB cameras, triangulated | resampled distractors | 48.4 | 59.2 | 84.0 | 87.4 | 46.7 | 50.6 | 70.6 | 84.8 | -3.9 |

### Resampled distractors minus layout model in the loss (paired over the same samples; points, 95% interval)

| row | samples | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% |
|---|---|---|---|---|---|---|---|---|---|---|
| one RGB camera: estimated 2D keypoints | hard | +3.5 [-0, +7] | +6.9 [+3, +11] | +5.4 [+1, +10] | +3.1 [-1, +7] | +2.7 [-1, +7] | +2.5 [-1, +6] | +1.7 [-1, +4] | +1.3 [-1, +4] | -0.8 [-3, +1] |
| one RGB camera: estimated 2D keypoints | all | +0.2 [-3, +3] | +1.9 [-1, +5] | +2.0 [-1, +5] | +1.2 [-2, +5] | +0.7 [-3, +4] | +0.0 [-3, +3] | -0.2 [-2, +2] | +0.5 [-1, +3] | -0.8 [-2, +1] |
| one RGB camera: 2D + learned 3D lift (combined) | hard | +1.0 [-2, +4] | -1.1 [-4, +2] | +1.4 [-2, +5] | +0.7 [-3, +5] | +1.1 [-3, +5] | +2.3 [-1, +6] | +1.1 [-2, +4] | -0.2 [-2, +2] | -1.5 [-3, -0] |
| one RGB camera: 2D + learned 3D lift (combined) | all | -0.4 [-3, +2] | -0.9 [-4, +2] | +0.3 [-3, +3] | -0.5 [-4, +3] | -0.6 [-4, +2] | +0.1 [-2, +3] | -0.1 [-3, +2] | -0.4 [-3, +2] | -2.1 [-4, -1] |
| one RGB-D camera: keypoints lifted with the depth image | hard | -4.3 [-8, -1] | -1.1 [-5, +2] | -1.4 [-5, +2] | -1.4 [-5, +2] | -0.9 [-5, +3] | -0.7 [-4, +3] | -1.3 [-5, +2] | -1.0 [-4, +2] | -0.1 [-2, +2] |
| one RGB-D camera: keypoints lifted with the depth image | all | -4.2 [-7, -2] | -1.1 [-4, +1] | -1.3 [-4, +1] | -1.3 [-4, +1] | -0.8 [-3, +2] | -0.0 [-2, +2] | +0.2 [-2, +3] | -1.1 [-3, +1] | -0.3 [-2, +1] |
| one RGB-D camera: depth lift + 2D + learned lift (combined) | hard | +3.2 [+0, +6] | +1.5 [-2, +4] | +1.3 [-2, +5] | -1.0 [-4, +2] | +2.3 [-1, +6] | +0.9 [-2, +5] | +0.7 [-3, +4] | +0.0 [-2, +2] | -1.1 [-3, +1] |
| one RGB-D camera: depth lift + 2D + learned lift (combined) | all | +0.6 [-2, +3] | +1.3 [-1, +3] | +0.5 [-2, +3] | -1.0 [-3, +1] | +0.7 [-2, +3] | -0.8 [-3, +2] | -0.7 [-3, +2] | -1.0 [-3, +1] | -2.1 [-4, -0] |
| two RGB cameras: triangulated 3D keypoints | hard | -3.4 [-9, +2] | -5.6 [-10, -1] | -3.6 [-8, +1] | -4.2 [-9, +0] | -0.2 [-5, +5] | -2.0 [-6, +2] | -2.2 [-5, +0] | -0.4 [-2, +1] | -0.8 [-3, +0] |
| two RGB cameras: triangulated 3D keypoints | all | -3.3 [-7, +0] | -5.5 [-9, -2] | -4.6 [-9, -1] | -3.7 [-7, -0] | -0.1 [-4, +4] | +0.4 [-3, +3] | -2.4 [-5, +0] | -1.4 [-4, +1] | -1.1 [-3, +0] |
| two RGB cameras: triangulated 3D + both cameras' 2D (combined) | hard | -2.6 [-8, +3] | +3.0 [-2, +7] | +2.8 [-2, +8] | -5.0 [-10, +0] | -0.2 [-4, +4] | -1.6 [-4, +1] | -1.0 [-4, +1] | -1.0 [-3, +0] | -1.0 [-3, +0] |
| two RGB cameras: triangulated 3D + both cameras' 2D (combined) | all | -2.6 [-6, +1] | +0.9 [-2, +4] | -0.9 [-4, +3] | -5.4 [-9, -2] | -1.2 [-4, +2] | -2.8 [-5, -1] | -2.3 [-5, -0] | -1.7 [-4, -0] | -1.7 [-4, -0] |

### Main rows with the other remedy (resampled distractors), hard samples

| sensors | input | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% |
|---|---|---|---|---|---|---|---|---|---|---|
| one RGB camera | estimated 2D keypoints | 40.2 [34–46] | 49.9 [44–56] | 56.6 [50–64] | 64.8 [58–71] | 71.5 [65–78] | 78.1 [73–83] | 83.1 [78–88] | 86.6 [82–91] | 89.7 [86–93] |
| one RGB camera | 2D + learned 3D lift (combined) | 40.0 [33–47] | 44.4 [38–51] | 52.1 [45–59] | 62.9 [56–70] | 73.8 [67–80] | 82.2 [77–87] | 85.8 [81–90] | 87.8 [84–92] | 90.2 [86–94] |
| one RGB-D camera | keypoints lifted with the depth image | 35.1 [29–41] | 43.7 [37–50] | 51.5 [45–58] | 61.3 [54–68] | 72.8 [67–79] | 79.6 [74–85] | 89.8 [86–93] | 92.1 [89–95] | 96.2 [94–98] |
| one RGB-D camera | depth lift + 2D + learned lift (combined) | 40.1 [33–47] | 47.0 [40–54] | 54.2 [47–61] | 64.6 [58–72] | 76.8 [71–82] | 85.0 [80–89] | 89.5 [86–93] | 91.5 [88–95] | 94.0 [91–97] |
| two RGB cameras | triangulated 3D keypoints | 34.8 [27–43] | 48.4 [40–57] | 59.2 [50–68] | 68.6 [60–77] | 84.0 [78–90] | 87.4 [81–93] | 95.0 [91–98] | 98.4 [96–100] | 98.2 [95–100] |
| two RGB cameras | triangulated 3D + both cameras' 2D (combined) | 38.0 [30–47] | 54.6 [45–64] | 63.6 [55–72] | 70.6 [62–78] | 84.0 [77–90] | 89.2 [83–94] | 94.4 [90–98] | 98.2 [96–100] | 98.8 [96–100] |
| ceiling: dataset hand annotation | 2D | 38.6 [34–44] | 43.8 [38–49] | 51.1 [45–57] | 60.4 [54–67] | 71.2 [65–77] | 79.2 [74–85] | 90.2 [86–94] | 93.8 [90–97] | 94.6 [91–97] |
| ceiling: dataset hand annotation | 3D | 41.9 [36–48] | 51.8 [45–59] | 57.4 [50–64] | 72.0 [65–78] | 84.8 [79–90] | 93.9 [90–97] | 97.8 [96–100] | 97.9 [96–100] | 98.4 [97–100] |

## 5. Seen subjects, unseen recordings (onset axis, layout model in the loss)

| sensors | input | samples | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| one RGB camera | estimated 2D keypoints | all (160) | 40.2 | 45.8 | 52.2 | 61.8 | 75.5 | 85.0 | 89.4 | 92.5 | 96.0 |
| one RGB camera | estimated 2D keypoints | hard (73) | 38.4 | 43.6 | 52.9 | 62.5 | 70.1 | 80.0 | 85.8 | 87.1 | 92.3 |
| one RGB camera | 2D + learned 3D lift (combined) | all (160) | 42.0 | 49.0 | 57.8 | 69.6 | 83.8 | 89.0 | 93.4 | 96.4 | 97.5 |
| one RGB camera | 2D + learned 3D lift (combined) | hard (73) | 41.1 | 51.2 | 58.4 | 70.1 | 80.5 | 85.2 | 91.0 | 93.7 | 94.5 |
| one RGB-D camera | keypoints lifted with the depth image | all (160) | 35.8 | 41.1 | 54.8 | 70.0 | 80.8 | 87.2 | 93.5 | 96.8 | 98.2 |
| one RGB-D camera | keypoints lifted with the depth image | hard (73) | 38.1 | 46.6 | 52.1 | 66.6 | 75.6 | 85.8 | 89.9 | 94.2 | 98.1 |
| one RGB-D camera | depth lift + 2D + learned lift (combined) | all (160) | 43.1 | 48.5 | 59.4 | 75.1 | 86.2 | 92.6 | 95.5 | 97.0 | 98.5 |
| one RGB-D camera | depth lift + 2D + learned lift (combined) | hard (73) | 45.2 | 51.0 | 58.6 | 74.0 | 81.6 | 89.9 | 92.9 | 94.5 | 96.7 |
| two RGB cameras | triangulated 3D keypoints | all (80) | 32.8 | 37.2 | 52.8 | 66.0 | 82.0 | 92.5 | 95.0 | 98.8 | 99.8 |
| two RGB cameras | triangulated 3D keypoints | hard (32) | 36.2 | 39.4 | 52.5 | 64.4 | 83.8 | 91.2 | 89.4 | 96.9 | 99.4 |
| two RGB cameras | triangulated 3D + both cameras' 2D (combined) | all (80) | 42.8 | 53.2 | 63.5 | 77.0 | 88.8 | 93.5 | 96.8 | 98.5 | 98.8 |
| two RGB cameras | triangulated 3D + both cameras' 2D (combined) | hard (32) | 40.6 | 47.5 | 60.0 | 72.5 | 83.1 | 86.9 | 95.0 | 99.4 | 100.0 |

## 6. Recording axis (0% = first recorded frame), unseen subjects, hard samples

For comparison with the first version of the project, which was scored on this axis.

| sensors | input | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% |
|---|---|---|---|---|---|---|---|---|---|---|
| one RGB camera | estimated 2D keypoints | 36.7 [31–43] | 42.8 [37–49] | 48.3 [42–55] | 59.0 [52–65] | 65.4 [59–72] | 75.0 [69–81] | 80.2 [75–85] | 85.1 [80–90] | 90.6 [86–94] |
| one RGB camera | 2D + learned 3D lift (combined) | 37.9 [31–44] | 43.8 [37–50] | 48.1 [41–55] | 60.3 [54–67] | 70.7 [64–77] | 79.5 [74–85] | 83.6 [78–88] | 87.6 [83–92] | 91.7 [88–95] |
| one RGB-D camera | keypoints lifted with the depth image | 39.2 [33–46] | 43.6 [37–50] | 50.0 [43–57] | 62.1 [55–69] | 72.2 [66–78] | 79.3 [74–85] | 90.4 [86–94] | 93.2 [89–96] | 96.4 [94–99] |
| one RGB-D camera | depth lift + 2D + learned lift (combined) | 35.7 [29–43] | 43.2 [36–50] | 49.9 [43–57] | 62.8 [56–70] | 72.4 [66–79] | 82.9 [78–88] | 88.2 [84–93] | 91.3 [88–95] | 95.1 [92–98] |
| two RGB cameras | triangulated 3D keypoints | 37.1 [29–46] | 54.1 [45–63] | 64.2 [56–73] | 68.6 [60–77] | 78.8 [72–86] | 88.4 [83–94] | 95.0 [90–98] | 98.8 [96–100] | 99.0 [97–100] |
| two RGB cameras | triangulated 3D + both cameras' 2D (combined) | 40.1 [31–49] | 49.4 [40–59] | 61.8 [53–71] | 71.8 [64–80] | 80.8 [74–88] | 90.6 [85–95] | 94.6 [90–98] | 98.6 [97–100] | 99.6 [99–100] |
| ceiling: dataset hand annotation | 2D | 36.9 [32–42] | 40.2 [35–46] | 46.6 [41–53] | 54.3 [48–61] | 68.0 [62–74] | 78.2 [72–83] | 86.7 [82–91] | 93.7 [90–97] | 95.1 [92–98] |
| ceiling: dataset hand annotation | 3D | 42.4 [36–49] | 49.5 [43–56] | 53.0 [46–60] | 66.9 [60–74] | 80.2 [74–86] | 90.3 [85–95] | 97.3 [94–100] | 98.5 [96–100] | 99.4 [98–100] |

## 7. All inputs and combinations (unseen subjects, hard samples, onset axis)

| sensors | input | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% |
|---|---|---|---|---|---|---|---|---|---|---|
| one RGB camera | estimated 2D keypoints | 36.7 | 43.0 | 51.2 | 61.7 | 68.8 | 75.6 | 81.4 | 85.3 | 90.6 |
| one RGB camera | learned 3D lift of the hand | 36.9 | 43.1 | 48.6 | 58.7 | 70.5 | 77.4 | 84.4 | 86.8 | 91.0 |
| one RGB camera | 2D + learned 3D lift (combined) | 39.0 | 45.5 | 50.7 | 62.1 | 72.7 | 79.9 | 84.7 | 87.9 | 91.7 |
| one RGB-D camera | keypoints lifted with the depth image | 39.4 | 44.9 | 52.9 | 62.7 | 73.7 | 80.3 | 91.1 | 93.2 | 96.3 |
| one RGB-D camera | depth lift + 2D + learned lift (combined) | 36.9 | 45.5 | 52.9 | 65.6 | 74.5 | 84.0 | 88.9 | 91.5 | 95.1 |
| two RGB cameras | triangulated 3D keypoints | 38.2 | 54.0 | 62.8 | 72.8 | 84.2 | 89.4 | 97.2 | 98.8 | 99.0 |
| two RGB cameras | triangulated 3D + both cameras' 2D (combined) | 40.6 | 51.6 | 60.8 | 75.6 | 84.2 | 90.8 | 95.4 | 99.2 | 99.8 |
| two RGB cameras | triangulated 3D + both cameras' 2D and lifts (combined) | 37.0 | 47.0 | 55.8 | 66.6 | 80.0 | 91.6 | 95.6 | 99.4 | 99.6 |
| ceiling: dataset hand annotation | 2D | 37.0 | 41.2 | 48.7 | 59.8 | 71.7 | 79.0 | 88.5 | 93.7 | 95.1 |
| ceiling: dataset hand annotation | 3D | 42.5 | 50.1 | 54.9 | 71.4 | 84.2 | 93.7 | 98.1 | 98.5 | 99.4 |

## 8. Frame budget

The model is shown every s-th frame and holds its last observation in between. One model per input, trained with the rate varied per sample and tested at each rate. Top-1 accuracy (%), mean of 5 seeds, onset axis, bias remedy: layout model in the loss.

### One RGB camera, estimated 2D keypoints

| frames per second | samples | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% |
|---|---|---|---|---|---|---|---|---|---|---|
| 30 | hard (214) | 33.7 | 44.5 | 51.7 | 57.5 | 68.1 | 73.6 | 81.4 | 85.4 | 91.8 |
| 30 | all (366) | 38.7 | 45.4 | 51.0 | 56.3 | 65.1 | 73.7 | 81.3 | 85.0 | 91.3 |
| 15 | hard (214) | 28.5 | 39.8 | 47.6 | 54.2 | 63.3 | 71.0 | 79.2 | 83.7 | 88.5 |
| 15 | all (366) | 33.9 | 42.9 | 49.3 | 55.0 | 62.5 | 71.0 | 79.5 | 84.3 | 88.7 |
| 7.5 | hard (214) | 29.7 | 30.0 | 35.0 | 46.4 | 54.7 | 59.6 | 70.5 | 77.9 | 82.1 |
| 7.5 | all (366) | 34.1 | 34.2 | 39.3 | 49.6 | 55.3 | 61.5 | 72.1 | 79.0 | 82.4 |
| 3.75 | hard (214) | 30.2 | 30.8 | 31.0 | 35.0 | 38.2 | 44.0 | 52.1 | 61.2 | 67.9 |
| 3.75 | all (366) | 34.7 | 35.9 | 34.8 | 39.5 | 41.9 | 47.9 | 55.1 | 64.6 | 70.5 |
| 1.875 | hard (214) | 29.2 | 29.0 | 29.4 | 31.7 | 33.7 | 38.0 | 40.9 | 43.0 | 49.7 |
| 1.875 | all (366) | 34.2 | 34.1 | 34.7 | 36.9 | 39.1 | 42.2 | 44.2 | 46.9 | 52.6 |

### Two RGB cameras, triangulated 3D keypoints

| frames per second | samples | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% |
|---|---|---|---|---|---|---|---|---|---|---|
| 30 | hard (100) | 44.2 | 52.2 | 56.0 | 67.8 | 80.0 | 88.2 | 95.6 | 98.6 | 98.8 |
| 30 | all (183) | 46.9 | 49.2 | 54.3 | 65.0 | 75.0 | 84.3 | 93.8 | 97.6 | 99.0 |
| 15 | hard (100) | 33.8 | 45.2 | 51.0 | 65.4 | 74.6 | 85.8 | 89.8 | 98.2 | 98.6 |
| 15 | all (183) | 38.9 | 46.7 | 50.9 | 63.7 | 70.9 | 82.4 | 89.7 | 97.2 | 98.7 |
| 7.5 | hard (100) | 34.5 | 34.2 | 42.9 | 57.4 | 68.6 | 81.2 | 87.2 | 93.0 | 97.6 |
| 7.5 | all (183) | 36.2 | 38.3 | 48.0 | 57.6 | 65.6 | 77.3 | 84.6 | 93.7 | 96.4 |
| 3.75 | hard (100) | 33.2 | 31.7 | 31.4 | 39.2 | 51.3 | 57.8 | 72.2 | 80.8 | 84.8 |
| 3.75 | all (183) | 34.7 | 35.2 | 35.7 | 42.6 | 53.1 | 60.4 | 71.9 | 83.3 | 88.2 |
| 1.875 | hard (100) | 33.8 | 33.0 | 32.8 | 33.9 | 36.6 | 42.8 | 48.3 | 50.1 | 56.8 |
| 1.875 | all (183) | 34.8 | 34.5 | 35.0 | 37.9 | 39.9 | 45.1 | 48.2 | 52.6 | 60.5 |


## 9. 3D error of the reaching hand's centre (unseen subjects, annotated frames)

| how 3D is obtained | median (cm) | 90th percentile (cm) | frames |
|---|---|---|---|
| one RGB camera: learned lift | 3.5 | 8.2 | 6104 |
| one RGB-D camera: depth image | 1.5 | 15.6 | 6053 |
| two RGB cameras: triangulation | 0.9 | 2.0 | 2919 |

## 10. Timing in seconds (unseen subjects)

Accuracy at a fixed time before contact, counting only frames at or after motion onset. The median reach lasts 0.83 s from onset to contact. "Decided for good" = the share of the reach after which the prediction (seeds combined) is on the target and never leaves it; "never" = still wrong at the last frame before contact.

| sensors | samples | 0.5 s before | 0.4 s before | 0.3 s before | 0.2 s before | 0.1 s before | decided for good, median | never |
|---|---|---|---|---|---|---|---|---|
| one RGB camera | hard (214) | 60 | 68 | 78 | 85 | 90 | 34% of the reach | 7% |
| one RGB camera | all (366) | 63 | 71 | 81 | 88 | 93 | 31% of the reach | 5% |
| one RGB-D camera | hard (214) | 63 | 68 | 82 | 90 | 93 | 31% of the reach | 5% |
| one RGB-D camera | all (366) | 64 | 72 | 84 | 91 | 94 | 29% of the reach | 3% |
| two RGB cameras | hard (100) | 65 | 75 | 91 | 98 | 99 | 22% of the reach | 0% |
| two RGB cameras | all (183) | 69 | 80 | 92 | 98 | 98 | 26% of the reach | 0% |

## 11. How the history is supplied (development folds, not the test subjects)

The recurrent model reads every frame from the first recorded one to the current one. It is compared with models given a fixed set of frames instead. Subject-wise cross-validation inside the training subjects, 2 seeds, layout model in the loss, recording axis, hard samples (`experiments/g27_history.py`).

| input | model | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% |
|---|---|---|---|---|---|---|---|---|---|---|
| one RGB camera, 2D | recurrent: every frame so far (in use) | 35.6 | 40.6 | 46.0 | 51.8 | 60.7 | 70.2 | 78.5 | 87.8 | 93.4 |
| one RGB camera, 2D | fixed: 8 frames spread from the first frame to now | 33.6 | 40.1 | 40.7 | 47.0 | 56.9 | 67.8 | 78.5 | 88.3 | 92.9 |
| one RGB camera, 2D | fixed: the last 8 frames (0.27 s) | 33.6 | 39.7 | 42.4 | 47.3 | 57.6 | 69.1 | 81.4 | 90.0 | 93.8 |
| one RGB camera, 2D | fixed: the current frame only | 33.8 | 37.7 | 41.9 | 48.4 | 61.1 | 71.9 | 84.6 | 91.1 | 93.2 |
| one RGB camera, learned lift | recurrent: every frame so far (in use) | 32.6 | 36.8 | 42.4 | 49.6 | 61.6 | 72.5 | 82.0 | 88.9 | 92.4 |
| one RGB camera, learned lift | fixed: 8 frames spread from the first frame to now | 32.8 | 36.5 | 40.9 | 47.3 | 59.5 | 71.5 | 82.2 | 88.2 | 92.3 |
| one RGB camera, learned lift | fixed: the last 8 frames (0.27 s) | 30.7 | 37.1 | 42.4 | 48.1 | 60.9 | 73.3 | 84.0 | 90.2 | 93.9 |
| one RGB camera, learned lift | fixed: the current frame only | 31.9 | 38.6 | 43.6 | 49.3 | 61.5 | 73.7 | 85.4 | 90.3 | 93.6 |
| one RGB-D camera, depth lift | recurrent: every frame so far (in use) | 39.7 | 42.4 | 48.4 | 52.7 | 62.1 | 72.7 | 85.0 | 91.6 | 95.7 |
| one RGB-D camera, depth lift | fixed: 8 frames spread from the first frame to now | 42.2 | 44.4 | 48.7 | 51.8 | 64.0 | 74.7 | 86.0 | 92.2 | 97.4 |
| one RGB-D camera, depth lift | fixed: the last 8 frames (0.27 s) | 39.9 | 42.1 | 47.6 | 52.8 | 64.2 | 76.5 | 86.9 | 93.6 | 97.8 |
| one RGB-D camera, depth lift | fixed: the current frame only | 38.1 | 40.5 | 45.6 | 52.5 | 62.6 | 76.2 | 88.1 | 93.2 | 97.7 |
| two RGB cameras, triangulated | recurrent: every frame so far (in use) | 33.5 | 39.5 | 44.9 | 48.9 | 62.7 | 77.0 | 88.5 | 94.5 | 96.2 |
| two RGB cameras, triangulated | fixed: 8 frames spread from the first frame to now | 31.1 | 39.4 | 44.2 | 49.3 | 62.7 | 78.6 | 89.6 | 93.3 | 95.7 |
| two RGB cameras, triangulated | fixed: the last 8 frames (0.27 s) | 32.5 | 40.8 | 44.3 | 50.1 | 64.9 | 77.7 | 89.7 | 94.8 | 96.2 |
| two RGB cameras, triangulated | fixed: the current frame only | 34.2 | 38.0 | 44.2 | 52.6 | 66.8 | 77.3 | 88.5 | 93.0 | 96.3 |

## Configuration

```json
{
 "seeds": [
  0,
  1,
  2,
  3,
  4
 ],
 "progress": [
  0.1,
  0.2,
  0.3,
  0.4,
  0.5,
  0.6,
  0.7,
  0.8,
  0.9
 ],
 "resample_within": "session",
 "methods": {
  "resample": "distractors resampled from target positions",
  "loss": "layout-only model added to the logits in training",
  "weights": "loss weighted by 1 / layout probability",
  "none": "no debiasing"
 },
 "configs": {
  "rgb2d": {
   "dataset": "wb2d",
   "groups": [
    "dyn",
    "rel",
    "shape"
   ],
   "aux_side": 0.5,
   "jitter": 0.2,
   "time_warp": 0.25,
   "start_crop": 6,
   "epochs": 80
  },
  "lift3d": {
   "dataset": "ref3d",
   "groups": [
    "dyn",
    "rel",
    "shape"
   ],
   "aux_side": 0.5,
   "time_warp": 0.25,
   "start_crop": 6,
   "epochs": 80
  },
  "depth3d": {
   "dataset": "depth3d_near",
   "groups": [
    "dyn",
    "rel",
    "shape"
   ],
   "aux_side": 0.5
  },
  "tri3d": {
   "dataset": "tri3d",
   "groups": [
    "dyn",
    "rel",
    "shape"
   ],
   "aux_side": 0.5
  },
  "gt2d": {
   "dataset": "gt2d",
   "groups": [
    "dyn",
    "rel",
    "shape"
   ]
  },
  "gt3d": {
   "dataset": "gt3d",
   "groups": [
    "dyn",
    "rel",
    "shape"
   ]
  }
 }
}
```
