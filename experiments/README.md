# Experiments

Scripts for the streaming pipeline. Run them from the repository root with `PYTHONPATH=experiments`, for example

```bash
PYTHONPATH=experiments python experiments/final3.py final session
```

They need the prepared data described in the top-level README (preprocessed records, whole-body keypoints and, for the RGB-D input, depth images). Datasets are built once and cached in `data/cache/`; results go to `results/` (not committed). `BC_DEVICE=cpu` runs everything without a GPU.

## Final evaluation and everything generated from it

Run in this order. The first three need the prepared data and a GPU (about 1.5 hours together); the rest read the saved predictions in `results/final/` and take minutes.

| script | what it does |
|---|---|
| `final3.py` | Final evaluation: every input trained with every bias remedy, five seeds, intervals over recordings |
| `final_framerate.py` | Frame budget on the test subjects for the final configuration |
| `pose_error.py` | 3D error of the reaching hand's centre for each way of getting 3D, against the dataset annotation |
| `make_tables.py` | Final tables for the documentation and the report, generated from the saved results |
| `figures.py` | Every figure for the report and the slides, rebuilt from saved results (no training) |
| `qualitative.py` | Qualitative examples: frames with the estimated keypoints and the model's belief over the candidates |
| `presentation.py` | Build the presentation kit: one folder per slide with the material to show, plus worked examples |

## Shared code

| script | what it does |
|---|---|
| `common.py` | Shared set-up for the development experiments: cached datasets and layout groups |
| `evalkit.py` | Evaluation helpers shared by the final run and the figure scripts |
| `final.py` | Train fixed configurations on all training subjects and report the two test sets |
| `final2.py` | Final evaluation of the streaming pipeline on the two test sets |

## Development studies

One script per question, numbered in the order they were run. Each trains with subject-wise four-fold cross-validation inside the eight training subjects and appends its result to `results/dev/log.jsonl`; the two test subjects are never touched. Outcomes and the decisions taken from them are recorded in [`../notes/experiment_log.md`](../notes/experiment_log.md) and summarised in [`../docs/project_overview.md`](../docs/project_overview.md).

| script | what it does |
|---|---|
| `g2_first.py` | First look at the estimated-pose inputs on the development folds |
| `g3_canon.py` | Candidate-centred trajectory features and object class, on the development folds (debiased in the loss) |
| `g4_diag.py` | Is early accuracy limited by data, by confusing the two hands, or by model settings? (one RGB camera, dev folds) |
| `g5_resample.py` | Distractor resampling as data augmentation and bias removal (dev folds) |
| `g6_ceiling.py` | Ceiling with near-perfect tracking: dataset hand keypoints, on samples annotated from the first frames |
| `g7_noise.py` | Tracking jitter: how much does it cost, and does causal smoothing recover it? (dev folds, debiased) |
| `g8_refine.py` | Learned hand refiner (one RGB camera): refined 2D and lifted 3D hands, on the dev folds |
| `g9_ensemble.py` | Out-of-fold predictions for every input, then combinations of inputs (dev folds, debiased + side loss) |
| `g10_subset.py` | Saved out-of-fold predictions split by whether the hand is annotated (inside the capture volume) from the start |
| `g11_onset.py` | Does the recording start before the reach does? Onset of hand motion, and accuracy on an onset-based axis |
| `g12_framerate.py` | Frame budget: how accuracy changes when the camera delivers fewer frames (dev folds, one RGB camera) |
| `g13_resample3d.py` | Bias removal without a layout model (distractors resampled from target positions) for every input, dev folds |
| `g14_lift.py` | Single-camera 3D lifter trained with two-camera triangulation targets: dev folds |
| `g15_distill.py` | One-camera student imitating a two-camera teacher (dev folds) |
| `g16_distill_tri.py` | Does imitating the combined teacher also help the two-camera model itself, and is it more than label softening? (dev folds) |
| `g17_depth.py` | Sturdier depth lifting for hands (nearer-quartile reading, hand-level consistency): dev folds |
| `g18_timeaug.py` | Time augmentation (replay faster/slower, start late) on the dev folds; judged on predictable and hard together |
| `g19_framerate_test.py` | Frame budget on the test subjects: one model per input trained with mixed frame rates, tested at each rate |
| `g20_slots.py` | Keeping each hand in the same slot over time (causal tracker): dev folds |
| `g21_learning_curve.py` | Learning curve over all four dev folds: accuracy on held-out subjects against the number of training subjects |
| `g22_jitter.py` | In-plane scene jitter (rotate / scale / shift everything together) for the one-camera 2D model: dev folds |
| `g23_augstack.py` | Stacked augmentation with longer training, per input: dev folds |
| `g24_members.py` | More members for the one-camera combination: models debiased in different ways (dev folds) |
| `g25_resample_frames.py` | Resampled distractors drawn from the same coordinate frame as the sample (dev folds) |
| `g26_resample_redraw.py` | Resampled distractors: redraw rejected positions instead of leaving the distractor in place (dev folds) |
| `g27_history.py` | How much of the past does the model need, and does it have to be recurrent? (dev folds) |
| `teacher.py` | Teacher models for distillation: the final configuration with weights saved, on all training subjects and per dev fold (so dev-fold students never imitate a teacher that saw their held-out subjects) |
| `distill.py` | Distil the best final teacher into progressively smaller students (hidden 64 to 4), comparing output (KL, logit L2), feature (L2, layer-normalised L2, cosine, L1) and candidate-relation distillation against two baselines without a teacher (plain cross-entropy, and the label loss with the layout model) |
| `distill_figures.py` | Part 2 figures and slide tables (smallest students run by run, student size against accuracy, the set-up diagram) |
| `e2e_frames.py` | Frame cache for the end-to-end student: both cameras' downscaled RGB frames and each candidate object's image position at the sample start |
| `e2e.py` | End-to-end student (90,325 parameters): pixels and object positions to a probability over the objects, no pose estimator, trained without a teacher and with each distillation loss from the full pipeline |
| `distill_paper.py` | Numbers, table and figure for the report's distillation section (recording-level bootstrap intervals) |

## Checks and diagnostics

| script | what it does |
|---|---|
| `smoke.py` | Smoke test of the streaming pipeline on the development folds: layout groups, layout-only model, first feature sets |
| `leak.py` | Sanity checks on the streaming model: exact ties at the first cutoff, causality under truncation, invariance to candidate order |
| `tri.py` | First test of two-camera triangulation: how many joints pass the ray-gap test and how far they are from the dataset annotation |
| `diag_motion.py` | How much has the reaching hand moved at each reach completion, and what does pure geometry give? |
| `diag_tri_coverage.py` | Why is the reaching hand triangulated on only three quarters of the frames? Coverage by reach completion and cause |
| `bias_gt.py` | Layout-bias remedies, tested with the dataset hand keypoints (2D) as the person input |
| `feat_gt.py` | Feature and model variants on dataset hand keypoints, with the layout bias removed in the loss |
