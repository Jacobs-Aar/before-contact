# Documentation

Before Contact: predicting which object a person will grasp, while the hand is still on its way.

## Where the final information is

| I want... | Go to |
|---|---|
| **the final numbers** (the only page to quote from) | [`final_results.md`](final_results.md) |
| the same numbers as LaTeX tables, CSV, and table images for slides | [`figures/tables/`](figures/tables/README.md) |
| **the figures** for the report and slides, with captions | [`figures/index.md`](figures/index.md) |
| example frames and video clips with the model's predictions | [`figures/qualitative/index.md`](figures/qualitative/index.md) |
| the whole story: what we did, how, why, and what it led to | [`project_overview.md`](project_overview.md) |
| an outline for the written report | [`report_outline.md`](report_outline.md) |
| **the presentation kit**: slide-by-slide outline, the material for each slide, worked examples | [`../presentation/README.md`](../presentation/README.md) |
| the first version of the project (baseline pipeline) | [`baseline_v1.md`](baseline_v1.md) |
| what each experiment script does | [`../experiments/README.md`](../experiments/README.md) |
| the raw lab notebook: every experiment in order, including dead ends | [`../notes/experiment_log.md`](../notes/experiment_log.md) |
| results of earlier versions (v1, generations 2 to 5) | [`../notes/results/`](../notes/results/) |
| how to install, get the data and rerun everything | [`../README.md`](../README.md) |

**Final vs intermediate.** Anything under `docs/final_results.md`, `docs/figures/final_*`,
`docs/figures/bias_*`, `docs/figures/time_*`, `docs/figures/tables/` and `presentation/` comes from the final run
(`results/final/`, five seeds, unseen subjects). Figures named `journey_*` and everything under
`notes/` are intermediate results: they explain decisions and are not the numbers to report as the
outcome.

## Rebuilding

```bash
# 1. train and evaluate everything (about 1.5 hours on one GPU); writes results/final/
PYTHONPATH=experiments python experiments/final3.py final session
PYTHONPATH=experiments python experiments/final_framerate.py final
PYTHONPATH=experiments python experiments/pose_error.py final

# 2. tables, figures, examples (minutes, no training)
PYTHONPATH=experiments python experiments/make_tables.py final
PYTHONPATH=experiments python experiments/figures.py final
PYTHONPATH=experiments python experiments/qualitative.py final --clips 5
PYTHONPATH=experiments python experiments/presentation.py final
```

Step 1 needs the prepared data described in the top-level README (preprocessed DexYCB records,
whole-body keypoints, depth images and calibration for the two cameras). Step 2 only needs
`results/final/` and the cached datasets in `data/cache/`.

## Conventions used everywhere

- **Reach completed**: 0% = the reaching hand starts to move, 100% = first contact with the target.
  The older *recording axis* (0% = first recorded frame) is reported alongside where stated.
- **Hard / predictable samples**: split by a model that sees only the object layout. Hard = the
  layout alone points at the wrong object.
- **Bias remedy of the main results**: the *layout model in the loss*. A frozen layout-only model's
  log-probabilities are added to the main model's scores during training, so the main model is
  only rewarded for what the layout cannot explain; at test time the main model runs alone.
  Explained in `project_overview.md` section 6 and drawn in `figures/diagram_layout_in_loss`.
  Resampled distractors are the alternative reported beside it.
- **Unseen subjects**: subjects 8 and 9; nothing was trained or chosen on them.
- **Colours in figures**: blue = one RGB camera, green = one RGB-D camera, orange = two RGB cameras,
  grey = references (chance, layout only, dataset annotation).
