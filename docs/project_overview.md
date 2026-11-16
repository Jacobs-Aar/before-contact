# Project overview: what we did, how, why, and what came of it

This is the narrative of the project from the first version to the final results. Numbers in the
"Final results" section are copied from [`final_results.md`](final_results.md), which is generated
from the saved predictions and is the page to quote from. Numbers in the earlier sections are
intermediate results that explain a decision; each says where it comes from. The complete lab
notebook, in time order and including every dead end, is
[`../notes/experiment_log.md`](../notes/experiment_log.md).

Figures named in `code font` are in [`figures/`](figures/index.md) as PNG and PDF.

## 1. The problem

A person stands at a table with three to five objects and reaches for one. Using only frames
recorded **before the hand touches anything**, say which object will be grasped, and say it as
early in the reach as possible. The intended use is a robot or assistive system that has to act
before the grasp happens.

Data: DexYCB, 10 subjects x 100 recordings, 30 frames per second. We use two of its eight cameras
(both view the table from the side), so each recording gives two camera samples.

Fixed definitions (never changed during the project):

- **Contact**: the first frame in which a hand joint is within 1 cm of the target object. Frames
  at or after contact are never shown to a model.
- **Candidates**: the positions of all objects on the table are given (from the dataset). The
  model chooses among them. Finding the objects is not part of this project.
- **Unseen subjects**: subjects 8 and 9 are the test set. Nothing was trained or chosen on them.
  A second test set holds unseen recordings of the training subjects.
- **Metric**: top-1 accuracy over the candidates as a function of how much of the reach has
  happened. Exact ties share the credit, so a model with no information scores exactly chance
  (about 26%).

Targets we set ourselves, on the hard samples defined in section 3: 35% at 20% of the reach, 60% at
30%, 80% at 50%, about 100% at 60%.

## 2. Version 1: a classifier over K frames

*Code: tag `v1-baseline`. Results: `notes/results/v1/`.*

**What.** A network that takes K frames sampled from the part of the reach seen so far and scores
every candidate. Inputs tried alone and combined: arm keypoints from Keypoint R-CNN, the dataset's
2D hand annotation, image features from a frozen ResNet-18, and a control input with only the
object boxes.

**What we saw** (unseen subjects, 8 frames): arm + hand reached 48% at 10% of the recording and 89%
at 90%. Image features made every combination worse on unseen subjects. The number of frames
hardly mattered.

**The warning sign.** 48% at a point where the person has barely moved is too good, and the control
input that sees *only the object boxes* scored 44% on its own.

## 3. The finding that redirected the project: the table gives the answer away

*Figures: `journey_v1_layout_bias`, `bias_object_positions`, `bias_layout_only_accuracy`.*

In DexYCB the object that gets picked up tends to sit in particular places. A model can score well
without looking at the person. To measure this we train a **layout-only model** (object positions
in, no person) and split every test set by its verdict:

- **predictable** samples: the layout-only model picks the right object;
- **hard** samples: it picks a wrong one.

On hard samples the version-1 models were at or below chance for the first 40% of the reach (arm +
hand: 24 / 22 / 27 / 32% at 10-40%), and far above it on predictable samples (79-82%). A rule with
no training at all ("the object the hand is heading towards") scored the same on both groups, so
the groups are equally difficult for anything that looks at the person; the gap is learned bias.

**Decisions taken from this.**

1. Hard-sample accuracy on unseen subjects became the main measure.
2. A change only counts as an improvement if predictable-sample accuracy holds too (otherwise a
   model can raise its hard-sample score simply by betting against the usual layout). In practice:
   both groups hold or rise, or their mean rises by more than the seed-to-seed spread.
3. Every later model is trained with a remedy against the layout shortcut (section 6).
4. Image features were dropped.

## 4. Why the person input was weak, and its replacement

*Source: experiment log, "Why the arm input was weak" and "Whole-body estimator pilot".*

Diagnostics on version 1 showed three problems with the arm keypoints: the detector confused the
two arms (both wrists on one spot in 29% of frames; the reaching wrist changed left/right slot in
48% of recordings); the wrist is the wrong point to track (late in the reach it is further from the
target than a neighbouring object is); and the dataset's hand annotation, the strongest input,
exists only once the hand is inside the capture volume (22% of frames in the first tenth of the
reach) and would not exist at all in a real deployment.

**Replacement.** A whole-body pose estimator (RTMW, 133 keypoints) run on every RGB frame. In a
pilot it cut the slot swaps from 54% to 16% of recordings and returned both hands on every frame
from frame 0, with hand-centre error of 3-5 pixels where the annotation exists. From here on **no
model uses the dataset's hand annotation at test time**; rows that do are marked as ceilings.

## 5. The streaming pipeline

*Code: `before_contact/stream.py`. Figure: `diagram_pipeline`.*

**What changed and why.**

| Change | Why |
|---|---|
| A causal recurrent model that outputs a prediction at every frame, trained with a loss at every frame | The task is "as early as possible"; one pass gives the whole accuracy-over-time curve, and the model learns from every moment of every reach |
| Hand-built features per (frame, body side, candidate): hand motion relative to each candidate, offsets, where the hand points, a minimum-jerk guess of the end point, hand shape | With 8 training subjects there is too little data to learn these from pixels; version 1's image features overfitted |
| No absolute positions in the features | In development they raised accuracy only on predictable samples: a pure layout channel (`journey_development_studies`, top left) |
| Both body sides processed with shared weights, scores merged; auxiliary loss "which hand is reaching" | The model is not told which hand reaches; this makes it left/right symmetric and helped early accuracy |
| Data in memory, features on the GPU | A model trains in under a minute, so every idea could be tested with cross-validation instead of guessed |

**A bug worth knowing about.** The first results were implausibly high (85% at 10%). A feature was
reading the hand's final position. It was fixed, and a unit test now checks that changing future
frames cannot change earlier predictions.

**Development protocol.** Every choice below was made by subject-wise 4-fold cross-validation
inside the 8 training subjects. The test subjects were only used for the numbered "generation"
evaluations and the final run.

## 6. Removing the layout shortcut

*Figures: `diagram_layout_in_loss`, `final_predictable_vs_hard`, `bias_predictable_vs_hard_grid`,
`bias_gap_summary`, `bias_hard_by_method`. Tables: `final_results.md` sections 3 and 4.*

**The remedy used for the main results: the layout model in the loss.**

1. A *layout model* is trained first. It sees only where the candidate objects are and nothing of
   the person. It learns exactly the shortcut: which positions tend to be targets. It is then
   frozen.
2. The main model (person keypoints and objects) is trained next. At every training step the
   layout model's log-probabilities for that scene are added to the main model's scores, and the
   loss is computed on the sum. Only the main model is updated.
3. Where the layout already points at the target, the sum is right before the main model does
   anything, so the main model earns nothing by learning the layout again. What is left for it to
   explain is what the layout cannot: where the person is reaching.
4. At test time the layout model is removed. The main model runs alone, on any scene, and needs
   nothing that is specific to this dataset's table arrangements.

The layout scores used for a training sample come from a layout model that did not train on that
sample's subject (subject-wise folds), so they are honest predictions and not memorised answers.

**Why this is the headline.** The aim is a model that can be taken to scenes that do not share
DexYCB's layout habits. This remedy targets the shortcut directly: it measures what the layout
gives away and discounts exactly that. It leaves the training scenes as they were recorded, so the
model never sees an arrangement of objects that did not occur. The evidence that it worked is the
comparison of the same model on predictable and on hard samples (section 9.3).

**The other schemes, trained for every input for comparison:**

| Scheme | Idea | Needs a layout model? |
|---|---|---|
| no remedy | plain training | no |
| inverse-layout weights | samples the layout model finds easy count less | yes, in training |
| **layout model in the loss** (main results) | above | yes, in training only |
| resampled distractors | in each training sample the reach and its target stay as recorded; the *other* objects are moved to places where targets usually sit (same camera and calibration session), with a new draw every epoch | no |

On the final test the last three are close to each other and far from "no remedy" (section 9.3).
Resampled distractors are reported next to the main results throughout (`diagram_resampling`).
Two refinements were tested for resampling in development (`journey_resampling_pool`, log
"Resampling pool"):

- **Draw from the same camera and session** instead of all training samples. Adopted: equal or
  better for every input, +2 to +5 points on hard samples from mid-reach for the 3D inputs.
- **Redraw a position that lands on the target** instead of leaving that distractor where it was.
  Not adopted: hard-sample accuracy is unchanged (within 1 to 2 points), but predictable samples
  fall below hard samples early in the reach and the mean of the two groups goes down.

## 7. Three sensor set-ups

*Figures: `final_hand_position_error`, `final_inputs_per_sensor_hard`.*

All three run the same pose estimator and the same model; they differ in how the keypoints are
placed in space.

| Set-up | How | 3D error of the hand centre (median / 90th percentile) |
|---|---|---|
| one RGB camera | 2D keypoints; plus a small network that lifts the hand to 3D, trained on the dataset's 3D hand annotation of the training subjects | 3.5 cm / 8.2 cm |
| one RGB-D camera | each keypoint lifted with the depth image (near quartile of a small window, because keypoints often sit on the edge of the hand) | 1.5 cm / 15.6 cm |
| two RGB cameras + calibration | keypoints triangulated; a joint is kept if the two rays pass within 4 cm | 0.9 cm / 2.0 cm |

Within a set-up, one model is trained per input and their probabilities are multiplied
("combined" rows). Why depth matters: with the dataset's own annotation as input, going from 2D to
3D was worth about 13 points at half-reach in development; the ordering of the three set-ups in
the final results follows their 3D accuracy.

## 8. What was tried on the way (intermediate results)

*Figures: `journey_development_studies`, `journey_learning_curve`, `journey_generations`. Full
tables: experiment log.*

Adopted, each on development-fold evidence:

| Idea | Effect in development (hard samples) |
|---|---|
| whole-body estimator instead of detector + dataset hand | early accuracy from chance level to 35-45% |
| auxiliary "which hand reaches" loss | +2 to +3 points in the first third |
| combining inputs within a set-up | +2 to +5 points mid-reach |
| nearest-quartile depth lifting | +2 to +4 points from 60% on |
| scene jitter + time warping + late start, longer training (one-camera inputs) | +1 to +3 points |
| resampling pool restricted to camera and session | see section 6 |
| recurrent model kept over fixed sets of frames | equal for 3D inputs, +4 to +5 points for the 2D input at 30-50% (below) |

Tried and not adopted (all documented in the log):

| Idea | Outcome |
|---|---|
| image features (version 1) | worse on unseen subjects in every pairing |
| object class as an input | worse (-5 points late in the reach) |
| body-centred trajectory features | no gain |
| smoothing the keypoints, mirrored test-time averaging, larger or deeper model | no gain |
| a learned tracker to keep hand identities stable | no gain |
| training the 3D lifter with two-camera triangulation as extra targets | no gain: one view does not contain the depth |
| **one-camera model imitating the two-camera model** | +4 to +6 points in development, **-2 to -8 on the test subjects**. The teacher had seen the held-out fold, so the development gain was a leak. Rejected; the protocol lesson is that model-to-model transfer needs nested folds |
| redrawing rejected distractor positions (resampling variant) | over-corrects (section 6) |

### How much history the model needs

*Figures: `journey_history_hard`, `journey_history_all`.*

Question from the team: would the model do better if at 20% of the reach it were given the frames
from the start of the movement up to 20%, at 50% the frames up to 50%, and so on, either as a
fixed set of frames or through a recurrent model?

The model in use already does the recurrent version of this. It is a GRU that starts at the first
recorded frame and reads every frame up to the current one, so each prediction rests on the whole
history. (It starts at the first recorded frame, which is at or before the start of the movement;
motion onset is only known in hindsight, so a live system could not start there.) The study
therefore compares it with three models that get a fixed set of frames in place of the recurrent
state, each trained with the layout model in the loss (`experiments/g27_history.py`; development
folds, 2 seeds, recording axis, hard samples):

| input | model | hard: 20% | 30% | 40% | 50% | 60% | 70% | 90% |
|---|---|---|---|---|---|---|---|---|
| one RGB camera, 2D | recurrent, every frame so far (in use) | 41 | 46 | 52 | 61 | 70 | 78 | 93 |
| one RGB camera, 2D | fixed: 8 frames spread from the first frame to now | 40 | 41 | 47 | 57 | 68 | 78 | 93 |
| one RGB camera, 2D | fixed: the last 8 frames (0.27 s) | 40 | 42 | 47 | 58 | 69 | 81 | 94 |
| one RGB camera, 2D | fixed: the current frame only | 38 | 42 | 48 | 61 | 72 | 85 | 93 |
| one RGB camera, learned lift | recurrent, every frame so far (in use) | 37 | 42 | 50 | 62 | 72 | 82 | 92 |
| one RGB camera, learned lift | fixed: 8 frames spread from the first frame to now | 36 | 41 | 47 | 59 | 72 | 82 | 92 |
| one RGB camera, learned lift | fixed: the last 8 frames (0.27 s) | 37 | 42 | 48 | 61 | 73 | 84 | 94 |
| one RGB camera, learned lift | fixed: the current frame only | 39 | 44 | 49 | 62 | 74 | 85 | 94 |
| one RGB-D camera, depth lift | recurrent, every frame so far (in use) | 42 | 48 | 53 | 62 | 73 | 85 | 96 |
| one RGB-D camera, depth lift | fixed: 8 frames spread from the first frame to now | 44 | 49 | 52 | 64 | 75 | 86 | 97 |
| one RGB-D camera, depth lift | fixed: the last 8 frames (0.27 s) | 42 | 48 | 53 | 64 | 77 | 87 | 98 |
| one RGB-D camera, depth lift | fixed: the current frame only | 41 | 46 | 53 | 63 | 76 | 88 | 98 |
| two RGB cameras, triangulated | recurrent, every frame so far (in use) | 40 | 45 | 49 | 63 | 77 | 88 | 96 |
| two RGB cameras, triangulated | fixed: 8 frames spread from the first frame to now | 39 | 44 | 49 | 63 | 79 | 90 | 96 |
| two RGB cameras, triangulated | fixed: the last 8 frames (0.27 s) | 41 | 44 | 50 | 65 | 78 | 90 | 96 |
| two RGB cameras, triangulated | fixed: the current frame only | 38 | 44 | 53 | 67 | 77 | 88 | 96 |

Reading.

- **The fixed set of frames spread over the whole history does not beat the recurrent model.** It
  is equal for the three 3D inputs (within 3 points) and 4 to 5 points lower for the 2D input at
  30-50% of the reach.
- **How the history is supplied matters little.** All four variants are within about 4 points of
  each other for the 3D inputs, which is the size of the seed-to-seed spread plus fold noise. Even
  the model that sees one frame at a time is level, and 3 to 7 points higher at 70% for the two
  one-RGB-camera inputs.
- **Why:** the per-frame features already summarise the past. Each frame carries the hand's
  velocity over the last 1, 2, 4 and 8 frames and its displacement since it was first seen, both
  expressed relative to every candidate object. With those in the input, extra memory in the model
  adds little.
- **Decision:** keep the recurrent model. Early in the reach it is equal-best within noise for every input, where
  the project's targets are, and it is the only variant that helps the 2D input there. The late
  advantage of the one-frame model for the one-RGB-camera inputs is noted as a possible follow-up (a combination
  of the two), not adopted without a test-set-free reason.


Three observations that shaped the evaluation:

- **Recordings start before the reach.** In about a quarter of recordings the hand is still for the
  first part (`data_motion_onset`). Measuring progress from the first recorded frame mixes waiting
  time into the scale, so the final results measure progress from **motion onset** and report the
  old axis alongside.
- **More subjects would help.** Training on 2, 4, 6 subjects gives a steadily rising curve with no
  sign of levelling off (`journey_learning_curve`): about 5 points per two subjects for one camera.
- **Tracking precision in 2D is not the limit.** Adding 2 to 4 pixels of noise to the dataset's 2D
  hand hardly changes accuracy, and the estimated keypoints match the dataset's 2D annotation as an
  input. (An earlier reading of the opposite was a mistake caused by comparing on an easier subset;
  it is corrected in the log.)

## 9. Final results

*Run: `results/final/`, 5 seeds per model, bias remedy = layout model in the loss unless stated,
progress from motion onset, unseen subjects. Brackets: 95% interval over recordings.*

### 9.1 Main table (hard samples)

*Figures: `final_headline_hard_onset`, `final_vs_targets`.*

| | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% |
|---|---|---|---|---|---|---|---|---|---|
| target | | 35 | 60 | | 80 | 100 | | | |
| first version (arm + dataset hand, recording axis) | 24 | 22 | 27 | 32 | 51 | 59 | 75 | 82 | 83 |
| one RGB camera (2D + learned lift) | 39 | 46 | 51 | 62 | 73 | 80 | 85 | 88 | 92 |
| **one RGB-D camera** (depth + 2D + learned lift) | 37 | 46 | 53 | 66 | 74 | 84 | 89 | 91 | 95 |
| **two RGB cameras** (triangulated + both 2D) | 41 | 52 | 61 | 76 | 84 | 91 | 95 | 99 | 100 |
| ceiling: dataset 3D hand annotation, one camera | 42 | 50 | 55 | 71 | 84 | 94 | 98 | 99 | 99 |

- **Two RGB cameras meet the targets at 20%, 30% and 50%** (52, 61, 84 against 35, 60, 80) and
  reach 91% at 60% [85-96], where the target was 100. They match the model fed with the dataset's
  own 3D annotation up to half-reach.
- **One RGB-D camera** meets the 20% target (46) and is 7, 6 and 16 points short of the targets at
  30%, 50% and 60% (53, 74, 84).
- **One RGB camera** is within 2 points of RGB-D up to half-reach and 3 to 4 points behind after.
- Against the first version the gain on hard samples is 20 to 35 points at 20-60%, without using
  the dataset's hand annotation. (The first version was scored from the first recorded frame; on
  that axis the final rows are within 0 to 4 points of the numbers above, see `final_results.md`
  section 6.)
- The intervals are wide (about ±7 points for one camera, ±9 for two) because the hard test set is
  214 camera samples / 100 recordings from two people. Differences of a few points between rows
  are not established.

### 9.2 All samples

*Figure: `final_headline_all_onset`.*

On all samples of unseen subjects: one RGB camera 50 / 55 / 73 / 81%, one RGB-D camera 51 / 56 /
74 / 84%, two RGB cameras 55 / 62 / 80 / 90% at 20 / 30 / 50 / 60% of the reach. The layout-only
model scores 41% throughout and chance is 26%. Accuracy on all samples and on hard samples is
within 1 to 4 points from 20% of the reach on, which is what a model that does not lean on the
layout should show.

### 9.3 Did the model learn the layout?

*Figures: `final_predictable_vs_hard`, `bias_predictable_vs_hard_grid`, `bias_gap_summary`.
Table: `final_results.md` section 3.*

The test: score the same model, running alone, on predictable samples (the layout points at the
target) and on hard samples (it points elsewhere). A model that learned the shortcut is better on
the first group. Gap = predictable minus hard, in points:

| final row | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% |
|---|---|---|---|---|---|---|---|---|---|
| one RGB camera | +16 | +11 | +11 | +3 | +1 | +3 | +2 | +3 | +4 |
| one RGB-D camera | +21 | +12 | +8 | 0 | -2 | -1 | -1 | +1 | +2 |
| two RGB cameras | +14 | +7 | +3 | -5 | -9 | -2 | 0 | -3 | -1 |
| *no remedy, 2D input* | *+34* | *+26* | *+21* | *+17* | *+13* | *+13* | *+8* | *+7* | *+6* |

- **From 30-40% of the reach on, no layout advantage can be shown**: the gap is within its
  interval of zero (the interval is roughly ±10 points) for every row.
- **In the first 10-20% a gap remains** (+14 to +21 at 10%, intervals exclude zero), about half
  of what the same inputs show with no remedy (+25 to +34 at 10%). At this point the hand has
  barely moved and hard-sample accuracy is 37-41%, so there is little person signal for the model
  to use. Part of this gap may not be learned layout at all: when the target is the object nearest
  the resting hand, both the layout model and a model reading the hand find it easy. The data
  cannot separate the two explanations.
- Mid-reach the 3D inputs score *lower* on predictable than on hard samples (triangulated input:
  -14 [-25, -3] at 50%). A remedy that discounts the layout can overshoot; the combined rows show
  less of it.
- The claim that is supported: **the layout shortcut is reduced by about half at the very start
  of the reach and is not detectable from about a third of the reach on.** "Free of bias" would be
  an overstatement.

All four schemes, same measure averaged over 10-60% of the reach, single inputs:

| input | no remedy | inverse-layout weights | layout model in the loss | resampled distractors |
|---|---|---|---|---|
| one RGB camera, 2D | +20.8 | +9.4 | +4.4 | -2.9 |
| one RGB camera, learned lift | +17.4 | +9.3 | +9.5 | +6.9 |
| one RGB-D camera, depth lift | +10.7 | +2.3 | +1.7 | +2.1 |
| two RGB cameras, triangulated | +6.0 | -5.3 | -4.8 | -3.9 |

The layout model in the loss and resampled distractors are not reliably different on the combined
rows (paired intervals in `final_results.md` section 4). Resampling is better for the 2D input
early (+5 to +7 points at 20-30%); the layout model is better for the triangulated input early
(+4 to +6 at 20-40%).

### 9.4 Timing

*Figures: `time_before_contact_hard`, `time_decided_for_good`, `time_before_motion_all`.*

- The median reach lasts 0.8 s from onset to contact. On hard samples the two-camera model is
  right 65% of the time 0.5 s before contact, 91% at 0.3 s and 98% at 0.2 s; one RGB-D camera 63%,
  82% and 90%; one RGB camera 60%, 78% and 85%.
- Half of the reaches are decided for good (correct and never changed again) by 22% of the reach
  with two cameras and by about a third with one camera (hard samples).
- **Before the hand moves** there is little to read. At the frame the hand starts to move the
  models are at 34-39% on all samples (chance 26%, layout-only 41%). For the small share of
  recordings with a still period, accuracy 0.1 s before onset is about 50% on 34 to 62 samples;
  this is too few to claim a pre-motion cue.

### 9.5 Other results

- **Frame rate** (`final_frame_rate`): halving to 15 frames per second costs 2-7 points
  between 20% and 60% of the reach; 7.5 frames per second costs 7-18; below that the early part
  is at chance.
- **New people** (`final_seen_vs_unseen`): in the first fifth of the reach unseen subjects are
  not harder than held-out recordings of training subjects; from 40% of the reach on they are 4 to
  13 points lower with one camera and 1 to 8 with two.
- **Scene size** (`final_breakdowns`): at half-reach, three-object scenes are 11 to 17 points
  easier than four- and five-object scenes.
- **Confidence** (`final_confidence`): the one-RGB-camera model's probability is well calibrated;
  the two-camera combination is under-confident (when it says 70% it is right 88% of the time).

## 10. Conclusions

1. On people it has never seen, the system identifies the grasp target well before contact:
   with two cameras, 61% at 30% of the reach and 84% at half-reach on samples where the table
   layout points at the wrong object.
2. Depth is the main lever for early prediction. Two calibrated RGB cameras match a model fed with
   the dataset's 3D hand annotation up to half-reach; one RGB-D camera is in between; a single RGB
   camera is last.
3. DexYCB's layouts leak the target. Without a remedy a model looks 6 to 21 points better where
   the layout gives the answer away. Reporting accuracy split by a layout-only model exposes this.
   Training with a frozen layout model in the loss removes the detectable advantage from about a
   third of the reach on and halves it at the very start; the resulting model runs without the
   layout model.
4. An off-the-shelf whole-body pose estimator is a sufficient person input; the dataset's hand
   annotation is not needed at test time.
5. The model uses the whole movement so far at every moment, through a recurrent state. Giving it
   a fixed set of frames from the start of the movement instead is no better; most of the useful
   history is already in the per-frame motion features.

## 11. Limitations and open ends

- Two test subjects and 100 hard recordings: intervals of ±7 to ±9 points.
- Object positions come from the dataset. A detector would be the next ablation.
- A layout advantage remains in the first 10-20% of the reach, and the 3D inputs overshoot
  mid-reach (section 9.3).
- The claim that the model transfers to other layouts is supported only indirectly, by the
  predictable/hard comparison inside DexYCB. It has not been run on another dataset.
- The 60% target (about 100%) is not met: 91% with two cameras.
- The depth lift has a long tail (10% of frames off by more than 15 cm); fixing it should move
  one RGB-D camera towards the two-camera row.
- One scene type (tabletop, static objects, one person), one dataset.
- Ideas not tried: synthetic camera views from the triangulated tracks to enlarge one-camera
  training; nested folds to allow model-to-model transfer.
