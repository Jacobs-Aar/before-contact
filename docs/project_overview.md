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

*Figures: `diagram_resampling`, `bias_predictable_vs_hard_grid`, `bias_gap_summary`,
`bias_hard_by_method`. Table: `final_results.md` section 4.*

Four training schemes were compared for every input:

| Scheme | Idea | Needs a layout model? |
|---|---|---|
| no remedy | plain training | no |
| inverse-layout weights | samples the layout model finds easy count less | yes |
| layout model in the loss | a frozen layout-only model's opinion is added to the main model's scores during training and removed at test time, so the main model gains nothing from re-learning the layout | yes |
| **resampled distractors** (headline) | in each training sample the reach and its target stay as recorded; the *other* objects are moved to places where targets usually sit (same camera and calibration session), with a new draw every epoch | no |

Why resampling is the headline: it removes the cue from the data instead of counteracting it with
a second model, it is one sentence to explain, and it needs nothing but the training set. On the
final test all three remedies are close to each other and far from "no remedy" (section 9.3).

Two refinements were tested for resampling in development (`journey_resampling_pool`, log
"Resampling pool"):

- **Draw from the same camera and session** instead of all training samples. Adopted: equal or
  better for every input, +2 to +5 points on hard samples from mid-reach for the 3D inputs.
- **Redraw a position that lands on the target** instead of leaving that distractor where it was
  (this happens to 29% of the distractors of the 3D inputs, because targets lie close together).
  Not adopted. Hard-sample accuracy is unchanged (within 1 to 2 points), but accuracy on
  predictable samples falls, for most inputs to 2 to 13 points *below* hard samples early in the
  reach, and the mean of the two groups goes down. The two variants are the two ends of a dial:
  one leaves a small advantage for layout-predictable samples early, the other a small deficit.
  A setting in between is the next thing to try if the early gap should be closer to zero.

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
| redrawing rejected distractor positions | over-corrects (section 6) |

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

*Run: `results/final/`, 5 seeds per model, bias remedy = resampled distractors unless stated,
progress from motion onset, unseen subjects. Brackets: 95% interval over recordings.*

### 9.1 Main table (hard samples)

*Figures: `final_headline_hard_onset`, `final_vs_targets`.*

| | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% |
|---|---|---|---|---|---|---|---|---|---|
| target | | 35 | 60 | | 80 | 100 | | | |
| first version (arm + dataset hand, recording axis) | 24 | 22 | 27 | 32 | 51 | 59 | 75 | 82 | 83 |
| one RGB camera (2D + learned lift) | 40 | 44 | 52 | 63 | 74 | 82 | 86 | 88 | 90 |
| **one RGB-D camera** (depth + 2D + learned lift) | 40 | 47 | 54 | 65 | 77 | 85 | 90 | 92 | 94 |
| **two RGB cameras** (triangulated + both 2D) | 38 | 55 | 64 | 71 | 84 | 89 | 94 | 98 | 99 |
| ceiling: dataset 3D hand annotation, one camera | 42 | 52 | 57 | 72 | 85 | 94 | 98 | 98 | 98 |

- **Two RGB cameras meet the targets at 20%, 30% and 50%** (55, 64, 84 against 35, 60, 80) and
  reach 89% at 60% [83-94], where the target was 100. They match the model fed with the dataset's
  own 3D annotation up to half-reach.
- **One RGB-D camera** meets the 20% target (47) and is 6, 3 and 15 points short of the targets at
  30%, 50% and 60% (54, 77, 85).
- **One RGB camera** is 2 to 3 points behind RGB-D through the middle of the reach.
- Against the first version the gain on hard samples is 20 to 40 points at 20-60%, without using
  the dataset's hand annotation. (The first version was scored from the first recorded frame; on
  that axis the final rows are within 1 to 3 points of the numbers above, see `final_results.md`
  section 6.)
- The intervals are wide (about ±7 points for one camera, ±9 for two) because the hard test set is
  214 camera samples / 100 recordings from two people. Differences of a few points between rows
  are not established.

### 9.2 All samples

*Figure: `final_headline_all_onset`.*

On all samples of unseen subjects: one RGB camera 49 / 55 / 73 / 81%, one RGB-D camera 52 / 57 /
74 / 83%, two RGB cameras 56 / 61 / 79 / 87% at 20 / 30 / 50 / 60% of the reach. The layout-only
model scores 41% throughout and chance is 26%.

### 9.3 Is the layout bias gone?

*Figures: `bias_predictable_vs_hard_grid`, `bias_gap_summary`.*

Gap = accuracy on predictable samples minus accuracy on hard samples, averaged over 10-60% of the
reach (0 = no advantage left where the table gives the answer away):

| input | no remedy | inverse-layout weights | layout model in the loss | resampled distractors |
|---|---|---|---|---|
| one RGB camera, 2D | +20.8 | +9.4 | +4.4 | -2.9 |
| one RGB camera, learned lift | +17.4 | +9.3 | +9.5 | +6.9 |
| one RGB-D camera, depth lift | +10.7 | +2.3 | +1.7 | +2.1 |
| two RGB cameras, triangulated | +6.0 | -5.3 | -4.8 | -3.9 |

- Without a remedy every input leans on the layout, the 2D input most (+21 points).
- With resampled distractors the gap is within about ±4 points of zero for three of the four
  inputs, which is inside its own uncertainty (roughly ±8). It is the only remedy that brings the
  2D input to zero.
- **Not fully gone:** the learned lift keeps a gap of about +7, and for the 3D inputs the gap that
  remains sits in the first 20-30% of the reach (predictable samples around 50%, hard samples
  around 37% at 10%). The combined rows inherit some of this.
- Resampling against the layout model in the loss, on the same samples: no reliable difference for
  the combined rows; resampling is better for the 2D input early (+5 to +7 points at 20-30%) and
  worse for the triangulated input early (-4 to -6 at 20-40%).

### 9.4 Timing

*Figures: `time_before_contact_hard`, `time_decided_for_good`, `time_before_motion_all`.*

- The median reach lasts 0.8 s from onset to contact. On hard samples the two-camera model is
  right 65% of the time 0.5 s before contact, 90% at 0.3 s and 96% at 0.2 s; one RGB-D camera 63%,
  83% and 90%.
- Half of the reaches are decided for good (correct and never changed again) by 21% of the reach
  with two cameras and by about a third with one camera.
- **Before the hand moves** there is little to read. At the frame the hand starts to move the
  models are at 35-36% on all samples (chance 26%, layout-only 41%). For the small share of
  recordings with a still period, accuracy in the 0.2 s before onset is 45-50%, on 30 to 100
  samples; this is too few to claim a pre-motion cue.

### 9.5 Other results

- **Frame rate** (`final_frame_rate`): halving to 15 frames per second costs 4-8 points
  mid-reach; 7.5 frames per second costs 10-18; below that the early part is at chance.
- **New people** (`final_seen_vs_unseen`): in the first third of the reach unseen subjects are
  not harder than held-out recordings of training subjects; from 40% of the reach on they are 3 to
  9 points lower.
- **Scene size** (`final_breakdowns`): at half-reach, three-object scenes are 10 to 20 points
  easier than four- and five-object scenes.
- **Confidence** (`final_confidence`): the predicted probability is roughly calibrated, slightly
  over-confident in the 60-90% range for the one-camera models.

## 10. Conclusions

1. On people it has never seen, the system identifies the grasp target well before contact:
   with two cameras, 64% at 30% of the reach and 84% at half-reach on samples where the table
   layout points at the wrong object.
2. Depth is the main lever for early prediction. Two calibrated RGB cameras match a model fed with
   the dataset's 3D hand annotation up to half-reach; one RGB-D camera is in between; a single RGB
   camera is last.
3. DexYCB's layouts leak the target. Without a remedy a model looks 6 to 21 points better where
   the layout gives the answer away. Reporting accuracy split by a layout-only model exposes this,
   and moving the distractors during training removes most of it without any auxiliary model.
4. An off-the-shelf whole-body pose estimator is a sufficient person input; the dataset's hand
   annotation is not needed at test time.

## 11. Limitations and open ends

- Two test subjects and 100 hard recordings: intervals of ±7 to ±9 points.
- Object positions come from the dataset. A detector would be the next ablation.
- Residual layout advantage early in the reach for the 3D inputs (section 9.3).
- The 60% target (about 100%) is not met: 89% with two cameras.
- The depth lift has a long tail (10% of frames off by more than 15 cm); fixing it should move
  one RGB-D camera towards the two-camera row.
- One scene type (tabletop, static objects, one person), one dataset.
- Ideas not tried: synthetic camera views from the triangulated tracks to enlarge one-camera
  training; nested folds to allow model-to-model transfer.
