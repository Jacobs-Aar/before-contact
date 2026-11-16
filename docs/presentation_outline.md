# Outline for the presentation

A slide-by-slide plan: what to show, what to say, and why it is in that position. Figure names
refer to [`figures/`](figures/index.md) (use the PNGs); clips and storyboards to
[`figures/qualitative/`](figures/qualitative/index.md). Numbers: [`final_results.md`](final_results.md).

Planned for about 10 minutes (12 main slides). For a 5-minute slot keep the slides marked ★.

**Story in one line:** *we set out to predict a grasp early, found our first model was reading
the table instead of the person, fixed that, and then found that depth decides how early you can
know.*

Tips that apply to every slide: one message per slide, written as the slide title; say the axis and
the test set out loud the first time a curve appears ("unseen people, hard samples, percent of the
reach completed"); keep the colours fixed (blue = one RGB camera, green = one RGB-D camera, orange =
two RGB cameras).

---

### 1. Title ★
- Title, names, course.
- Background: a muted loop of one clip (`clip_early_hard_*.mp4`). People understand the task from
  the video before a word is said.

### 2. The task ★
**Title:** "Which object will be picked up? Answer before the hand arrives."
- **Show:** one storyboard (`storyboard_early_hard_*`), built up frame by frame: scene with lettered
  objects, then the hand moving, then the probability bars shifting.
- **Say:** what the model gets (camera frames, object positions), what it must output (one of the
  objects, at every frame), what counts as success (right, and early).
- **Why here:** everything later is measured against "percent of the reach completed", so define it
  now. Use `diagram_timeline` as a strip at the bottom: 0% = hand starts to move, 100% = contact.

### 3. Why it matters and what exists
**Title:** "Acting before the grasp needs prediction, not recognition."
- One motivating picture (handover, shared workspace). Two lines on related work: anticipation
  benchmarks predict the next action about a second ahead; intent prediction in robotics mostly
  assumes motion capture. We use cameras only and report accuracy over the whole reach.
- Keep to 30 seconds.

### 4. First attempt, and a result that was too good ★
**Title:** "Our first model was 48% right before the person had moved."
- **Show:** left panel of `journey_v1_layout_bias` only at first (predictable samples look great).
- **Say:** this looked like success. Then ask the audience: how can it know before any motion?
- **Why here:** set up the twist. This is the most memorable part of the project.

### 5. The twist: it was reading the table ★
**Title:** "A model that never sees the person scores 41%."
- **Show:** `bias_layout_only_accuracy` (chance 26% vs layout-only 41%), then
  `bias_object_positions` (targets sit in a narrower region).
- Then reveal the right panel of `journey_v1_layout_bias`: on samples where the layout points the
  wrong way, the first model is at or below chance until the hand is almost there.
- **Say:** from here on we report "hard samples": the ones where the table alone gives the wrong
  answer.

### 6. The fix: let a layout model take the easy credit ★
**Title:** "Train next to a model that only knows the table."
- **Show:** `diagram_layout_in_loss` (reveal the training row first, then the test row).
- **Say:** first train a small model that sees only the object positions; it learns the shortcut
  and is frozen. Then train the real model with the layout model's opinion added to its scores.
  Whatever the table already explains earns the real model nothing, so it has to learn from the
  person. At test time the layout model is thrown away and the real model runs alone.
- **Why this one:** we want a model that works where the table is arranged differently. Mention
  in one sentence that two other remedies were trained for comparison and came out close.
- **Show:** `final_predictable_vs_hard`: the same model scored where the table helps (dashed) and
  where it misleads (solid). From about a third of the reach the two lines agree.
- **Numbers to say:** with no remedy the 2D model is 34 points better at the start of the reach
  where the table helps; with the layout model that is roughly halved at the start and not
  detectable from 30-40% of the reach on. Do not say "bias-free".

### 7. The system ★
**Title:** "Pose estimator, three ways to get depth, one small streaming model."
- **Show:** `diagram_pipeline`.
- **Say (in this order):** an off-the-shelf whole-body pose estimator runs on every frame; the
  keypoints are placed in space in one of three ways (2D + learned lift / depth image / two-camera
  triangulation); simple per-object features; a recurrent model updates a probability over the
  objects at every frame. No ground-truth hand annotation at test time.
- **Why here and not earlier:** the audience now knows the problem the design has to solve.

### 8. Main result ★
**Title:** "Two cameras: 61% at 30% of the reach, 84% at half-reach, on unseen people."
- **Show:** `final_headline_hard_onset`. Build it one line at a time: one RGB camera, one RGB-D
  camera, two RGB cameras, then the dashed ceiling and the target stars.
- **Say:** unseen subjects, hard samples. Two cameras meet our targets at 20, 30 and 50% and match
  a model that is fed the dataset's own 3D hand annotation up to half-reach. One RGB-D camera:
  53% and 74%. The first version was at 27% and 51%.
- Optionally follow with `final_vs_targets` as a one-glance summary.
- Mention the bands: two test subjects, so roughly ±7 to ±9 points.

### 9. What it means in real time
**Title:** "Right 91% of the time 0.3 seconds before contact."
- **Show:** `time_before_contact_hard`.
- **Say:** a reach lasts about 0.8 s. With two cameras the model is right in 65% of cases half a
  second before contact, 91% at 0.3 s. Half of all reaches are decided for good in the first fifth
  of the motion (`time_decided_for_good` as a backup slide).
- **Why:** percentages of a reach are abstract; seconds are what a robot designer needs.

### 10. Why depth matters ★
**Title:** "Better 2D tracking would not help. Depth does."
- **Show:** `final_estimated_vs_annotation` next to `final_hand_position_error`.
- **Say:** our estimated 2D keypoints do as well as the dataset's 2D annotation; the gap is between
  2D and 3D. Hand position error: 3.5 cm from one camera, 1.5 cm with depth (but with a long tail),
  0.9 cm with two cameras, and accuracy follows the same order.

### 11. Seeing it work, and fail ★
**Title:** "Examples."
- **Show:** one clip of an early correct prediction on a hard sample (`clip_early_hard_*`), then
  one late prediction (`clip_late_*` or `storyboard_late_*`; with the final models the two-camera
  model has no reach in these examples that is still wrong at contact). In the failure, point at what goes wrong
  (two objects close together along the line of the reach, or the hand hovering).
- Keep each clip under 10 seconds; they play at one third of real time.

### 12. What did not work, and what we learned ★
**Title:** "Three lessons."
- **Show:** three short lines, each with a tiny figure:
  1. *Check what a control model can do before trusting a number* (layout-only model).
  2. *A gain in validation can be a leak:* imitating the two-camera model gained 4-6 points in
     development and lost 2-8 on the test subjects (bottom-right panel of
     `journey_development_studies`).
  3. *More people, more frames:* accuracy is still rising with the number of training subjects
     (`journey_learning_curve`), and halving the frame rate costs 2-7 points (`final_frame_rate`).
- Close with limitations in one breath (two test subjects, object positions given, one dataset)
  and what comes next (object detection, a robot in the loop).

### 13. Thank you / questions
- Repeat the headline number and leave `final_headline_hard_onset` on screen.

---

## Backup slides (for questions)

| Likely question | Slide |
|---|---|
| "How do you know the bias is really gone?" | `final_predictable_vs_hard` and the gap rows in `final_results.md` section 3; say it is not detectable from a third of the reach on, that an advantage of 14 to 21 points remains in the first tenth, and that it was not tested on another dataset |
| "Why not the other debiasing methods?" | `bias_hard_by_method` and the paired-difference table in `final_results.md` section 4: the three remedies are close; `diagram_resampling` explains the alternative (moving the other objects in training) |
| "Does the model use the whole movement or only the last frames?" | `journey_history_hard`: the recurrent model reads every frame so far; compared with fixed sets of frames |
| "What about before the hand moves?" | `time_before_motion_all`: little beyond chance; few recordings have a still period |
| "Does it work on all samples, not only hard ones?" | `final_headline_all_onset` |
| "How does it do on the people it trained on?" | `final_seen_vs_unseen` |
| "What frame rate do you need?" | `final_frame_rate` |
| "Which objects are hard?" | `final_breakdowns` |
| "Is the confidence usable?" | `final_confidence` |
| "Why measure from motion onset?" | `data_motion_onset` and `final_axis_comparison` |
| "How did you get from the first version to this?" | `journey_generations` |
| "Do the objects come from a detector?" | No: positions are from the dataset; it is the stated limitation and the next ablation |

## Practical notes

- All figures have white backgrounds; they sit best on a white or very light slide.
- The PNGs are 300 dpi. For a single panel of a multi-panel figure, crop the PNG.
- Clips are MP4 (H.264), 10 frames per second; Google Slides needs them uploaded to Drive first.
- If only one figure fits, use `final_headline_hard_onset`.
