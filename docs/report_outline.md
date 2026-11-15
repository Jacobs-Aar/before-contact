# Outline for the written report

A suggested structure, with what goes in each section, why it is there, and which figures and
tables to use. Figure names refer to [`figures/`](figures/index.md) (PDF for LaTeX); table files to
[`figures/tables/`](figures/tables/) (`\input{}`-ready). All numbers: [`final_results.md`](final_results.md).

**The one-sentence message** the whole report should serve:

> From camera input alone, the object a person is reaching for can be identified well before
> contact on people the model has never seen (84% at half-reach with two cameras, on samples where
> the table layout points the wrong way), but only if the model is prevented from learning the
> table instead of the person, and only early if it has depth.

Suggested length for an 8-page two-column report is given per section.

---

## Abstract (150-200 words)

- Task in one sentence; why it matters in one sentence.
- The three things we found: (1) the layout shortcut and the evaluation that exposes it, (2) depth
  is what buys early prediction, (3) headline numbers.
- Give two numbers only: two RGB cameras, hard samples, 30% and 50% of the reach (64%, 84%), and
  say "unseen subjects".

## 1. Introduction (0.75 page)

**Purpose:** make the reader care and tell them what to expect.

- Motivation: a robot or assistive device that must act before the grasp happens.
- The task, stated informally with one picture.
  **Figure:** one storyboard from `figures/qualitative/` (an "early_hard" one), cropped to three or
  four frames. It shows the input, the candidates and the belief changing over time better than
  any paragraph.
- The three questions: how early, with which sensors, and is the model really reading the person.
- Contributions as a short list (streaming formulation and onset-based evaluation; layout-bias
  analysis and remedies; sensor comparison with an off-the-shelf pose estimator; supporting
  analyses).

**Why this order:** the bias finding is the most original part of the project; flag it in the
introduction so the reader does not take the first plot at face value.

## 2. Related work (0.5 page)

**Purpose:** place the project; keep it short.

- Action / next-active-object anticipation (egocentric benchmarks): different viewpoint, fixed
  anticipation horizon, no explicit candidate set.
- Reach-target and intent prediction in human-robot interaction: same goal, usually motion-capture
  input.
- Hand-object datasets and whole-body pose estimation: what we build on.
- Dataset bias / shortcut learning and bias-only baselines: where the layout-only model and two of
  the remedies come from.

Each paragraph ends with one sentence on how our setting differs. Check every citation by hand.

## 3. Task and data (0.75 page)

**Purpose:** make every later number unambiguous.

- DexYCB in two sentences; the two cameras used; counts per split.
- Contact definition; what the model may see.
- Reach completion and motion onset. **Figure:** `diagram_timeline`.
  Say plainly that recordings start before the reach (`data_motion_onset` in the appendix) and
  that this is why progress is measured from onset; mention that the recording axis is in the
  appendix.
- Candidates are given; object detection is out of scope.
- Splits: unseen subjects (8, 9), seen-subject test set, development folds.
- Metric, tie handling, chance level.

## 4. The layout shortcut (0.75 page)

**Purpose:** the turning point. Put it before the method, because it explains why the method and
the evaluation look the way they do.

- The first version in three sentences and its suspiciously good early accuracy.
- The layout-only control: 41-44% without seeing the person.
- **Figure:** `journey_v1_layout_bias` (predictable vs hard, first version).
- **Figure (small):** `bias_object_positions` or `bias_layout_only_accuracy`.
- Definition of predictable / hard samples; the training-free heading rule scoring the same on
  both groups as evidence that the groups are equally difficult.
- The evaluation rule adopted: hard samples are the yardstick, and predictable accuracy must hold.

## 5. Method (1.5 pages)

**Purpose:** enough to reimplement; reasons next to each choice.

- **Figure:** `diagram_pipeline` across both columns.
- 5.1 Person input: whole-body estimator, which keypoints, cleaning rules. One sentence with the
  pilot numbers on left/right swaps to justify replacing the first detector.
- 5.2 Three sensor set-ups: 2D + learned lift; depth lift (near quartile); triangulation (ray gap
  test). **Figure or table:** `final_hand_position_error`.
- 5.3 Features: list the groups and say why absolute position is excluded.
- 5.4 Streaming model: per-candidate encoder, GRU, interaction over candidates, two sides with
  shared weights, per-frame loss, auxiliary side loss. Causality check.
- 5.5 Bias remedies: the four schemes. **Figure:** `diagram_resampling`. State the assumption
  behind resampling (the reach does not depend on where the other objects are).
- 5.6 Combination of inputs within a set-up.

## 6. Experimental protocol (0.3 page)

- Development by subject-wise cross-validation; the selection rule; test subjects untouched.
- Five seeds; intervals from resampling recordings; what the intervals do and do not cover.
- Every row states its sensor assumptions; ceilings are marked.

## 7. Results (2 pages)

Order the subsections by the three questions from the introduction.

**7.1 How early, and with which sensors?**
- **Figure:** `final_headline_hard_onset`. **Table:** `main_hard_onset.tex`.
- Text: the three set-ups at 20 / 30 / 50 / 60%; comparison with the targets
  (`final_vs_targets` if space allows); comparison with the first version; the two-camera row
  matching the 3D-annotation ceiling up to half-reach; width of the intervals.
- One sentence on all samples (`final_headline_all_onset`, table `main_all_onset.tex` in the
  appendix).

**7.2 Is the model reading the person?**
- **Figure:** `bias_predictable_vs_hard_grid` (or its first and last columns only if space is
  short). **Figure:** `bias_gap_summary`.
- Text: gap without a remedy; gap with each remedy; resampling against the layout model in the
  loss (paired differences from `final_results.md` section 4); what remains early for the 3D
  inputs. Be explicit that the bias is reduced to within the noise, not proven zero.

**7.3 What limits early prediction?**
- Depth: `final_estimated_vs_annotation` (estimated 2D equals annotated 2D; the gap is 2D vs 3D)
  with `final_hand_position_error`.
- Data: `journey_learning_curve`.
- Frame rate: `final_frame_rate`.

**7.4 When is the target known in real time?**
- `time_before_contact_hard` (seconds before contact) and `time_decided_for_good`.
- Before the hand moves: `time_before_motion_all`, with the caveat about sample counts.

**7.5 Qualitative examples**
- One success and one failure storyboard from `figures/qualitative/` ("early_hard" and "missed").

## 8. What did not work (0.4 page)

**Purpose:** credit for the process, and useful to a reader who would try the same things.

- A table of rejected ideas with one-line outcomes (copy from `project_overview.md` section 8).
- One paragraph on the imitation result: gain in development, loss on test, cause (teacher had
  seen the held-out fold), lesson. **Figure:** bottom-right panel of `journey_development_studies`.
- One sentence each on the future-frame bug and the causality test.

## 9. Limitations and future work (0.3 page)

- Two test subjects; given object positions; residual early bias for 3D inputs; one scene type.
- Future: object detection; fixing the depth-lift tail; more subjects or synthetic views;
  a robot in the loop.

## 10. Conclusion (0.2 page)

Restate the one-sentence message with the three numbers (30%, 50%, and seconds before contact).

## Appendix

- `main_hard_recording.tex` (recording axis) and `final_axis_comparison`.
- `bias_remedies.tex` (all inputs, all remedies).
- `final_seen_vs_unseen`, `final_breakdowns`, `final_confidence`, `data_motion_onset`.
- `journey_generations`, `journey_development_studies`, `journey_resampling_pool`.
- Hyper-parameters (from the "Configuration" block of `final_results.md`).
- Statement of who did what, and the disclosure of tools used.

---

## Checklist before submitting

- [ ] Every number in the text matches `final_results.md`.
- [ ] Every plot says which subjects, which samples (hard / all) and which axis.
- [ ] "Hard samples" and "reach completion from motion onset" are defined before first use.
- [ ] Ceiling rows are never described as our system.
- [ ] The claim about bias is "reduced to within the noise", not "eliminated".
- [ ] Citations checked against the actual papers.
