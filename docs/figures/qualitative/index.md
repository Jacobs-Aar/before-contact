# Qualitative examples

Unseen subjects, camera 1. Candidates are lettered; the target is marked in the first bar panel. Under every frame the bars give the probability each model puts on each candidate (dark: two RGB cameras, triangulated 3D + both 2D; medium: one RGB-D camera, combined; light: one RGB camera, 2D + learned lift). White skeleton: estimated arm and hand keypoints the model receives.

"Settled at" is the share of the reach (from motion onset) after which the two-camera model never leaves the target.

| file | group | subject / recording | target | candidates | layout group | settled at |
|---|---|---|---|---|---|---|
| `storyboard_early_hard_08_20201002_105951_1900.png` (+ .pdf) | Read early although the layout points elsewhere | 20201002-subject-08 / 20201002_105951 | tuna fish can | A master chef can, B sugar box, C tuna fish can, D banana, E extra large clamp | hard | 0% |
| `clip_early_hard_08_20201002_105951_1900.mp4` | Read early although the layout points elsewhere (video, 10 fps = one third of real time) | 20201002-subject-08 / 20201002_105951 | tuna fish can | | | |
| `storyboard_early_hard_08_20201002_110453_1900.png` (+ .pdf) | Read early although the layout points elsewhere | 20201002-subject-08 / 20201002_110453 | potted meat can | A gelatin box, B potted meat can, C scissors | hard | 0% |
| `storyboard_early_hard_08_20201002_111644_1900.png` (+ .pdf) | Read early although the layout points elsewhere | 20201002-subject-08 / 20201002_111644 | mug | A gelatin box, B bowl, C mug, D large marker, E extra large clamp | hard | 0% |
| `storyboard_early_hard_08_20201002_111710_1900.png` (+ .pdf) | Read early although the layout points elsewhere | 20201002-subject-08 / 20201002_111710 | mug | A mug, B power drill, C large marker, D extra large clamp | hard | 0% |
| `storyboard_early_hard_08_20201002_112530_1900.png` (+ .pdf) | Read early although the layout points elsewhere | 20201002-subject-08 / 20201002_112530 | scissors | A sugar box, B gelatin box, C potted meat can, D scissors, E foam brick | hard | 0% |
| `storyboard_early_predictable_08_20201002_105035_1900.png` (+ .pdf) | Read early, layout agrees | 20201002-subject-08 / 20201002_105035 | cracker box | A master chef can, B cracker box, C scissors | predictable | 0% |
| `clip_early_predictable_08_20201002_105035_1900.mp4` | Read early, layout agrees (video, 10 fps = one third of real time) | 20201002-subject-08 / 20201002_105035 | cracker box | | | |
| `storyboard_early_predictable_08_20201002_105225_1900.png` (+ .pdf) | Read early, layout agrees | 20201002-subject-08 / 20201002_105225 | sugar box | A sugar box, B power drill, C foam brick | predictable | 0% |
| `storyboard_typical_08_20201002_110319_1900.png` (+ .pdf) | A typical reach: settled around mid-reach | 20201002-subject-08 / 20201002_110319 | gelatin box | A master chef can, B gelatin box, C potted meat can, D pitcher base | predictable | 35% |
| `clip_typical_08_20201002_110319_1900.mp4` | A typical reach: settled around mid-reach (video, 10 fps = one third of real time) | 20201002-subject-08 / 20201002_110319 | gelatin box | | | |
| `storyboard_typical_09_20201015_151252_1900.png` (+ .pdf) | A typical reach: settled around mid-reach | 20201015-subject-09 / 20201015_151252 | extra large clamp | A tomato soup can, B gelatin box, C bleach cleanser, D extra large clamp | hard | 36% |
| `storyboard_typical_08_20201002_105708_1900.png` (+ .pdf) | A typical reach: settled around mid-reach | 20201002-subject-08 / 20201002_105708 | mustard bottle | A master chef can, B mustard bottle, C mug, D large marker | hard | 36% |
| `storyboard_typical_09_20201015_143403_1900.png` (+ .pdf) | A typical reach: settled around mid-reach | 20201015-subject-09 / 20201015_143403 | tomato soup can | A tomato soup can, B potted meat can, C extra large clamp | predictable | 36% |
| `storyboard_late_08_20201002_112956_1900.png` (+ .pdf) | Read late: the hand commits only near the end | 20201002-subject-08 / 20201002_112956 | extra large clamp | A cracker box, B pudding box, C potted meat can, D power drill, E extra large clamp | predictable | 70% |
| `clip_late_08_20201002_112956_1900.mp4` | Read late: the hand commits only near the end (video, 10 fps = one third of real time) | 20201002-subject-08 / 20201002_112956 | extra large clamp | | | |
| `storyboard_late_08_20201002_111241_1900.png` (+ .pdf) | Read late: the hand commits only near the end | 20201002-subject-08 / 20201002_111241 | bleach cleanser | A master chef can, B gelatin box, C bleach cleanser | predictable | 71% |
| `storyboard_late_09_20201015_145606_1900.png` (+ .pdf) | Read late: the hand commits only near the end | 20201015-subject-09 / 20201015_145606 | bleach cleanser | A sugar box, B bleach cleanser, C bowl, D extra large clamp | predictable | 78% |
| `storyboard_missed_09_20201015_151610_1900.png` (+ .pdf) | Missed: wrong at the last frame before contact | 20201015-subject-09 / 20201015_151610 | foam brick | A cracker box, B banana, C mug, D foam brick | hard | 100% |
| `clip_missed_09_20201015_151610_1900.mp4` | Missed: wrong at the last frame before contact (video, 10 fps = one third of real time) | 20201015-subject-09 / 20201015_151610 | foam brick | | | |
| `storyboard_missed_09_20201015_145111_1900.png` (+ .pdf) | Missed: wrong at the last frame before contact | 20201015-subject-09 / 20201015_145111 | banana | A tomato soup can, B banana, C mug, D wood block | hard | 100% |
| `storyboard_missed_08_20201002_110940_1900.png` (+ .pdf) | Missed: wrong at the last frame before contact | 20201002-subject-08 / 20201002_110940 | pitcher base | A pudding box, B banana, C pitcher base, D scissors | predictable | 100% |
