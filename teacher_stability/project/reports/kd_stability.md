# Student KD seed stability on SST-2

The comparison uses the existing validation results for Ettin-encoder-17m, with the same fixed labeled 10% subset and student training seeds 0, 1, and 2. The original student runs are not retrained.

| Method | Accuracy, % | F1, % | Seeds |
|---|---:|---:|---:|
| Student CE, 10% labels | 84.29 ± 1.29 | 84.68 ± 1.20 | 3 |
| Student KD, labeled 10% only | 84.06 ± 0.60 | 84.68 ± 0.52 | 3 |
| Student KD, all texts; 10% labels | 88.07 ± 0.20 | 88.43 ± 0.13 | 3 |
| Student KD, teacher seed 1 | 88.61 ± 0.43 | 88.96 ± 0.37 | 3 |
| Student KD, teacher seed 2 | 88.38 ± 0.73 | 88.81 ± 0.63 | 3 |

## Interpretation

Using all training texts for distillation improves mean accuracy over CE by +3.78 percentage points (sample std of paired differences: 1.21).
Compared with KD on the labeled 10% only, the gain is +4.01 percentage points (sample std of paired differences: 0.53).
Accuracy sample std is 1.29 points for CE, 0.60 for labeled-only KD, and 0.20 for KD on all texts. Lower observed std indicates less run-to-run variation in this sample, not guaranteed robustness.

## Limitations

Only three student seeds are available. The labeled subset is fixed, so this estimates training-seed variability, not data-selection variability. All results are SST-2 validation scores, not hidden test scores. Student KD using only labeled texts does not show an accuracy gain over CE in these runs. No statistical significance is claimed.

The table also reports KDU trained using teacher seed 1 and teacher seed 2, separating teacher-checkpoint choice from student-seed variation descriptively.

![Student KD stability](kd_stability.png)
