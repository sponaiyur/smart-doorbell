### Reproducibility — Model Files Are Saved Once and Committed

**Rule:** `model_gesture.npz` and `model_word.npz` are the team's models. **Do not regenerate them on another machine.** Pull them from the repository.

**Why**

- QAT and float training use PyTorch. The same code, seed and data give different weights on a different machine or library version.
- Measured with the same gesture recipe (TEAM 15, seed 15, 60 float epochs, 15 QAT epochs):

| Model | Assignment 4 notebook (Python 3.13.5, another machine) | Project notebook (this laptop: Python 3.13.9, numpy 2.3.5, torch 2.12.1) |
|---|---|---|
| float | 0.933 | 0.925 |
| PTQ 8-bit | 0.933 | 0.917 |
| QAT 8-bit | 0.950 | 0.958 |
| QAT 2-bit | 0.833 | 0.842 |

- The cause of the difference was not isolated (library version, CPU or threads). The point is that the numbers move, so a rerun elsewhere would silently change the models that the board, the twin, the run files and both members' write-ups refer to.
- On this laptop the gesture sweep was run twice in separate kernels and gave identical output, so the difference is between machines, not between runs.

**Which files**

| File | Made by | md5 when frozen |
|---|---|---|
| `model_gesture.npz` | Member 2, `project_models.ipynb` section 4 (QAT 8-bit, name `qat8`) | `c44a985cf30358713a07d946bab669a7` |
| `model_word.npz` | Member 1, `project_models.ipynb` section 3 (PTQ 8-bit, name `ptq8`) | `16d71c45460243e1448839adc6fb32b3` |

The headers `doorbell_system/gesture_model.h` and `doorbell_system/word_model.h` are exported from these files with `export_model.py`. Re-exporting from the committed `.npz` is safe; the exporter is deterministic.

**How to check after every notebook run**

```
git diff --stat -- model_gesture.npz model_word.npz      # must print nothing
md5 model_gesture.npz model_word.npz                     # macOS; md5sum on Linux
```

**Protection in the notebook**

- The gesture save cell now keeps an existing `model_gesture.npz` instead of overwriting it. It still trains and prints accuracies, so a rerun shows that machine's numbers without changing the committed model.
- **The word cells have no such guard:** they call `save('model_word.npz', ...)` directly. Running them, including **Run All**, overwrites the word model. Until Member 1 adds a guard, run only the cells you need, or restore with `git checkout -- model_word.npz`.
