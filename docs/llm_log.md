### LLM Log 01 — Activation Calibration Output Mismatch

**Component:** Custom Quantisation — `calibrate()`  
**Functionality:** Post-training quantisation (PTQ) and quantisation-aware training (QAT) support.

**1. Observed error**

The validation cell failed at:

```python
_am = calibrate(_P, _X)
assert len(_am) == len(_P) and all(float(a) > 0 for a in _am)
```

The diagnostic output showed:

- Number of model layers: 2
- Number of activation ranges returned: 3
- All activation ranges were positive.
- No numerical instability was observed.

**2. Root cause**

The original implementation appended:
- Maximum absolute input activation.
- Maximum absolute output activation after Layer 0's ReLU.
- Maximum absolute output activation after Layer 1's ReLU.

This produced `number_of_layers + 1` activation ranges.

However, the downstream `quantise()` function uses `act_max[i]` as the input activation range for layer `i`. Therefore, it requires exactly one input activation range per layer.

The final layer's output range is unnecessary because no subsequent layer consumes it.

**3. Modification**

- Retained the initial input activation range.
- Modified the calibration loop to process only the hidden layers (`len(params) - 1`).
- Removed calibration of the final layer's output.

**4. Expected outcome**

For a two-layer network, calibration now returns:

1. Input range for Layer 0.
2. Input range for Layer 1 (Layer 0's ReLU output).

The returned list should contain exactly two positive values.

**5. Validation status**

- [x] Identified the mismatch.
- [x] Confirmed all activation ranges were positive.
- [x] Corrected the calibration implementation.
- [ ] Re-run the complete quantiser validation cell.
- [ ] Verify subsequent quantisation and integer inference tests.

---

### Member 2 (Anushka Sharan) — LLM Log, Gesture Model

**Tool:** Claude Code (model Claude Opus 5.5), run in this repository on 18 Dec 2026. Every number it reported was checked against a notebook output or a file, as listed below.

| # | What I asked | What it produced | What I checked | Where it was wrong or needed correcting |
|---|---|---|---|---|
| 1 | Compare the five quantiser functions in `project_models.ipynb` with mine from `doorbell_gesture.ipynb` (A3/A4) | A diff: `quantise_tensor`, `int_forward` and `fake_quant` identical; `calibrate` differs (`range(2)` → `range(len(params)-1)`, plus a `1e-8` floor); `quantise` differs only by a removed comment | Ran the project's test cell on my original functions: it **fails** (`calibrate must return one positive range per layer`) because `range(2)` is hard-coded and the test model has 2 layers. On a 3-layer 600-64-32-6 model both versions give identical ranges and identical integer scores at 8, 4 and 2 bits. Kept the notebook's (Member 1's) version, which is the documented fix in Debugging Log 01 above | Nothing wrong; the difference was real and is the fix already logged by Member 1 |
| 2 | Train the gesture model and measure float, PTQ and QAT at 8, 6, 4, 3, 2 bits with confusion matrix, per-class precision/recall and confidence | Notebook cells "4a" (sweep, confusion matrices, choice rule) and a check that the saved file equals the chosen row | Sweep run twice in separate kernels: identical output. Saved model reproduces the sweep's qat8 scores exactly (`True`). `model_word.npz` md5 unchanged before and after | — |
| 3 | Choose the configuration by held-out performance and stable confidence, not by smallest bits | A first rule that ranked by the *share of correct windows* with confidence ≥ 0.80 | Looked at what the rule rewarded | **Wrong:** that share is conditioned on being correct, so it rewards a model for getting fewer windows right. It picked qat4 (97.4%, 111 confident of 114 right) over qat8 (95.7%, 110 of 115). Replaced with counts over all 120 windows and a one-window tolerance, which picks qat8. The correction was made before saving; the notebook prints both metrics, and `gesture_observations.md` records it. The saving run was started with qat8 from a hand calculation of the revised rule on the first run's numbers; the rule cell in that same run printed `chosen by the rule: qat8` before the save cell ran |
| 4 | Save, export and compile the gesture model | `model_gesture.npz` (`qat8`), `doorbell_system/gesture_model.h`, scratch compile with arduino-cli (ESP32S3, CDC on boot, OPI PSRAM) | Header arrays compared value-by-value with the `.npz`: all six match. Header name `qat8`, layers 600→64→32→6, no `demo` text left. Compile succeeded | Nothing was run on the board (no board connected) |
| 5 | Evaluate on the continuous day-1 scene and explain errors | Twin run with kit defaults, plus a cell listing the model's windows around each missed and false gesture | Checked each cause against the twin's event and action lists around the error times | — |
| 6 | Gesture-variability evidence for Responsible AI | A cell running the saved model on the held-out windows of all 30 team "styles" from `team_motion.py` | Numbers taken from the cell output | First draft of the write-up said shake was the lowest class for "24" styles and that the worst five styles "all" had low amplitude; the output shows 25 (lowest or tied) and one of the five has amplitude 1.17. Corrected before saving |
| 7 | Write observations, viva notes and a reproducibility note | `docs/gesture_observations.md`, `docs/gesture_viva_notes.md`, `docs/reproducibility.md`; a guard in the gesture save cell so an existing `model_gesture.npz` is never overwritten | Re-ran the notebook after adding the guard: `model_gesture.npz` md5 unchanged (`c44a985c…`), word model unchanged | — |

# LLM Log 02 – Class-Specific Confidence Threshold for Urgent Gesture Detection

### Observation

During Day 2 validation, Candidate C (`word_thr=0.8`, `gest_thr=0.9`, `gest_need=2`) improved gesture precision from 0.75 to 0.86 and maintained gesture recall at 0.96. However, it missed one urgent alert associated with a true shake gesture.

### Investigation

The missed shake occurred at approximately 281.149 seconds.

Inspection of the gesture model's sliding-window predictions revealed:

| Time (s) | Predicted gesture | Confidence |
|---:|---|---:|
| 281.20 | Shake | 0.854 |
| 281.40 | Shake | 0.998 |
| 281.60 | Shake | 0.856 |
| 281.80 | Shake | 1.000 |

The detector requires two consecutive predictions to exceed the configured confidence threshold. At a global threshold of 0.9, neither consecutive pair qualifies because the first prediction in each pair falls below the threshold.

The preceding knock was detected at 279.2 seconds. The 2-second gesture cooldown had elapsed by the time the shake predictions became eligible. Therefore, the missed urgent alert was attributable to the confidence threshold rather than cooldown suppression.

### Proposed Modification

Introduce class-specific gesture confidence thresholds while retaining the existing consecutive-prediction requirement and cooldown:

- Default gesture threshold: 0.9.
- Shake threshold: 0.8.
- Gesture consecutive requirement: 2.
- Gesture cooldown: 2.0 seconds.

This allows moderately confident shake predictions to qualify without lowering the confidence threshold for other gesture classes.

### Evaluation Plan

Test the modification on both Day 1 and Day 2 using the same frozen models and scenes.

Compare:
- Gesture precision and recall.
- Action precision and recall.
- Urgent-alert detection.
- False urgent alerts.
- False wake-ups per streamed hour.

### Status

**Proposed; not yet evaluated.**

The modification is an experimental hypothesis. It must demonstrate improved urgent-alert detection without unacceptable increases in false activations before being recommended for firmware integration.
## Hardware integration and verification assistance

Rhea asked Codex to audit the integrated project and prepare the physical run. The first sandboxed compile failed while launching the Windows compiler. The same build succeeded with direct access to the installed toolchain. The committed model headers were reproduced from both frozen checkpoints after the exporter was made compatible with Python 3.11.

The repository's tuned threshold existed in the Python twin only. Codex added a configurable `shake_thr` to the sketch and exposed it in `GET` and `INFO`. The twin reproduced the existing before-and-after scores on both provided scenes. The shake override was derived after looking at Day 2, so the team treats that run as development evidence and reserves the instructor's day as an untouched evaluation.

The first short serial check passed, but the initial 300-second run stopped after a 30-second interval with no detections. Codex initially proceeded from the short check to measurement and found that the laptop reader treated expected silence as a connection failure. It now waits through quiet periods and still requires the final summary and full frame counts. That first full attempt remains marked invalid and is excluded from scoring.
