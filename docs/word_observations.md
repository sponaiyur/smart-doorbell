# Member 1 — Word Model Evaluation and Member 3 Handoff (PTQ 8-bit)

**Owner:** Member 1, Team 15  
**Model:** Word recognition model (`ptq8`)  
**Architecture:** 637 → 64 → 32 → 6  
**Quantisation:** Post-Training Quantisation (PTQ), 8-bit weights and activations  
**Input:** 49 frames × 13 MFCC coefficients = 637 features  
**Classes:** `on`, `off`, `stop`, `go`, `_unknown`, `_silence`  
**Saved model:** `model_word.npz`  
**Exported firmware header:** `doorbell_system/word_model.h`

This document records the final word-model evaluation, continuous-stream experiments, and handoff requirements for Member 3. The model and evaluation artifacts are frozen; the ESP32 hardware results must be measured separately.

---

## 1. Model architecture and audio preprocessing

### 1.1 Model architecture

| Property | Configuration |
|---|---|
| Input features | 637 |
| Hidden layer 1 | 64 neurons, ReLU |
| Hidden layer 2 | 32 neurons, ReLU |
| Output layer | 6 neurons |
| Total parameters | 43,110 |
| Quantisation | PTQ 8-bit |
| Model type | `ptq8` |
| Input classes | `on`, `off`, `stop`, `go`, `_unknown`, `_silence` |

The model uses the team's custom quantisation implementation from `project_models.ipynb`.

### 1.2 Audio preprocessing

The preprocessing pipeline must remain consistent between the laptop and ESP32 implementations.

| Parameter | Value |
|---|---:|
| Sampling frequency | 16,000 Hz |
| Window length | 480 samples (30 ms) |
| Hop length | 320 samples (20 ms) |
| FFT size | 512 |
| Mel filters | 40 |
| MFCC coefficients | 13 |
| Input frames | 49 |
| Final input size | 637 |

Feature extraction is performed using `features.py` on the laptop and `doorbell_system/features.h` on the board.

**Member 3 must verify that the board's MFCC output matches the laptop pipeline sufficiently closely before interpreting differences in model predictions as model or quantisation errors.**

---

## 2. Dataset and training configuration

| Property | Value |
|---|---:|
| Original training clips | 144 |
| Augmented training samples | 720 |
| Held-out test samples | 72 |
| Number of classes | 6 |
| Training samples per class | 120 |
| Test samples per class | 12 |

Five augmented versions were generated per original training clip.

The held-out test set was kept separate from the augmented training samples.

---

## 3. Model selection and quantisation evaluation

### 3.1 Accuracy comparison

| Model | Accuracy |
|---|---:|
| Floating-point model | 0.861 (62/72) |
| QAT 8-bit | 0.847 (61/72) |
| **PTQ 8-bit** | **0.861 (62/72)** |

PTQ 8-bit was selected because it retained the floating-point model's held-out accuracy.

### 3.2 Quantisation agreement

A direct comparison between the floating-point model and the selected PTQ 8-bit model produced:

- Floating-point accuracy: 0.861
- PTQ 8-bit accuracy: 0.861
- Prediction agreement: **100%**
- Changed predictions: **0**

The quantised model therefore preserved all predictions of the floating-point model on the comparison set.

### 3.3 Model export

The selected model was exported using:

```bash
python export_model.py model_word.npz --as word
```

Export output:

```text
word model 'ptq8'
int8 storage
8-bit weights
layers 637 -> 64 -> 32 -> 6
43,110 parameters
```

The generated `doorbell_system/word_model.h` contains:

| Exported component | Size |
|---|---:|
| `WORD_L0_W` | 40,768 |
| `WORD_L1_W` | 2,048 |
| `WORD_L2_W` | 192 |
| Layer dimensions | 637 → 64 → 32 → 6 |

The header identifies the model as `ptq8` and uses the class order:

```text
on,off,stop,go,_unknown,_silence
```

---

## 4. Held-out evaluation — PTQ 8-bit

### 4.1 Confusion matrix

Rows represent actual classes; columns represent predicted classes.

| Actual / Predicted | on | off | stop | go | _unknown | _silence |
|---|---:|---:|---:|---:|---:|---:|
| **on** | 11 | 0 | 0 | 1 | 0 | 0 |
| **off** | 0 | 11 | 1 | 0 | 0 | 0 |
| **stop** | 0 | 0 | 12 | 0 | 0 | 0 |
| **go** | 0 | 0 | 0 | 12 | 0 | 0 |
| **_unknown** | 3 | 0 | 1 | 4 | 4 | 0 |
| **_silence** | 0 | 0 | 0 | 0 | 0 | 12 |

### 4.2 Class-wise precision and recall

| Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| on | 0.786 | 0.917 | 0.846 |
| off | 1.000 | 0.917 | 0.957 |
| stop | 0.857 | 1.000 | 0.923 |
| go | 0.706 | 1.000 | 0.828 |
| _unknown | 1.000 | 0.333 | 0.500 |
| _silence | 1.000 | 1.000 | 1.000 |

### 4.3 Important observation

The main weakness is `_unknown` recall:

- Only 4 of 12 unknown samples were correctly classified.
- Eight unknown samples were classified as command words.
- Four were classified as `go`, three as `on`, and one as `stop`.

Command-word recall remained at or above 91.7%, with perfect recall for `stop` and `go` on this held-out set.

The perfect silence result is based on only 12 synthetic held-out samples. It should not be interpreted as proof of robustness to real-world background noise.

---

## 5. Continuous-stream evaluation

The laptop twin was used to evaluate the selected word model together with the gesture model and door logic.

The evaluation distinguishes model-level classification accuracy from system-level detection and action performance.

### 5.1 Day 1 — Default baseline versus tuned configuration

| Metric | Default baseline | Tuned configuration |
|---|---:|---:|
| Word recall | 0.81 | 0.81 |
| Word precision | 0.93 | 0.93 |
| Gesture recall | 0.91 | 0.95 |
| Gesture precision | 0.83 | 0.91 |
| Action recall | 0.84 | 0.90 |
| Action precision | 0.89 | 0.94 |
| False wake-ups/hour | 36 | 24 |

Tuned configuration:

- `word_thr = 0.80`
- `gest_thr = 0.90`
- `shake` threshold override = `0.80`
- `gest_need = 2`
- Other settings retained their defaults.

The word-model metrics remained unchanged, while gesture precision and overall action performance improved.

### 5.2 Day 2 — Default baseline versus tuned configuration

| Metric | Default baseline | Tuned configuration |
|---|---:|---:|
| Word recall | 0.85 | 0.85 |
| Word precision | 0.92 | 0.92 |
| Gesture recall | 0.96 | 1.00 |
| Gesture precision | 0.75 | 0.86 |
| Action recall | 0.94 | 0.97 |
| Action precision | 0.86 | 0.92 |
| False wake-ups/hour | 36 | 24 |

The tuned configuration improved action precision and recall while reducing false wake-ups.

### 5.3 Final action-level results

| Action | Day 1 | Day 2 |
|---|---:|---:|
| Cancel | 6/7 | 1/1 |
| DND | 1/1 | 2/2 |
| Message | 3/5 | 4/5 |
| Ring | 4/4 | 5/5 |
| Urgent | 1/1 | 5/5 |
| Visitor | 19/20 | 16/16 |

The final tuned configuration achieved:

- Day 1 action recall: 0.90; precision: 0.94.
- Day 2 action recall: 0.97; precision: 0.92.
- Urgent detection: **6/6 across the two evaluated days**.
- False wake-ups: 24 per streamed hour on both days.

These are laptop-twin results, not ESP32 measurements.

---

## 6. Threshold investigation — urgent gesture recovery

The default configuration missed an urgent event on Day 1.

Investigation showed that a wave prediction could fire immediately before a shake. The shared gesture cooldown then suppressed subsequent shake detections, even when the gesture model confidently recognised the shake.

A later threshold experiment also showed that a uniform gesture threshold of 0.90 missed one urgent event on Day 2.

The final experiment introduced a class-specific threshold:

| Gesture class | Confidence threshold |
|---|---:|
| Default gesture threshold | 0.90 |
| Shake | 0.80 |

With `gest_need = 2`, this recovered the previously missed Day 2 urgent event.

| Metric | Uniform 0.90 threshold | Class-specific threshold |
|---|---:|---:|
| Day 1 urgent | 1/1 | 1/1 |
| Day 2 urgent | 4/5 | 5/5 |
| Day 2 gesture recall | 0.96 | 1.00 |
| Day 2 gesture precision | 0.86 | 0.86 |
| Day 2 action recall | 0.94 | 0.97 |
| Day 2 action precision | 0.91 | 0.92 |
| Day 2 false wake-ups/hour | 24 | 24 |

**Decision:** Retain the class-specific shake threshold in the recommended configuration. Urgent-event misses have a higher consequence than a small increase in ordinary false detections.

**Important implementation limitation:** The experiment was validated in the laptop twin. The current firmware's `Settings` and `Detector.step()` use a single global `gest_thr`. Member 3 must implement the per-class threshold override in `doorbell_system/door_logic.h` and validate it on the board. Do not claim the ESP32 uses this configuration until that implementation is tested.

---

## 7. Residual system error analysis

### 7.1 Day 1

Remaining missed actions:

| Time (s) | Missed action |
|---:|---|
| 150.204 | visitor |
| 153.019 | message |
| 198.236 | message |
| 230.041 | cancel |

False actions:

| Time (s) | False action |
|---:|---|
| 109.0 | visitor |
| 228.6 | visitor |

### 7.2 Day 2 — Message/ring conflict

The remaining message/ring conflict was investigated.

| Time (s) | Ground truth / detection | Result |
|---:|---|---|
| 250.114 | Actual visitor wave | Visitor event |
| 250.600 | Wave detected, confidence 0.999 | Correct visitor action |
| 252.894 | Actual `on` command | Missed |
| 253.190 | `go` detected, confidence 0.963 | False ring |

The word model confidently classified the actual `on` command as `go`. Since the door was awake, the door logic correctly mapped `go` to `ring`.

**Conclusion:** This is a word-model misclassification, not a door-logic error. The high confidence of the incorrect prediction also means that simply increasing the word threshold is unlikely to resolve it.

This residual error was documented rather than pursued through further threshold tuning.

---

## 8. Recommended configuration for Member 3

The following configuration is the recommended starting point for hardware validation.

| Setting | Value |
|---|---:|
| `word_hop` | 10 |
| `word_thr` | 0.80 |
| `word_need` | 2 |
| `word_cool` | 1.0 |
| `gest_hop` | 10 |
| `gest_thr` (default) | 0.90 |
| `gest_thr` for shake | 0.80 |
| `gest_need` | 2 |
| `gest_cool` | 2.0 |
| `awake` | 6.0 |

The global settings can be applied using the existing `SET` command. The shake override requires a firmware implementation change.

### 8.1 Suggested firmware implementation

The current firmware passes one threshold to `Detector.step()`:

```cpp
int step(float t, const float *p, int n, float thr, int need, float cool)
```

To support the validated twin configuration, the gesture detector needs to select a threshold based on the predicted class.

Conceptually:

```cpp
float threshold = (predicted_class == SHAKE)
                    ? shake_threshold
                    : gest_threshold;
```

The selected threshold should then be used in the confidence comparison.

Member 3 should:

1. Implement the class-specific threshold in `door_logic.h`.
2. Preserve the existing global threshold as the default for all other gesture classes.
3. Verify that the board reports the expected settings.
4. Run the same Day 1 and Day 2 scenes on the ESP32.
5. Compare board detections and actions against the twin results.

If the firmware change cannot be completed, retain the existing global-threshold implementation and clearly report that the class-specific improvement was only validated in simulation.

---

## 9. Member 3 handoff checklist

### Model and preprocessing

- [ ] Use the committed `model_word.npz`; do not retrain or regenerate it.
- [ ] Use `doorbell_system/word_model.h` generated from that frozen model.
- [ ] Verify the model is identified as `ptq8`.
- [ ] Verify the input dimensions are 637 → 64 → 32 → 6.
- [ ] Verify audio preprocessing: 16 kHz, 30 ms window, 20 ms hop, 13 MFCC coefficients, 49 frames.
- [ ] Verify board and laptop MFCC implementations are consistent.

### Hardware validation

- [ ] Confirm the word model is loaded correctly using `INFO`.
- [ ] Verify the model's memory placement.
- [ ] Benchmark word-model inference on the ESP32.
- [ ] Record model inference time and memory usage.
- [ ] Run the continuous-stream evaluation.
- [ ] Compare the board's word detections against the laptop twin.
- [ ] Implement and verify the class-specific shake threshold if using the tuned configuration.

### Reporting

- [ ] Record board-side word precision and recall.
- [ ] Record board-side action precision and recall.
- [ ] Record average detection delay.
- [ ] Record false wake-ups per streamed hour.
- [ ] Distinguish laptop-twin results from actual hardware results.
- [ ] Document any differences caused by board execution or kernel selection.

---

## 10. Reproducibility and frozen artifacts

The selected word model must not be regenerated on another machine.

| Artifact | Purpose | Frozen MD5 |
|---|---|---|
| `model_word.npz` | Selected PTQ 8-bit model | `16d71c45460243e1448839adc6fb32b3` |
| `doorbell_system/word_model.h` | Firmware-exported model | Deterministically generated from the NPZ |

Verify the model file using PowerShell:

```powershell
Get-FileHash .\model_word.npz -Algorithm MD5
```

Expected hash:

```text
16d71c45460243e1448839adc6fb32b3
```

The exporter can be safely rerun using the frozen NPZ:

```bash
python export_model.py model_word.npz --as word
```

Avoid running the notebook's word-model save cells or using Run All, as those cells can overwrite the frozen model.

---

## 11. Final decision and limitations

**Selected model:** PTQ 8-bit word model (`ptq8`).

**Selected configuration:** Word threshold 0.80, default gesture threshold 0.90, shake-specific threshold 0.80, and two consecutive detections required.

The selected word model retained 100% prediction agreement with the floating-point model on the comparison set. Continuous-stream testing showed improved system performance after tuning, particularly for urgent-event detection.

Remaining limitations:

1. `_unknown` recall is only 33.3% on the held-out synthetic test set.
2. An `on` command was confidently misclassified as `go` during Day 2 stream evaluation.
3. All audio samples are synthetic; performance on real voices, accents, background chatter and microphone conditions has not been established.
4. The continuous-stream results were obtained using the laptop twin. Actual ESP32 performance and board-side detection quality must be measured independently.
5. The class-specific shake threshold still requires firmware implementation and hardware validation.

**Final handoff:** Member 1's word model, quantisation, export and laptop-side evaluation are complete. Member 3 owns firmware integration, board-side validation, hardware benchmarking and confirmation of the final deployed configuration.