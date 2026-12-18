### Member 2 — Gesture Model Evaluation (QAT 8-bit)

**Owner:** Anushka Sharan (Member 2), Team 15  
**Architecture:** 600 → 64 → 32 → 6 (100 samples × 6 IMU channels; classes `idle wave circle shake knock tilt`)  
**Quantisation:** Quantisation-Aware Training, 8-bit weights, 8-bit activations  
**Training windows:** 600  
**Held-out test windows:** 120 (20 per class)  
**Floating-point accuracy:** 92.5% (111/120)  
**QAT 8-bit accuracy:** 95.8% (115/120)  
**Saved file:** `model_gesture.npz` (name `qat8`), exported to `doorbell_system/gesture_model.h`

Every number below comes from an output cell of `project_models.ipynb`, section 4a and the cells after it. Run on this laptop: Python 3.13.9, numpy 2.3.5, torch 2.12.1.

---

**1. Held-out accuracy of every candidate (120 windows)**

| Bits | PTQ | QAT |
|---|---|---|
| float (32) | 0.925 (111/120) | — |
| 8 | 0.917 (110/120) | **0.958 (115/120)** |
| 6 | 0.925 (111/120) | 0.958 (115/120) |
| 4 | 0.950 (114/120) | 0.950 (114/120) |
| 3 | 0.917 (110/120) | 0.958 (115/120) |
| 2 | 0.558 (67/120) | 0.842 (101/120) |

- PTQ holds from 8 down to 3 bits and collapses at 2 bits (0.558), as in Assignment 4.
- QAT recovers 2-bit to 0.842 but not to the level of the 3 to 8-bit models.
- The differences between the 3 to 8-bit models are 1 to 5 windows. With 120 windows, one window is 0.8 points.

**2. Choice and rule**

The rule, applied in cell "Choosing the gesture model", counts over all 120 windows and treats one window as noise at every step:

1. Keep the quantised candidates within one window of the best accuracy (115/120): ptq4, qat8, qat6, qat4 and qat3.
2. Among those, keep the ones within one window of the most *confident-correct* windows: right **and** confidence ≥ 0.80, the board's default `gest_thr`.
   - qat3 111, qat4 111 and qat8 110 stay in; qat6 (108) and ptq4 (106) drop out.
   - Then keep the ones within one window of the fewest *confident-wrong* windows: qat8 3, qat3 3 and qat4 4 all stay in.
3. If still tied, take the most bits: **qat8**.

Bits are never reduced for their own sake. Every bit width is stored one weight per byte (41,048 B of weights and biases here), and Assignment 4 measured them at the same speed.

**Correction:** the first version of step 2 used the *share of correct windows* above 0.80. That share is conditioned on being correct, so it rewards a model for getting fewer windows right, and it picked qat4 (97.4%) over qat8 (95.7%). It was replaced by the counts above before the model was saved. The notebook prints both.

**3. Confusion matrix — QAT 8-bit (rows = true, columns = predicted)**

| | idle | wave | circle | shake | knock | tilt |
|---|---|---|---|---|---|---|
| **idle** | 20 | 0 | 0 | 0 | 0 | 0 |
| **wave** | 0 | 20 | 0 | 0 | 0 | 0 |
| **circle** | 0 | 1 | 19 | 0 | 0 | 0 |
| **shake** | 0 | 1 | 1 | 18 | 0 | 0 |
| **knock** | 0 | 0 | 0 | 2 | 18 | 0 |
| **tilt** | 0 | 0 | 0 | 0 | 0 | 20 |

**4. Class-wise precision and recall — QAT 8-bit**

| Class | Precision | Recall |
|---|---|---|
| idle | 1.00 | 1.00 |
| wave | 0.91 | 1.00 |
| circle | 0.95 | 0.95 |
| shake | 0.90 | 0.90 |
| knock | 1.00 | 0.90 |
| tilt | 1.00 | 1.00 |

**5. Confidence behaviour — QAT 8-bit**

Confidence here is the softmax probability of the predicted class, computed the way the board and twin compute it.

- Median confidence: 0.999 on right windows and 1.000 on wrong windows.
- Right windows at ≥ 0.80: 110 of 115. The other 5 right windows would not pass the default threshold.
- Wrong windows at ≥ 0.80: 3 of 5. Lowering or raising `gest_thr` cannot remove these three:

| Window | True → predicted | Confidence |
|---|---|---|
| 35 | knock → shake | 1.00 |
| 96 | knock → shake | 1.00 |
| 44 | shake → circle | 1.00 |
| 65 | shake → wave | 0.77 |
| 106 | circle → wave | 0.78 |

- The same three confident mistakes (35, 44, 96) appear in the float model and in every 3 to 8-bit candidate. They come from the data and the model's capacity, not from quantisation.
- The 2-bit models are much less sure of themselves. The median confidence on right windows is 0.592 for ptq2 and 0.736 for qat2, and only 41 of qat2's 101 right windows reach 0.80. A 2-bit gesture model would need a much lower `gest_thr`.

**6. Continuous stream, day 1 (twin, kit default settings)**

Settings: `gest_thr = 0.80`, `gest_need = 2`, `gest_cool = 2.0`, `gest_hop = 10`. The word model is Member 1's `model_word.npz`. The door logic is the kit's `door_logic.h` defaults, not Member 3's tuned version.

- **Gestures:** recall 0.91 (20/22), precision 0.83 (20/24), missed 2, false 4, average delay 0.60 s.
- **True gestures on day 1:** wave 15, knock 5, shake 1, tilt 1, circle 0.
- **Urgent (shake):** 0 of 1 correct, 0 false. **No false urgent alert, but the only urgent of the day was missed.**
- **Visitor:** 19 of 20 correct, 3 false, so 36.0 false wake-ups per streamed hour.

| # | Error | True event | Detected (window time, label, conf) | Cause |
|---|---|---|---|---|
| 1 | Missed shake → **missed urgent** | shake at 175.48 s | wave 0.98 at 176.0 s (fired); shake 1.00 from 176.4 s to 177.4 s (suppressed) | The start of the shake looked like a wave for two windows (0.858, 0.980). The wave fired, and the shared 2.0 s `gest_cool` then blocked every shake window until 178.0 s, when the stream was already idle. The model saw the shake clearly; the door logic did not let it through. |
| 2 | Missed knock → whole visit lost | knock at 150.20 s | knock 0.826 at 151.2 s, 0.601 at 151.4 s, 0.949 at 152.0 s; idle elsewhere | The knock never reached ≥ 0.80 on two windows in a row, so `gest_need = 2` was never met. Near-miss: one window at 0.826 and a later one at 0.949. The visitor wake-up was lost, so the command after it (message, "on" at 153.0 s) could not count either. |
| 3 | False knock → false visitor | tilt at 108.91 s | knock 0.999 at 108.8 s, 0.995 at 109.0 s | The first windows of the tilt read as knock. The tilt itself was detected at 111.0 s, at the end of the cool-down, so `dnd` was still correct but 2.1 s late. |
| 4 | False circle → false message | wave at 137.50 s, then "on" at 141.04 s | circle 0.809 at 139.6 s, 0.831 at 139.8 s | The tail of a correctly detected wave read as circle. The door was awake, so the circle became the command, `message`, 1.2 s too early to match. The door then slept, and the visitor's real "on" (detected at 141.59 s) was ignored. Near-miss: 0.831 only just passed 0.80. |
| 5 | Duplicate wave → false visitor | wave at 226.63 s | wave 1.00 at 226.6 s, again 0.998 at 228.6 s | One long wave stays in the 2 s window for longer than `gest_cool = 2.0` s, so it was counted twice. |

**7. Gesture variability (other gesture styles)**

`team_motion.py` gives each team number its own style: amplitude, speed, tremor and sensor noise. The saved model was run on the 120 held-out windows of all 30 styles (cell "Gesture variability"). This is synthetic: other styles stand in for other people, not real users.

- **Accuracy on the 29 styles it never saw:** median 0.942, worst 0.850 (style 13), best 0.967. Our own style: 0.958.
- **Shake is the weakest class:** median recall 0.80. It is the lowest (or tied-lowest) class for 25 of the 30 styles; knock is lowest for the other 5. Over 29 × 20 shake windows, **150 of 580 were not read as shake at ≥ 0.80**.
- **Correlation of accuracy with style amplitude:** +0.59. Smaller, gentler movements are recognised worse: four of the worst five styles have amplitude 0.82 to 0.88 (the fifth, style 5, has 1.17). Tremor showed no clear correlation (+0.04).
- **False shake at ≥ 0.80** (a possible false urgent) happened once in 3,480 windows of the other 29 styles, and twice in our own 120 (windows 35 and 96).

---

**Responsible AI notes (gesture side, from the measurements above)**

1. **Missed urgent is the more likely failure, not a false urgent.**
   - Held-out: 2 of 120 windows are confident knock → shake, so a forceful knock *can* look like urgent.
   - Stream: day 1 had 0 false urgent alerts, but the only real shake was missed (error 1).
   - Other styles: 150 of 580 shake windows were missed against 1 false shake in 3,480 windows.
   - For a doorbell, a missed urgent hurts the visitor who needs help. A false urgent costs the owner a disturbance that do-not-disturb cannot hold back.
   - The measured trade-off points towards making shake easier to get through, not harder. The clearest fix is in the door logic: a cool-down per label would have let the 1.00-confidence shake windows through in error 1. This is a suggestion for Member 3's `door_logic.h`; it was not implemented or measured here.
2. **Missed gestures lose the whole visit.** A wave or knock is the only way to wake the doorbell, and a command word while it is asleep does nothing. A missed wake-up (error 2) therefore loses the command after it too. A false command (error 4) puts the door back to sleep and loses the visitor's real command.
3. **Accessibility.**
   - The door can only be woken by a hand gesture. A visitor who cannot wave or knock, for example with limited arm movement or carrying something, cannot use the voice commands at all, because words count only after a wake-up. This comes from the rules of the door, not from a measurement.
   - The variability test shows smaller-amplitude styles are recognised worse (worst style 0.850). People who move gently or weakly may need to repeat gestures.
   - We have no real users' motion data. All of these numbers come from synthetic styles.
4. **Gesture variability.**
   - The model was trained on one synthetic style.
   - On other synthetic styles, accuracy dropped by up to 10.8 points (0.958 to 0.850), mostly through shake and knock.
   - Real people differ in more ways than four style numbers: hand dominance, mounting height, glove or no glove, age. None of these was tested.
5. **Confidence is not a safety margin.** Three of the five held-out mistakes have confidence 1.00. A higher `gest_thr` would mainly remove correct but unsure detections (5 right windows are already below 0.80), not these confident mistakes.

**Limitations**

- 120 held-out windows (20 per class): one window is 0.8 points, and the 3 to 8-bit candidates differ by at most 5 windows.
- Day 1 has only one shake and no circle as true gestures, so its urgent and circle numbers are anecdotes, not rates.
- Day 2 was not run: day 2 is for after Member 3 freezes the settings.
- The stream numbers come from the twin with kernel `c` defaults. Nothing here was run on the board. ESP-NN (`ansi`, `simd`) may change a few detections; in Assignment 4, qat2 differed from `c` on 6 of 120 windows.
- The model was selected on the held-out windows, so its held-out accuracy is slightly optimistic as an estimate of unseen data.

**Decision:** QAT 8-bit (`qat8`) is the gesture model. It is frozen in `model_gesture.npz` and must not be regenerated; see `docs/reproducibility.md`.
