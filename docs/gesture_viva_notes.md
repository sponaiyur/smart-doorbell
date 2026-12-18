### Member 2 — Gesture Viva Notes (Anushka Sharan)

Short answers, each backed by a number in `docs/gesture_observations.md` or a notebook output.

**What is the gesture model?**
An MLP, 600 → 64 → 32 → 6. Its input is 2 s of motion: 100 samples at 50 Hz × 6 channels (ax ay az gx gy gz, raw int16), normalised per channel with the training mean and standard deviation. Its output is six classes: idle, wave, circle, shake, knock, tilt. It has 40,742 parameters, stored as 41,048 B of int8 weights and int32 biases.

**Which version did you ship and why?**
QAT 8-bit: 0.958 (115/120) on held-out windows, against float 0.925. The rule:
1. Keep candidates within one window of the best accuracy.
2. Then within one window of the most confident-correct windows (right and ≥ 0.80), and of the fewest confident-wrong windows.
3. Then take the most bits.

qat8, qat4 and qat3 tie on steps 1 and 2, so step 3 picks qat8. I don't pick fewer bits for their own sake: as built, every bit width takes one byte per weight and runs at the same speed (Assignment 4).

**Why is QAT 8-bit better than float here?**
By 4 windows (111 → 115). With 120 windows, I treat that as "at least as good", not as proof that QAT improves the model. The extra 15 epochs of fine-tuning with rounding in the loop may also act as extra training.

**What did 2 bits do?**
PTQ2 fell to 0.558, because the only weights left are -1, 0 and +1 times one scale. QAT2 recovered to 0.842 but is unsure of itself: its median confidence on right windows is 0.736, and only 41 of its 101 right windows reach 0.80. On the stream it would need a lower `gest_thr`.

**Which mistakes does the model make?**
Knock → shake (2 of 20 knock windows, both at confidence 1.00) and shake → wave or circle (2 of 20). These three confident mistakes (windows 35, 44, 96) are the same in float and in every 3 to 8-bit model, so they are not caused by quantisation.

**How does the stream differ from held-out windows?**
On held-out windows the gesture is centred in the window. On the stream, the window slides every 0.2 s, so it sees the start and end of a gesture: the start of a shake looks like a wave, and the start of a tilt looks like a knock. Day 1 on the twin: gesture recall 0.91 and precision 0.83, against 0.958 window accuracy.

**Three errors on day 1, and their causes**
1. **Missed urgent.** The start of the shake read as wave (0.98) and fired. The shared 2 s cool-down then blocked the shake windows, even though they were at 1.00.
2. **Missed knock.** It never had two windows in a row at ≥ 0.80 (0.826, then 0.601), so the whole visit was lost.
3. **False message.** The tail of a wave read as circle (0.831), which became the command; the visitor's real "on" was then ignored.

**False urgent or missed urgent: which is worse, and what did you see?**
We saw missed urgents more often. Day 1 had 0 false urgent alerts and 1 missed. Over 29 other styles, 150 of 580 shake windows were missed against 1 false shake in 3,480 windows. A missed urgent hurts the visitor who needs help, so I would make shake easier to get through. The clearest fix is a cool-down per label in `door_logic.h` (Member 3); I suggested it but did not measure it.

**Who might it fail for?**
- People who move gently: accuracy correlates +0.59 with style amplitude, and the worst style scored 0.850.
- Anyone who cannot wave or knock: a gesture is the only way to wake the door, and words count only after a wake-up.
- All data is synthetic; no real user was tested.

**Board?**
The header compiles for the ESP32-S3 (433,876 B program, 43,712 B globals), but nothing has been run on the board yet. Placement, kernel timing and the board's agreement with the twin are still to be measured with the board.

**Why must `model_gesture.npz` never be regenerated?**
The same recipe gave float 0.933 in my Assignment 4 notebook (another machine) and 0.925 here. A rerun elsewhere would silently change the model. See `docs/reproducibility.md`.
