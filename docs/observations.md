### Member 1 — Word Model Evaluation (PTQ 8-bit)

**Architecture:** 637 → 64 → 32 → 6  
**Quantisation:** Post-Training Quantisation (8-bit)  
**Training samples:** 720  
**Held-out test samples:** 72  
**Floating-point accuracy:** 86.11%  
**PTQ accuracy:** 86.11%  
**Prediction agreement with FP32:** 100%

**Key observations:**

1. PTQ 8-bit preserved all floating-point model predictions across the 72 held-out samples.
2. `off`, `stop`, and `go` achieved 100%, 100%, and 100% recall respectively.
3. `on` achieved 91.7% recall.
4. The `_unknown` class achieved only 33.3% recall, indicating difficulty distinguishing ordinary speech from command words.
5. `_silence` achieved perfect precision and recall on the held-out samples.

**Limitations:**

- The held-out dataset contains only 12 samples per class.
- Synthetic speech does not establish robustness to real-world voices, accents, background conversations or microphone variation.
- Unknown-speech misclassification could cause false command detections and must be considered during system-level evaluation.

**Decision:** Retain PTQ 8-bit as the selected word-model configuration. Defer further optimisation until full-system evaluation.