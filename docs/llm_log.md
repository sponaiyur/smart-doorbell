### Debugging Log 01 — Activation Calibration Output Mismatch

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