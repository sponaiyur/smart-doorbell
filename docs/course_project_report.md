# The Complete Smart Doorbell

AI255TBD Edge AI · Course project · Team 15 Perceptron

## System and operating rules

The laptop streams 16 kHz int16 mono audio and six int16 motion channels at 50 Hz through the ESP32-S3's COM/UART bridge. On the ESP32, a 480-sample Hann window and 320-sample hop feed a 512-point FFT, a 40-band mel filterbank and a DCT that retains 13 MFCCs. The word model reads 49 feature frames and the gesture model reads 100 motion samples. Each model runs approximately five times per second. Consecutive confident outputs trigger detections, with a cooldown to prevent repeated triggers.

A wave or knock wakes the door for six seconds. During that interval, go rings, on or a circle requests a message, stop or off cancels, and a shake raises an urgent alert. A tilt toggles do-not-disturb in the local hub. A recognised word can be logged without triggering an action if the door is asleep. Ring and message decisions during do-not-disturb are held and urgent alerts still reach the owner.

The board sends compact detections and actions to the laptop. The player logs detections and forwards decisions to the hub. Each action gets a template reply and a battery estimate from our actual Team 15 Assignment 1 checkpoint loaded through A1_DIR. The battery model sees voltage, temperature, visitor count so far as rings_per_day, Wi-Fi RSSI as a model input, and battery age. Neither the board nor the hub needs a network service beyond localhost during the demo.

## Models and deployment

The word model is PTQ8 (637 → 64 → 32 → 6), with 86.1% held-out accuracy and 72/72 class agreement with float. The gesture model is QAT8 (600 → 64 → 32 → 6), with 115/120 held-out windows correct (95.8%). These closed-window accuracies measure classification with aligned inputs. Stream scores also depend on sliding window alignment, confidence thresholds, consecutive agreement, cooldown and whether the door is awake.

We used Arduino IDE 2.3.10, Espressif core 3.3.12 and an ESP32-S3-DevKitC-1 N16R8 at 240 MHz. Flash is 16 MB and PSRAM is configured in OPI mode. USB CDC On Boot is disabled for the COM/UART connection. The firmware uses a built-in 16 MB partition scheme. Windows used Python 3.11.6, pyserial 3.5, NumPy 2.4.6, CPU PyTorch 2.16.0, FastAPI 0.168.3 and Uvicorn 0.58.0. We kept the frozen checkpoints from the team repo and verified both firmware headers by re-exporting.

## Placement and kernel measurements

Both models are stored in flash and copied into SRAM for inference after startup. Together, their weights and biases occupy 84,464 bytes. With both copies active, INFO reported 250,892 free internal SRAM bytes and a largest free block of 192,500 bytes. The compiler reported 410,567 bytes of program storage and 42,988 bytes of static dynamic-memory allocation. Runtime heap allocations are additional.

| Model | Placement | C warm / cold (µs) | ANSI warm / cold (µs) | SIMD warm / cold (µs) |
| --- | --- | ---: | ---: | ---: |
| word | flash | 4,313.8 / 4,317.3 | 3,040.4 / 3,043.6 | 2,235.3 / 2,239.3 |
| word | sram | 3,641.0 / 3,649.4 | 2,375.7 / 2,383.6 | 683.8 / 691.6 |
| word | psram | 4,120.2 / 4,126.6 | 2,849.3 / 2,852.4 | 1,357.5 / 1,361.9 |
| gesture | flash | 4,074.1 / 4,080.6 | 2,876.4 / 2,882.7 | 2,094.4 / 2,113.7 |
| gesture | sram | 3,443.9 / 3,451.4 | 2,249.1 / 2,256.0 | 642.8 / 649.7 |
| gesture | psram | 3,895.1 / 3,902.6 | 2,695.2 / 2,698.6 | 1,276.9 / 1,286.5 |

The warm SRAM SIMD speed-ups over warm SRAM C are approximately 5.32× for words and 5.36× for gestures. ESP-NN vectorises int8 operations in the hidden layers. Its fixed-point requantisation can round differently from the plain loop, so the physical stream scores are evaluated independently. QAT8 and PTQ8 both use one byte per weight, plus int32 biases. A lower bit-width would only save weight storage here with explicit packing and a suitable decoding strategy. Cold timings use a 256 KiB PSRAM cache-eviction buffer. The benchmark measures invocation latency after cache eviction and does not include the cost of running that prelude.

## Evaluation on the two provided scenes

We use one placement and kernel for all physical comparisons. Baseline uses a gesture confidence threshold of 0.80 for every class. The tuned configuration uses 0.90 for the other gestures and 0.80 for shake, retaining the two-consecutive-prediction rule. The word threshold stays at 0.80. The shake exception was selected after a Day 2 miss surfaced in the twin. Day 2 therefore supplies development evidence for the final configuration, and the instructor's unseen day is the independent test.

All scored hardware runs lasted 300 streamed seconds at real-time speed and passed the frame and sample checks. In the table, R is recall and P is precision. A false wake in five streamed minutes contributes 12 per streamed hour.

| Day | Run | Word R / P | Gesture R / P | Action R / P | False wakes/h | Action delay (s) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | baseline | 0.812 / 0.929 | 0.909 / 0.833 | 0.842 / 0.889 | 36.0 | 0.545 |
| 1 | final | 0.812 / 0.929 | 0.955 / 0.913 | 0.895 / 0.944 | 24.0 | 0.579 |
| 2 | baseline | 0.846 / 0.917 | 0.960 / 0.750 | 0.941 / 0.865 | 36.0 | 0.628 |
| 2 | final | 0.846 / 0.917 | 1.000 / 0.862 | 0.971 / 0.917 | 24.0 | 0.66 |

The twin reproduced the original development results. Day 1 action matches rose from 32/38 to 34/38 and Day 2 from 32/34 to 33/34. It recorded 36 false wakes per streamed hour at baseline and 24 after tuning on both days. The hardware table above is independently scored. A single action changes recall by roughly three percentage points, so the size of these scenes limits the strength of general conclusions.

### Action outcomes on the physical board

| Day | Variant | Correct actions | Wrong or extra | Urgent correct | Hub replies |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | baseline | 32/38 | 4 | 0/1 | 36 |
| 1 | final | 34/38 | 2 | 1/1 | 36 |
| 2 | baseline | 32/34 | 5 | 5/5 | 37 |
| 2 | final | 33/34 | 3 | 5/5 | 36 |

## Cost breakdown

The following rows use the tuned Day 1 physical run. The four comparison runs used the same hub process. The demo source uses a neutral held-request message so it applies to rings and messages alike. Model parameters and model input-window sizes are shown separately. The int8 scratch buffers are shared across the two sequential model calls. The memory entries count the named data structures and omit allocator overhead, task stacks and framework allocations. MFCC work arrays are allocated on the heap and their placement was not instrumented. The 256 KiB cache-eviction buffer is in PSRAM. Battery model size is the float32 parameter payload.

| Stage | Where | Memory | Mean per operation | Rate/s | Share of stream |
| --- | --- | --- | ---: | ---: | ---: |
| MFCC | Board | 52,452 B heap + 1,920 B input buffer | 1,777.95 µs | 50.00 | 8.889% |
| Word inference | Board | 43,416 B SRAM copy + 2,548 B input | 700.94 µs | 4.99 | 0.350% |
| Gesture inference | Board | 41,048 B SRAM copy + 2,400 B input | 646.57 µs | 4.97 | 0.321% |
| Detection and rules | Board | 44 B detector and door state + shared settings | 1.41 µs | 9.96 | 0.001% |
| Send events | Board | 21 B application output payload scratch | 42.63 µs | 0.24 | 0.001% |
| Framing, CRC, buffers | Board | 2,061 B RX buffer + 1,024 B CRC table | 321.66 µs | 100.00 | 3.217% |
| Total busy | Board | 2,048 B int8 activation scratch shared | 38.337 s per day | — | 12.779% |
| Battery model | Laptop | 11,396 B float32 parameters | 0.55 ms | 0.120 | — |
| Template reply | Laptop | Template strings and per-event output | 0.00 ms | 0.120 | — |

Day 1 transferred **10,170,013 bytes in** and **1,719 bytes out** in the board's stream counters. The output counter covers detections and actions and precedes the final summary frame. Raw mono audio alone would use 16,000 × 2 × 300 = 9,600,000 bytes. From board decision to completed hub reply, the Day 1 mean was 11.5 ms and the maximum was 33.8 ms. The estimated action latency in the score table starts at the ground-truth event and uses stream time.

### Energy estimate

We use 3.3 V and the 240 MHz modem-sleep table with RF inactive as a datasheet proxy. The typical peripheral-clock-enabled estimates are 47.6 mA for WAITI and 65.9 mA for one active core doing 32-bit memory access while the other is idle. These imply 0.1571 W idle and 0.2175 W active. Per-stage incremental energy is its busy time multiplied by the power difference of 0.06039 W. This is a chip-level estimate. USB bridge, regulator and PSRAM overhead are not measured, and the active test pattern only approximates the mixed workload.

The idle term over 300 s is 47.12 J. Day 1's measured 38.337 s busy time adds 2.32 J, for an estimated **49.44 J**. We did not put the board into light or deep sleep while streaming. The Assignment 1 battery model incorporates number of visitors but has no processor-occupancy input. Extra MFCC and inference time could reduce real battery life even when the model inputs stay the same.

[Source: Espressif ESP32-S3 datasheet, Table 5-9](https://documentation.espressif.com/esp32-s3_datasheet_en.pdf#page=67)

## Errors and responsible use

Day 1 missed actions: visitor at 150.204 s, message at 153.019 s, message at 198.236 s, cancel at 230.041 s.

Day 1 false actions: visitor at 109.000 s, visitor at 228.600 s.

Day 2 missed actions: message at 252.894 s.

Day 2 false actions: visitor at 43.400 s, visitor at 104.000 s, ring at 253.190 s.

Three examples from the tuned Day 1 physical run show different failure modes.

1. **False wake near a tilt.** The reference at 108.905 s was a tilt. At 109.0 s the board instead emitted knock at high confidence and woke the door. It detected the tilt correctly at 111.0 s. The extra wake shows that an overlapping window can trigger a wrong class before the intended gesture is detected.
2. **Missed wake and command.** The board emitted no nearby knock for the 150.204 s visitor and no nearby on for the 153.019 s message. A failed wake can prevent a later command from acting. Here the word was also missed, so the traces support both failures and cannot attribute the lost message solely to the wake gate.
3. **Missed word while awake.** The 195.4 s wave opened the six-second command window. The expected on at 198.236 s had no matching word detection, so the missed message came from the word detection path despite a successful wake.

- **Missed visitor versus false urgent.** Missed alerts hurt visitors and can be especially serious when the situation is urgent. False urgent alerts interrupt the owner and repeated alarms can reduce trust. The separate shake threshold preserves sensitivity after a wake, while two consecutive confident outputs and the awake rule limit false alerts.
- **Privacy.** The serial return stream contains labels and actions, and the hub receives the decisions. A deployed device can keep raw conversation and motion local. When an error occurs, labels and timings alone make it harder to reconstruct the original cause.
- **Replies.** This run uses fixed templates. They report the action and approximate estimated battery days and avoid inventing a visitor's identity or message content. Do-not-disturb messages and urgent delivery follow explicit hub rules.
- **Applicability.** Synthetic data cannot establish robustness for different languages, accents, users with limited mobility, different gesture amplitudes, outdoor noise or unusual device mounting.

## Reproducibility and contributions

The exact run files are `run_15_baseline.json`, `run_15_final.json`, `run_15_day2_baseline.json`, `run_15_day2_final.json`. The board benchmark is in `board_check.json`. The board's instructor-provided live run will be recorded separately. The Assignment 1 checkpoint is from Team 15 revision `21c4700`.

- Shraddha PS implemented and evaluated the PTQ8 word model and documented the twin tuning and urgent-event trade-off.
- Anushka Sharan trained, selected and exported the QAT8 gesture model, checked its held-out predictions and wrote the reproducibility notes.
- Rhea Parthiban integrated and flashed the two-model firmware, ran the physical benchmarks and stream evaluation, and verified the hub against the real battery checkpoint.
- Varsha VS contributed to Assignment 3, the team's earlier quantised-model deployment work that informed the course project.

See [the LLM log](llm_log.md) for assistance on model development and integration. The initial board stream timeout incorrectly treated a quiet period as a communication failure. The invalid attempt was saved and excluded from scoring. The corrected player waits for the complete summary.
