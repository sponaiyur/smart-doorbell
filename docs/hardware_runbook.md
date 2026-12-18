# Team 15 hardware and demo runbook

Use the ESP32-S3-DevKitC-1 N16R8 and one USB data cable in the board's COM/UART connector. The laptop supplies audio and motion over serial.

## Firmware

Open `doorbell_system/doorbell_system.ino` in Arduino IDE 2.3.10 with Espressif ESP32 core 3.3.12. Select ESP32S3 Dev Module, the current COM port, USB CDC On Boot **Disabled**, CPU Frequency **240 MHz**, Upload Mode **UART0 / Hardware CDC**, Flash Size **16 MB**, Partition Scheme **16M Flash (3MB APP/9.9MB FATFS)** and **OPI PSRAM**. Upload and close Serial Monitor. The two committed model headers have been checked by re-exporting the frozen checkpoints. The notebook training cells can overwrite those checkpoints.

In PowerShell from the `smart-doorbell` directory:

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py board_link.py ports
$port = 'COM3'
& $py board_link.py --port $port info
```

Expect `word_model ptq8`, `gesture_model qat8`, both with 8-bit weights, `espnn yes` and `psram_size 8388608`. Change `$port` if Windows enumerates a different port. If COM3 is busy, close Serial Monitor and other board scripts. If the port is absent, check the cable and use `ports` again.

## Local hub with the real battery checkpoint

Open a second PowerShell window in `smart-doorbell`. The adjacent checkout `assignment1-battery` comes from the Team 15 Assignment 1 repo. The project virtual environment on this laptop has NumPy, pyserial, FastAPI, Uvicorn, Requests and CPU PyTorch installed.

```powershell
$env:A1_DIR = (Resolve-Path '..\assignment1-battery').Path
$env:A1_MOCK = '0'
$env:HUB_LM = 'none'
.\.venv\Scripts\python.exe -m uvicorn hub.app:app --host 127.0.0.1 --port 8000
```

Leave this terminal open. `play_scene.py` prints the battery source at the start. Expect `A1 model (loaded from A1_DIR)` and a numeric estimate. If port 8000 is already serving the verified hub, use that instance.

## Placement, benchmark and controlled comparison

`board_check.py` writes `board_check.json` with both models' warm and cold timings. The initial measurement on this board found SRAM plus SIMD fastest for both. Configure both models after each reboot, then verify placement and kernel with `INFO`.

```powershell
& $py board_check.py --port $port
& $py board_link.py --port $port send 'PLACE word sram'
& $py board_link.py --port $port send 'PLACE gesture sram'
& $py board_link.py --port $port send 'KERNEL word simd'
& $py board_link.py --port $port send 'KERNEL gesture simd'
& $py board_link.py --port $port info
```

Check for `OK` on all four commands and `sram`/`simd` for both models in `INFO`. The flash image survives power loss. `PLACE`, `KERNEL` and `SET` affect the current session in RAM.

Days 1 and 2 already exist in the repo. For the report, keep models, placement, kernel and hub constant. The baseline uses the default 0.80 global gesture threshold. The documented tuned configuration uses 0.90 for gestures other than shake and 0.80 for shake. The shake override was proposed after inspecting Day 2 in the laptop twin, so Day 2 is a development result for this configuration. The instructor's new day is the untouched test.

```powershell
$hub = 'http://127.0.0.1:8000'
foreach ($day in 1,2) {
    & $py play_scene.py --team 15 --port $port --day $day --hub $hub --tag baseline --set word_thr=0.80 gest_thr=0.80 shake_thr=-1 gest_need=2
    if ($LASTEXITCODE -ne 0) { break }
    & $py play_scene.py --team 15 --port $port --day $day --hub $hub --tag final --set word_thr=0.80 gest_thr=0.90 shake_thr=0.80 gest_need=2
    if ($LASTEXITCODE -ne 0) { break }
}
```

Allow five minutes per scene. Check `VALID run`, the saved filename, and that the hub returned a battery estimate and template reply for each decision. Record prediction scores, stage timings, link bytes and decision-to-reply latency from the full runs. The 20-second smoke run is a setup check.

## Live unseen-day demo

Start the hub and confirm the two SRAM/SIMD placements. Set `$day` to the instructor's number when they give it to you. Then run:

```powershell
& $py door_scene.py --team 15 --day $day
& $py play_scene.py --team 15 --port $port --day $day --hub http://127.0.0.1:8000 --tag demo --set word_thr=0.80 gest_thr=0.90 shake_thr=0.80 gest_need=2
```

Show the `INFO` model and placement lines, the live `ACTION` and `hub:` lines, and the final `VALID run` and score. Explain that gesture recognition wakes the door, word recognition can trigger a command during the six-second awake interval, and the local hub asks the Assignment 1 network for battery life. In do-not-disturb mode the hub holds rings and messages while still delivering urgent alerts. If the run is invalid, use the serial error printed at the end to diagnose it and follow the brief's retry procedure.
