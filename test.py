from pathlib import Path

p = Path("doorbell_system/word_model.h")
s = p.read_text()

checks = [
    "WORD_SIZES[4] = {637, 64, 32, 6}",
    "WORD_L0_W[40768]",
    "WORD_L1_W[2048]",
    "WORD_L2_W[192]",
    '"ptq8"',
    '"on,off,stop,go,_unknown,_silence"',
]

for item in checks:
    print(("PASS" if item in s else "FAIL"), item)