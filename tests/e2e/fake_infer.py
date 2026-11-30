"""Stand-in for sd-scripts' anima_minimal_inference.py / moss_image_minimal_inference.py in --from_file mode: reads the
same prompt file, prints the same kind of lines, and saves one image per prompt under the names the real scripts use
(<time to the millisecond>_<seed>.png, in the order of the prompt file). No GPU, no models.

Environment switches for tests:
  FAKE_INFER_DELAY   seconds per image (default 0.02)
  FAKE_INFER_FAIL    exit with code 1, before saving anything, when the LoRA's file name contains this text
  FAKE_INFER_DROP    save one image fewer when the LoRA's file name contains this text
  FAKE_INFER_LOG     file that gets one JSON line per run: the full argument list"""
import datetime
import json
import os
import sys
import time
from pathlib import Path

from PIL import Image

argv = sys.argv[1:]


def value(option):
    return argv[argv.index(option) + 1]


lora = Path(value("--lora_weight"))
save_path = Path(value("--save_path"))
if os.environ.get("FAKE_INFER_LOG"):
    with open(os.environ["FAKE_INFER_LOG"], "a", encoding="utf-8") as f:
        f.write(json.dumps(argv) + "\n")
print(f"INFO Loading LoRA weight from: {lora}", flush=True)
if os.environ.get("FAKE_INFER_FAIL") and os.environ["FAKE_INFER_FAIL"] in lora.name:
    print("torch.OutOfMemoryError: CUDA out of memory. (fake)", flush=True)
    sys.exit(1)

prompts = []
for line in open(value("--from_file"), encoding="utf-8").read().splitlines():
    line = line.strip()
    if not line or line.startswith("#"):
        continue
    parts = line.split(" --")
    options = {p.split(" ", 1)[0]: p.split(" ", 1)[1].strip() for p in parts[1:] if " " in p}
    prompts.append((parts[0].strip(), options))
if os.environ.get("FAKE_INFER_DROP") and os.environ["FAKE_INFER_DROP"] in lora.name:
    prompts = prompts[:-1]

delay = float(os.environ.get("FAKE_INFER_DELAY", "0.02"))
shade = sum(lora.name.encode()) % 200
save_path.mkdir(parents=True, exist_ok=True)
for i, (prompt, options) in enumerate(prompts):
    print(f"INFO Generating {i + 1}/{len(prompts)}: {prompt}", flush=True)
    steps = int(options.get("s", 4))
    for step in range(1, 3):
        sys.stdout.write(f"\rDenoising steps:  {step * 50}%|##  | {step}/{steps} [00:00<00:00]")
        sys.stdout.flush()
        time.sleep(delay / 2)
    print(flush=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f")[:-3]
    w, h = int(options.get("w", 64)), int(options.get("h", 64))
    Image.new("RGB", (max(8, w // 16), max(8, h // 16)), (shade, 60 * i % 255, 120)).save(save_path / f"{stamp}_{options.get('d', 0)}.png")
    print(f"INFO Sample images saved to: {save_path}/{stamp}_{options.get('d', 0)}", flush=True)
    time.sleep(0.003)   # the real scripts take seconds per image; this keeps the millisecond names apart
print("INFO Done!", flush=True)
