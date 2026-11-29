"""The "Generate new grid" button: the page's prompts rendered with every LoRA a run has saved, as LoRAs × prompts.

The real app code runs here; only the generation script is replaced, by tests/e2e/fake_infer.py, which reads the same
prompt file and saves images under the names sd-scripts' scripts use. What the app passes to the real scripts is
checked against their real argument parsers in test_trainer_preview.py."""
import json
import os
import sys
import time
from pathlib import Path

import toml
from PIL import Image

from _harness import check, finish, load_app

g = load_app()
ANIMA, MOSS = g["MODEL_ANIMA"], g["MODEL_MOSS"]
OUT = g["OUTPUT_BASE"]
FAKE = Path(__file__).resolve().parent / "e2e" / "fake_infer.py"
work = g["_work"]
models = work / "models"
models.mkdir()
for name in ("dit", "qwen", "vae", "moss_dit", "moss_te", "moss_vae"):
    (models / f"{name}.safetensors").write_bytes(b"x")
infer_log = work / "infer_args.jsonl"
os.environ["FAKE_INFER_LOG"] = str(infer_log)


def make_run(keyword, steps=(100, 200, 300), total=300, final=True, family=ANIMA, run="20260101_000000", extra=None):
    run_dir = OUT / keyword / run
    (run_dir / "configs").mkdir(parents=True)
    cfg = {"output_name": keyword, "max_train_steps": total, "vae": str(models / "vae.safetensors"),
           "pretrained_model_name_or_path": str(models / "dit.safetensors"), "qwen3": str(models / "qwen.safetensors"),
           "vae_chunk_size": 32, "vae_disable_cache": True}
    if family == MOSS:
        del cfg["qwen3"], cfg["vae_chunk_size"], cfg["vae_disable_cache"]
        cfg.update({"pretrained_model_name_or_path": str(models / "moss_dit.safetensors"), "text_encoder": str(models / "moss_te.safetensors"),
                    "vae": str(models / "moss_vae.safetensors"), "network_module": "networks.lora_generic"})
    cfg.update(extra or {})
    (run_dir / "configs" / f"{keyword}_training.toml").write_text(toml.dumps(cfg), encoding="utf-8")
    (run_dir / "run.json").write_text(json.dumps({"keyword": keyword, "model_family": family}), encoding="utf-8")
    for step in steps:
        (run_dir / f"{keyword}-step{step:08d}.safetensors").write_bytes(b"lora")
    if final:
        (run_dir / f"{keyword}.safetensors").write_bytes(b"final")
    return run_dir, cfg


def last_lines(n=12):
    return g["console"].text().splitlines()[-n:]


def start(keyword, prompts="one girl\nsecond prompt", neg="bad", w=1024, h=1024, steps=30, cfg=4.0, seed=42, moss=("", 50, 3.0), clear=True):
    if clear:
        g["console"].clear()
    return g["start_preview_grid"](keyword, prompts, neg, w, h, steps, cfg, seed, *moss)


def wait_done(timeout=60):
    end = time.time() + timeout
    while time.time() < end:
        if g["tool_runner"].busy() is None:
            return True
        time.sleep(0.05)
    return False


def grids(run_dir):
    d = run_dir / "preview_grids"
    return sorted(p for p in d.iterdir() if p.is_dir()) if d.is_dir() else []


def use_fake():
    def fake_command(model_family, cfg, lora, prompts_file, save_dir):
        return [sys.executable, str(FAKE), "--family", model_family, "--lora_weight", str(lora), "--from_file", str(prompts_file),
                "--save_path", str(save_dir)]
    g["build_preview_command"] = fake_command


real_command = g["build_preview_command"]

# --- which LoRAs a run has, and in which order -----------------------------------------------------------------------
run_a, cfg_a = make_run("kw", steps=(300, 100, 200), total=300)
(run_a / "kw-step00000100-state").mkdir()                              # a resume point is a folder, not a LoRA
(run_a / "other-step00000100.safetensors").write_bytes(b"x")           # another name's file in the same folder
(run_a / "kw-step100.safetensors").write_bytes(b"x")                   # not the trainer's eight-digit name
loras = g["run_loras"](run_a, cfg_a)
check("a run's LoRAs come in training order, the final one last", [(f, l) for f, l, _ in loras] ==
      [("step00000100", "step 100"), ("step00000200", "step 200"), ("final", "step 300 (final)")], [(f, l) for f, l, _ in loras])
check("a checkpoint saved on the last step isn't rendered twice: the final LoRA stands for it",
      [p.name for _, _, p in loras] == ["kw-step00000100.safetensors", "kw-step00000200.safetensors", "kw.safetensors"])
run_b, cfg_b = make_run("halted", steps=(100, 137), total=300, final=False)
check("a run that hasn't finished: its step checkpoints, including a Halt & Save one",
      [l for _, l, _ in g["run_loras"](run_b, cfg_b)] == ["step 100", "step 137"])
run_c, cfg_c = make_run("ext", steps=(300, 600), total=900)
(run_c / "ext-step00000600-final.safetensors").write_bytes(b"x")       # Train More keeps the earlier final LoRA under this name
(run_c / "ext-step00000450-final.safetensors").write_bytes(b"x")       # …also when no checkpoint was saved on that step
got = [(l, p.name) for _, l, p in g["run_loras"](run_c, cfg_c)]
check("after Train More, an earlier final LoRA is one of the steps, once",
      got == [("step 300", "ext-step00000300.safetensors"), ("step 450", "ext-step00000450-final.safetensors"),
              ("step 600", "ext-step00000600.safetensors"), ("step 900 (final)", "ext.safetensors")], got)
run_d, cfg_d = make_run("a[1]", steps=(100,), total=200)
check("a keyword with characters that mean something in a file pattern", [l for _, l, _ in g["run_loras"](run_d, cfg_d)] == ["step 100", "step 200 (final)"])
check("no output name, no LoRAs", g["run_loras"](run_a, {}) == [])

# --- the command for sd-scripts' generation scripts ------------------------------------------------------------------
cmd = real_command(ANIMA, cfg_a, run_a / "kw.safetensors", work / "p.txt", work / "out")
opt = lambda c, o: c[c.index(o) + 1]
check("Anima: the run's own model files, the LoRA, the prompt file and the output folder",
      cmd[0] == str(g["PORTABLE_PYTHON"].resolve()) and cmd[1].endswith("sd-scripts/anima_minimal_inference.py")
      and (opt(cmd, "--dit"), opt(cmd, "--text_encoder"), opt(cmd, "--vae")) == (cfg_a["pretrained_model_name_or_path"], cfg_a["qwen3"], cfg_a["vae"])
      and opt(cmd, "--lora_weight").endswith("/kw.safetensors") and opt(cmd, "--from_file").endswith("/p.txt")
      and opt(cmd, "--save_path").endswith("/out"), cmd)
check("Anima: the flow shift of the previews made during training, and the run's low-memory VAE settings",
      opt(cmd, "--flow_shift") == "3.0" and opt(cmd, "--vae_chunk_size") == "32" and "--vae_disable_cache" in cmd, cmd)
run_m, cfg_m = make_run("mossy", family=MOSS, extra={"convrot_int8": True, "convrot_int8_text_encoder": True, "blocks_to_swap": 36,
                                                     "text_encoder_blocks_to_swap": 28, "tokenizer_cache_dir": str(work / "tok")})
cmd = real_command(MOSS, cfg_m, run_m / "mossy.safetensors", work / "p.txt", work / "out")
check("MOSS-Image: its own script and text encoder, and the memory options the run trained with",
      cmd[1].endswith("sd-scripts/moss_image_minimal_inference.py") and opt(cmd, "--text_encoder") == cfg_m["text_encoder"]
      and "--convrot_int8" in cmd and "--convrot_int8_text_encoder" in cmd and opt(cmd, "--blocks_to_swap") == "36"
      and "--text_encoder_cpu" in cmd and opt(cmd, "--tokenizer_cache_dir") == str(work / "tok") and "--flow_shift" not in cmd, cmd)
run_m2, cfg_m2 = make_run("mossy2", family=MOSS)
cmd = real_command(MOSS, cfg_m2, run_m2 / "mossy2.safetensors", work / "p.txt", work / "out")
check("MOSS-Image without those options: none are passed (pre-quantized files are recognised by sd-scripts itself)",
      not any(o in cmd for o in ("--convrot_int8", "--convrot_int8_text_encoder", "--blocks_to_swap", "--text_encoder_cpu", "--tokenizer_cache_dir")), cmd)

# --- when it won't start ---------------------------------------------------------------------------------------------
out = start("nobody")
check("no run for the keyword", "No runs for 'nobody'" in last_lines(1)[0], last_lines(1))
check("the generation script missing from the install is reported, not launched", "generation script is missing" in start("kw"), last_lines(1))
(g["TRAIN_DIR"]).mkdir(parents=True, exist_ok=True)
for script in ("anima_minimal_inference.py", "moss_image_minimal_inference.py"):
    (g["TRAIN_DIR"] / script).write_text("# stand-in\n", encoding="utf-8")
use_fake()
run_e, _ = make_run("empty", steps=(), final=False)
check("a run without a saved LoRA", "hasn't saved a LoRA yet" in start("empty"), last_lines(1))
run_g, _ = make_run("gone", extra={"qwen3": str(models / "moved_away.safetensors")})
check("the run's model files no longer there: named", "moved_away.safetensors" in start("gone") and not grids(run_g), last_lines(1))
g["training_manager"].is_running = lambda: True
check("training is running: refused, the GPU is in use", "Training is using the GPU" in start("kw") and not grids(run_a), last_lines(1))
g["training_manager"].is_running = lambda: False
(OUT / "kw" / "20260101_000000" / "configs" / "kw_training.toml").rename(work / "kw_training.toml")
check("a run without a training config", "no training config" in start("kw"), last_lines(1))
(work / "kw_training.toml").rename(OUT / "kw" / "20260101_000000" / "configs" / "kw_training.toml")

# --- a grid, start to finish -----------------------------------------------------------------------------------------
os.environ["FAKE_INFER_DELAY"] = "0.4"
infer_log.unlink(missing_ok=True)
text = start("kw", prompts="one girl\nkw, second prompt\n\n", w=1000, h=1210)
check("the job is announced with what it will make", "3 LoRA(s) × 2 prompt(s)" in text and "Anima · 992×1184 · 30 steps · CFG 4 · seed 42" in text, text)
check("a size the generation script wouldn't accept is fitted, and said", "1000×1210 isn't a multiple of 32" in text and "using 992×1184" in text, text)
check("it runs as a background job, shown in the status line", g["tool_runner"].busy() == "Preview grid"
      and "Preview grid running" in g["status_line"](g["training_manager"].snapshot()))
blocked, _ = g["tool_blocks_training"](str(work))
check("training can't start while a grid is being generated", blocked is not None and "preview grid is being generated" in blocked, blocked)
check("a second grid can't start meanwhile", "Preview grid is still running" in start("kw", clear=False), last_lines(2))
check("another dataset tool can't start meanwhile", "Preview grid is still running" in g["start_rename"](str(work)), last_lines(1))
seen_partial = None
end = time.time() + 30
while time.time() < end and g["tool_runner"].busy():
    version, path = g["preview_grid_state"].snapshot()
    if path and Path(path).name.startswith("grid_0") and Path(path).exists() and seen_partial is None:
        with Image.open(path) as im:
            seen_partial = (Path(path).name, im.size)
    time.sleep(0.02)
check("finished", wait_done())
os.environ["FAKE_INFER_DELAY"] = "0.02"
check("the grid appears while it is being made, a row at a time", seen_partial is not None and seen_partial[0] in ("grid_01.png", "grid_02.png"), seen_partial)
gdir = grids(run_a)[-1]
check("one folder per grid in the run, holding the prompt file, the log, a folder of images per LoRA and the grid",
      sorted(p.name for p in gdir.iterdir()) == ["final", "generate.log", "grid.png", "kw_prompts.txt", "step00000100", "step00000200"],
      sorted(p.name for p in gdir.iterdir()))
lines = (gdir / "kw_prompts.txt").read_text(encoding="utf-8").splitlines()
check("the prompt file: the trigger word added where it's missing, the page's negative prompt, size, CFG, steps and seed",
      lines == ["kw, one girl --n bad --w 992 --h 1184 --l 4.0 --s 30 --d 42", "kw, second prompt --n bad --w 992 --h 1184 --l 4.0 --s 30 --d 42"], lines)
runs = [json.loads(l) for l in infer_log.read_text(encoding="utf-8").splitlines()]
check("one generation run per LoRA, in training order, each into its own folder",
      [(Path(opt(r, "--lora_weight")).name, Path(opt(r, "--save_path")).name) for r in runs] ==
      [("kw-step00000100.safetensors", "step00000100"), ("kw-step00000200.safetensors", "step00000200"), ("kw.safetensors", "final")], runs)
with Image.open(gdir / "grid.png") as im:
    size = im.size
cell_h = int(384 * (1184 // 16) / (992 // 16))     # the fake images keep the requested proportions
check("the grid: 3 rows × 2 columns of 384-wide cells, with a line per prompt and the settings underneath",
      size == (150 + 2 * 390 + 6, 32 + 3 * (cell_h + 6) + 6 + 3 * 20 + 6), (size, cell_h))
version, path = g["preview_grid_state"].snapshot()
check("the finished grid is what the page is given; the partial ones are gone", path == str(gdir / "grid.png") and not list(gdir.glob("grid_*.png")), path)
text = "\n".join(last_lines(6))
check("the log says what was made and where the full-size images are",
      "Preview grid 3 LoRA(s) × 2 prompt(s)" in text and str(gdir / "grid.png") in text and f"Full-size images: {gdir}" in text, text)
check("the generation script's own output reaches the log, each image's progress bar as one line however often it was redrawn",
      g["console"].text().count("Denoising steps:") == 6 and (gdir / "generate.log").read_text(encoding="utf-8").count("Denoising steps:") == 12
      and "Loading LoRA weight" in g["console"].text(), g["console"].text().count("Denoising steps:"))
check("…and is kept in generate.log", (gdir / "generate.log").read_text(encoding="utf-8").count("INFO Done!") == 3)

# --- the page picks the grid up through its regular polling -----------------------------------------------------------
out = g["poll_ui"](None)
check("a freshly opened page is given the newest grid", out[5] == str(gdir / "grid.png") and out[6]["grid"] == version, out[5])
again = g["poll_ui"](out[6])
check("…and not again until there is a newer one", again[5] is not out[5] and not isinstance(again[5], str), type(again[5]))
(gdir / "grid.png").rename(gdir / "grid_moved.png")
check("a grid whose file has since been deleted isn't sent", not isinstance(g["poll_ui"](None)[5], str))
(gdir / "grid_moved.png").rename(gdir / "grid.png")
check("the grid built from training previews still has its own size and file",
      g["build_checkpoint_grid"](run_a)[0] is None)   # this run has no training previews
(run_a / "sample").mkdir()
for step in (100, 200):
    for i in range(2):
        Image.new("RGB", (64, 96), (step, 10, 10)).save(run_a / "sample" / f"kw_{step:06d}_{i:02d}_20260101000000_42.png")
path, msg = g["build_checkpoint_grid"](run_a)
with Image.open(path) as im:
    check("…steps × prompts at 256 wide, as before", im.size == (150 + 2 * 262 + 6, 32 + 2 * (384 + 6) + 6) and "2 step(s) × 2 prompt(s)" in msg, im.size)

# --- MOSS-Image: its own preview settings and size rule -----------------------------------------------------------------
start("mossy", prompts="a portrait of mossy", w=1000, h=1016, steps=30, cfg=4.0, moss=("", 20, 2.5))
check("MOSS-Image run finished", wait_done())
gdir_m = grids(run_m)[-1]
lines = (gdir_m / "mossy_prompts.txt").read_text(encoding="utf-8").splitlines()
check("a MOSS-Image run uses that model's steps, CFG and (empty) negative prompt, and multiples of 16",
      lines == ["a portrait of mossy --w 992 --h 1008 --l 2.5 --s 20 --d 42"], lines)
check("…and the script is told which model", "MOSS-Image · 992×1008 · 20 steps · CFG 2.5" in g["console"].text())

# --- failures --------------------------------------------------------------------------------------------------------
os.environ["FAKE_INFER_FAIL"] = "step00000100"
start("kw")
wait_done()
gdir = grids(run_a)[-1]
text = g["console"].text()
check("the first LoRA failing stops the job: the others would fail the same way",
      "step 100: no row in the grid, the generation script ended with exit code 1" in text and "the others were not tried" in text
      and not (gdir / "grid.png").exists() and not (gdir / "step00000200").exists(), last_lines(4))
check("the script's own error is in the log", "CUDA out of memory" in text)
os.environ["FAKE_INFER_FAIL"] = "step00000200"
start("kw")
wait_done()
gdir = grids(run_a)[-1]
text = g["console"].text()
with Image.open(gdir / "grid.png") as im:
    rows = (im.size[1] - 32 - 6 - 3 * 20 - 6) // (384 + 6)
check("a later LoRA failing costs only its row", rows == 2 and "step 200: no row in the grid" in text
      and "Preview grid 2 LoRA(s) × 2 prompt(s)" in text and "(1 LoRA(s) failed)" in text, (rows, last_lines(4)))
del os.environ["FAKE_INFER_FAIL"]
os.environ["FAKE_INFER_DROP"] = "step00000200"
start("kw")
wait_done()
text = g["console"].text()
check("fewer images than prompts: that LoRA gets no row, because the images can't be matched to prompts",
      "step 200: no row in the grid, it saved 1 image(s) for 2 prompt(s)" in text and "Preview grid 2 LoRA(s) × 2 prompt(s)" in text, last_lines(4))
del os.environ["FAKE_INFER_DROP"]

# --- stopping --------------------------------------------------------------------------------------------------------
check("Stop with nothing running says so", "No preview grid is being generated" in g["stop_preview_grid"]())
os.environ["FAKE_INFER_DELAY"] = "0.6"
start("kw")
end = time.time() + 20
while time.time() < end and not (grids(run_a)[-1] / "step00000100").is_dir():
    time.sleep(0.02)
while time.time() < end and g["preview_grid_state"].snapshot()[1] != str(grids(run_a)[-1] / "grid_01.png"):
    time.sleep(0.02)
t0 = time.time()
g["stop_preview_grid"]()
check("Stop ends the job promptly", wait_done(10) and time.time() - t0 < 8, time.time() - t0)
gdir = grids(run_a)[-1]
text = g["console"].text()
with Image.open(gdir / "grid.png") as im:
    rows = (im.size[1] - 32 - 6 - 3 * 20 - 6) // (384 + 6)
check("…keeping the rows that were finished", rows == 1 and "Preview grid stopped early: 1 LoRA(s) × 2 prompt(s)" in text
      and not (gdir / "final").exists(), (rows, last_lines(4)))
check("…and no generation process is left behind", g["preview_grid_state"].proc is None)
os.environ["FAKE_INFER_DELAY"] = "0.02"
start("kw")
check("the next grid runs normally after a stop", wait_done() and (grids(run_a)[-1] / "grid.png").exists()
      and "Preview grid 3 LoRA(s)" in g["console"].text(), last_lines(3))

# --- more LoRAs than a grid shows ---------------------------------------------------------------------------------------
run_many, cfg_many = make_run("many", steps=tuple(range(10, 460, 10)), total=450)
text = start("many", prompts="x")
wait_done()
check("more than 40 saved LoRAs: the newest 40", "45 LoRAs saved: the grid uses the newest 40" in g["console"].text()
      and "Preview grid 40 LoRA(s) × 1 prompt(s)" in g["console"].text() and not (grids(run_many)[-1] / "step00000050").exists()
      and (grids(run_many)[-1] / "step00000060").exists(), last_lines(3))
finish()
