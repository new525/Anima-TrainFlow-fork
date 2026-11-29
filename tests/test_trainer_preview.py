"""The preview grid against sd-scripts' real generation scripts, without a GPU or model files.

TrainFlow renders a grid by running anima_minimal_inference.py / moss_image_minimal_inference.py once per LoRA. Here
the command lines and prompt files it writes are read by those scripts' own argument and prompt-line parsers, their
size checks run on the sizes it passes, and their own code names the images, so that what the app relies on (which
option carries what, the order images are saved in, the LoRA key prefix) is checked against the code that will run.
The generation itself needs the models and a GPU and is not run.

Needs the trainer's packages (torch, transformers, diffusers…). On Windows this script re-runs itself with
python_embeded\\python.exe when the current Python doesn't have them; otherwise it reports SKIP."""
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

TESTS = Path(__file__).resolve().parent
REPO = TESTS.parent
SD = REPO / "training" / "sd-scripts"
try:
    import torch  # noqa: F401
    import transformers  # noqa: F401
    import diffusers  # noqa: F401
except ImportError:
    embedded = REPO / "python_embeded" / ("python.exe" if os.name == "nt" else "bin/python")
    if embedded.exists() and Path(sys.executable).resolve() != embedded.resolve() and not os.environ.get("TF_REEXEC"):
        sys.exit(subprocess.run([str(embedded), str(Path(__file__).resolve())], env=dict(os.environ, TF_REEXEC="1")).returncode)
    print("SKIP: needs the trainer's packages (torch etc.): run with python_embeded\\python.exe, or pip install the "
          "packages from training/sd-scripts/requirements.txt")
    sys.exit(0)

import torch  # noqa: E402

sys.path.insert(0, str(TESTS))
sys.path.insert(0, str(SD))
from _harness import check, finish, load_app  # noqa: E402

real_torch = sys.modules["torch"]
g = load_app()                      # the app runs with a stand-in torch…
sys.modules["torch"] = real_torch   # …sd-scripts with the real one
import anima_minimal_inference as anima_gen  # noqa: E402
import moss_image_minimal_inference as moss_gen  # noqa: E402
from networks import lora_anima, network_base  # noqa: E402

ANIMA, MOSS = g["MODEL_ANIMA"], g["MODEL_MOSS"]
work = Path(tempfile.mkdtemp(prefix="tf_prev_"))
models = {k: str(work / f"{k}.safetensors") for k in ("dit_path", "qwen_path", "vae_path", "te_path")}
for f in models.values():
    Path(f).write_bytes(b"x")


def parsed(module, cmd):
    """The script's own parse of the command line the app would launch (everything after `python script.py`)."""
    argv, sys.argv = sys.argv, [cmd[1], *cmd[2:]]
    try:
        return module.parse_args()
    finally:
        sys.argv = argv


def training_cfg(family, blocks=0, moss=None):
    import toml
    out = work / f"run_{family}_{blocks}_{len(moss or {})}"
    out.mkdir()
    path = g["create_training_toml"]("kw", out, out, 32, "1.0", "Prodigy", 300, 100, 100, models, out / "p.txt", 42, 1, 1, out / "halt", True,
                                     blocks, 0, model_family=family, moss=moss)
    return {k: v for k, v in toml.load(str(path)).items() if v is not None}


# --- the scripts start under the bundled Python ---------------------------------------------------------------------------
# python_embeded has a python310._pth file: PYTHONPATH is ignored and a script's own folder is not on the module path.
# `python -I` behaves the same way here. Without the [TrainFlow] lines at the top of each script, `library` isn't found.
for script in ("anima_minimal_inference.py", "moss_image_minimal_inference.py", "anima_train_network.py", "moss_image_train_network.py"):
    r = subprocess.run([sys.executable, "-I", str(SD / script), "--help"], cwd=str(work), capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    check(f"{script} finds sd-scripts' modules when Python doesn't add the script's folder itself",
          r.returncode == 0 and "usage:" in r.stdout, (r.stdout + r.stderr).strip().splitlines()[-1:])

# --- Anima ------------------------------------------------------------------------------------------------------------
cfg = training_cfg(ANIMA)
cmd = g["build_preview_command"](ANIMA, cfg, work / "kw-step00000100.safetensors", work / "prompts.txt", work / "out")
check("the Anima command names sd-scripts' Anima generation script, which is in the repository",
      Path(cmd[1]).name == "anima_minimal_inference.py" and (SD / "anima_minimal_inference.py").is_file())
a = parsed(anima_gen, cmd)
check("Anima: the script reads the run's DiT, text encoder and VAE from the command",
      (a.dit, a.text_encoder, a.vae) == (cfg["pretrained_model_name_or_path"], cfg["qwen3"], cfg["vae"]), (a.dit, a.text_encoder, a.vae))
check("Anima: one LoRA at full strength, the prompt file, the output folder",
      a.lora_weight == [(work / "kw-step00000100.safetensors").resolve().as_posix()] and a.lora_multiplier == 1.0
      and a.from_file == (work / "prompts.txt").resolve().as_posix() and a.save_path == (work / "out").resolve().as_posix() and a.prompt is None,
      (a.lora_weight, a.lora_multiplier, a.from_file, a.save_path))
check("Anima: flow shift 3 as in training previews (the script's own default is 5), the trainer's low-memory VAE settings, images out",
      a.flow_shift == 3.0 and a.vae_chunk_size == 32 and a.vae_disable_cache is True and a.output_type == "images"
      and anima_gen.parse_args.__module__ == "anima_minimal_inference", (a.flow_shift, a.vae_chunk_size, a.vae_disable_cache))
from library import anima_train_utils  # noqa: E402
import inspect  # noqa: E402
check("…and 3 is what sd-scripts' training previews use for Anima",
      'prompt_dict.get("flow_shift", 3.0)' in inspect.getsource(anima_train_utils._sample_image_inference) and g["ANIMA_PREVIEW_FLOW_SHIFT"] == 3.0)

prompts_file = g["create_sample_prompts"]("kw", "kw", "1girl, smile\nkw, night -- city", "worst quality, low quality", 992, 1184, 30, 4.0, 42, work,
                                          model_family=ANIMA)
lines = [l for l in Path(prompts_file).read_text(encoding="utf-8").splitlines() if l.strip()]
data = anima_gen.preprocess_prompts_for_batch(lines, a)
check("Anima: the script reads prompt, negative prompt, size, CFG, steps and seed from each line of the prompt file",
      data[0] == {"prompt": "kw, 1girl, smile", "negative_prompt": "worst quality, low quality", "image_size_width": 992, "image_size_height": 1184,
                  "guidance_scale": 4.0, "infer_steps": 30, "seed": 42} and len(data) == 2, data)
per_prompt = [anima_gen.apply_overrides(a, d) for d in data]
check("Anima: the fitted size passes the script's size check, and an unfitted one would not",
      anima_gen.check_inputs(per_prompt[0]) == (1184, 992) and per_prompt[0].flow_shift == 3.0, per_prompt[0].image_size)
try:
    bad = anima_gen.apply_overrides(a, {"image_size_width": 1000, "image_size_height": 1210})
    anima_gen.check_inputs(bad)
    refused = False
except ValueError:
    refused = True
check("…(1000×1210 is refused by the script, which is why the app fits it to 992×1184)", refused)

# the script's own code names the files: sorted by name they come back in the order they were saved
save_dir = work / "saved_anima"
names = []
for i, args_i in enumerate(per_prompt * 3):
    args_i.save_path = str(save_dir)
    names.append(Path(anima_gen.save_images(torch.zeros(3, 16, 16), args_i)).name + ".png")
    time.sleep(0.005)    # a real image takes seconds; the names go down to the millisecond
check("Anima: images named by the script sort into the order they were saved in, which is the order of the prompt file",
      sorted(p.name for p in save_dir.glob("*.png")) == names and len(set(names)) == 6, names)
check("Anima LoRAs are saved under the key prefix the generation script keeps",
      lora_anima.LoRANetwork.LORA_PREFIX_ANIMA == "lora_unet" and 'k.startswith("lora_unet_")' in inspect.getsource(anima_gen.load_dit_model))

# --- MOSS-Image ---------------------------------------------------------------------------------------------------------
moss_models = {"dit_path": models["dit_path"], "te_path": models["te_path"], "vae_path": models["vae_path"]}
models_saved, models = models, moss_models
cfg = training_cfg(MOSS, blocks=36, moss={"convrot_int8": True, "convrot_int8_te": True, "h2d_only": True, "te_blocks_to_swap": 28,
                                         "tokenizer_dir": str(work)})
cmd = g["build_preview_command"](MOSS, cfg, work / "kw.safetensors", work / "prompts.txt", work / "out")
check("the MOSS-Image command names sd-scripts' MOSS-Image generation script, which is in the repository",
      Path(cmd[1]).name == "moss_image_minimal_inference.py" and (SD / "moss_image_minimal_inference.py").is_file())
m = parsed(moss_gen, cmd)
check("MOSS-Image: the script reads the run's DiT, text encoder and VAE, the LoRA, the prompt file and the output folder",
      (m.dit, m.text_encoder, m.vae) == (cfg["pretrained_model_name_or_path"], cfg["text_encoder"], cfg["vae"])
      and m.lora_weight == [(work / "kw.safetensors").resolve().as_posix()] and m.from_file == (work / "prompts.txt").resolve().as_posix()
      and m.save_path == (work / "out").resolve().as_posix(), (m.dit, m.text_encoder, m.vae, m.lora_weight))
check("MOSS-Image: the memory options of the run: INT8 for both models, 36 blocks swapped, the tokenizer folder",
      m.convrot_int8 is True and m.convrot_int8_text_encoder is True and m.blocks_to_swap == 36 and m.tokenizer_cache_dir == cfg["tokenizer_cache_dir"],
      (m.convrot_int8, m.convrot_int8_text_encoder, m.blocks_to_swap, m.tokenizer_cache_dir))
check("MOSS-Image: a text encoder that needed layer streaming to fit the GPU encodes the prompts on the CPU",
      cfg["text_encoder_blocks_to_swap"] == 28 and m.text_encoder_cpu is True)
check("MOSS-Image: flow shift, CFG skip layer and steps stay the script's defaults, which are the training previews' too",
      m.flow_shift == 5.0 and m.uncond_skip_layers == "22" and (m.infer_steps, m.guidance_scale) == (50, 3.0))
cfg_plain = training_cfg(MOSS, moss={"convrot_int8": False, "convrot_int8_te": False})
m2 = parsed(moss_gen, g["build_preview_command"](MOSS, cfg_plain, work / "kw.safetensors", work / "prompts.txt", work / "out"))
check("MOSS-Image without them: bf16 on the GPU, nothing swapped",
      (m2.convrot_int8, m2.convrot_int8_text_encoder, m2.blocks_to_swap, m2.text_encoder_cpu, m2.tokenizer_cache_dir) == (False, False, 0, False, None))
models = models_saved

prompts_file = g["create_sample_prompts"]("kw", "kw", "a portrait of kw at night", "", 992, 1008, 20, 2.5, 7, work, model_family=MOSS)
line = Path(prompts_file).read_text(encoding="utf-8").strip()
overrides = moss_gen.parse_prompt_line(line)
check("MOSS-Image: the script reads the prompt line; no negative prompt is written, so its empty default applies",
      overrides == {"prompt": "a portrait of kw at night", "image_size_width": 992, "image_size_height": 1008, "guidance_scale": 2.5,
                    "infer_steps": 20, "seed": 7} and m.negative_prompt == "", overrides)
mp = moss_gen.apply_overrides(m, overrides)
check("MOSS-Image: the fitted size passes the script's size check", moss_gen.check_inputs(mp) == (1008, 992), mp.image_size)
save_dir = work / "saved_moss"
names = []
for _ in range(5):
    mp.save_path = str(save_dir)
    names.append(Path(moss_gen.save_image(torch.zeros(3, 16, 16), mp)).name)
    time.sleep(0.005)
check("MOSS-Image: images named by the script sort into the order they were saved in",
      sorted(p.name for p in save_dir.glob("*.png")) == names and len(set(names)) == 5, names)


class MossImageBlock(torch.nn.Module):     # the class name is how sd-scripts' LoRA module recognises a MOSS-Image DiT
    pass


dit = torch.nn.Sequential(MossImageBlock())
check("MOSS-Image LoRAs are saved under the key prefix the generation script keeps",
      network_base.detect_arch_config(dit, []).unet_prefix == "lora_unet"
      and 'load_lora_weights(args, "lora_unet_")' in inspect.getsource(moss_gen.load_dit_model))
finish()
