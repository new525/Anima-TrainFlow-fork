"""Caption files per model, and the tagger choice in the trainer.

caption_files.py is the one list of caption files the trainer and the captioner share. Here: its helpers, the
trainer's dataset tools moving every one of an image's caption files with it (Rename to Numbers, duplicates set
aside, the inspector), and Auto-Caption with either tagger (WD, Kagami) through a stand-in for the model."""
import json
import sys
from pathlib import Path

from PIL import Image

from _harness import REPO, bucket, check, drain, finish, load_app, sample_images, tmpdir

sys.path.insert(0, str(REPO))
import caption_files as cf  # noqa: E402

SUFFIXES = [".toriigate.txt", ".joycaption.txt", ".gemma4.txt", ".gemma4opus.txt", ".wd.txt", ".kagami.txt"]

# --- the list ---------------------------------------------------------------------------------------------------------------
check("seven kinds of caption file: the tag caption and one per captioner model",
      [(k.key, k.suffix) for k in cf.CAPTION_KINDS] == [("toriigate", ".toriigate.txt"), ("joycaption", ".joycaption.txt"), ("gemma4", ".gemma4.txt"),
                                                        ("gemma4opus", ".gemma4opus.txt"), ("tags", ".txt"), ("wd", ".wd.txt"), ("kagami", ".kagami.txt")])
check("the four vision-language models write sentences, the taggers and .txt tags",
      [k.natural_language for k in cf.CAPTION_KINDS] == [True, True, True, True, False, False, False])
check("everything but the plain .txt rides along with its image", list(cf.COMPANION_SUFFIXES) == SUFFIXES)
check("caption_file: next to the image, the image's extension dropped",
      [cf.caption_file(Path("ds/my.pic.jpeg"), k).name for k in ("tags", "kagami", "joycaption")] == ["my.pic.txt", "my.pic.kagami.txt", "my.pic.joycaption.txt"])
check("companion_of: which image and model a file name belongs to, in any letter case; a plain .txt is none",
      cf.companion_of("Cat.WD.TXT")[0] == "Cat" and cf.companion_of("Cat.WD.TXT")[1].key == "wd" and cf.companion_of("a.b.gemma4.txt")[0] == "a.b"
      and cf.companion_of("a.gemma4opus.txt")[1].key == "gemma4opus" and cf.companion_of("a.gemma4.txt")[1].key == "gemma4"
      and cf.companion_of("cat.txt") is None and cf.companion_of("cat.png") is None and cf.companion_of(".kagami.txt") is None)
check("owner_stem: an image really named 'cat.wd' keeps 'cat.wd.txt' as its tag caption",
      cf.owner_stem("cat.wd.txt", {"cat"})[1].key == "wd" and cf.owner_stem("cat.wd.txt", {"cat", "cat.wd"}) == ("cat.wd", None)
      and cf.owner_stem("dog.wd.txt", {"cat"}) is None and cf.owner_stem("CAT.txt", {"cat"}) == ("CAT", None))
check("kinds_from: keys, labels and the three choices of 1.18 and earlier, always in the list's order",
      cf.kinds_from(["kagami", "ToriiGate (.toriigate.txt)"]) == ["toriigate", "kagami"] and cf.kinds_from("Natural language (.toriigate.txt)") == ["toriigate"]
      and cf.kinds_from("Both (one picked at random each step)") == ["toriigate", "tags"] and cf.kinds_from("Tags (.txt)") == ["tags"]
      and cf.kinds_from(None) == [] and cf.kinds_from([]) == [])
try:
    cf.kinds_from(["nonsense"])
    refused = ""
except ValueError as e:
    refused = str(e)
check("…anything else is an error, not a silent default", "unknown caption source: 'nonsense'" in refused, refused)

# --- the trainer's dataset tools carry every caption file ---------------------------------------------------------------------
g = load_app()
d = tmpdir()
for n in ("b", "a"):
    Image.new("RGB", (600, 900), (10 if n == "a" else 200, 0, 0)).save(d / f"{n}.png")
    (d / f"{n}.txt").write_text("1girl, solo", encoding="utf-8")
    for sfx in SUFFIXES:
        (d / f"{n}{sfx}").write_text(f"{sfx} of {n}\nsecond line", encoding="utf-8")
out = drain(g, g["inspect_dataset"](str(d), "kw"))
check("inspector: each model's captions are counted by kind", all(f"2/2 image(s) have a {'natural-language' if s in SUFFIXES[:4] else 'tag'} caption from the captioner ({s}"
                                                                 in out for s in SUFFIXES), [l for l in out.splitlines() if "captioner" in l])
check("…and none is taken for a tag caption: no orphans, no multi-line warnings, tag statistics from the two .txt only",
      "with no image" not in out and "more than one line" not in out and ("Captions: 2 " in out or "Captions: 2 |" in out), out.splitlines()[:3])
drain(g, g["rename_dataset_sequential"](str(d)))
check("Rename to Numbers renames all six with their image",
      all((d / f"001{s}").read_text(encoding="utf-8").startswith(f"{s} of a") and (d / f"002{s}").read_text(encoding="utf-8").startswith(f"{s} of b")
          and not (d / f"a{s}").exists() for s in SUFFIXES) and (d / "001.txt").exists(), sorted(p.name for p in d.iterdir()))
(d / "zz.kagami.txt").write_text("x", encoding="utf-8")
(d / "zz.joycaption.txt").write_text("x", encoding="utf-8")
out = drain(g, g["inspect_dataset"](str(d), "kw"))
check("inspector: a model caption whose image is gone is flagged by name", "2 captioner file(s) with no image:" in out and "zz.kagami.txt" in out
      and "zz.joycaption.txt" in out, [l for l in out.splitlines() if "no image" in l])
d = tmpdir()
Image.new("RGB", (600, 900), (5, 5, 5)).save(d / "x.png")
Image.new("RGB", (600, 900), (5, 5, 5)).save(d / "y.png")
(d / "003.wd.txt").write_text("left over from an earlier dataset", encoding="utf-8")
out = drain(g, g["rename_dataset_sequential"](str(d)))
Image.new("RGB", (600, 900), (5, 5, 5)).save(d / "zzz.png")
out = drain(g, g["rename_dataset_sequential"](str(d)))
check("Rename refuses when a model caption already sits on a new name (it would attach to the wrong image)",
      "Rename aborted" in out and "003.wd.txt" in out and (d / "zzz.png").exists(), out.splitlines()[-3:])
d = tmpdir()
Image.new("RGB", (600, 900), (5, 5, 5)).save(d / "cat.wd.png")
(d / "cat.wd.txt").write_text("1girl", encoding="utf-8")
out = drain(g, g["inspect_dataset"](str(d), "kw"))
check("an image that is itself called 'cat.wd': its .txt is its tag caption, not a WD caption of 'cat'",
      "captioner" not in out and "no caption" not in out.lower().replace("no caption file(s)", ""), [l for l in out.splitlines() if "caption" in l.lower()])
REAL = sample_images()
d = tmpdir()
a = Image.open(REAL / "astronaut.png").convert("RGB")
a.save(d / "big.png")
a.resize((300, 300)).save(d / "small.jpg")
for sfx in SUFFIXES:
    (d / f"small{sfx}").write_text(f"{sfx} written for the small copy", encoding="utf-8")
(d / "big.kagami.txt").write_text("the big one's own kagami tags", encoding="utf-8")
bucket(g, d)
check("duplicate set aside: all its model captions go with it",
      all((d / "duplicates" / f"small{s}").exists() and not (d / f"small{s}").exists() for s in SUFFIXES), sorted(p.name for p in (d / "duplicates").iterdir()))
check("…the kept copy gets a copy of each kind it lacks, and keeps the one it had",
      all((d / f"big{s}").read_text(encoding="utf-8") == f"{s} written for the small copy" for s in SUFFIXES if s != ".kagami.txt")
      and (d / "big.kagami.txt").read_text(encoding="utf-8") == "the big one's own kagami tags")

# --- Auto-Caption with either tagger ---------------------------------------------------------------------------------------------
check("the trainer offers both taggers, WD first and the default", [k for _, k in g["taggers"].choices()] == ["wd", "kagami"]
      and g["DEFAULT_SETTINGS"]["tagger_model"] == "wd" and g["tagger_for"]("wd") is g["wd_tagger"])
check("each tagger keeps its files under the app's models/ folder", g["tagger_for"]("kagami").model_dir == g["ROOT"] / "models" / "kagami-24k"
      and g["wd_tagger"].model_dir == g["ROOT"] / "models" / "wd-eva02-large-tagger-v3")
calls = []


def stand_in(key, caption, files_there=True):
    t = g["tagger_for"](key)
    state = {"there": files_there}
    t.missing_files = lambda: [] if state["there"] else [t.model_path]
    t.ensure_files = lambda progress=None: (calls.append(f"download {key}"), progress and progress(t.spec.model_name, 5 * 2**20, 10 * 2**20),
                                            state.update(there=True), [t.model_path])[-1]
    t.load_model = lambda: (calls.append(f"load {key}"), "FAKE")[1]
    t.predict = lambda img, gen, char: (calls.append((key, gen, char)), caption)[1]
    t.unload_model = lambda: calls.append(f"unload {key}")


stand_in("wd", "hatsune miku, 1girl")
stand_in("kagami", "1girl, solo", files_there=False)
d = tmpdir()
for n in ("a", "b"):
    Image.new("RGB", (64, 64), (1, 2, 3)).save(d / f"{n}.png")
(d / "a.kagami.txt").write_text("from the captioner", encoding="utf-8")
out = drain(g, g["run_auto_tagging"](str(d), 0.37, 0.85, False, False, "kagami"))
check("Kagami in the trainer writes the training caption <name>.txt, like WD does (the captioner's .kagami.txt is another file)",
      (d / "a.txt").read_text(encoding="utf-8") == "1girl, solo" and (d / "b.txt").read_text(encoding="utf-8") == "1girl, solo"
      and (d / "a.kagami.txt").read_text(encoding="utf-8") == "from the captioner" and not (d / "b.kagami.txt").exists(), sorted(p.name for p in d.iterdir()))
check("…the model was missing: downloaded first, with where from and progress, then loaded, used and unloaded",
      calls[0] == "download kagami" and calls[1] == "load kagami" and calls[-1] == "unload kagami"
      and "Kagami-24k isn't in" in out and "downloading it from huggingface.co/Redstonexs/kagami-24k" in out and "model_prob.onnx: 5 / 10 MB" in out, (calls[:2], out))
check("…the log says it has no character tags and names the model", "Kagami-24k has general tags only: no character names, and the Character Tags Threshold isn't used." in out
      and "Initializing Kagami-24k" in out and "Tagging complete! Processed: 2" in out, out)
check("…the threshold from the page reaches it", [c for c in calls if isinstance(c, tuple)] == [("kagami", 0.37, 0.85)] * 2, calls)
del calls[:]
d = tmpdir()
Image.new("RGB", (64, 64), (1, 2, 3)).save(d / "a.png")
out = drain(g, g["run_auto_tagging"](str(d), 0.35, 0.85, False, False))
check("no tagger named: the WD tagger, as before, already on disk so nothing is downloaded",
      (d / "a.txt").read_text(encoding="utf-8") == "hatsune miku, 1girl" and calls[0] == "load wd" and "Initializing WD-Tagger" in out
      and "general tags only" not in out and not any(str(c).startswith("download") for c in calls), calls)
out = drain(g, g["run_auto_tagging"](str(d), 0.35, 0.85, True, False, "nope"))
check("an unknown tagger is refused before anything is touched", "unknown tagger: 'nope'" in out and (d / "a.txt").read_text(encoding="utf-8") == "hatsune miku, 1girl", out)


def failing(progress=None):
    raise g["TaggerError"]("download failed (404): https://huggingface.co/x")


g["tagger_for"]("kagami").missing_files = lambda: [Path("model_prob.onnx")]
g["tagger_for"]("kagami").ensure_files = failing
out = drain(g, g["run_auto_tagging"](str(d), 0.37, 0.85, True, False, "kagami"))
check("a download that fails is reported, and the caption that was there is kept",
      "Critical Tagger Error: download failed (404)" in out and (d / "a.txt").read_text(encoding="utf-8") == "hatsune miku, 1girl", out)
up = g["tagger_changed"]("kagami")
check("choosing Kagami in the page sets its suggested threshold and greys out the character threshold",
      up[0]["value"] == 0.37 and up[1]["interactive"] is False, up)
up = g["tagger_changed"]("wd")
check("…choosing WD sets 0.35 and gives the character threshold back", up[0]["value"] == 0.35 and up[1]["interactive"] is True, up)
g["SETTINGS_FILE"].write_text(json.dumps({"tagger_model": "kagami"}), encoding="utf-8")
ok = g["load_settings"]()["tagger_model"]
g["SETTINGS_FILE"].write_text(json.dumps({"tagger_model": "deleted-model"}), encoding="utf-8")
check("the tagger choice is a saved setting; an unknown one falls back to WD", ok == "kagami" and g["load_settings"]()["tagger_model"] == "wd")
finish()
