"""taggers.py: the two ONNX taggers the trainer's Auto-Caption and the captioner share (WD EVA02-Large v3, Kagami-24k).

Each model wants a different input, and a wrong one is not an error: the tags just get quietly worse. So the input
each model is given is checked here against an independent rewrite of the model's own reference code (SmilingWolf's
for WD as the app has always fed it; Kagami's predict.py). Runs without the model files.

With the real files present (models/wd-eva02-large-tagger-v3, models/kagami-24k, or TF_TAGGER_MODELS=<folder holding
both>), the models themselves are run on the CPU as well."""
import csv
import http.server
import os
import sys
import tempfile
import threading
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from _harness import REPO, check, finish

sys.path.insert(0, str(REPO))
import taggers  # noqa: E402

WD, KG = taggers.TAGGERS["wd"], taggers.TAGGERS["kagami"]
check("two taggers, the WD one first and the default", list(taggers.TAGGERS) == ["wd", "kagami"] and taggers.DEFAULT_TAGGER == "wd")
check("WD: its repo, the folder the app has always kept it in, general + character tags, thresholds 0.35 / 0.85",
      (WD.repo, WD.folder, WD.files, WD.has_characters, WD.general_threshold, WD.character_threshold) ==
      ("SmilingWolf/wd-eva02-large-tagger-v3", "wd-eva02-large-tagger-v3", (("model.onnx", "model.onnx"), ("selected_tags.csv", "selected_tags.csv")),
       True, 0.35, 0.85))
check("Kagami: its repo and files (the model that outputs probabilities), general tags only, its card's threshold 0.37",
      (KG.repo, KG.folder, KG.files, KG.has_characters, KG.general_threshold) ==
      ("Redstonexs/kagami-24k", "kagami-24k", (("onnx/model_prob.onnx", "model_prob.onnx"), ("selected_tags.csv", "selected_tags.csv")), False, 0.37))
check("dropdown choices carry what each model is", [k for _, k in taggers.choices()] == ["wd", "kagami"]
      and "no character names" in taggers.choices()[1][0] and "character" in taggers.choices()[0][0])


def scene(size, mode="RGB"):
    im = Image.new("RGB", size, (250, 250, 250))
    d = ImageDraw.Draw(im)
    w, h = size
    d.rectangle([0, int(h * .7), w, h], fill=(60, 160, 80))
    d.ellipse([int(w * .35), int(h * .15), int(w * .65), int(h * .45)], fill=(250, 210, 180), outline=(0, 0, 0), width=3)
    d.rectangle([int(w * .4), int(h * .45), int(w * .6), int(h * .8)], fill=(200, 30, 40))
    if mode == "RGBA":
        im = im.convert("RGBA")
        a = Image.new("L", size, 255)
        ImageDraw.Draw(a).rectangle([0, 0, w // 3, h // 3], fill=0)
        im.putalpha(a)
    elif mode == "P":
        im = im.convert("P", palette=Image.ADAPTIVE, colors=32)
    elif mode == "L":
        im = im.convert("L")
    return im


PICS = {"square": scene((448, 448)), "wide": scene((900, 500)), "tall, transparent": scene((400, 1000), "RGBA"),
        "palette": scene((640, 480), "P"), "grey": scene((300, 200), "L"), "tiny": scene((90, 60))}


# --- reference inputs, written out independently of taggers.py ---------------------------------------------------------
def wd_reference(image):
    """What the app's WDTagger.preprocess did up to 1.18 (SmilingWolf's layout): N×H×W×C, BGR, 0..255."""
    canvas = Image.new("RGBA", image.size, (255, 255, 255))
    canvas.alpha_composite(image.convert("RGBA"))
    image = canvas.convert("RGB")
    side = max(image.size)
    padded = Image.new("RGB", (side, side), (255, 255, 255))
    padded.paste(image, ((side - image.size[0]) // 2, (side - image.size[1]) // 2))
    if side != 448:
        padded = padded.resize((448, 448), Image.BICUBIC)
    return np.expand_dims(np.asarray(padded, dtype=np.float32)[:, :, ::-1], axis=0)


def kagami_reference(image):
    """What Kagami-24k's predict.py does: white under transparency, white square pad, bicubic to 448, -1..1,
    RGB -> BGR, N×C×H×W."""
    if image.mode in ("RGBA", "LA", "P"):
        rgba = image.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255))
        bg.alpha_composite(rgba)
        image = bg.convert("RGB")
    else:
        image = image.convert("RGB")
    w, h = image.size
    if w != h:
        s = max(w, h)
        bg = Image.new("RGB", (s, s), (255, 255, 255))
        bg.paste(image, ((s - w) // 2, (s - h) // 2))
        image = bg
    image = image.resize((448, 448), Image.BICUBIC)
    x = np.asarray(image, dtype=np.float32) / 255.0
    x = (x - 0.5) / 0.5
    x = x[:, :, ::-1]
    return np.ascontiguousarray(x.transpose(2, 0, 1))[None]


wd, kg = taggers.OnnxTagger("wd"), taggers.OnnxTagger("kagami")
same = {n: np.array_equal(wd.preprocess(im), wd_reference(im)) for n, im in PICS.items()}
check("WD is given what it always was: batch × 448 × 448 × 3, BGR, 0..255 (every picture identical to the old code's input)",
      all(same.values()) and wd.preprocess(PICS["wide"]).shape == (1, 448, 448, 3) and wd.preprocess(PICS["wide"]).dtype == np.float32
      and wd.preprocess(PICS["wide"]).max() > 200, same)
same = {n: np.array_equal(kg.preprocess(im), kagami_reference(im)) for n, im in PICS.items()}
x = kg.preprocess(PICS["wide"])
check("Kagami is given what its predict.py makes: batch × 3 × 448 × 448, BGR, -1..1 (every picture identical)",
      all(same.values()) and x.shape == (1, 3, 448, 448) and x.dtype == np.float32 and -1.0 <= x.min() < -0.5 and 0.9 < x.max() <= 1.0, same)
red = Image.new("RGB", (448, 448), (255, 0, 0))
check("both get BGR: a red picture is high in the last channel",
      wd.preprocess(red)[0, 0, 0].tolist() == [0.0, 0.0, 255.0] and kg.preprocess(red)[0, :, 0, 0].tolist() == [-1.0, -1.0, 1.0])
corner = scene((400, 400), "RGBA")
check("transparency becomes white, not black", wd.preprocess(corner)[0, 5, 5].tolist() == [255.0, 255.0, 255.0]
      and kg.preprocess(corner)[0, :, 5, 5].tolist() == [1.0, 1.0, 1.0])

# --- the tag list and the caption ------------------------------------------------------------------------------------------
work = Path(tempfile.mkdtemp(prefix="tf_tag_"))
folder = work / WD.folder
folder.mkdir()
rows = [("1girl", 0), ("hatsune_miku_(cosplay)", 4), ("smile", 0), ("holding_(object)", 0), ("^_^", 0), ("general", 9), ("null", 0),
        ("kagamine_rin", 4)]
with open(folder / "selected_tags.csv", "w", encoding="utf-8", newline="") as f:
    w = csv.writer(f)
    w.writerow(["tag_id", "name", "category", "count"])
    for i, (name, cat) in enumerate(rows):
        w.writerow([i, name, cat, 10])
t = taggers.OnnxTagger("wd", work)
check("a model that isn't on disk: both files are named as missing", [p.name for p in t.missing_files()] == ["model.onnx"]
      and [p.name for p in taggers.OnnxTagger("kagami", work).missing_files()] == ["model_prob.onnx", "selected_tags.csv"])
try:
    t.load_model()
    refused = ""
except FileNotFoundError as e:
    refused = str(e)
check("loading it without the files says which", "model.onnx" in refused and "WD EVA02-Large v3" in refused, refused)
t.read_tags()
check("tag list: underscores become spaces, a kaomoji keeps its own, and a tag called 'null' stays 'null'",
      t.tag_names == ["1girl", "hatsune miku (cosplay)", "smile", "holding (object)", "^_^", "general", "null", "kagamine rin"], t.tag_names)
check("…general tags are category 0, character tags category 4, others (ratings) are left out",
      t.general_indexes == [0, 2, 3, 4, 6] and t.character_indexes == [1, 7])


class FakeSession:
    def __init__(self, probs, output="output"):
        self.probs, self.output, self.fed = np.array([probs], dtype=np.float32), output, None

    def get_inputs(self):
        return [type("I", (), {"name": "input"})()]

    def get_outputs(self):
        return [type("O", (), {"name": self.output})()]

    def run(self, outputs, feeds):
        self.fed = feeds
        return [self.probs]


t.model = FakeSession([0.50, 0.95, 0.90, 0.36, 0.35, 0.99, 0.10, 0.80])
caption = t.predict(PICS["square"], 0.35, 0.85)
check("caption: character tags first, then general tags most confident first; a tag exactly at the threshold is left out; "
      "parentheses stay plain", caption == "hatsune miku (cosplay), smile, 1girl, holding (object)", caption)
check("…and the picture went in under the model's input name", list(t.model.fed) == ["input"] and t.model.fed["input"].shape == (1, 448, 448, 3))
check("a lower character threshold lets the second character in, in tag-list order",
      t.predict(PICS["square"], 0.9, 0.5) == "hatsune miku (cosplay), kagamine rin")
t._output = "logits"
t.model = FakeSession([4.0, -4.0, 0.0, -1.0, 2.0, 9.0, -9.0, -9.0], "logits")
check("a model file that outputs logits gets the sigmoid applied (Kagami's model.onnx; the app uses model_prob.onnx)",
      t.predict(PICS["square"], 0.5, 0.5) == "1girl, ^_^", t.predict(PICS["square"], 0.5, 0.5))
t.unload_model()
check("unload drops the model", t.model is None)


# --- download on first use -------------------------------------------------------------------------------------------------
class Handler(http.server.BaseHTTPRequestHandler):
    files = {"/Redstonexs/kagami-24k/resolve/main/onnx/model_prob.onnx": os.urandom(300_000),
             "/Redstonexs/kagami-24k/resolve/main/selected_tags.csv": b"tag_id,name,category\n0,1girl,0\n"}
    ranges = []

    def do_GET(self):
        body = self.files.get(self.path)
        if body is None:
            self.send_response(404); self.end_headers(); return
        start = 0
        if self.headers.get("Range"):
            Handler.ranges.append(self.headers["Range"])
            start = int(self.headers["Range"].split("=")[1].rstrip("-"))
        self.send_response(206 if start else 200)
        self.send_header("Content-Length", str(len(body) - start))
        self.end_headers()
        self.wfile.write(body[start:])

    def log_message(self, *a):
        pass


server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
threading.Thread(target=server.serve_forever, daemon=True).start()
real_url, taggers.HF_URL = taggers.HF_URL, f"http://127.0.0.1:{server.server_address[1]}"
try:
    k = taggers.OnnxTagger("kagami", work)
    seen = []
    fetched = k.ensure_files(lambda name, done, total: seen.append((name, done, total)))
    check("a missing model is downloaded into models/<its folder>/ under the names the tagger loads",
          sorted(p.name for p in fetched) == ["model_prob.onnx", "selected_tags.csv"] and k.missing_files() == []
          and (work / "kagami-24k" / "model_prob.onnx").read_bytes() == Handler.files["/Redstonexs/kagami-24k/resolve/main/onnx/model_prob.onnx"]
          and not list((work / "kagami-24k").glob("*.part")), [p.name for p in fetched])
    check("…with progress reported", seen and seen[-1][1] == seen[-1][2] > 0, seen[-1:])
    check("…and nothing is fetched again when it's there", k.ensure_files() == [])
    model = work / "kagami-24k" / "model_prob.onnx"
    model.rename(model.with_name("model_prob.onnx.part"))
    with open(model.with_name("model_prob.onnx.part"), "r+b") as f:
        f.truncate(100_000)
    k.ensure_files()
    check("an interrupted download is resumed, and ends up exact", Handler.ranges[-1] == "bytes=100000-"
          and model.read_bytes() == Handler.files["/Redstonexs/kagami-24k/resolve/main/onnx/model_prob.onnx"], Handler.ranges)
    try:
        taggers.OnnxTagger("wd", work / "elsewhere").ensure_files()
        failed = ""
    except taggers.TaggerError as e:
        failed = str(e)
    check("a failed download says so, with the address", "404" in failed and "wd-eva02-large-tagger-v3/resolve/main/model.onnx" in failed, failed)
finally:
    taggers.HF_URL = real_url
    server.shutdown()

# --- the real models, when they are here --------------------------------------------------------------------------------
base = Path(os.environ.get("TF_TAGGER_MODELS") or REPO / "models")
real = {key: taggers.OnnxTagger(key, base) for key in ("wd", "kagami")}
if any(t.missing_files() for t in real.values()):
    print(f"SKIP (real models): not in {base} — set TF_TAGGER_MODELS to a folder holding wd-eva02-large-tagger-v3/ and kagami-24k/")
else:
    w, k = real["wd"], real["kagami"]
    mode = (w.load_model(prefer_gpu=False), k.load_model(prefer_gpu=False))
    check("REAL: both models load in onnxruntime", all(m in ("GPU (CUDA)", "CPU (Slow Mode)") for m in mode), mode)
    wi, ki = w.model.get_inputs()[0], k.model.get_inputs()[0]
    check("REAL WD: the model's declared input is batch × 448 × 448 × 3, which is what it is given",
          list(wi.shape[1:]) == [448, 448, 3] and w.preprocess(PICS["wide"]).shape[1:] == (448, 448, 3), wi.shape)
    check("REAL Kagami: the model's declared input is batch × 3 × 448 × 448 under the name 'input', which is what it is given",
          ki.name == "input" and list(ki.shape[1:]) == [3, 448, 448] and k.preprocess(PICS["wide"]).shape[1:] == (3, 448, 448), (ki.name, ki.shape))
    check("REAL WD: 10,861 tags, 8,106 general and 2,751 character, one output per tag",
          (len(w.tag_names), len(w.general_indexes), len(w.character_indexes)) == (10861, 8106, 2751)
          and w.probabilities(PICS["square"]).shape == (10861,), (len(w.tag_names), len(w.general_indexes), len(w.character_indexes)))
    pk = k.probabilities(PICS["square"])
    check("REAL Kagami: 24,000 general tags and no character tags, one probability (0..1) per tag",
          (len(k.tag_names), len(k.general_indexes), len(k.character_indexes)) == (24000, 24000, 0) and pk.shape == (24000,)
          and 0.0 <= float(pk.min()) and float(pk.max()) <= 1.0 and k._output != "logits", (pk.shape, float(pk.min()), float(pk.max())))
    drawn = {key: t.predict(PICS["square"], t.spec.general_threshold, 0.85) for key, t in real.items()}
    check("REAL: the drawn test scene (shapes on white) is tagged alike by both models: no humans, white and simple background",
          all(all(tag in c.split(", ") for tag in ("no humans", "white background", "simple background")) for c in drawn.values()), drawn)
    try:
        k.model.run(None, {"input": wd_reference(PICS["square"])})
        swapped = "accepted"
    except Exception as e:  # noqa: BLE001  (onnxruntime's own error types)
        swapped = type(e).__name__
    check("REAL Kagami: handed WD's layout by mistake, onnxruntime refuses the shape; the channel order and value range "
          "are what only the reference comparison above can catch", swapped != "accepted", swapped)
    for t in real.values():
        t.unload_model()
finish()
