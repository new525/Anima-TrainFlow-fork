"""The captioner's choice of model: ToriiGate, JoyCaption Beta One, Gemma 4 (E4B and the 31B Opus distill), and the WD
and Kagami taggers.

Each model: its own caption file, its own prompts and request settings (JoyCaption's and Gemma 4's are checked against
what their makers publish), and what is sent to llama-server, against the stand-in server e2e/fake_llama_server.py.
The taggers run through a stand-in for taggers.OnnxTagger, and through the real models when TF_TAGGER_MODELS is set.

Not covered here, because it needs the models and llama.cpp: JoyCaption and Gemma 4 actually captioning an image."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx
from PIL import Image

from _harness import DATA, REPO, TESTS, check, finish

TOOL = REPO / "tools" / "toriigate-captioner"
sys.path.insert(0, str(TOOL))
os.environ["TG_CAPTIONER_SETTINGS"] = str(Path(tempfile.mkdtemp(prefix="tf_cm_")) / "settings.json")
import toriigate_captioner as tc  # noqa: E402
import captioner_ui as cui  # noqa: E402
import caption_files  # noqa: E402

FAKE = TESTS / "e2e" / "fake_llama_server.py"
joy = tc.joy


def grabber():
    d = Path(tempfile.mkdtemp(prefix="tf_cm_")) / "ds"
    shutil.copytree(DATA / "grabber", d)
    return d


# --- the models and their files ----------------------------------------------------------------------------------------
C = tc.CAPTIONERS
check("six models: ToriiGate first and the default", list(C) == ["toriigate", "joycaption", "gemma4", "gemma4opus", "wd", "kagami"]
      and tc.DEFAULT_CAPTIONER == "toriigate" and tc.Options().captioner == "toriigate")
check("every model writes its own file", {k: c.suffix for k, c in C.items()} ==
      {"toriigate": ".toriigate.txt", "joycaption": ".joycaption.txt", "gemma4": ".gemma4.txt", "gemma4opus": ".gemma4opus.txt",
       "wd": ".wd.txt", "kagami": ".kagami.txt"})
check("…the same file names the trainer goes by (caption_files.py)",
      all(caption_files.KIND[k].suffix == c.suffix for k, c in C.items()) and len(set(c.suffix for c in C.values())) == 6)
img = Path("ds") / "pic.one.png"
check("caption_path: <name without extension><the model's suffix>",
      [tc.caption_path(img, k).name for k in C] == ["pic.one.toriigate.txt", "pic.one.joycaption.txt", "pic.one.gemma4.txt",
                                                    "pic.one.gemma4opus.txt", "pic.one.wd.txt", "pic.one.kagami.txt"] and tc.caption_path(img).name == "pic.one.toriigate.txt")
check("four run in llama-server, two are taggers", [c.kind for c in C.values()] == ["vlm", "vlm", "vlm", "vlm", "tagger", "tagger"])
check("ToriiGate is as before: its GGUF build, its prompts' formats, temperature 0.5, 2048 tokens, tags in its prompt",
      (C["toriigate"].repo, C["toriigate"].model, C["toriigate"].mmproj) == ("SleepVeryHard/ToriiGate-0.5_GGUF", "ToriiGate-0.5_Q8_0.gguf", "mmproj_BF16.gguf")
      and list(C["toriigate"].formats) == tc.FORMATS and C["toriigate"].default_format == "short"
      and tc.request_settings(tc.Options()) == {"max_tokens": 2048, "temperature": 0.5} and C["toriigate"].tag_hints)
check("JoyCaption: the GGUF build with its projector, the model card's system prompt, temperature 0.6, top-p 0.9, 512 tokens",
      (C["joycaption"].repo, C["joycaption"].model, C["joycaption"].mmproj) ==
      ("concedo/llama-joycaption-beta-one-hf-llava-mmproj-gguf", "Llama-Joycaption-Beta-One-Hf-Llava-Q4_K.gguf",
       "llama-joycaption-beta-one-llava-mmproj-model-f16.gguf")
      and C["joycaption"].system_prompt == "You are a helpful image captioner."
      and tc.request_settings(tc.Options(captioner="joycaption")) == {"max_tokens": 512, "temperature": 0.6, "top_p": 0.9})
check("Gemma 4: ggml-org's E4B build, Google's sampling settings (temperature 1.0, top-p 0.95, top-k 64)",
      (C["gemma4"].repo, C["gemma4"].model, C["gemma4"].mmproj) ==
      ("ggml-org/gemma-4-E4B-it-GGUF", "gemma-4-E4B-it-Q4_0.gguf", "mmproj-gemma-4-E4B-it-BF16.gguf")
      and tc.request_settings(tc.Options(captioner="gemma4")) == {"max_tokens": 512, "temperature": 1.0, "top_p": 0.95, "top_k": 64})
OPUS = C["gemma4opus"]
check("Gemma 4 31B Opus distill: TeichAI's Q4_K_M file with the F16 projector from the same repo",
      (OPUS.repo, OPUS.model, OPUS.mmproj) == ("TeichAI/gemma-4-31B-it-Claude-Opus-Distill-GGUF",
                                              "gemma-4-31B-it-Claude-Opus-Distill.q4_k_m.gguf", "mmproj-F16.gguf"))
check("…Gemma 4's prompts, system prompt, formats and sampling (its card gives the same: 1.0 / 0.95 / 64)",
      tc.request_settings(tc.Options(captioner="gemma4opus")) == tc.request_settings(tc.Options(captioner="gemma4"))
      and OPUS.system_prompt == tc.GEMMA_SYSTEM_PROMPT and OPUS.formats == C["gemma4"].formats and OPUS.tag_hints
      and all(tc.default_template(f, "gemma4opus") == tc.GEMMA_PROMPTS[f] for f in ("short", "long")))
check("…loaded with GPU layers 'auto' (18.7 GB is more than most cards hold); the others keep 'all'",
      {k: c.gpu_layers for k, c in C.items() if c.kind == "vlm"} == {"toriigate": "all", "joycaption": "all", "gemma4": "all", "gemma4opus": "auto"}
      and tc.server_gpu_layers(tc.ServerConfig(), OPUS) == "auto" and tc.server_gpu_layers(tc.ServerConfig(), C["gemma4"]) == "all")
check("…unless you fill GPU layers in yourself", tc.server_gpu_layers(tc.ServerConfig(gpu_layers=" 30 "), OPUS) == "30"
      and tc.server_gpu_layers(tc.ServerConfig(gpu_layers="all"), OPUS) == "all" and tc.ServerConfig().gpu_layers == "")
check("…and given three times as long for a caption; your own time limit replaces any model's",
      (tc.request_timeout(tc.Options(captioner="gemma4opus")), tc.request_timeout(tc.Options(captioner="gemma4")), tc.request_timeout(tc.Options()))
      == (1800.0, 600.0, 600.0) and tc.request_timeout(tc.Options(captioner="gemma4opus", timeout=90)) == 90.0)
cmd = tc.LlamaServer("llama-server", Path("m.gguf"), Path("mm.gguf"), tc.server_gpu_layers(tc.ServerConfig(), OPUS)).command()
check("llama-server's command for it: -ngl auto, and thinking switched off as for every model",
      cmd[cmd.index("-ngl") + 1] == "auto" and cmd[cmd.index("--reasoning") + 1] == "off", cmd)
check("your own temperature and token limit replace the model's; its other sampling settings stay",
      tc.request_settings(tc.Options(captioner="gemma4", temperature=0.2, max_tokens=900)) ==
      {"max_tokens": 900, "temperature": 0.2, "top_p": 0.95, "top_k": 64}
      and tc.request_settings(tc.Options(temperature=0.0))["temperature"] == 0.0)
cfg = tc.ServerConfig()
check("model files: the chosen model's own unless you fill the fields in",
      tc.server_files(cfg, C["joycaption"])[1] == "Llama-Joycaption-Beta-One-Hf-Llava-Q4_K.gguf"
      and tc.server_files(tc.ServerConfig(model="Llama-Joycaption-Beta-One-Hf-Llava-Q8_0.gguf"), C["joycaption"]) ==
      ("concedo/llama-joycaption-beta-one-hf-llava-mmproj-gguf", "Llama-Joycaption-Beta-One-Hf-Llava-Q8_0.gguf",
       "llama-joycaption-beta-one-llava-mmproj-model-f16.gguf"))

# --- JoyCaption's prompts are its author's --------------------------------------------------------------------------------
check("JoyCaption prompts: the author's wordings (spot checks against the published list)",
      joy.PROMPTS["descriptive"] == ["Write a detailed description for this image.",
                                     "Write a detailed description for this image in {word_count} words or less.",
                                     "Write a {length} detailed description for this image."]
      and joy.PROMPTS["straightforward"][0].startswith("Write a straightforward caption for this image. Begin with the main subject and medium.")
      and joy.PROMPTS["straightforward"][0].endswith("without starting with “This image is…” or similar phrasing.")
      and joy.PROMPTS["booru-like-tags"][0] == "Write a list of Booru-like tags for this image."
      and joy.PROMPTS["danbooru-tags"][0].startswith("Generate only comma-separated Danbooru tags (lowercase_underscores).")
      and joy.NAME_OPTION == "If there is a person/character in the image you must refer to them as {name}."
      and joy.LENGTHS == ["any", "very short", "short", "medium-length", "long", "very long"])
check("…each caption type in its three wordings, and every one offered as a format",
      all(len(v) == 3 and "{word_count}" in v[1] and "{length}" in v[2] and "{" not in v[0] for v in joy.PROMPTS.values())
      and list(C["joycaption"].formats) == list(joy.PROMPTS) and C["joycaption"].default_format == "straightforward")
check("length: none → the plain wording; a length → that wording; a number → the word-count wording",
      tc.joycaption_prompt("descriptive") == "Write a detailed description for this image."
      and tc.joycaption_prompt("descriptive", "short") == "Write a short detailed description for this image."
      and tc.joycaption_prompt("descriptive", "60") == "Write a detailed description for this image in 60 words or less.")
try:
    tc.joycaption_prompt("descriptive", "tiny")
    refused = ""
except tc.CaptionError as e:
    refused = str(e)
check("a length it doesn't know is refused, with the ones it does", "unknown length 'tiny'" in refused and "medium-length" in refused, refused)

d = grabber()
index = tc.EmbeddedTagIndex(d)
jo = tc.Options(captioner="joycaption")
item, src = tc.grounding(d / "a03.jpg", index, jo)                       # one character: hatsune miku
q, note = tc.build_query(item, jo, "a03.jpg")
check("JoyCaption: its own prompt, the one known character through its own name instruction, and no tags",
      q == joy.PROMPTS["straightforward"][0] + " If there is a person/character in the image you must refer to them as hatsune miku."
      and note == "" and "long hair" not in q and not tc.uses_tag_hints(jo), q[-140:])
q2, _ = tc.build_query(item, tc.Options(captioner="joycaption", names="none"), "a03.jpg")
check("…'never name characters' leaves the name instruction out", q2 == joy.PROMPTS["straightforward"][0])
two = dict(item, characters=["hatsune miku", "kagamine rin"])
q3, note3 = tc.build_query(two, jo, "x.jpg")
check("…with two names known, none is given (the instruction takes one), and the log says so",
      q3 == joy.PROMPTS["straightforward"][0] and "takes one name; 2 are known" in note3, note3)
q4, _ = tc.build_query(item, tc.Options(captioner="joycaption", format="descriptive", length="very short", names="none"), "a03.jpg")
check("…format and length choose the wording", q4 == "Write a very short detailed description for this image.", q4)
q5, _ = tc.build_query(item, tc.Options(captioner="joycaption", format="long_thoughts", names="none"), "a03.jpg")
check("no format given means the model's default", tc.Options().format == "" and tc.format_of(tc.Options()) == "short"
      and tc.format_of(tc.Options(captioner="joycaption")) == "straightforward" and tc.format_of(tc.Options(captioner="kagami")) == "tags")
check("a format saved for another model means that model's default here", q5 == joy.PROMPTS["straightforward"][0]
      and tc.format_of(tc.Options(captioner="joycaption", format="long_thoughts")) == "straightforward"
      and tc.format_of(tc.Options(captioner="gemma4", format="long")) == "long" and tc.format_of(tc.Options(format="json")) == "json")
mine = "Describe it.{tags}{characters}"
q6, _ = tc.build_query(item, tc.Options(captioner="joycaption", prompt=mine), "a03.jpg")
check("your own prompt for JoyCaption: {tags} and {characters} are filled in, as plain sentences",
      q6.startswith("Describe it.\nBooru tags for this image, as hints") and "long hair" in q6
      and q6.endswith("Characters in the image: hatsune miku. Use these names.") and tc.uses_tag_hints(tc.Options(captioner="joycaption", prompt=mine)), q6)

# --- Gemma 4: TrainFlow's prompts -------------------------------------------------------------------------------------------
go = tc.Options(captioner="gemma4")
item, _ = tc.grounding(d / "a03.jpg", index, go)
q, note = tc.build_query(item, go, "a03.jpg")
check("Gemma 4: a training-caption prompt, the tags as hints that may be wrong, the known name to use",
      q.startswith("Write a caption for this image in 2 to 4 sentences.") and "Answer with the caption only." in q
      and "Booru tags for this image, as hints (they can be incomplete or wrong; use one only where it matches what you see): " in q
      and "long hair" in q and "1girl" in q and q.endswith("Characters in the image: hatsune miku. Use these names.")
      and "{" not in q and tc.uses_tag_hints(go), q)
check("…artist tags stay out unless asked for, as with ToriiGate", "kantoku" not in q
      and "kantoku" in tc.build_query(tc.grounding(d / "a03.jpg", index, tc.Options(captioner="gemma4", include_artists=True))[0],
                                      tc.Options(captioner="gemma4", include_artists=True), "a03.jpg")[0])
no_names = dict(item, characters=[])
check("…no name known: told not to name anyone; 'recognise' mode: only when certain; hints off: no tag section",
      tc.build_query(no_names, go, "x")[0].endswith("Do not name any character.")
      and tc.build_query(no_names, tc.Options(captioner="gemma4", names="recognize"), "x")[0].endswith("Name a character only if you recognise them with certainty.")
      and "Booru tags" not in tc.build_query(item, tc.Options(captioner="gemma4", use_tags=False), "x")[0])
check("…the long format asks for paragraphs", tc.build_query(item, tc.Options(captioner="gemma4", format="long"), "x")[0]
      .startswith("Write a detailed caption for this image in one or two paragraphs."))
check("the model's own prompt as a template, per model (📋 Load, --show-prompt)",
      tc.default_template("short", "gemma4") == tc.GEMMA_PROMPTS["short"] and tc.GEMMA_PROMPTS["short"].endswith("{tags}{characters}")
      and tc.default_template("descriptive", "joycaption", "long") == "Write a long detailed description for this image."
      and tc.default_template("short") == tc.default_template("short", "toriigate") and tc.default_template("short").endswith("{tags}{characters}"))

# --- what reaches the server, and which file is written ------------------------------------------------------------------------
port = tc.free_port()
rec = Path(tempfile.mkdtemp()) / "requests.jsonl"
proc = subprocess.Popen([sys.executable, str(FAKE), "--port", str(port)], stdout=subprocess.DEVNULL,
                        env=dict(os.environ, FAKE_LLAMA_MODE="normal", FAKE_LLAMA_LOAD="0", FAKE_LLAMA_RECORD=str(rec)))
url = f"http://127.0.0.1:{port}"
for _ in range(100):
    try:
        if httpx.get(f"{url}/health", timeout=1).status_code == 200:
            break
    except httpx.HTTPError:
        time.sleep(0.1)


def records():
    return [json.loads(line) for line in rec.read_text(encoding="utf-8").splitlines()] if rec.exists() else []


try:
    events = []
    session = tc.Session(tc.ServerConfig(mode="external", url=url), events.append)
    said = lambda: "\n".join(e.message for e in events if e.kind == "log")   # noqa: E731
    n_images = len(tc.list_images(d))
    s1 = session.caption_folder(d, tc.Options(captioner="joycaption"))
    r = records()
    check("JoyCaption run: a .joycaption.txt per image, nothing else written",
          s1["captioned"] == n_images and len(list(d.glob("*.joycaption.txt"))) == n_images
          and not list(d.glob("*.toriigate.txt")) and not list(d.glob("*.gemma4.txt")), (s1, sorted(p.name for p in d.glob("*.txt"))[:4]))
    check("…each request with JoyCaption's system prompt, temperature 0.6, top-p 0.9, 512 tokens, and its own prompt",
          all(x["system"] == "You are a helpful image captioner." and x["temperature"] == 0.6 and x["top_p"] == 0.9 and x["top_k"] is None
              and x["max_tokens"] == 512 and x["query"].startswith("Write a straightforward caption for this image.") for x in r), r[0])
    check("…the log says which file, and that this model's prompts have no place for tags",
          "to caption with joycaption → <name>.joycaption.txt" in said() and "have no place for tags, so the images' tags aren't sent" in said()
          and "No tag hints for" not in said() and "Tag hints:" not in said(), said()[:400])
    log_line = (d / tc.LOG_NAME).read_text(encoding="utf-8").splitlines()[0]
    check("…the per-image log names the model", "  joycaption  straightforward  " in log_line, log_line)
    events.clear()
    n_before = len(records())
    s2 = session.caption_folder(d, tc.Options(captioner="gemma4", format="long"))
    r = records()[n_before:]
    check("Gemma 4 run on the same folder: a .gemma4.txt per image; the JoyCaption files are no reason to skip",
          s2["captioned"] == n_images and s2["skipped"] == 0 and len(list(d.glob("*.gemma4.txt"))) == n_images, s2)
    check("…each request with TrainFlow's system prompt for it and Google's sampling settings",
          all(x["system"] == tc.GEMMA_SYSTEM_PROMPT and x["temperature"] == 1.0 and x["top_p"] == 0.95 and x["top_k"] == 64
              and x["max_tokens"] == 512 and x["query"].startswith("Write a detailed caption for this image") for x in r), r[0])
    check("…and the tags as hints in the prompt", any("Booru tags for this image, as hints" in x["query"] and "hatsune miku" in x["query"] for x in r)
          and "Tag hints: 13 from embedded tags" in said())
    events.clear()
    s3 = session.caption_folder(d, tc.Options(captioner="joycaption"))
    check("a second JoyCaption run skips what it has; overwrite is per model",
          s3["captioned"] == 0 and s3["skipped"] == n_images and f"{n_images} already have .joycaption.txt" in said(), s3)
    s4 = session.caption_folder(d, tc.Options())
    check("ToriiGate still writes .toriigate.txt, next to the other two", s4["captioned"] == n_images
          and all((d / f"a03{sfx}").exists() for sfx in (".toriigate.txt", ".joycaption.txt", ".gemma4.txt")))
    events.clear()
    session.caption_folder(d, tc.Options(captioner="joycaption", format="long_thoughts", overwrite=True), limit=1)
    check("a format this model doesn't have: said, and its default used", "'long_thoughts' isn't one of joycaption's formats: using 'straightforward'" in said())
    events.clear()
    n_before = len(records())
    s5 = session.caption_folder(d, tc.Options(captioner="gemma4opus"))
    r = records()[n_before:]
    check("the 31B distill on the same folder: a .gemma4opus.txt per image, next to the E4B's .gemma4.txt",
          s5["captioned"] == n_images and s5["skipped"] == 0 and len(list(d.glob("*.gemma4opus.txt"))) == n_images
          and len(list(d.glob("*.gemma4.txt"))) == n_images and "to caption with gemma4opus → <name>.gemma4opus.txt" in said(), (s5, said()[:300]))
    check("…asked as Gemma 4 is: the same system prompt, prompt and sampling, tags as hints",
          all(x["system"] == tc.GEMMA_SYSTEM_PROMPT and x["temperature"] == 1.0 and x["top_p"] == 0.95 and x["top_k"] == 64
              and x["max_tokens"] == 512 and x["query"].startswith("Write a caption for this image") for x in r)
          and any("Booru tags for this image, as hints" in x["query"] for x in r), r[0])
    check("…and every request to it switches thinking off (its chat template thinks by default); no other model's does",
          all(x["chat_template_kwargs"] == {"enable_thinking": False} for x in r)
          and all(x["chat_template_kwargs"] is None for x in records()[:n_before]), r[0])
    check("the tag captions were never touched", not list(d.glob("a0[1-9].txt")))
finally:
    proc.kill()


# --- a model that reasons: its thinking is never written as a caption -------------------------------------------------------
def one_run(mode, captioner):
    """Caption the Grabber folder with a server in this mode: (stats, folder, what was logged)."""
    port = tc.free_port()
    proc = subprocess.Popen([sys.executable, str(FAKE), "--port", str(port)], stdout=subprocess.DEVNULL,
                            env=dict(os.environ, FAKE_LLAMA_MODE=mode, FAKE_LLAMA_LOAD="0"))
    url = f"http://127.0.0.1:{port}"
    try:
        for _ in range(100):
            try:
                if httpx.get(f"{url}/health", timeout=1).status_code == 200:
                    break
            except httpx.HTTPError:
                time.sleep(0.1)
        d, events = grabber(), []
        stats = tc.Session(tc.ServerConfig(mode="external", url=url), events.append).caption_folder(d, tc.Options(captioner=captioner), limit=2)
        return stats, d, "\n".join(e.message for e in events)
    finally:
        proc.kill()


stats, d, said_all = one_run("channel", "gemma4opus")
texts = [f.read_text(encoding="utf-8") for f in d.glob("*.gemma4opus.txt")]
check("Gemma 4's empty thinking block in front of the answer (its larger models write one with thinking off): taken out",
      stats["captioned"] == 2 and len(texts) == 2 and all(t.startswith("A caption for a") and "channel" not in t for t in texts), texts)
stats, d, said_all = one_run("reasoning", "gemma4opus")
check("an answer that is only thinking: the image fails, nothing is written, and the message says why",
      stats["captioned"] == 0 and stats["failed"] == 2 and not list(d.glob("*.gemma4opus.txt"))
      and "answered with thinking only" in said_all and "--reasoning off" in said_all, said_all[-400:])
stats, d, said_all = one_run("reasoning_length", "gemma4opus")
check("…cut off while thinking: the message says to raise Max new tokens",
      stats["failed"] == 2 and "ran out of tokens while thinking — raise Max new tokens" in said_all, said_all[-400:])
stats, d, said_all = one_run("reasoning", "gemma4")
check("…the same for Gemma 4 E4B and JoyCaption: thoughts are not a caption",
      stats["failed"] == 2 and not list(d.glob("*.gemma4.txt")) and one_run("reasoning", "joycaption")[0]["failed"] == 2)
stats, d, said_all = one_run("reasoning", "toriigate")
check("…ToriiGate keeps its exception: its chat template can put the whole answer there",
      stats["captioned"] == 2 and all(f.read_text(encoding="utf-8").startswith("A caption") for f in d.glob("*.toriigate.txt")), stats)


# --- one model in llama-server at a time -----------------------------------------------------------------------------------
class FakeServer:
    started = []

    layers = []

    def __init__(self, exe, model, mmproj, gpu_layers="all", ctx=8192):
        self.model, self.mmproj, self.port, self.stopped = Path(model), Path(mmproj), 1234, False
        FakeServer.layers.append(gpu_layers)

    def start(self, stop_event=None):
        FakeServer.started.append((self.model.name, self.mmproj.name))
        return "http://127.0.0.1:1234"

    def alive(self):
        return not self.stopped

    def stop(self):
        self.stopped = True


real = (tc.LlamaServer, tc.model_file, tc.find_llama_server)
tc.LlamaServer, tc.model_file, tc.find_llama_server = FakeServer, (lambda repo, name, progress=None: Path(repo.replace("/", "__")) / name), (lambda: Path("llama-server"))
try:
    events = []
    session = tc.Session(tc.ServerConfig(keep_running=True), events.append)
    session.prepare(None, "joycaption")
    first = session.server
    session.prepare(None, "joycaption")
    check("the same model again: the loaded one is used", FakeServer.started == [("Llama-Joycaption-Beta-One-Hf-Llava-Q4_K.gguf",
                                                                                 "llama-joycaption-beta-one-llava-mmproj-model-f16.gguf")], FakeServer.started)
    session.prepare(None, "gemma4")
    check("another model: the first is stopped and the new one's files are loaded",
          first.stopped and FakeServer.started[-1] == ("gemma-4-E4B-it-Q4_0.gguf", "mmproj-gemma-4-E4B-it-BF16.gguf") and len(FakeServer.started) == 2,
          FakeServer.started)
    events.clear()
    session.prepare(None, "gemma4opus")
    said_now = "\n".join(e.message for e in events)
    check("the 31B distill: its two files, loaded with GPU layers 'auto' where the E4B got 'all', and the log says what that means",
          FakeServer.started[-1] == ("gemma-4-31B-it-Claude-Opus-Distill.q4_k_m.gguf", "mmproj-F16.gguf")
          and FakeServer.layers[-2:] == ["all", "auto"] and "GPU layers: auto" in said_now and "the rest on the CPU" in said_now, said_now)
    n = len(FakeServer.started)
    session.prepare(None, "gemma4opus")
    check("…asked for again: not loaded twice", len(FakeServer.started) == n)
    session.cfg.gpu_layers = "24"
    session.prepare(None, "gemma4opus")
    check("…another GPU layers setting: loaded again with it", len(FakeServer.started) == n + 1 and FakeServer.layers[-1] == "24")
    session.cfg.gpu_layers = ""
    session.prepare(None, "toriigate")
    check("…and back to ToriiGate's", FakeServer.started[-1] == ("ToriiGate-0.5_Q8_0.gguf", "mmproj_BF16.gguf") and FakeServer.layers[-1] == "all")
    try:
        session.prepare(None, "wd")
        refused = ""
    except tc.SetupError as e:
        refused = str(e)
    check("a tagger is never handed to llama-server", "tagger" in refused, refused)
finally:
    tc.LlamaServer, tc.model_file, tc.find_llama_server = real


# --- the two taggers ---------------------------------------------------------------------------------------------------------
class FakeTagger:
    made, calls = [], []

    def __init__(self, key, models_dir=None):
        self.spec, self.model, self.model_dir = tc.taggers.TAGGERS[key], None, Path("models") / tc.taggers.TAGGERS[key].folder
        self.files_there = True
        FakeTagger.made.append(self)

    def missing_files(self):
        return [] if self.files_there else [self.model_dir / self.spec.model_name]

    def ensure_files(self, progress=None):
        FakeTagger.calls.append("download")
        self.files_there = True
        return []

    def load_model(self):
        self.model = object()
        FakeTagger.calls.append(f"load {self.spec.key}")
        return "CPU (Slow Mode)"

    def predict(self, image, gen, char):
        FakeTagger.calls.append((self.spec.key, image.size, gen, char))
        return "" if image.size == (1, 1) else ("hatsune miku, 1girl, solo" if self.spec.has_characters else "1girl, solo")

    def unload_model(self):
        self.model = None
        FakeTagger.calls.append(f"unload {self.spec.key}")


check("the captioner has TrainFlow's taggers.py", tc.taggers is not None and set(tc.taggers.TAGGERS) == {"wd", "kagami"})
real_tagger = tc.taggers.OnnxTagger
tc.taggers.OnnxTagger = FakeTagger
try:
    d = grabber()
    (d / "a01.txt").write_text("my own tags", encoding="utf-8")
    Image.new("RGB", (1, 1)).save(d / "zz_dot.png")
    n_images = len(tc.list_images(d))
    events = []
    session = tc.Session(tc.ServerConfig(), events.append)
    said = lambda: "\n".join(e.message for e in events if e.kind == "log")   # noqa: E731
    s = session.caption_folder(d, tc.Options(captioner="kagami"))
    check("Kagami run: a .kagami.txt per image, tags as the trainer writes them", s["captioned"] == n_images - 1
          and (d / "a03.kagami.txt").read_text(encoding="utf-8") == "1girl, solo\n" and len(list(d.glob("*.kagami.txt"))) == n_images - 1, s)
    check("…the tag caption next to it is left alone", (d / "a01.txt").read_text(encoding="utf-8") == "my own tags" and not (d / "a03.txt").exists())
    check("…with the model's own threshold (0.37), loaded once, no llama-server involved",
          FakeTagger.calls[0] == "load kagami" and FakeTagger.calls.count("load kagami") == 1 and session.server is None
          and all(c[2] == 0.37 for c in FakeTagger.calls if isinstance(c, tuple)), FakeTagger.calls[:3])
    session.close()
    check("…and unloaded when the run's session is closed (the UI and the command line do that after a run)",
          FakeTagger.calls[-1] == "unload kagami" and session.tagger is None and "⏏ Tagger unloaded" in said())
    check("…a picture with no tag above the threshold is reported, not given an empty file",
          s["failed"] == 1 and "zz_dot.png: no tag reached the threshold (0.37)" in said() and not (d / "zz_dot.kagami.txt").exists(), said()[-300:])
    check("…the log says it has no character names, and nothing about tag hints or prompts",
          "Kagami-24k has general tags only: no character names." in said() and "hints" not in said().lower() and "prompt" not in said().lower(), said())
    log_line = (d / tc.LOG_NAME).read_text(encoding="utf-8").splitlines()[0]
    check("…the per-image log names the model and the threshold", "  kagami  tags  " in log_line and "(threshold 0.37)" in log_line and "hints" not in log_line, log_line)
    del FakeTagger.calls[:]
    events.clear()
    s = session.caption_folder(d, tc.Options(captioner="wd", general_threshold=0.5, character_threshold=0.9), limit=3)
    check("WD run: .wd.txt with the character first, your thresholds passed on",
          s["captioned"] == 3 and (d / "a01.wd.txt").read_text(encoding="utf-8") == "hatsune miku, 1girl, solo\n"
          and [c[2:] for c in FakeTagger.calls if isinstance(c, tuple)] == [(0.5, 0.9)] * 3 and "(threshold 0.5, characters 0.9)" in
          (d / tc.LOG_NAME).read_text(encoding="utf-8").splitlines()[-1], s)
    del FakeTagger.calls[:], FakeTagger.made[:]
    session2 = tc.Session(tc.ServerConfig(keep_running=True), events.append)
    made_missing = []

    class Missing(FakeTagger):
        def __init__(self, key, models_dir=None):
            super().__init__(key, models_dir)
            self.files_there = False
            made_missing.append(self)
    tc.taggers.OnnxTagger = Missing
    events.clear()
    session2.caption_folder(d, tc.Options(captioner="wd", overwrite=True), limit=1)
    check("a tagger that isn't on disk yet is downloaded first, and the log says from where",
          FakeTagger.calls[:2] == ["download", "load wd"] and "downloading it from huggingface.co/SmilingWolf/wd-eva02-large-tagger-v3" in said(), FakeTagger.calls[:3])
    check("'keep the model loaded' keeps the tagger too", session2.tagger is not None and "unload wd" not in FakeTagger.calls)
    session2.caption_folder(d, tc.Options(captioner="wd", overwrite=True), limit=1)
    check("…so a second run doesn't load it again", FakeTagger.calls.count("load wd") == 1)
    session2.caption_folder(d, tc.Options(captioner="kagami", overwrite=True), limit=1)
    check("…and the other tagger replaces it", "unload wd" in FakeTagger.calls and session2.tagger.spec.key == "kagami")
    session2.close(force=True)
    check("⏏ Unload frees it", session2.tagger is None and FakeTagger.calls[-1] == "unload kagami")
    res_dir = grabber()
    events.clear()
    tc.taggers.OnnxTagger = FakeTagger
    session3 = tc.Session(tc.ServerConfig(), events.append)
    session3.prepare_tagger("wd")
    res = session3.caption_one(res_dir / "a03.jpg", tc.Options(captioner="wd"), write=False)
    check("🔍 Try one image with a tagger: the tags, nothing written", res["text"] == "hatsune miku, 1girl, solo" and res["query"] == ""
          and not list(res_dir.glob("*.wd.txt")))
    session3.close(force=True)
finally:
    tc.taggers.OnnxTagger = real_tagger

missing_taggers, tc.taggers = tc.taggers, None
try:
    try:
        tc.Session(tc.ServerConfig()).caption_folder(grabber(), tc.Options(captioner="wd"))
        refused = ""
    except tc.SetupError as e:
        refused = str(e)
    check("the captioner copied out of the TrainFlow folder: the taggers say what they need", "taggers.py from the TrainFlow folder" in refused, refused)
finally:
    tc.taggers = missing_taggers

real_dir = os.environ.get("TF_TAGGER_MODELS")
if not real_dir:
    print("SKIP (real taggers through the captioner): set TF_TAGGER_MODELS to a folder holding wd-eva02-large-tagger-v3/ and kagami-24k/")
else:
    saved, tc.taggers.MODELS_DIR = tc.taggers.MODELS_DIR, Path(real_dir)
    try:
        d = grabber()
        events = []
        session = tc.Session(tc.ServerConfig(), events.append)
        for key in ("wd", "kagami"):
            summary = session.caption_folder(d, tc.Options(captioner=key), limit=3)
            files = sorted(d.glob(f"*{C[key].suffix}"))
            texts = [f.read_text(encoding="utf-8").strip() for f in files]
            check(f"REAL {key}: three pictures tagged by the real model through the captioner, into {C[key].suffix}",
                  summary["captioned"] == 3 and summary["failed"] == 0 and len(files) == 3
                  and all(len(t.split(", ")) >= 3 and "_" not in t.replace("^_^", "") for t in texts), texts)
    finally:
        tc.taggers.MODELS_DIR = saved

# --- command line ------------------------------------------------------------------------------------------------------------
def cli(*args):
    return subprocess.run([sys.executable, str(TOOL / "toriigate_captioner.py"), *args], capture_output=True, text=True,
                          encoding="utf-8", errors="replace", env=dict(os.environ, PYTHONIOENCODING="utf-8"))


d = grabber()
r = cli("--help")
check("--help lists the six models with their files and formats", all(f"{k}  →  <name>{c.suffix}" in r.stdout for k, c in C.items())
      and "straightforward" in r.stdout and "[default]" in r.stdout and "--captioner" in r.stdout, r.stdout[-600:])
r = cli(str(d), "--captioner", "joycaption", "--dry-run", "--limit", "2")
check("--captioner joycaption --dry-run: JoyCaption's prompt per image, tags marked as not sent",
      r.returncode == 0 and r.stdout.count("Write a straightforward caption for this image.") == 2 and "(hints: not sent)" in r.stdout, r.stdout[:300] + r.stderr[-300:])
r = cli(str(d), "--captioner", "gemma4", "--format", "long", "--dry-run", "--limit", "1")
check("--captioner gemma4 --dry-run: its prompt with the image's tags", r.returncode == 0 and "Write a detailed caption for this image" in r.stdout
      and "Booru tags for this image, as hints" in r.stdout and "(hints: embedded tags" in r.stdout, r.stdout[:300] + r.stderr[-300:])
r = cli("--captioner", "gemma4", "--show-prompt")
check("--show-prompt for Gemma 4: the template and system prompt", r.returncode == 0 and "{tags}{characters}" in r.stdout and tc.GEMMA_SYSTEM_PROMPT in r.stdout)
r = cli("--captioner", "joycaption", "--show-prompt", "--format", "descriptive", "--length", "40")
check("--show-prompt for JoyCaption with a word count", "Write a detailed description for this image in 40 words or less." in r.stdout
      and "You are a helpful image captioner." in r.stdout, r.stdout)
r = cli(str(d), "--captioner", "joycaption", "--format", "long_thoughts")
check("a format of another model is refused on the command line, with this model's", r.returncode == 2
      and "not one of joycaption's formats (straightforward, descriptive" in r.stderr, r.stderr[-300:])
r = cli(str(d), "--captioner", "joycaption", "--length", "enormous", "--dry-run")
check("an unknown --length is refused", r.returncode == 2 and "unknown length 'enormous'" in r.stderr, r.stderr[-200:])
r = cli(str(d), "--captioner", "kagami", "--dry-run", "--limit", "2")
check("--captioner kagami --dry-run: which file each image would get", r.returncode == 0 and "a01.jpg -> a01.kagami.txt" in r.stdout
      and "is a tagger" in r.stdout, r.stdout)
r = cli(str(d), "--dry-run", "--limit", "1")
check("no --captioner: ToriiGate, as before", r.returncode == 0 and "# Captioning format:" in r.stdout, r.stdout[:200])

# --- web UI helpers ------------------------------------------------------------------------------------------------------------
out = cui.captioner_changed("joycaption")
check("UI, choosing JoyCaption: its formats (default first chosen), the length box shown, the prompt boxes kept, its files",
      "`<name>.joycaption.txt`" in out[0] and out[1]["value"] == "straightforward" and [k for _, k in out[1]["choices"]] == list(joy.PROMPTS)
      and out[2]["visible"] is True and out[3]["visible"] is True and out[4]["visible"] is False
      and out[5]["value"] == C["joycaption"].repo and out[6]["value"] == C["joycaption"].model and out[7]["value"] == C["joycaption"].mmproj
      and out[9]["label"] == "Overwrite existing .joycaption.txt" and "0.6" in out[12]["label"] and "512" in out[13]["label"], out[:3])
out = cui.captioner_changed("kagami")
check("UI, choosing Kagami: the threshold boxes instead of the prompt and server boxes; no character threshold to set",
      out[2]["visible"] is False and out[3]["visible"] is False and out[4]["visible"] is True and out[1]["value"] == "tags"
      and "0.37" in out[10]["label"] and out[11]["interactive"] is False and out[5]["value"] == "" and out[9]["label"] == "Overwrite existing .kagami.txt", out[10])
out = cui.captioner_changed("wd")
check("UI, choosing WD: both thresholds", "0.35" in out[10]["label"] and out[11]["interactive"] is True)
out = cui.captioner_changed("toriigate")
check("UI, back to ToriiGate: its formats and files, no length box", out[1]["value"] == "short" and out[2]["visible"] is False
      and out[3]["visible"] is True and out[6]["value"] == "ToriiGate-0.5_Q8_0.gguf" and "0.5" in out[12]["label"] and "2048" in out[13]["label"])
out = cui.captioner_changed("gemma4opus")
check("UI, choosing the 31B distill: its file name, its files, Gemma's formats, and GPU layers set to auto",
      "`<name>.gemma4opus.txt`" in out[0] and "18.7 GB" in out[0] and out[1]["value"] == "short" and [k for _, k in out[1]["choices"]] == ["short", "long"]
      and (out[5]["value"], out[6]["value"], out[7]["value"]) == (OPUS.repo, OPUS.model, OPUS.mmproj) and out[8]["value"] == "auto"
      and out[9]["label"] == "Overwrite existing .gemma4opus.txt" and out[3]["visible"] is True, out[:2])
check("UI, choosing any other model: GPU layers back to all", all(cui.captioner_changed(k)[8]["value"] == "all" for k in ("toriigate", "joycaption", "gemma4")))
v = dict(cui.DEFAULTS, folder="x", captioner="gemma4opus", gpu_layers=None)
_, opts, cfg = cui.split_values([v[k] for k in cui.UI_KEYS])
check("UI: an emptied GPU layers box means the model's own", cfg.gpu_layers == "" and tc.server_gpu_layers(cfg, tc.captioner_of(opts)) == "auto"
      and cui.DEFAULTS["gpu_layers"] == "")
check("UI: 📋 Load gives the chosen model's prompt and system prompt",
      cui.load_prompt("long", "gemma4") == (tc.GEMMA_PROMPTS["long"], tc.GEMMA_SYSTEM_PROMPT)
      and cui.load_prompt("descriptive", "joycaption", "short") == ("Write a short detailed description for this image.", "You are a helpful image captioner.")
      and cui.load_prompt("long") == (tc.default_template("long"), tc.tg.system_prompt))
v = dict(cui.DEFAULTS, folder="x", captioner="gemma4", temperature="", max_tokens=None, general_threshold="", character_threshold=0.9, length="")
_, opts, cfg = cui.split_values([v[k] for k in cui.UI_KEYS])
check("UI: empty number boxes mean the model's own", (opts.temperature, opts.max_tokens, opts.general_threshold, opts.character_threshold, opts.length)
      == (None, None, None, 0.9, "any") and tc.request_settings(opts)["temperature"] == 1.0 and (cfg.repo, cfg.model, cfg.mmproj) == ("", "", ""))
check("UI defaults: no model files or sampling settings pinned", (cui.DEFAULTS["repo"], cui.DEFAULTS["model"], cui.DEFAULTS["temperature"],
                                                                    cui.DEFAULTS["max_tokens"], cui.DEFAULTS["captioner"]) == ("", "", None, None, "toriigate"))
old_settings = {"folder": "C:/ds", "format": "long", "temperature": 0.5, "max_tokens": 2048, "repo": "SleepVeryHard/ToriiGate-0.5_GGUF",
                "model": "ToriiGate-0.5_Q8_0.gguf", "mmproj": "mmproj_BF16.gguf", "characters": "mychar", "seed": 7}
cui.SETTINGS.write_text(json.dumps(old_settings), encoding="utf-8")
s = cui.load_settings()
check("settings saved by 1.18: ToriiGate's defaults that were stored as if chosen don't follow you to another model; your own choices stay",
      (s["temperature"], s["max_tokens"], s["repo"], s["model"], s["mmproj"]) == (None, None, "", "", "")
      and (s["folder"], s["format"], s["characters"], s["seed"], s["captioner"]) == ("C:/ds", "long", "mychar", 7, "toriigate"), s)
cui.SETTINGS.write_text(json.dumps(dict(old_settings, temperature=0.3, model="ToriiGate-0.5_Q4_K_L.gguf")), encoding="utf-8")
s = cui.load_settings()
check("…a temperature or model file you did change is kept", (s["temperature"], s["model"], s["repo"]) == (0.3, "ToriiGate-0.5_Q4_K_L.gguf", ""), s)
cui.SETTINGS.write_text(json.dumps(dict(old_settings, captioner="joycaption", temperature=0.5)), encoding="utf-8")
s = cui.load_settings()
check("settings saved by this version are read as they are", (s["captioner"], s["temperature"]) == ("joycaption", 0.5))
cui.SETTINGS.write_text(json.dumps({"captioner": "something else"}), encoding="utf-8")
check("an unknown model in the settings falls back to ToriiGate", cui.load_settings()["captioner"] == "toriigate")
finish()
