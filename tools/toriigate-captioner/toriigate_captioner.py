"""Captioner: captions for a folder of images, from the model you choose. Each model writes to its own file next to
the image, so several can be kept side by side; the tag captions (<name>.txt) are never touched.

  toriigate   <name>.toriigate.txt    ToriiGate 0.5 (Minthy/ToriiGate-0.5, a Qwen3.5-4B fine-tune for anime art, MIT)
  joycaption  <name>.joycaption.txt   JoyCaption Beta One (fancyfeast, Llama 3.1 8B + SigLIP2; photos and art alike)
  gemma4      <name>.gemma4.txt       Gemma 4 E4B (Google, Apache-2.0; a general model that follows your instructions)
  gemma4opus  <name>.gemma4opus.txt   Gemma 4 31B fine-tuned on Claude Opus reasoning (TeichAI, Apache-2.0; 18.7 GB)
  wd          <name>.wd.txt           WD EVA02-Large tagger v3 (SmilingWolf; Danbooru tags, general + character)
  kagami      <name>.kagami.txt       Kagami-24k tagger (Redstonexs; Danbooru tags, general only)

The first four are vision-language models and run in llama.cpp's llama-server from GGUF builds; the two taggers
run in onnxruntime through TrainFlow's taggers.py, from the same files the trainer's Auto-Caption uses.

ToriiGate: prompts come from the model's own scripts/prompts.py (bundled unmodified as prompts.py), and requests
follow its reference script (scripts/caption_distributed.py): image scaled to at most 1 megapixel and sent as JPEG
quality 95, the image before the text, temperature 0.5, up to 2048 new tokens. Booru tags and character names are
given to the model as grounding, which its card recommends for correct names: from tags embedded by Grabber
(character:/artist:/copyright: namespaces tell which is which), otherwise from the image's tag caption (.txt),
and/or names you type in.

JoyCaption: the prompts are the ones its author lists (joycaption_prompts.py, copied unchanged), with the model
card's system prompt, temperature 0.6, top-p 0.9 and 512 new tokens. Its card says it "is not a general instruction
follower", so tags are not sent to it; one known character name is, through its own "refer to them as" instruction.

Gemma 4: a general model with no captioning prompt of its own. The prompts here are TrainFlow's (GEMMA_PROMPTS),
written for training captions; tags and names are passed as hints. Google's recommended sampling is used
(temperature 1.0, top-p 0.95, top-k 64).

Gemma 4 31B Opus distill (TeichAI/gemma-4-31B-it-Claude-Opus-Distill-GGUF, Q4_K_M): the 31B Gemma 4 fine-tuned on
reasoning traces. Same prompts and sampling as Gemma 4 (its card gives the same sampling). Its 18.7 GB don't fit
most cards, so it is loaded with -ngl auto: llama.cpp puts as many layers on the GPU as fit and runs the rest on
the CPU. Its chat template thinks unless told otherwise; llama-server is started with --reasoning off (as for
every model here) and each request says so too, and an answer that is only thinking is an error, not a caption.

The prompt can be replaced with your own: a template in which {tags} and {characters} stand for the image's tag
section and character section. For ToriiGate those are exactly what prompts.py writes; the model's own prompt for a
format, as a template, is default_template(format), and filled in it is byte for byte what prompts.py makes. Its
model card discourages changing the prompts, so check an edit on a few images first.

Command line:  python toriigate_captioner.py <folder> [options]      (python toriigate_captioner.py --help)
Web UI:        python captioner_ui.py
"""
from __future__ import annotations

import argparse
import base64
import copy
import io
import os
import random
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
# The portable Python's ._pth file keeps the script's folder off sys.path.
for _p in (str(HERE), str(REPO)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import httpx  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402

import prompts as tg  # noqa: E402  (ToriiGate's official prompts, unmodified)
import joycaption_prompts as joy  # noqa: E402  (JoyCaption's official prompts, unmodified)

try:
    from embedded_tags import KAOMOJIS, NL_CAPTION_SUFFIX, EmbeddedTagIndex, namespaced_tags  # TrainFlow's reader
except ImportError:  # the captioner copied out of the TrainFlow folder: no embedded tags, .txt captions still work
    EmbeddedTagIndex = None
    KAOMOJIS = []
    NL_CAPTION_SUFFIX = ".toriigate.txt"

    def namespaced_tags(items):
        return [("general", t) for t in items]
# Which file each model writes: TrainFlow's caption_files.py is the list the trainer goes by.
SUFFIXES = {"toriigate": ".toriigate.txt", "joycaption": ".joycaption.txt", "gemma4": ".gemma4.txt",
            "gemma4opus": ".gemma4opus.txt", "wd": ".wd.txt", "kagami": ".kagami.txt"}
try:
    import caption_files
    assert all(caption_files.KIND[k].suffix == v for k, v in SUFFIXES.items()), "caption_files.py disagrees"
except ImportError:   # the captioner copied out of the TrainFlow folder
    caption_files = None
try:
    import taggers  # TrainFlow's ONNX taggers (WD, Kagami), shared with the trainer's Auto-Caption
except ImportError:   # copied out of the TrainFlow folder, or onnxruntime/numpy missing: the two taggers can't run
    taggers = None
try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except ImportError:
    pass
try:
    import pillow_jxl  # noqa: F401
except ImportError:
    pass

VERSION = "1.3"
# --- llama.cpp: a pinned release (its flags are what this file uses), Windows CUDA 12.4 build (runs on Turing+)
LLAMA_CPP_TAG = "b12211"
LLAMA_CPP_ASSETS = (f"llama-{LLAMA_CPP_TAG}-bin-win-cuda-12.4-x64.zip", "cudart-llama-bin-win-cuda-12.4-x64.zip")
LLAMA_CPP_URL = "https://github.com/ggml-org/llama.cpp/releases/download/{tag}/{asset}"
# --- ToriiGate: GGUF build listed on the model card (llama.cpp needs the text model and the vision projector, mmproj)
MODEL_REPO = "SleepVeryHard/ToriiGate-0.5_GGUF"
MODEL_FILE = "ToriiGate-0.5_Q8_0.gguf"
MMPROJ_FILE = "mmproj_BF16.gguf"
HF_URL = "https://huggingface.co"
RUNTIME = HERE / "runtime"
MODELS = HERE / "models"
# --- request settings from ToriiGate's reference script (the image handling is used for every model)
MAX_PIXELS = 1_000_000
JPEG_QUALITY = 95
TEMPERATURE = 0.5
MAX_TOKENS = 2048

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".avif", ".jxl", ".heic", ".heif", ".hif", ".tif", ".tiff"}
LOG_NAME = "toriigate_captions.log"
HINT_PROBE = 20           # images looked at before a run to warn that none of them has tag hints
FORMATS = list(tg.prompts_b)             # ToriiGate's
FORMAT_NOTES = {
    "short": "a few sentences covering the main things — the best fit for training captions",
    "long": "2 to 5 vivid paragraphs (long: with tags it can pass Anima's 512-token caption limit)",
    "chroma-style": "summary, numbered parts, Midjourney-style summary, commission request",
    "json": "JSON: each character, background, effects, texts, atmosphere",
    "min_structured_json": "short JSON with tag-like phrases",
    "min_structured_md": "markdown: thoughts about characters, key details, structured description (needs names)",
    "long_thoughts": "markdown in 6 parts, starting with reasoning about who is who (needs names)",
    "long_thoughts_v2": "reasoning, key details, long description, per character (needs names)",
    "json_comic": "JSON for comics: frame by frame",
    "md_comic": "markdown for comics: frame by frame (needs names)",
}
JOY_FORMAT_NOTES = {
    "straightforward": "concise and objective: subject and medium first, concrete details, no mood — the best fit for training captions",
    "descriptive": "a detailed description in a formal tone",
    "descriptive-casual": "a description in a casual tone (the author calls this one 'a bit weird')",
    "sd-prompt": "written like a Stable Diffusion prompt: natural language mixed with booru-like tags",
    "danbooru-tags": "comma-separated Danbooru tags, artist/copyright/character first",
    "booru-like-tags": "a list of booru-like tags, not limited to real booru tags",
}
# Gemma 4 has no captioning prompt of its own: these two are TrainFlow's, written for training captions. {tags} and
# {characters} are replaced for each image (see generic_sections); a part with nothing to say is left out.
GEMMA_SYSTEM_PROMPT = ("You write captions for images. The captions train a text-to-image model, so each one describes "
                       "only what is visible in the image, accurately, in plain English, with no commentary.")
GEMMA_PROMPTS = {
    "short": ("Write a caption for this image in 2 to 4 sentences. Start with the main subject. Cover who or what is "
              "shown, their appearance and clothing, the pose or action, the setting, and the medium or art style. "
              "State only what you can see. Do not mention what is absent, do not describe the image's quality or "
              "resolution, and do not begin with phrases like \"This image shows\" or \"The image depicts\". "
              "Answer with the caption only.\n" + "{tags}{characters}"),
    "long": ("Write a detailed caption for this image in one or two paragraphs. Start with the main subject. Describe "
             "each person or character (appearance, clothing, expression, pose, action), how they relate to each other, "
             "the setting and background, the composition and viewpoint, the lighting and colors, any visible text, "
             "and the medium or art style. State only what you can see. Do not mention what is absent, do not describe "
             "the image's quality or resolution, and do not begin with phrases like \"This image shows\" or \"The "
             "image depicts\". Answer with the caption only.\n" + "{tags}{characters}"),
}
GEMMA_FORMAT_NOTES = {"short": "2 to 4 sentences — the best fit for training captions", "long": "one or two detailed paragraphs"}
TAGGER_FORMAT_NOTES = {"tags": "comma-separated tags, the most confident first; character tags (WD only) lead"}


@dataclass(frozen=True)
class Captioner:
    """One of the models this tool can caption with."""
    key: str
    label: str
    kind: str                      # "vlm": runs in llama-server · "tagger": runs in onnxruntime through taggers.py
    formats: Dict[str, str]        # caption format -> one line about it
    default_format: str
    repo: str = ""                 # vlm: Hugging Face repo of the GGUF build …
    model: str = ""                # … its model file …
    mmproj: str = ""               # … and its vision projector
    system_prompt: str = ""
    temperature: float = 0.0
    max_tokens: int = 0
    sampling: Dict[str, float] = field(default_factory=dict)   # further request settings the model's makers give
    tag_hints: bool = False        # the model's own prompt has a place for the image's tags
    note: str = ""
    gpu_layers: str = "all"        # llama-server's -ngl. "auto": as many layers as fit, for a model larger than most cards
    timeout: float = 600.0         # seconds to wait for one caption
    answer_in_reasoning: bool = False   # its chat template can put the whole answer in the thinking part: use that
    thinking_off: bool = False     # its chat template thinks unless told not to: say so in every request as well

    @property
    def suffix(self) -> str:
        return SUFFIXES[self.key]


CAPTIONERS: Dict[str, Captioner] = {c.key: c for c in (
    Captioner("toriigate", "ToriiGate 0.5 — anime art; uses your tags and character names", "vlm",
              {k: FORMAT_NOTES.get(k, "") for k in FORMATS}, "short", MODEL_REPO, MODEL_FILE, MMPROJ_FILE,
              tg.system_prompt, TEMPERATURE, MAX_TOKENS, {}, True,
              "Qwen3.5-4B fine-tune for anime and booru art. 5.2 GB + 0.7 GB.", answer_in_reasoning=True),
    Captioner("joycaption", "JoyCaption Beta One — photos and art alike; its own fixed prompts", "vlm",
              JOY_FORMAT_NOTES, "straightforward", "concedo/llama-joycaption-beta-one-hf-llava-mmproj-gguf",
              "Llama-Joycaption-Beta-One-Hf-Llava-Q4_K.gguf", "llama-joycaption-beta-one-llava-mmproj-model-f16.gguf",
              joy.SYSTEM_PROMPT, joy.TEMPERATURE, joy.MAX_TOKENS, {"top_p": joy.TOP_P}, False,
              "Llama 3.1 8B + SigLIP2. 4.9 GB + 0.9 GB (Q8_0, 8.5 GB, is in the same repo). Tags aren't sent to it."),
    Captioner("gemma4", "Gemma 4 E4B — general model; follows the prompt you give it", "vlm",
              GEMMA_FORMAT_NOTES, "short", "ggml-org/gemma-4-E4B-it-GGUF", "gemma-4-E4B-it-Q4_0.gguf",
              "mmproj-gemma-4-E4B-it-BF16.gguf", GEMMA_SYSTEM_PROMPT, 1.0, 512, {"top_p": 0.95, "top_k": 64}, True,
              "Google's Gemma 4 E4B. 4.6 GB + 1.0 GB (Q8_0, 8.0 GB, is in the same repo). The prompts are TrainFlow's."),
    Captioner("gemma4opus", "Gemma 4 31B Opus distill — the large Gemma 4, fine-tuned on reasoning; 18.7 GB, slow", "vlm",
              GEMMA_FORMAT_NOTES, "short", "TeichAI/gemma-4-31B-it-Claude-Opus-Distill-GGUF",
              "gemma-4-31B-it-Claude-Opus-Distill.q4_k_m.gguf", "mmproj-F16.gguf", GEMMA_SYSTEM_PROMPT, 1.0, 512,
              {"top_p": 0.95, "top_k": 64}, True,
              "TeichAI's fine-tune of Gemma 4 31B on Claude Opus reasoning traces, Q4_K_M. **18.7 GB + 1.2 GB**: more than "
              "most cards hold, so *GPU layers* is `auto` (as many layers on the GPU as fit, the rest on the CPU from "
              "system RAM) and captions take longer. The prompts are TrainFlow's, the same as Gemma 4's.",
              gpu_layers="auto", timeout=1800.0, thinking_off=True),
    Captioner("wd", "WD EVA02-Large tagger v3 — Danbooru tags, with character names", "tagger",
              TAGGER_FORMAT_NOTES, "tags", note="The trainer's tagger. 1.26 GB, shared with the trainer (models/)."),
    Captioner("kagami", "Kagami-24k tagger — Danbooru tags, 24,000 general tags, no character names", "tagger",
              TAGGER_FORMAT_NOTES, "tags", note="0.66 GB, shared with the trainer (models/)."),
)}
DEFAULT_CAPTIONER = "toriigate"
GEMMA_MODELS = ("gemma4", "gemma4opus")     # these share GEMMA_PROMPTS and GEMMA_SYSTEM_PROMPT


def captioner_of(opts_or_key) -> Captioner:
    key = opts_or_key if isinstance(opts_or_key, str) else (getattr(opts_or_key, "captioner", "") or DEFAULT_CAPTIONER)
    if key not in CAPTIONERS:
        raise CaptionError(f"unknown model '{key}' (choose from: {', '.join(CAPTIONERS)})")
    return CAPTIONERS[key]


def format_of(opts) -> str:
    """The caption format in use: the one asked for if this model has it, else the model's default (a format saved
    for another model means nothing to this one)."""
    spec = captioner_of(opts)
    return opts.format if opts.format in spec.formats else spec.default_format


NAMES_MODES = {
    "known": "use the names given or found in Grabber tags; otherwise don't guess names",
    "recognize": "use the names given or found; otherwise let the model recognise characters",
    "none": "never name characters",
}
# Custom prompts: placeholders for the per-image parts of prompts.make_user_query's output
TAGS_SLOT, CHARS_SLOT = "{tags}", "{characters}"
_SLOTS = re.compile(r"\{tags\}|\{characters\}")
_FORMAT_HEAD = "# Captioning format:\n"
_CHARS_HEAD = "# Characters on picture:"
_THINK = re.compile(r"<think>.*?</think>\s*", re.S)
# Gemma 4's thinking block. Its larger models write an empty one even with thinking off (their card says so);
# llama-server normally takes it out, this is for a server that doesn't.
_CHANNEL = re.compile(r"<\|channel>thought\n.*?<channel\|>\s*", re.S)
_SCORE_TAG = re.compile(r"^score_\d+(?:_up)?$", re.I)


class CaptionError(RuntimeError):
    pass


class SetupError(RuntimeError):
    pass


@dataclass
class Options:
    captioner: str = DEFAULT_CAPTIONER   # see CAPTIONERS
    format: str = ""              # one of the chosen model's formats; empty or another model's: its default
    length: str = "any"           # JoyCaption: any / very short / short / medium-length / long / very long / a word count
    names: str = "known"          # see NAMES_MODES
    characters: str = ""          # comma-separated names used for every image (e.g. your trigger word)
    use_tags: bool = True         # give the image's booru tags as grounding
    tag_style: str = "plain"      # plain: "long hair, smile" / booru: "long_hair smile" (both supported by prompts.py)
    include_artists: bool = False
    overwrite: bool = False
    temperature: Optional[float] = None   # None: what the model's makers use (ToriiGate 0.5, JoyCaption 0.6, Gemma 4 1.0)
    max_tokens: Optional[int] = None      # None: the model's (ToriiGate 2048, JoyCaption and both Gemma 4 512)
    general_threshold: Optional[float] = None    # taggers. None: the model's (WD 0.35, Kagami 0.37)
    character_threshold: Optional[float] = None  # WD only. None: 0.85
    seed: int = -1                # -1: random each time
    timeout: Optional[float] = None       # seconds to wait for one caption. None: the model's (600; the 31B 1800)
    prompt: str = ""              # your own prompt template ({tags}, {characters}); empty: the model's own
    system_prompt: str = ""       # empty: the model's own


@dataclass
class ServerConfig:
    mode: str = "auto"            # auto: download + run llama.cpp / local: run llama_server / external: use url
    llama_server: str = ""
    url: str = ""
    repo: str = ""                # empty: the chosen model's own repo …
    model: str = ""               # … model file (a file in repo, or a path to a local .gguf) …
    mmproj: str = ""              # … and vision projector
    gpu_layers: str = ""          # all / auto (as many as fit) / a number. Empty: the model's own (all; the 31B auto)
    ctx: int = 8192
    keep_running: bool = False


# ======================================================================================================================
# Grounding and prompts
# ======================================================================================================================
def caption_path(image: Path, captioner="toriigate") -> Path:
    """Where a model's caption of an image goes: <name><that model's suffix>."""
    return image.with_name(image.stem + captioner_of(captioner).suffix)


def server_files(cfg: "ServerConfig", spec: Captioner) -> Tuple[str, str, str]:
    """(repo, model file, projector file) to load: the fields that were filled in, the model's own for the rest."""
    return (cfg.repo.strip() or spec.repo, cfg.model.strip() or spec.model, cfg.mmproj.strip() or spec.mmproj)


def server_gpu_layers(cfg: "ServerConfig", spec: Captioner) -> str:
    """llama-server's -ngl for this model: what was filled in, else the model's own."""
    return str(cfg.gpu_layers or "").strip() or spec.gpu_layers


def request_timeout(opts: "Options") -> float:
    return float(opts.timeout or captioner_of(opts).timeout)


def uses_tag_hints(opts: Options) -> bool:
    """Whether the image's tags go into this run's prompts."""
    spec = captioner_of(opts)
    if spec.kind != "vlm" or not opts.use_tags:
        return False
    return TAGS_SLOT in opts.prompt if opts.prompt.strip() else spec.tag_hints


def list_images(folder: Path) -> List[Path]:
    return sorted((f for f in Path(folder).iterdir()
                   if f.is_file() and f.suffix.lower() in IMAGE_EXTS and not f.name.startswith((".", "~"))),
                  key=lambda p: (p.name.lower(), p.name))


def _split_caption(text: str) -> List[str]:
    first = next((line for line in text.splitlines() if line.strip()), "")
    return [t.strip() for t in first.split(",") if t.strip()]


def _dedupe(seq):
    seen, out = set(), []
    for x in seq:
        k = x.lower()
        if k not in seen:
            seen.add(k)
            out.append(x)
    return out


def grounding(image: Path, index, opts: Options) -> Tuple[dict, str]:
    """The item dict prompts.make_user_query expects, and where its tags came from."""
    tags: List[str] = []
    chars: List[str] = []
    source = ""
    if index is not None:
        items, src = index.items_for(image)
        if items:
            for section, t in namespaced_tags(items):
                if section == "character":
                    chars.append(t)
                elif section == "artist":
                    if opts.include_artists:
                        tags.append(t)
                else:
                    tags.append(t)
            source = f"embedded tags ({src})"
    if not tags and not chars:
        txt = image.with_suffix(".txt")
        if txt.is_file():
            for t in _split_caption(txt.read_text(encoding="utf-8", errors="replace")):
                if t.startswith("@"):
                    if opts.include_artists:
                        tags.append(t[1:].strip())
                else:
                    tags.append(t)
            source = txt.name
    tags = [t for t in tags if not _SCORE_TAG.match(t)]
    given = [c.strip() for c in re.split(r"[,;\n]", opts.characters or "") if c.strip()]
    if given:
        chars = given
        source = (source + " + " if source else "") + "names given"

    def styled(t: str) -> str:
        t = re.sub(r"\s+", " ", t.strip())
        if t in KAOMOJIS or opts.tag_style != "booru":
            return t
        return t.replace(" ", "_")
    item = {"tags": _dedupe(styled(t) for t in tags), "characters": _dedupe(styled(c) for c in chars),
            # prompts.py reads these even when unused; its fallback is a string, so they must be real dicts
            "char_p_tags": {"chars": {}, "skins": {}}, "char_descr": {"chars": {}, "skins": {}}}
    return item, source


TAG_FIELDS = "XMP Subject/Keywords, IPTC Keywords or Windows keywords, in the image, its original in original_images/, or an .xmp sidecar"
NO_READER = "ℹ️ embedded_tags.py isn't next to the captioner (it lives in the TrainFlow folder), so tags embedded in the images can't be read; .txt captions still work."


def why_no_hints(image: Path, index) -> str:
    """One line saying what was looked at when an image has no tag hints at all (no embedded tags, no .txt)."""
    txt = f"no {image.stem}.txt"
    if index is None:
        return f"{txt} · embedded tags can't be read here (embedded_tags.py is missing)"
    return f"{index.explain(image)[1]} · {txt}"


def hint_report(folder: Path, opts: Options, limit: Optional[int] = None,
                stop_event: Optional[threading.Event] = None) -> List[str]:
    """Where each image's tag hints would come from, without loading the model: counts, and for images with none,
    what their files do carry. The answer to "why does the log say hints: none?"."""
    folder = Path(folder)
    images = list_images(folder)[: limit or None]
    if not images:
        return ["❌ No images in this folder."]
    index = EmbeddedTagIndex(folder) if EmbeddedTagIndex is not None else None
    embedded: dict = {}
    from_txt, names_only, bare, other = [], [], [], []
    for image in images:
        if stop_event is not None and stop_event.is_set():
            break
        item, source = grounding(image, index, opts)
        if source.startswith("embedded tags"):
            where = source[len("embedded tags ("):].split(")")[0] + (")" if "(original" in source else "")
            embedded[where] = embedded.get(where, 0) + 1
        elif item["tags"] or (source and not source.startswith("names given")):
            from_txt.append(image.name)
        else:
            if item["characters"]:
                names_only.append(image.name)
            kind, text = index.explain(image) if index is not None else ("bare", "")
            (other if kind == "other" else bare).append((image.name, text))

    def some(names, n=5):
        return ", ".join(names[:n]) + (f" … (+{len(names) - n})" if len(names) > n else "")
    n_embedded, n_none = sum(embedded.values()), len(bare) + len(other)
    out = [f"🔎 Tag hints for {len(images)} image(s) in {folder}: {n_embedded} from embedded tags, {len(from_txt)} from "
           f".txt captions, {n_none} with none"]
    if index is None:
        out.append(NO_READER)
    for where, n in sorted(embedded.items(), key=lambda kv: -kv[1]):
        out.append(f"   {n:>5} embedded: {where}")
    if from_txt:
        out.append(f"   {len(from_txt):>5} from their .txt caption, having no embedded tags: {some(from_txt)}")
    if bare:
        out.append(f"   {len(bare):>5} with no metadata at all, in the image or an original of it: {some([n for n, _ in bare])}")
        out.append(f"         e.g. {bare[0][1]}")
    if other:
        out.append(f"   {len(other):>5} with metadata, but no tags where they are read from: {some([n for n, _ in other])}")
        for name, text in other[:3]:
            out.append(f"         {text}")
    if n_none:
        out.append(f"   Tags are read from {TAG_FIELDS}.")
        if bare and not other and not n_embedded:
            out.append("   Nothing here carries any metadata, so the downloader didn't write tags into these files (or they "
                       "were re-saved since by something that drops metadata). With Grabber: exiftool has to be installed "
                       "where Grabber finds it, and the file's extension has to be in its Exiftool extension list "
                       "(by default jpg jpeg png gif mp4, so not webp).")
    if names_only:
        out.append(f"   {len(names_only)} of those still get the names you typed in.")
    if not opts.use_tags and (n_embedded or from_txt):
        out.append("   'Give the image's tags as hints' is off: tags aren't sent, only character names.")
    return out


def name_settings(item: dict, opts: Options) -> Tuple[bool, bool, str]:
    """(use_names, add_characters, note) for prompts.make_user_query."""
    fmt = format_of(opts)
    names_only = tg.prompts_names_only.get(fmt, False)
    has_names = bool(item["characters"])
    if opts.names == "none" and not names_only:
        return False, False, ""
    if has_names:
        return True, True, ("" if opts.names != "none" else
                            f"'{fmt}' only works with named characters, so the names are used anyway")
    if opts.names == "recognize" or names_only:
        return True, False, ("" if opts.names == "recognize" else
                             f"'{fmt}' needs named characters; none known, so the model is asked to recognise them")
    return False, False, ""


def default_template(fmt: str, captioner: str = "toriigate", length: str = "any") -> str:
    """The model's own prompt for a format, with its per-image parts as {tags} and {characters} where it has them."""
    spec = captioner_of(captioner)
    if spec.kind != "vlm":
        raise CaptionError(f"{spec.key} is a tagger: it has no prompt")
    if fmt not in spec.formats:
        fmt = spec.default_format
    if spec.key == "joycaption":
        return joycaption_prompt(fmt, length)
    if spec.key in GEMMA_MODELS:
        return GEMMA_PROMPTS[fmt]
    return _FORMAT_HEAD + tg.prompts_b[fmt] + "\n" + TAGS_SLOT + CHARS_SLOT


def joycaption_prompt(fmt: str, length: str = "any") -> str:
    """One of JoyCaption's own prompts: the plain wording, the one with a word count, or the one with a length."""
    plain, counted, sized = joy.PROMPTS[fmt]
    length = (str(length or "any")).strip().lower()
    if length == "any":
        return plain
    if length.isdigit():
        return counted.format(word_count=length)
    if length not in joy.LENGTHS:
        raise CaptionError(f"unknown length '{length}' (choose from: {', '.join(joy.LENGTHS)}, or a number of words)")
    return sized.format(length=length)


def spoken(tag: str, opts: Options) -> str:
    """A tag or name as it goes into a sentence: 'hatsune miku', not 'hatsune_miku' (prompts.py does this itself for
    ToriiGate). Kaomoji keep their underscores, and the booru tag style keeps everything as it is."""
    return tag if opts.tag_style == "booru" or tag in KAOMOJIS else tag.replace("_", " ")


def generic_sections(item: dict, opts: Options) -> Tuple[str, str]:
    """(tag section, character section) for models without prompts.py: plain sentences, each '' when it has nothing
    to say. The tags are hints, and said to be: a general model otherwise copies a wrong tag into the caption."""
    tags = ""
    if opts.use_tags and item["tags"]:
        tags = ("\nBooru tags for this image, as hints (they can be incomplete or wrong; use one only where it matches "
                "what you see): " + ", ".join(spoken(t, opts) for t in item["tags"]) + "\n")
    names = [spoken(c, opts) for c in item["characters"]] if opts.names != "none" else []
    if names:
        chars = f"\nCharacters in the image: {', '.join(names)}. Use these names.\n"
    elif opts.names == "recognize":
        chars = "\nName a character only if you recognise them with certainty.\n"
    else:
        chars = "\nDo not name any character.\n"
    return tags, chars


def prompt_sections(query: str, fmt: str) -> Tuple[str, str]:
    """Split prompts.make_user_query's output into (tag section, character section), as written. The first is ''
    when no tags were sent; the second is always there (it also says when names aren't to be guessed)."""
    head = _FORMAT_HEAD + tg.prompts_b[fmt] + "\n"
    if not query.startswith(head) or _CHARS_HEAD not in query:
        raise CaptionError("prompts.py's output isn't laid out as expected; is prompts.py the official file?")
    rest = query[len(head):]
    i = rest.index(_CHARS_HEAD)
    return rest[:i], rest[i:]


def custom_prompt_label(opts: Options) -> str:
    parts = [n for n, v in (("custom prompt", opts.prompt), ("custom system prompt", opts.system_prompt)) if v.strip()]
    return f" ({' + '.join(parts)})" if parts else ""


def prompt_warnings(opts: Options) -> List[str]:
    """Things about a custom prompt worth saying once before a run."""
    if not opts.prompt.strip() or captioner_of(opts).kind != "vlm":
        return []
    out = []
    if TAGS_SLOT not in opts.prompt and opts.use_tags:
        out.append(f"ℹ️ Your prompt has no {TAGS_SLOT}: the images' tags aren't sent.")
    if CHARS_SLOT not in opts.prompt:
        out.append(f"ℹ️ Your prompt has no {CHARS_SLOT}: character names (and 'don't guess names') aren't sent.")
    return out


def build_query(item: dict, opts: Options, key: str = "") -> Tuple[str, str]:
    """(user prompt, note). prompts.make_user_query shuffles the tags; seeding by the image's name keeps the prompt
    for an image the same from run to run. With a custom prompt, its {tags} and {characters} are replaced by the
    sections prompts.py wrote for this image."""
    spec = captioner_of(opts)
    if spec.kind != "vlm":
        return "", ""
    if spec.key != "toriigate":
        return build_generic_query(item, opts, spec)
    fmt = format_of(opts)
    use_names, add_chars, note = name_settings(item, opts)
    state = random.getstate()
    random.seed(key)
    try:
        query = tg.make_user_query(copy.deepcopy(item), fmt, use_names, opts.use_tags and bool(item["tags"]),
                                   add_chars, False, False, underscores_replace=(opts.tag_style != "booru"))
    finally:
        random.setstate(state)
    if opts.prompt.strip():
        sections = dict(zip((TAGS_SLOT, CHARS_SLOT), prompt_sections(query, fmt)))
        query = _SLOTS.sub(lambda m: sections[m.group(0)], opts.prompt)
    return query, note


def build_generic_query(item: dict, opts: Options, spec: Captioner) -> Tuple[str, str]:
    """(user prompt, note) for JoyCaption and Gemma 4."""
    fmt, note = format_of(opts), ""
    names = [spoken(c, opts) for c in item["characters"]] if opts.names != "none" else []
    if opts.prompt.strip():
        template = opts.prompt
    elif spec.key == "joycaption":
        template = joycaption_prompt(fmt, opts.length)
        # The author's own way to give a name. It is written for one, so it is only used with one.
        if len(names) == 1:
            template += " " + joy.NAME_OPTION.replace("{name}", names[0])
        elif len(names) > 1:
            note = f"JoyCaption's name instruction takes one name; {len(names)} are known, so none is given"
    else:
        template = GEMMA_PROMPTS[fmt]
    sections = dict(zip((TAGS_SLOT, CHARS_SLOT), generic_sections(item, opts)))
    return _SLOTS.sub(lambda m: sections[m.group(0)], template).rstrip("\n"), note


def encode_image(path: Path) -> Tuple[str, Tuple[int, int]]:
    """Upright RGB (transparency on white), at most MAX_PIXELS, JPEG -> base64, as the reference script sends it."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA", "PA") or (im.mode == "P" and "transparency" in im.info):
            rgba = im.convert("RGBA")
            im = Image.new("RGB", rgba.size, (255, 255, 255))
            im.paste(rgba, mask=rgba.getchannel("A"))
        else:
            im = im.convert("RGB")
        w, h = im.size
        if w * h > MAX_PIXELS:
            scale = (MAX_PIXELS / (w * h)) ** 0.5
            im = im.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=JPEG_QUALITY)
        return base64.b64encode(buf.getvalue()).decode("ascii"), im.size


def request_settings(opts: Options) -> dict:
    """Temperature, token limit and the model's further sampling settings: yours where given, else the model's."""
    spec = captioner_of(opts)
    out = {"max_tokens": int(opts.max_tokens or spec.max_tokens),
           "temperature": float(spec.temperature if opts.temperature is None else opts.temperature)}
    out.update(spec.sampling)
    return out


def request_caption(client: httpx.Client, base_url: str, image_b64: str, query: str, opts: Options) -> dict:
    spec = captioner_of(opts)
    payload = {
        "model": "toriigate",     # the alias llama-server is started with (see LlamaServer.command), whatever it serves
        "messages": [
            {"role": "system", "content": [{"type": "text", "text": opts.system_prompt if opts.system_prompt.strip()
                                                                    else spec.system_prompt}]},
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}},
                                         {"type": "text", "text": query}]},
        ],
        "stream": False, **request_settings(opts),
    }
    if spec.thinking_off:
        # llama-server reads this per request (the same switch as its --reasoning off), so a server of your own that
        # was started without that option doesn't let the model think its token limit away either.
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    if int(opts.seed) >= 0:
        payload["seed"] = int(opts.seed)
    try:
        r = client.post(f"{base_url.rstrip('/')}/v1/chat/completions", json=payload, timeout=request_timeout(opts))
    except httpx.TimeoutException as e:
        raise CaptionError(f"no answer within {request_timeout(opts):.0f} s") from e
    if r.status_code != 200:
        raise CaptionError(f"server answered {r.status_code}: {r.text[:300]}")
    data = r.json()
    choice = data["choices"][0]
    msg = choice.get("message") or {}
    text = msg.get("content") or ""
    text = _CHANNEL.sub("", _THINK.sub("", text)).strip()
    thinking = (msg.get("reasoning_content") or "").strip()
    if not text and thinking:
        if not spec.answer_in_reasoning:
            # A model that reasons (the 31B distill above all): its thoughts are not a caption to train on.
            raise CaptionError(f"the model answered with thinking only ({len(thinking)} characters) and no caption"
                               + (": it ran out of tokens while thinking — raise Max new tokens"
                                  if choice.get("finish_reason") == "length" else "")
                               + ". Thinking is switched off in the llama-server this tool starts (--reasoning off); "
                                 "a server of your own needs that option too.")
        text = thinking                   # a chat template that puts the whole answer in the thinking part
    if not text:
        raise CaptionError("the model returned an empty caption")
    return {"text": text, "finish_reason": choice.get("finish_reason"), "usage": data.get("usage") or {}}


def write_caption(image: Path, text: str, captioner="toriigate") -> Path:
    dest = caption_path(image, captioner)
    tmp = dest.with_name(dest.name + ".part")
    tmp.write_text(text.rstrip() + "\n", encoding="utf-8")
    os.replace(tmp, dest)
    return dest


# ======================================================================================================================
# Downloads
# ======================================================================================================================
def _hf_headers() -> dict:
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    return {"Authorization": f"Bearer {token}"} if token else {}


def download(url: str, dest: Path, progress: Optional[Callable[[str, int, int], None]] = None,
             headers: Optional[dict] = None) -> Path:
    """Stream url to dest through dest.part, resuming a partial download."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    hdrs = dict(headers or {})
    if have:
        hdrs["Range"] = f"bytes={have}-"
    with httpx.stream("GET", url, headers=hdrs, follow_redirects=True, timeout=httpx.Timeout(60, read=300)) as r:
        if r.status_code == 416:            # already complete
            os.replace(part, dest)
            return dest
        if r.status_code not in (200, 206):
            raise SetupError(f"download failed ({r.status_code}): {url}")
        if r.status_code == 200:
            have = 0                         # server ignored the range: start over
        total = have + int(r.headers.get("content-length") or 0)
        free = shutil.disk_usage(dest.parent).free
        if total - have > free:           # said before gigabytes are written, not when the disk runs full
            raise SetupError(f"not enough disk space for {dest.name}: {(total - have) / 1e9:.1f} GB still to download, "
                             f"{free / 1e9:.1f} GB free on the drive of {dest.parent}")
        with open(part, "ab" if have else "wb") as f:
            done, last = have, 0.0
            for chunk in r.iter_bytes(1 << 20):
                f.write(chunk)
                done += len(chunk)
                if progress and time.time() - last > 0.5:
                    progress(dest.name, done, total)
                    last = time.time()
    if progress:
        progress(dest.name, done, total)
    os.replace(part, dest)
    return dest


def list_repo_files(repo: str = MODEL_REPO) -> List[Tuple[str, int]]:
    """(file name, size in bytes) of the .gguf files in a Hugging Face model repo."""
    r = httpx.get(f"{HF_URL}/api/models/{repo}", params={"blobs": "true"}, headers=_hf_headers(),
                  follow_redirects=True, timeout=30)
    if r.status_code != 200:
        raise SetupError(f"couldn't list {repo} on Hugging Face ({r.status_code})")
    return sorted((s["rfilename"], int(s.get("size") or 0)) for s in r.json().get("siblings", [])
                  if s["rfilename"].lower().endswith(".gguf"))


def model_file(repo: str, name: str, progress=None) -> Path:
    """A local .gguf path: name itself if it's an existing file, else downloaded from repo into models/."""
    p = Path(name).expanduser()
    if p.is_file():
        return p
    dest = MODELS / repo.replace("/", "__") / name
    if dest.is_file():
        return dest
    return download(f"{HF_URL}/{repo}/resolve/main/{name}", dest, progress, _hf_headers())


def find_llama_server(folder: Path = RUNTIME / "llama.cpp", platform: Optional[str] = None) -> Optional[Path]:
    if not folder.is_dir():
        return None
    exe = "llama-server.exe" if (platform or os.name) == "nt" else "llama-server"
    return next(iter(sorted(folder.rglob(exe))), None)


def ensure_llama_server(progress=None, platform: Optional[str] = None, url_template: str = LLAMA_CPP_URL,
                        folder: Path = RUNTIME / "llama.cpp") -> Path:
    found = find_llama_server(folder, platform)
    if found:
        return found
    if (platform or os.name) != "nt":
        raise SetupError("The automatic llama.cpp download is the Windows CUDA build. Elsewhere, install llama.cpp "
                         "and choose 'local' with the path to llama-server.")
    downloads = folder.parent / "downloads"
    for asset in LLAMA_CPP_ASSETS:
        zpath = download(url_template.format(tag=LLAMA_CPP_TAG, asset=asset), downloads / asset, progress)
        with zipfile.ZipFile(zpath) as z:
            for info in z.infolist():   # no paths outside the folder
                target = (folder / info.filename).resolve()
                if folder.resolve() not in target.parents and target != folder.resolve():
                    raise SetupError(f"unexpected path in {asset}: {info.filename}")
            z.extractall(folder)
    found = find_llama_server(folder, platform)
    if not found:
        raise SetupError(f"llama-server wasn't in the llama.cpp {LLAMA_CPP_TAG} download")
    return found


# ======================================================================================================================
# llama-server
# ======================================================================================================================
def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class LlamaServer:
    """A llama-server process serving one model + vision projector on 127.0.0.1."""

    def __init__(self, exe, model: Path, mmproj: Path, gpu_layers: str = "all", ctx: int = 8192,
                 port: Optional[int] = None, log_path: Path = RUNTIME / "llama-server.log", extra: Sequence[str] = ()):
        self.cmd_prefix = list(exe) if isinstance(exe, (list, tuple)) else [str(exe)]
        self.model, self.mmproj = Path(model), Path(mmproj)
        self.gpu_layers, self.ctx, self.port = str(gpu_layers), int(ctx), port or free_port()
        self.log_path, self.extra = Path(log_path), list(extra)
        self.proc: Optional[subprocess.Popen] = None

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def command(self) -> List[str]:
        return self.cmd_prefix + ["-m", str(self.model), "--mmproj", str(self.mmproj), "-ngl", self.gpu_layers,
                                  "-c", str(self.ctx), "--host", "127.0.0.1", "--port", str(self.port),
                                  "--reasoning", "off",     # the answer goes to content, not a thinking block
                                  "--no-webui", "--alias", "toriigate", "-np", "1"] + self.extra

    def log_tail(self, n: int = 15) -> str:
        try:
            lines = self.log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            return ""
        return "\n".join(lines[-n:])

    def start(self, timeout: float = 900.0, stop_event: Optional[threading.Event] = None) -> str:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        with open(self.log_path, "w", encoding="utf-8") as log:
            self.proc = subprocess.Popen(self.command(), stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                         creationflags=flags)
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise SetupError(f"llama-server exited (code {self.proc.returncode}) while loading:\n{self.log_tail()}")
            if stop_event is not None and stop_event.is_set():
                self.stop()
                raise SetupError("stopped while the model was loading")
            try:
                if httpx.get(f"{self.url}/health", timeout=2).status_code == 200:
                    return self.url
            except httpx.HTTPError:
                pass
            time.sleep(0.5)
        self.stop()
        raise SetupError(f"llama-server wasn't ready after {timeout:.0f} s:\n{self.log_tail()}")

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(5)
        self.proc = None


# ======================================================================================================================
# A captioning session: server set-up + folder loop (used by the CLI and the web UI)
# ======================================================================================================================
@dataclass
class Event:
    kind: str                     # "log" | "progress" | "caption" | "done"
    message: str = ""
    done: int = 0
    total: int = 0
    image: str = ""
    caption: str = ""
    query: str = ""


class Session:
    def __init__(self, server: ServerConfig, emit: Callable[[Event], None] = lambda e: None):
        self.cfg = server
        self.emit = emit
        self.server: Optional[LlamaServer] = None
        self.base_url: Optional[str] = None
        self.loaded: Optional[Tuple[str, ...]] = None         # (repo, model, mmproj, GPU layers) the running server was started with
        self.tagger = None                                     # a loaded taggers.OnnxTagger, between images
        self.client = httpx.Client()

    def log(self, msg: str) -> None:
        self.emit(Event("log", msg))

    def _progress(self, name: str, done: int, total: int) -> None:
        pct = f"{100 * done / total:.0f}%" if total else ""
        self.emit(Event("progress", f"⬇ {name}: {done / 2**20:,.0f} / {total / 2**20:,.0f} MB {pct}", done, total))

    def prepare(self, stop_event: Optional[threading.Event] = None, captioner="toriigate") -> str:
        """Download what's missing, start llama-server with this model (or check the external one); returns its URL.
        A server that is running another model is stopped first."""
        spec = captioner_of(captioner)
        if spec.kind != "vlm":
            raise SetupError(f"{spec.key} is a tagger: it doesn't run in llama-server")
        cfg = self.cfg
        repo, model_name, mmproj_name = files = server_files(cfg, spec)
        layers = server_gpu_layers(cfg, spec)
        wanted = (*files, layers)
        # self.loaded is None for a server this session didn't start itself: it is taken as it is.
        if self.base_url and (self.server is None or self.server.alive()) and (cfg.mode == "external" or self.loaded in (None, wanted)):
            return self.base_url
        if self.server is not None:
            self.close(force=True)
        self.unload_tagger()
        if cfg.mode == "external":
            url = cfg.url.strip().rstrip("/")
            if not url:
                raise SetupError("no server URL given")
            try:
                ok = httpx.get(f"{url}/health", timeout=10).status_code == 200
            except httpx.HTTPError as e:
                raise SetupError(f"can't reach {url}: {e}") from e
            if not ok:
                raise SetupError(f"{url} isn't ready (its /health didn't answer 200)")
            self.base_url = url
            self.log(f"🔌 Using the server at {url}")
            return url
        if cfg.mode == "local":
            exe = Path(cfg.llama_server.strip().strip('"')).expanduser()
            if not exe.is_file():
                raise SetupError(f"llama-server not found: {exe}")
        else:
            exe = find_llama_server()
            if exe is None:
                self.log(f"⬇ Downloading llama.cpp {LLAMA_CPP_TAG} (Windows, CUDA 12.4)…")
                exe = ensure_llama_server(self._progress)
        self.log(f"📦 Model files ({spec.key}: {repo})…")
        model = model_file(repo, model_name, self._progress)
        mmproj = model_file(repo, mmproj_name, self._progress)
        self.server = LlamaServer(exe, model, mmproj, layers, cfg.ctx)
        self.log(f"🚀 Loading {model.name} + {mmproj.name} in llama-server (port {self.server.port}, GPU layers: {layers})…")
        if layers == "auto":
            self.log("ℹ️ GPU layers 'auto': llama.cpp puts as many layers on the GPU as fit in its free memory and runs "
                     "the rest on the CPU from system RAM. How it was split is in runtime/llama-server.log.")
        t0 = time.time()
        self.base_url = self.server.start(stop_event=stop_event)
        self.loaded = wanted
        self.log(f"✅ Model ready in {time.time() - t0:.0f} s")
        return self.base_url

    # --- the two taggers: no server, the model runs in this process (taggers.py, shared with the trainer)
    def prepare_tagger(self, captioner) -> str:
        spec = captioner_of(captioner)
        if taggers is None:
            raise SetupError("The taggers need taggers.py from the TrainFlow folder (two levels up from the captioner) and "
                             "its Python packages (onnxruntime, numpy); they weren't found.")
        if self.tagger is not None and self.tagger.spec.key == spec.key and self.tagger.model is not None:
            return "already loaded"
        self.unload_tagger()
        if self.server is not None:        # one model on the GPU at a time
            self.close(force=True)
        tagger = taggers.OnnxTagger(spec.key)
        if tagger.missing_files():
            self.log(f"⬇ {tagger.spec.label} isn't in {tagger.model_dir} yet: downloading it from "
                     f"huggingface.co/{tagger.spec.repo} …")
            try:
                tagger.ensure_files(self._progress)
            except taggers.TaggerError as e:
                raise SetupError(str(e)) from e
        try:
            mode = tagger.load_model()
        except Exception as e:  # noqa: BLE001  (onnxruntime's errors aren't one class)
            raise SetupError(f"couldn't load {tagger.spec.label}: {e}") from e
        self.tagger = tagger
        self.log(f"🚀 {tagger.spec.label} loaded using: {mode}")
        if not tagger.spec.has_characters:
            self.log(f"ℹ️ {tagger.spec.label} has general tags only: no character names.")
        return mode

    def unload_tagger(self) -> None:
        if self.tagger is not None:
            self.tagger.unload_model()
            self.tagger = None

    def tag_one(self, image: Path, opts: Options, write: bool = True) -> dict:
        spec = self.tagger.spec
        gen = spec.general_threshold if opts.general_threshold is None else float(opts.general_threshold)
        char = spec.character_threshold if opts.character_threshold is None else float(opts.character_threshold)
        t0 = time.time()
        with Image.open(image) as im:
            text = self.tagger.predict(ImageOps.exif_transpose(im), gen, char)     # tag what the picture shows
        if not text:
            raise CaptionError(f"no tag reached the threshold ({gen:g})")
        res = {"text": text, "finish_reason": "stop", "usage": {}, "seconds": time.time() - t0, "query": "",
               "note": f"threshold {gen:g}" + (f", characters {char:g}" if spec.has_characters else ""), "source": "",
               "item": {"tags": [], "characters": []}, "size": None}
        if write:
            res["path"] = write_caption(image, text, opts.captioner)
        return res

    def close(self, force: bool = False) -> None:
        if self.tagger is not None and (force or not self.cfg.keep_running):
            self.unload_tagger()
            self.log("⏏ Tagger unloaded")
        if self.server is not None and (force or not self.cfg.keep_running):
            self.server.stop()
            self.server, self.base_url, self.loaded = None, None, None
            self.log("⏏ Model unloaded")

    def caption_one(self, image: Path, opts: Options, index=None, write: bool = True) -> dict:
        if captioner_of(opts).kind == "tagger":
            return self.tag_one(image, opts, write)
        item, source = grounding(image, index, opts)
        query, note = build_query(item, opts, image.name)
        b64, size = encode_image(image)
        t0 = time.time()
        res = request_caption(self.client, self.base_url, b64, query, opts)
        res.update(seconds=time.time() - t0, query=query, note=note, source=source, item=item, size=size)
        if write:
            res["path"] = write_caption(image, res["text"], opts.captioner)
        return res

    def caption_folder(self, folder: Path, opts: Options, stop_event: Optional[threading.Event] = None,
                       limit: Optional[int] = None) -> dict:
        folder = Path(folder)
        spec = captioner_of(opts)
        is_tagger = spec.kind == "tagger"
        hints_used = uses_tag_hints(opts)
        fmt = format_of(opts)
        images = list_images(folder)
        todo = [im for im in images if opts.overwrite or not caption_path(im, spec.key).exists()]
        skipped = len(images) - len(todo)
        if limit and len(todo) > limit:
            todo = todo[:limit]
        summary = {"images": len(images), "captioned": 0, "skipped": skipped, "failed": 0, "stopped": False}
        if not images:
            self.log("❌ No images in this folder.")
            return summary
        self.log(f"🖼 {len(images)} image(s): {len(todo)} to caption with {spec.key} → <name>{spec.suffix}"
                 + (f" (limit {limit})" if limit and len(todo) == limit else "")
                 + (f", {skipped} already have {spec.suffix} (overwrite is off)" if skipped else ""))
        if not todo:
            return summary
        if opts.format and opts.format != fmt and not is_tagger:
            self.log(f"ℹ️ '{opts.format}' isn't one of {spec.key}'s formats: using '{fmt}'.")
        for w in prompt_warnings(opts):
            self.log(w)
        stop_event = stop_event or threading.Event()
        index = EmbeddedTagIndex(folder) if EmbeddedTagIndex is not None and not is_tagger else None
        if index is None and not is_tagger:
            self.log(NO_READER)
        if spec.kind == "vlm" and opts.use_tags and not hints_used and not opts.prompt.strip():
            self.log(f"ℹ️ {spec.key}'s own prompts have no place for tags, so the images' tags aren't sent"
                     + (" (a single known character name is)." if spec.key == "joycaption" and opts.names != "none" else "."))
        # Before the model loads: if the first images have no tag hints at all, say so and say what they do carry.
        probe = todo[:HINT_PROBE]
        probed = [grounding(im, index, opts)[0] for im in probe] if hints_used else []
        if probed and not any(item["tags"] or item["characters"] for item in probed):
            self.log(f"⚠️ No tag hints for {'any of the first ' + str(len(probe)) + ' images' if len(probe) > 1 else 'this image'}: "
                     f"the captions are written from the picture alone.")
            self.log(f"   {probe[0].name} — {why_no_hints(probe[0], index)}")
            self.log(f"   Tags are read from {TAG_FIELDS}. 🔎 Check hints lists every image.")
        if is_tagger:
            self.prepare_tagger(spec.key)
        else:
            self.prepare(stop_event, spec.key)
        log_file = folder / LOG_NAME
        t_start = time.time()
        hint_counts = {"embedded tags": 0, ".txt": 0, "none": 0}
        for n, image in enumerate(todo, start=1):
            if stop_event.is_set():
                summary["stopped"] = True
                self.log("⏹ Stopped.")
                break
            try:
                res = self.caption_one(image, opts, index)
            except (CaptionError, OSError, ValueError, KeyError, IndexError, TypeError) as e:
                summary["failed"] += 1
                self.log(f"❌ {image.name}: {e}")
                self._append_log(log_file, f"{image.name}  FAILED  {e}")
                if self.server is not None and not self.server.alive():
                    self.log(f"❌ llama-server stopped:\n{self.server.log_tail()}")
                    break
                continue
            except httpx.HTTPError as e:   # server gone
                summary["failed"] += 1
                self.log(f"❌ {image.name}: lost the server ({e}).")
                break
            summary["captioned"] += 1
            hint_counts["embedded tags" if res["source"].startswith("embedded tags") else
                        ".txt" if res["source"] and not res["source"].startswith("names given") else "none"] += 1
            tokens = res["usage"].get("completion_tokens")
            warn = " ⚠️ hit the token limit (caption may be cut off)" if res["finish_reason"] == "length" else ""
            self._append_log(log_file, f"{image.name}  " + ("" if spec.key == "toriigate" else f"{spec.key}  ")
                             + f"{fmt}{custom_prompt_label(opts)}  {res['seconds']:.1f}s"
                             + (f"  {tokens} tokens" if tokens else "")
                             + ("" if is_tagger else f"  hints: {res['source'] or 'none'}")
                             + (f"  ({res['note']})" if res["note"] else "") + warn)
            elapsed = time.time() - t_start
            eta = elapsed / n * (len(todo) - n)
            self.emit(Event("caption", f"✏️ {image.name} ({res['seconds']:.1f} s){warn}", n, len(todo),
                            str(image), res["text"], res["query"]))
            self.emit(Event("progress", f"{n}/{len(todo)} · about {eta / 60:.0f} min left" if n < len(todo) else
                            f"{n}/{len(todo)}", n, len(todo)))
        summary["hints"] = hint_counts
        self.log(f"🏁 Captioned {summary['captioned']}, skipped {summary['skipped']}, failed {summary['failed']}."
                 + (f" Tag hints: {hint_counts['embedded tags']} from embedded tags, {hint_counts['.txt']} from .txt, "
                    f"{hint_counts['none']} none." if summary["captioned"] and hints_used else "")
                 + f" Log: {log_file.name}")
        return summary

    @staticmethod
    def _append_log(path: Path, line: str) -> None:
        try:
            with open(path, "a", encoding="utf-8") as f:
                f.write(time.strftime("%Y-%m-%d %H:%M:%S  ") + line + "\n")
        except OSError:
            pass


# ======================================================================================================================
# Command line
# ======================================================================================================================
def parse_args(argv=None):
    formats = "\n".join(f"{spec.key}  →  <name>{spec.suffix}   ({spec.label.split(' — ')[0]})\n"
                        + "\n".join(f"  {k:20s} {v}" + ("  [default]" if k == spec.default_format else "")
                                    for k, v in spec.formats.items()) for spec in CAPTIONERS.values())
    ap = argparse.ArgumentParser(
        prog="toriigate_captioner",
        description="Captions for a folder of images, from the model you choose. Each model writes its own file next "
                    "to each image (<image>.toriigate.txt, <image>.joycaption.txt, …); <image>.txt is never touched.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="models and their formats:\n" + formats)
    ap.add_argument("folder", nargs="?", help="folder of images")
    g = ap.add_argument_group("captions")
    g.add_argument("--captioner", default=DEFAULT_CAPTIONER, choices=list(CAPTIONERS),
                   help="the model to caption with (default: toriigate); each writes its own file, see below")
    g.add_argument("--format", default="", help="one of the model's formats, listed below (default: the model's own default)")
    g.add_argument("--length", default="any", help="joycaption: " + ", ".join(joy.LENGTHS) + ", or a number of words")
    g.add_argument("--names", default="known", choices=list(NAMES_MODES), help="; ".join(f"{k}: {v}" for k, v in NAMES_MODES.items()))
    g.add_argument("--characters", default="", help="comma-separated names to use for every image (e.g. your trigger word)")
    g.add_argument("--no-tags", action="store_true", help="don't give the image's booru tags as hints")
    g.add_argument("--check-hints", action="store_true",
                   help="report where each image's tag hints would come from, and why some have none; loads nothing")
    g.add_argument("--tag-style", default="plain", choices=["plain", "booru"])
    g.add_argument("--include-artists", action="store_true", help="also pass artist tags as hints")
    g.add_argument("--overwrite", action="store_true", help="caption images that already have this model's caption file")
    g.add_argument("--limit", type=int, default=0, help="caption at most this many images")
    g.add_argument("--temperature", type=float, default=None, help="default: the model's (toriigate 0.5, joycaption 0.6, gemma4 and gemma4opus 1.0)")
    g.add_argument("--max-tokens", type=int, default=None, help="default: the model's (toriigate 2048, the others 512)")
    g.add_argument("--seed", type=int, default=-1)
    g.add_argument("--general-threshold", type=float, default=None, help="wd, kagami: keep tags above this (default: wd 0.35, kagami 0.37)")
    g.add_argument("--character-threshold", type=float, default=None, help="wd: keep character tags above this (default 0.85)")
    g.add_argument("--dry-run", action="store_true", help="print the prompt for each image; load nothing")
    p = ap.add_argument_group("your own prompt (ToriiGate's card discourages changing it, and JoyCaption only follows its "
                              "own prompts: try a few images first)")
    p.add_argument("--show-prompt", action="store_true",
                   help="print the model's own prompt for --format as a template, and its system prompt, then exit")
    p.add_argument("--prompt-file", default="",
                   help=f"use this prompt template instead: {TAGS_SLOT} and {CHARS_SLOT} are replaced by each "
                        "image's tag and character sections (start from --show-prompt)")
    p.add_argument("--system-prompt-file", default="", help="use this system prompt instead of the model's own")
    s = ap.add_argument_group("model and server (toriigate, joycaption, gemma4, gemma4opus)")
    s.add_argument("--server-url", default="", help="use an already running llama-server (or compatible) at this URL")
    s.add_argument("--llama-server", default="", help="path to llama-server to run (default: download llama.cpp on Windows)")
    s.add_argument("--repo", default="", help="Hugging Face repo of the GGUF build (default: the model's own)")
    s.add_argument("--model", default="", help="GGUF file in --repo, or a local path (default: the model's own)")
    s.add_argument("--mmproj", default="", help="vision projector file in --repo, or a local path (default: the model's own)")
    s.add_argument("--gpu-layers", default="", help="all, auto (as many as fit in the GPU's free memory) or a number "
                                                    "(default: the model's own: auto for gemma4opus, all for the rest)")
    s.add_argument("--timeout", type=float, default=None, help="seconds to wait for one caption (default: 600; gemma4opus 1800)")
    s.add_argument("--ctx", type=int, default=8192)
    s.add_argument("--download-only", action="store_true", help="download what --captioner needs, then exit")
    s.add_argument("--list-files", action="store_true", help="list the .gguf files in the model's repo and exit")
    a = ap.parse_args(argv)
    spec = CAPTIONERS[a.captioner]
    if a.format and a.format not in spec.formats:
        ap.error(f"--format {a.format}: not one of {a.captioner}'s formats ({', '.join(spec.formats)})")
    a.format = a.format or spec.default_format
    if a.captioner == "joycaption":
        try:
            joycaption_prompt(a.format, a.length)
        except CaptionError as e:
            ap.error(f"--length: {e}")
    return a


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):   # a Windows pipe/redirect defaults to the ANSI code page: no emoji
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    a = parse_args(argv)
    spec = CAPTIONERS[a.captioner]
    if a.show_prompt:
        if spec.kind != "vlm":
            print(f"{spec.key} is a tagger: it has no prompt.")
            return 0
        print(f"===== prompt template ({spec.key}, {a.format})\n{default_template(a.format, spec.key, a.length)}\n"
              f"===== system prompt\n{spec.system_prompt}")
        return 0
    try:
        prompt, system = (Path(f).read_text(encoding="utf-8-sig") if f else ""
                          for f in (a.prompt_file, a.system_prompt_file))
    except OSError as e:
        print(f"can't read {e.filename}: {e.strerror}")
        return 2
    opts = Options(captioner=a.captioner, format=a.format, length=a.length, names=a.names, characters=a.characters,
                   use_tags=not a.no_tags, tag_style=a.tag_style, include_artists=a.include_artists, overwrite=a.overwrite,
                   temperature=a.temperature, max_tokens=a.max_tokens, seed=a.seed, prompt=prompt, system_prompt=system,
                   general_threshold=a.general_threshold, character_threshold=a.character_threshold, timeout=a.timeout)
    cfg = ServerConfig(mode="external" if a.server_url else ("local" if a.llama_server else "auto"),
                       llama_server=a.llama_server, url=a.server_url, repo=a.repo, model=a.model, mmproj=a.mmproj,
                       gpu_layers=a.gpu_layers, ctx=a.ctx)

    def emit(e: Event):
        if e.kind == "progress" and e.message.startswith("⬇"):
            print("\r" + e.message, end="", flush=True)
        elif e.kind == "caption":
            print(f"[{e.done}/{e.total}] {Path(e.image).name}: {e.caption[:120].replace(chr(10), ' ')}…" if len(e.caption) > 120
                  else f"[{e.done}/{e.total}] {Path(e.image).name}: {e.caption}", flush=True)
        elif e.kind == "log":
            print(e.message, flush=True)

    if a.list_files:
        if spec.kind != "vlm":
            print(f"{spec.key} is a tagger: its files are fixed (see taggers.py).")
            return 0
        for name, size in list_repo_files(server_files(cfg, spec)[0]):
            print(f"{size / 2**30:6.2f} GB  {name}")
        return 0
    session = Session(cfg, emit)
    try:
        if a.download_only:
            if spec.kind == "tagger":
                if taggers is None:
                    raise SetupError("taggers.py (in the TrainFlow folder) or its packages weren't found")
                tagger = taggers.OnnxTagger(spec.key)
                tagger.ensure_files(session._progress)
                print("\n" + "\n".join(str(tagger.model_dir / local) for _, local in tagger.spec.files))
                return 0
            if cfg.mode == "auto":
                ensure_llama_server(session._progress)
            repo, model_name, mmproj_name = server_files(cfg, spec)
            for f in (model_name, mmproj_name):
                print("\n" + str(model_file(repo, f, session._progress)))
            return 0
        if not a.folder:
            print("give a folder of images (see --help)")
            return 2
        folder = Path(a.folder)
        if not folder.is_dir():
            print(f"not a folder: {folder}")
            return 2
        if a.check_hints:
            print("\n".join(hint_report(folder, opts, a.limit or None)))
            return 0
        if a.dry_run and spec.kind != "vlm":
            for image in list_images(folder)[: a.limit or None]:
                print(f"{image.name} -> {caption_path(image, spec.key).name}")
            print(f"{spec.key} is a tagger: there is no prompt to show.")
            return 0
        if a.dry_run:
            for w in prompt_warnings(opts):
                print(w)
            if opts.system_prompt.strip():
                print(f"===== system prompt\n{opts.system_prompt}")
            hints_used = uses_tag_hints(opts)
            index = EmbeddedTagIndex(folder) if EmbeddedTagIndex is not None else None
            for image in list_images(folder)[: a.limit or None]:
                item, source = grounding(image, index, opts)
                query, note = build_query(item, opts, image.name)
                print(f"===== {image.name}   (hints: {(source or 'none') if hints_used or source.endswith('names given') else 'not sent'})"
                      f"{'   ' + note if note else ''}"
                      + ("" if source or not hints_used else f"\n      [{why_no_hints(image, index)}]") + f"\n{query}")
            return 0
        stop = threading.Event()
        try:
            summary = session.caption_folder(folder, opts, stop, a.limit or None)
        except KeyboardInterrupt:
            stop.set()
            print("\ninterrupted")
            return 130
        return 0 if summary["failed"] == 0 else 1
    except SetupError as e:
        print(f"\n❌ {e}")
        return 3
    finally:
        session.close(force=True)


if __name__ == "__main__":
    sys.exit(main())
