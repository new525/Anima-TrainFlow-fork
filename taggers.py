"""Danbooru taggers (ONNX) shared by the trainer's Auto-Caption (app.py) and the captioner (tools/toriigate-captioner).

Two models, both run with onnxruntime:

  wd      SmilingWolf/wd-eva02-large-tagger-v3   general + character tags       models/wd-eva02-large-tagger-v3/
  kagami  Redstonexs/kagami-24k                  general tags only (24,000)     models/kagami-24k/

Each model wants its own input, and feeding one the other's is not an error onnxruntime reports: the tags just get
quietly worse. So the two layouts are spelled out here from the models' own reference code:

  wd      SmilingWolf's ONNX: batch × height × width × channel, BGR, raw 0..255 values
  kagami  its predict.py:     batch × channel × height × width, BGR, values scaled to -1..1

Both: transparency on white, padded to a white square, resized to 448 (bicubic).

A model that isn't on disk yet is downloaded from Hugging Face into models/ the first time it's used."""
from __future__ import annotations

import csv
import gc
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

try:
    from embedded_tags import KAOMOJIS
except ImportError:      # used outside the TrainFlow folder: kaomoji tags then lose their underscores like other tags
    KAOMOJIS = []

HF_URL = "https://huggingface.co"
MODELS_DIR = Path(__file__).resolve().parent / "models"
SIDE = 448


@dataclass(frozen=True)
class TaggerSpec:
    key: str
    label: str                        # for dropdowns
    short: str                        # in sentences: "the WD tagger"
    repo: str
    folder: str                       # under models/
    files: Tuple[Tuple[str, str], ...]   # (path in the repo, file name on disk); the first is the model, the second the tag list
    channels_first: bool              # False: N×H×W×C. True: N×C×H×W
    unit_range: bool                  # False: 0..255. True: -1..1
    has_characters: bool
    general_threshold: float
    character_threshold: float
    note: str                         # one line for the user

    @property
    def model_name(self) -> str:
        return self.files[0][1]

    @property
    def tags_name(self) -> str:
        return self.files[1][1]


TAGGERS = {
    "wd": TaggerSpec(
        key="wd", label="WD EVA02-Large v3", short="WD tagger", repo="SmilingWolf/wd-eva02-large-tagger-v3", folder="wd-eva02-large-tagger-v3",
        files=(("model.onnx", "model.onnx"), ("selected_tags.csv", "selected_tags.csv")),
        channels_first=False, unit_range=False, has_characters=True, general_threshold=0.35, character_threshold=0.85,
        note="general and character tags (8,106 general, 2,751 character); 1.26 GB"),
    "kagami": TaggerSpec(
        key="kagami", label="Kagami-24k", short="Kagami tagger", repo="Redstonexs/kagami-24k", folder="kagami-24k",
        files=(("onnx/model_prob.onnx", "model_prob.onnx"), ("selected_tags.csv", "selected_tags.csv")),
        channels_first=True, unit_range=True, has_characters=False, general_threshold=0.37, character_threshold=0.85,
        note="general tags only, no character names (24,000 tags; its card suggests threshold 0.37, or 0.54 for fewer, "
             "surer tags); 0.66 GB"),
}
DEFAULT_TAGGER = "wd"


class TaggerError(RuntimeError):
    pass


def download(url: str, dest: Path, progress: Optional[Callable[[str, int, int], None]] = None) -> Path:
    """Stream url to dest through dest.part, resuming a partial download."""
    import httpx
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    if have:
        headers["Range"] = f"bytes={have}-"
    try:
        with httpx.stream("GET", url, headers=headers, follow_redirects=True, timeout=httpx.Timeout(60, read=300)) as r:
            if r.status_code == 416:            # the .part file is already the whole file
                os.replace(part, dest)
                return dest
            if r.status_code not in (200, 206):
                raise TaggerError(f"download failed ({r.status_code}): {url}")
            if r.status_code == 200:
                have = 0                        # the server ignored the range: start over
            total = have + int(r.headers.get("content-length") or 0)
            done, last = have, 0.0
            with open(part, "ab" if have else "wb") as f:
                for chunk in r.iter_bytes(1 << 20):
                    f.write(chunk)
                    done += len(chunk)
                    if progress and time.time() - last > 0.5:
                        progress(dest.name, done, total)
                        last = time.time()
    except httpx.HTTPError as e:
        raise TaggerError(f"download failed ({type(e).__name__}: {e}): {url}") from e
    if progress:
        progress(dest.name, done, total)
    os.replace(part, dest)
    return dest


def to_white_rgb(image: Image.Image) -> Image.Image:
    canvas = Image.new("RGBA", image.size, (255, 255, 255))
    canvas.alpha_composite(image.convert("RGBA"))
    return canvas.convert("RGB")


def pad_square(image: Image.Image) -> Image.Image:
    side = max(image.size)
    if image.size == (side, side):
        return image
    padded = Image.new("RGB", (side, side), (255, 255, 255))
    padded.paste(image, ((side - image.size[0]) // 2, (side - image.size[1]) // 2))
    return padded


class OnnxTagger:
    def __init__(self, spec: TaggerSpec | str = DEFAULT_TAGGER, models_dir: Optional[Path] = None):
        self.spec = TAGGERS[spec] if isinstance(spec, str) else spec
        self.model_dir = Path(models_dir or MODELS_DIR) / self.spec.folder
        self.model = None
        self.tag_names: List[str] = []
        self.general_indexes: List[int] = []
        self.character_indexes: List[int] = []
        self.kaomojis = KAOMOJIS

    # --- files
    @property
    def model_path(self) -> Path:
        return self.model_dir / self.spec.model_name

    @property
    def csv_path(self) -> Path:
        return self.model_dir / self.spec.tags_name

    def missing_files(self) -> List[Path]:
        return [self.model_dir / local for _, local in self.spec.files if not (self.model_dir / local).is_file()]

    def ensure_files(self, progress: Optional[Callable[[str, int, int], None]] = None) -> List[Path]:
        """Download what isn't in models/<folder>/ yet. Returns the files that were fetched."""
        fetched = []
        for remote, local in self.spec.files:
            dest = self.model_dir / local
            if not dest.is_file():
                download(f"{HF_URL}/{self.spec.repo}/resolve/main/{remote}", dest, progress)
                fetched.append(dest)
        return fetched

    # --- model
    def read_tags(self) -> None:
        names, general, character = [], [], []
        with open(self.csv_path, encoding="utf-8", newline="") as f:
            for i, row in enumerate(csv.DictReader(f)):
                name = row["name"]
                names.append(name if name in self.kaomojis else name.replace("_", " "))
                category = str(row.get("category", "0")).strip()
                if category == "0":
                    general.append(i)
                elif category == "4":
                    character.append(i)
        self.tag_names, self.general_indexes, self.character_indexes = names, general, character

    def load_model(self, prefer_gpu: bool = True) -> str:
        if self.model is not None:
            return "Already loaded"
        missing = self.missing_files()
        if missing:
            raise FileNotFoundError(f"{self.spec.label}: not found: " + ", ".join(str(m) for m in missing))
        import onnxruntime as rt
        self.read_tags()
        providers: list = ["CPUExecutionProvider"]
        if prefer_gpu:
            providers.insert(0, ("CUDAExecutionProvider", {"device_id": 0, "arena_extend_strategy": "kNextPowerOfTwo",
                                                           "cudnn_conv_algo_search": "EXHAUSTIVE",
                                                           "do_copy_in_default_stream": True}))
        self.model = rt.InferenceSession(str(self.model_path), providers=providers)
        self._input = self.model.get_inputs()[0].name
        self._output = self.model.get_outputs()[0].name
        return "GPU (CUDA)" if "CUDA" in self.model.get_providers()[0] else "CPU (Slow Mode)"

    def unload_model(self) -> None:
        if self.model is not None:
            del self.model
            self.model = None
            gc.collect()
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:  # noqa: BLE001  (no torch here, or a stand-in)
                pass

    # --- tagging
    def preprocess(self, image: Image.Image) -> np.ndarray:
        square = pad_square(to_white_rgb(image))
        if square.size != (SIDE, SIDE):
            square = square.resize((SIDE, SIDE), Image.BICUBIC)
        x = np.asarray(square, dtype=np.float32)            # H×W×C, RGB, 0..255
        if self.spec.unit_range:
            x = (x / 255.0 - 0.5) / 0.5
        x = x[:, :, ::-1]                                   # RGB -> BGR
        if self.spec.channels_first:
            x = x.transpose(2, 0, 1)
        return np.ascontiguousarray(x)[None]

    def probabilities(self, image: Image.Image) -> np.ndarray:
        name = getattr(self, "_input", None) or self.model.get_inputs()[0].name
        out = self.model.run(None, {name: self.preprocess(image)})[0][0]
        if getattr(self, "_output", "") == "logits":        # a model file that hasn't the sigmoid built in
            out = 1.0 / (1.0 + np.exp(-out.astype(np.float64)))
        return out

    def tags(self, image: Image.Image, gen_thresh: float, char_thresh: float) -> Tuple[List[str], List[str]]:
        """(character tags, general tags most confident first) above the thresholds."""
        preds = self.probabilities(image)
        n = len(preds)
        general = sorted((i for i in self.general_indexes if i < n and preds[i] > gen_thresh), key=lambda i: -preds[i])
        chars = [i for i in self.character_indexes if i < n and preds[i] > char_thresh]
        return [self.tag_names[i] for i in chars], [self.tag_names[i] for i in general]

    def predict(self, image: Image.Image, gen_thresh: float, char_thresh: float) -> str:
        """The caption: character tags, then general tags. Parentheses stay plain, e.g. "hatsune miku (cosplay)":
        sd-scripts feeds captions to the text encoder verbatim, and Forge/ComfyUI turn a prompt's \\( back into (
        before encoding, so a \\( in a caption would train on backslashes that never reach the model."""
        chars, general = self.tags(image, gen_thresh, char_thresh)
        return ", ".join(chars + general)


def choices() -> Sequence[Tuple[str, str]]:
    """(label, key) for a dropdown."""
    return [(f"{s.label} — {s.note}", s.key) for s in TAGGERS.values()]
