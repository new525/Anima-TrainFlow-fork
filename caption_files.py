"""The caption files TrainFlow knows about: one kind per captioning model, each with its own file name ending.

    image.png
    image.txt             tags, the file Anima trains on (written by the trainer's Auto-Caption, or by you)
    image.toriigate.txt   ToriiGate 0.5      )
    image.joycaption.txt  JoyCaption          ) natural language, written by the captioner
    image.gemma4.txt      Gemma 4 E4B        )
    image.gemma4opus.txt  Gemma 4 31B, Opus distill )
    image.wd.txt          WD EVA02 tagger    ) tags, written by the captioner
    image.kagami.txt      Kagami-24k tagger  )

Shared by the trainer (app.py) and the captioner (tools/toriigate-captioner), so that both agree on which files
belong to an image: the dataset tools move, rename and set aside every one of them with its image, and a MOSS-Image
run can train on any of them."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple


@dataclass(frozen=True)
class CaptionKind:
    key: str
    suffix: str                 # what follows the image's name without its extension
    label: str                  # how the trainer's Caption Source lists it
    natural_language: bool      # True: the whole file is the caption. False: comma-separated tags, first line only
    name: str                   # the model, for messages


CAPTION_KINDS: Tuple[CaptionKind, ...] = (
    CaptionKind("toriigate", ".toriigate.txt", "ToriiGate (.toriigate.txt)", True, "ToriiGate"),
    CaptionKind("joycaption", ".joycaption.txt", "JoyCaption (.joycaption.txt)", True, "JoyCaption"),
    CaptionKind("gemma4", ".gemma4.txt", "Gemma 4 (.gemma4.txt)", True, "Gemma 4"),
    CaptionKind("gemma4opus", ".gemma4opus.txt", "Gemma 4 31B Opus distill (.gemma4opus.txt)", True,
                "Gemma 4 31B Opus distill"),
    CaptionKind("tags", ".txt", "Tags (.txt)", False, "tag"),
    CaptionKind("wd", ".wd.txt", "WD tagger (.wd.txt)", False, "WD tagger"),
    CaptionKind("kagami", ".kagami.txt", "Kagami tagger (.kagami.txt)", False, "Kagami tagger"),
)
KIND: Dict[str, CaptionKind] = {k.key: k for k in CAPTION_KINDS}
TAGS = KIND["tags"]
# Every kind but the plain .txt: files that ride along with an image and are never mistaken for its tag caption.
COMPANION_KINDS: Tuple[CaptionKind, ...] = tuple(k for k in CAPTION_KINDS if k.key != "tags")
COMPANION_SUFFIXES: Tuple[str, ...] = tuple(k.suffix for k in COMPANION_KINDS)


def caption_file(image: Path, kind: str) -> Path:
    """Where the caption of this kind for an image is kept."""
    image = Path(image)
    return image.with_name(image.stem + KIND[kind].suffix)


def companion_of(filename: str) -> Optional[Tuple[str, CaptionKind]]:
    """(image stem, kind) if a file name ends like one of the model caption files (image.toriigate.txt -> image),
    else None. The plain image.txt is not a companion: it is the tag caption."""
    low = filename.lower()
    for kind in COMPANION_KINDS:
        if low.endswith(kind.suffix) and len(filename) > len(kind.suffix):
            return filename[:-len(kind.suffix)], kind
    return None


def owner_stem(filename: str, stems_casefold: Iterable[str]) -> Optional[Tuple[str, Optional[CaptionKind]]]:
    """Which image a .txt file belongs to, given the images' stems (casefolded): (stem as written in the file name,
    kind), kind None for the plain tag caption. An exact match wins, so the tag caption of an image that is really
    called 'cat.wd.png' is not taken for a WD caption of 'cat'."""
    stems = stems_casefold if isinstance(stems_casefold, (set, frozenset, dict)) else set(stems_casefold)
    stem = filename[:-4] if filename.lower().endswith(".txt") else None
    if stem is None:
        return None
    if stem.casefold() in stems:
        return stem, None
    comp = companion_of(filename)
    if comp is not None and comp[0].casefold() in stems:
        return comp
    return None


def kinds_from(value) -> List[str]:
    """Caption kinds, in CAPTION_KINDS order, from what a setting or an old run recorded: a list of keys or labels,
    or one of the three choices earlier versions had."""
    legacy = {"Natural language (.toriigate.txt)": ["toriigate"], "Tags (.txt)": ["tags"],
              "Both (one picked at random each step)": ["toriigate", "tags"]}
    if value is None or value == "" or value == []:
        return []
    items = legacy.get(value, [value]) if isinstance(value, str) else list(value)
    by_label = {k.label: k.key for k in CAPTION_KINDS}
    keys = []
    for item in items:
        if isinstance(item, str) and item in legacy and item not in by_label:
            keys += legacy[item]
            continue
        key = item if item in KIND else by_label.get(item)
        if key is None:
            raise ValueError(f"unknown caption source: {item!r}")
        keys.append(key)
    return [k.key for k in CAPTION_KINDS if k.key in keys]
