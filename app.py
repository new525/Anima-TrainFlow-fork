import os
import re
import json
import platform
import subprocess
import toml
import glob
import math
from pathlib import Path
import sys
import warnings
# The portable Python's ._pth file keeps the script's folder off sys.path; shared modules live next to app.py.
sys.path.insert(0, str(Path(__file__).resolve().parent))
# Gradio 6.17.3 looks up a status-code name that newer Starlette has renamed, on every button press, and Starlette
# prints a deprecation warning each time. It says nothing about the request; keep it out of the console.
warnings.filterwarnings("ignore", message=r"'HTTP_422_UNPROCESSABLE_ENTITY' is deprecated")
import caption_files  # noqa: E402
from caption_files import CAPTION_KINDS, COMPANION_KINDS, KIND, caption_file, companion_of, owner_stem  # noqa: E402
from taggers import DEFAULT_TAGGER, TAGGERS, OnnxTagger, TaggerError  # noqa: E402
import taggers  # noqa: E402
import gradio as gr
import psutil
from PIL import Image, ImageOps
import torch
import numpy as np
import onnxruntime as rt
try:
    import pillow_jxl  # noqa: F401 — registers JPEG XL with Pillow (pillow-jxl-plugin)
    JXL_PLUGIN = True
except ImportError:
    JXL_PLUGIN = False
try:
    import pillow_heif  # HEIC/HEIF (iPhone photos). Applies the container's rotation and resets EXIF orientation,
    pillow_heif.register_heif_opener()  # so exif_transpose afterwards doesn't rotate a second time.
    HEIF_PLUGIN = True
except ImportError:
    HEIF_PLUGIN = False
import pandas as pd
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import cv2
import shutil
import struct
import importlib.util
from typing import Generator, List, Tuple

CSS = """
.gradio-container {
    position: relative !important;
}

#main-header {
    margin-bottom: -10px !important;
}

.attribution {
    position: absolute;
    right: 25px;
    top: 5px;
    z-index: 99999;
    pointer-events: none;
}

.author-text {
    font-family: 'Inter', 'Segoe UI', sans-serif;
    font-size: 16px;
    font-weight: 700;
    text-shadow: 0 0 15px rgba(187, 154, 247, 0.6);
    letter-spacing: 0.5px;
}

#log-container textarea {
    font-family: 'JetBrains Mono', 'Fira Code', 'Cascadia Code', 'Consolas', monospace !important;
    font-size: 14px !important;
    line-height: 1.3 !important;
    white-space: pre-wrap !important;
    overflow-x: hidden !important;
    height: 385px !important;
    border: 1px solid #2f334d !important;
}

*::-webkit-scrollbar {
    width: 6px !important;
    height: 6px !important;
}
*::-webkit-scrollbar-track {
    background: rgba(0, 0, 0, 0.1) !important;
}
*::-webkit-scrollbar-thumb {
    background: #7aa2f7 !important;
    border-radius: 10px !important;
}
*::-webkit-scrollbar-thumb:hover {
    background: #bb9af7 !important;
}

footer {
    display: none !important;
}

"""

JS_SCROLL = """
function() {
    setTimeout(() => {
        const el = document.querySelector('#log-container textarea');
        if (el) {
            el.scrollTop = el.scrollHeight;
        }
    }, 50);
}
"""


# Image types sd-scripts trains on (library/train_util.py IMAGE_EXTENSIONS); every tool uses the same list.
VALID_IMAGE_EXTS = {'.png', '.jpg', '.jpeg', '.webp', '.bmp'}
# Files bucketing turns into a PNG original first: the middle frame of a video or GIF, or the decoded image.
# Videos are decoded with OpenCV's bundled FFmpeg, everything else with Pillow. AVIF: sd-scripts only reads it
# with the pillow_avif plugin, which isn't installed. JXL: Pillow needs pillow-jxl-plugin. HEIC/HEIF: pillow-heif.
VIDEO_EXTS = {'.mp4', '.m4v', '.mov', '.webm', '.mkv', '.avi', '.wmv', '.flv', '.mpg', '.mpeg'}
PIL_CONVERT_EXTS = {'.gif', '.avif', '.jxl', '.heic', '.heif', '.hif'}
MEDIA_EXTS = VIDEO_EXTS | PIL_CONVERT_EXTS
# Any other file in the dataset folder is probed (Pillow, then OpenCV for video) unless it's one of these.
NEVER_PROBE_EXTS = {
    '.txt', '.caption', '.json', '.toml', '.yaml', '.yml', '.csv', '.md', '.log', '.ini', '.xml', '.html', '.htm',
    '.npz', '.npy', '.safetensors', '.ckpt', '.pt', '.pth', '.bin', '.onnx', '.part', '.tmp', '.bak', '.xmp',
    '.zip', '.7z', '.rar', '.tar', '.gz', '.exe', '.dll', '.bat', '.py', '.lnk', '.url', '.db',
    '.m3u', '.m3u8', '.pls', '.cue', '.srt', '.ass', '.ssa', '.vtt', '.sub',      # FFmpeg would follow playlists
    '.mp3', '.wav', '.flac', '.ogg', '.opus', '.m4a', '.aac', '.wma',             # audio, no frames
}
NEVER_PROBE_NAMES = {'thumbs.db', 'desktop.ini', '.ds_store'}
# Pillow formats whose extra frames are an animation (middle frame wanted). Others keep the frame Pillow opens
# by default: a TIFF's first page, a PSD's flattened composite (its other "frames" are single layers).
ANIMATED_PIL_FORMATS = {'GIF', 'WEBP', 'PNG', 'APNG', 'AVIF', 'JXL', 'FLI', 'MPO'}

LOG_BLACKLIST = [
    "triton not found",
    "flop counting will not work",
    "Lib\\site-packages\\torch\\utils\\flop_counter.py"
]


LOG_BOX__MAX_LINES = 16
POLL_INTERVAL = 1.0  # seconds between UI refreshes of the log and preview gallery
ANIMA_SWAPPABLE_BLOCKS = 26  # Anima 2B has 28 DiT blocks; sd-scripts allows swapping at most num_blocks - 2
GALLERY_HEIGHT = 440
MAX_LOG_LINES = 500


ROOT = Path(__file__).resolve().parent
PORTABLE_PYTHON = ROOT / "python_embeded" / "python.exe"

TRAIN_BASE = ROOT / "training"
OUTPUT_BASE = TRAIN_BASE / "output"
SETTINGS_FILE = TRAIN_BASE / "settings.json"

TRAIN_DIR = TRAIN_BASE / "sd-scripts" 
TRAIN_SCRIPT = TRAIN_DIR / "anima_train_network.py"

# MOSS-Image (OpenMOSS): a 5B DiT of 42 blocks, the Qwen3.5-9B text encoder (32 layers) and the FLUX.2 VAE.
# Trained by sd-scripts' moss_image_train_network.py; nothing is shared with Anima (models, caches, LoRA format).
MODEL_ANIMA, MODEL_MOSS = "Anima", "MOSS-Image"
MODEL_FAMILIES = [MODEL_ANIMA, MODEL_MOSS]
MOSS_TRAIN_SCRIPT = TRAIN_DIR / "moss_image_train_network.py"
MOSS_SWAPPABLE_BLOCKS = 40  # 42 DiT blocks; sd-scripts allows swapping at most num_blocks - 2
MOSS_TE_LAYERS = 32
# What a MOSS-Image run reads as captions: one or more of the caption files in caption_files.py. The model was
# trained on long natural-language captions. With several kinds chosen, each image carries one candidate per kind it
# has and sd-scripts picks one at random at every step.
MOSS_CAPTION_LABELS = [k.label for k in CAPTION_KINDS]
DEFAULT_CAPTION_SOURCE = [KIND["toriigate"].label]
# The three choices versions up to 1.18 had; settings and runs that recorded one of them still mean the same.
CAPTIONS_NL = "Natural language (.toriigate.txt)"
CAPTIONS_TAGS = "Tags (.txt)"
CAPTIONS_BOTH = "Both (one picked at random each step)"
MOSS_CAPTION_SOURCES = [CAPTIONS_NL, CAPTIONS_TAGS, CAPTIONS_BOTH]


def caption_source_labels(value) -> List[str]:
    """A caption-source setting (a list of labels or keys, or one of the old choices) as the list of labels the
    Caption Source checkboxes show. Anything unreadable becomes the default."""
    try:
        keys = caption_files.kinds_from(value)
    except ValueError:
        keys = []
    return [KIND[k].label for k in keys] or list(DEFAULT_CAPTION_SOURCE)


def describe_caption_source(keys: List[str]) -> str:
    return " + ".join(KIND[k].label for k in keys)
MOSS_CAPTION_SEPARATOR = "---===---"  # sd-scripts' multiline_caption_separator: lines that start with it split candidates

for d in [TRAIN_BASE, OUTPUT_BASE]:
    d.mkdir(parents=True, exist_ok=True)


# ==========================================
# SERVER-SIDE CONSOLE
# The log lives here, not in the browser. Every browser tab just displays it,
# so a page refresh (or a second tab) shows the same log instead of losing it.
# ==========================================
TQDM_RE = re.compile(r"^(?P<desc>.*?)\s*\d+%\|")


class Console:
    def __init__(self, max_lines: int = MAX_LOG_LINES) -> None:
        self._lines: List[str] = []
        self._lock = threading.Lock()
        self._max_lines = max_lines
        self.version = 0

    def _trim(self) -> None:
        if len(self._lines) > self._max_lines:
            del self._lines[:-self._max_lines]

    def clear(self) -> None:
        with self._lock:
            self._lines.clear()
            self.version += 1

    def append(self, line: str) -> None:
        with self._lock:
            self._lines.append(line)
            self._trim()
            self.version += 1

    def extend(self, lines: List[str]) -> None:
        with self._lock:
            self._lines.extend(lines)
            self._trim()
            self.version += 1

    def replace_last_if(self, line: str, marker: str) -> None:
        """Overwrite the last line if it contains `marker`, otherwise append (used for in-place progress)."""
        with self._lock:
            if self._lines and marker in self._lines[-1]:
                self._lines[-1] = line
            else:
                self._lines.append(line)
                self._trim()
            self.version += 1

    def add_process_line(self, line: str) -> None:
        """Append a subprocess line, collapsing successive refreshes of the same tqdm bar into one line."""
        m = TQDM_RE.match(line)
        with self._lock:
            if m and self._lines:
                prev = TQDM_RE.match(self._lines[-1])
                if prev and prev.group("desc") == m.group("desc"):
                    self._lines[-1] = line
                    self.version += 1
                    return
            self._lines.append(line)
            self._trim()
            self.version += 1

    def text(self) -> str:
        with self._lock:
            return "\n".join(self._lines)

    def snapshot(self) -> Tuple[int, str]:
        with self._lock:
            return self.version, "\n".join(self._lines)


console = Console()


# ==========================================
# TRAINING MANAGER
# The trainer runs as an independent process: its own process group (no console
# window on Windows), output written straight to <run>/logs/train_*.log. The app only
# tails that file. So the trainer survives page refreshes AND closing or restarting the
# app; <run>/trainer.json lets a restarted app find the running trainer and reattach.
#
# Pause  = suspend the trainer's process tree in place (instant; VRAM stays allocated).
# Halt   = ask the trainer to save a LoRA + resumable state after the current step, then exit.
# Resume = relaunch a halted (or crashed) run from its newest saved state.
# ==========================================
STEP_RE = re.compile(r"^steps:.*?\|\s*(\d+)/(\d+)")
LOSS_RE = re.compile(r"avr_loss=([-+0-9.eE]+|nan|inf)")
HALTED_RE = re.compile(r"HALTED at step (\d+)")
TRAINER_MARKER = "trainer.json"

if platform.system() == "Windows":
    # Own process group (Ctrl+C in the app console doesn't reach it) and its own hidden console
    # (closing the app console doesn't kill it). accelerate's child inherits that hidden console
    # and the log-file handles.
    DETACH_KWARGS = {"creationflags": getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
                                      | getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)}
else:
    DETACH_KWARGS = {"start_new_session": True}


def iter_log_lines(chunks):
    """Split raw trainer output into lines on \\n and \\r (tqdm redraws with \\r)."""
    buf = b""
    for chunk in chunks:
        buf += chunk
        buf = buf.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
        *lines, buf = buf.split(b"\n")
        for raw in lines:
            yield raw.decode("utf-8", errors="ignore").strip()
    if buf:
        yield buf.decode("utf-8", errors="ignore").strip()


def parse_losses(log_paths: List[Path]) -> List[Tuple[int, float]]:
    """(step, moving-average loss) pairs from trainer logs, one per step (last value wins)."""
    by_step: dict = {}
    for lp in log_paths:
        try:
            with open(lp, "rb") as f:
                for line in iter_log_lines(iter(lambda: f.read(1 << 20), b"")):
                    m, lm = STEP_RE.match(line), LOSS_RE.search(line)
                    if m and lm:
                        try:
                            by_step[int(m.group(1))] = float(lm.group(1))
                        except ValueError:
                            pass
        except OSError:
            continue
    return sorted(by_step.items())


class TrainingManager:
    def __init__(self, console: Console) -> None:
        self.console = console
        self._lock = threading.Lock()
        self._popen: subprocess.Popen | None = None  # set when this app instance launched the trainer
        self._ps: psutil.Process | None = None        # set for launched and reattached trainers
        self._stop_requested = False
        self._halt_requested = False
        self._saw_halted = False
        self.state = "idle"  # idle | running | paused | halting | halted | stopping | stopped | finished | failed
        self.run_dir: Path | None = None
        self.sample_dir: Path | None = None
        self.gallery_since = 0.0
        self.log_path: Path | None = None
        self.halt_file: Path | None = None
        self.output_name = ""
        self.step: Tuple[int, int] | None = None
        self.losses: List[Tuple[int, float]] = []
        self.loss_version = 0

    # ---------- process helpers ----------
    def _alive_locked(self) -> bool:
        if self._popen is not None:
            return self._popen.poll() is None
        if self._ps is not None:
            try:
                return self._ps.is_running() and self._ps.status() != psutil.STATUS_ZOMBIE
            except psutil.NoSuchProcess:
                return False
        return False

    def _process_tree(self) -> List[psutil.Process]:
        if self._ps is None or not self._alive_locked():
            return []
        try:
            return [self._ps] + self._ps.children(recursive=True)
        except psutil.NoSuchProcess:
            return []

    def _write_marker_locked(self) -> None:
        if self.run_dir is None or self._ps is None:
            return
        data = {"pid": self._ps.pid, "create_time": self._ps.create_time(), "log_path": str(self.log_path),
                "halt_file": str(self.halt_file), "gallery_since": self.gallery_since, "output_name": self.output_name,
                "paused": self.state == "paused", "halt_requested": self._halt_requested}
        try:
            tmp = self.run_dir / (TRAINER_MARKER + ".part")
            tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
            os.replace(tmp, self.run_dir / TRAINER_MARKER)
        except OSError:
            pass

    def is_running(self) -> bool:
        with self._lock:
            return self._alive_locked()

    def gallery_source(self) -> Tuple[Path | None, float]:
        with self._lock:
            return self.sample_dir, self.gallery_since

    def snapshot(self) -> dict:
        with self._lock:
            return {"state": self.state, "step": self.step, "run_dir": self.run_dir, "output_name": self.output_name}

    def loss_snapshot(self) -> Tuple[int, List[Tuple[int, float]]]:
        with self._lock:
            return self.loss_version, list(self.losses)

    # ---------- launch / reattach ----------
    def _begin_locked(self, run_dir: Path, log_path: Path, halt_file: Path, gallery_since: float, output_name: str) -> None:
        self._stop_requested = False
        self._halt_requested = False
        self._saw_halted = False
        self.run_dir = run_dir
        self.sample_dir = run_dir / "sample"  # sd-scripts writes samples to <output_dir>/sample
        self.gallery_since = gallery_since
        self.log_path = log_path
        self.halt_file = halt_file
        self.output_name = output_name
        self.step = None
        # loss history of this run so far (earlier logs, e.g. before a halt) so the chart continues
        self.losses = parse_losses(sorted((run_dir / "logs").glob("*.log")))
        self.loss_version += 1

    def start(self, cmd: List[str], cwd: Path, env: dict, run_dir: Path, log_path: Path, halt_file: Path,
              gallery_since: float, output_name: str = "") -> bool:
        with self._lock:
            if self._alive_locked():
                return False
            try:
                halt_file.unlink()  # stale request from an earlier run must not halt this one at step 1
            except FileNotFoundError:
                pass
            log_path.parent.mkdir(parents=True, exist_ok=True)
            env = dict(env, PYTHONUNBUFFERED="1")  # the trainer writes to a file now: flush every line
            with open(log_path, "ab") as log_handle:
                popen = subprocess.Popen(cmd, stdout=log_handle, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                         cwd=str(cwd), env=env, **DETACH_KWARGS)
            # Only record the run once the process actually launched.
            self._begin_locked(run_dir, log_path, halt_file, gallery_since, output_name)
            self._popen = popen
            self._ps = psutil.Process(popen.pid)
            self.state = "running"
            self._write_marker_locked()
        threading.Thread(target=self._tail, args=(log_path, 0), daemon=True, name="train-log-tail").start()
        return True

    def reattach(self, output_base: Path) -> bool:
        """Find a trainer that outlived a previous app instance and follow it again."""
        for marker in sorted(output_base.glob(f"*/*/{TRAINER_MARKER}"), key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                data = json.loads(marker.read_text(encoding="utf-8"))
                ps = psutil.Process(int(data["pid"]))
                same = abs(ps.create_time() - float(data["create_time"])) < 1.0  # guard against PID reuse
                alive = same and ps.is_running() and ps.status() != psutil.STATUS_ZOMBIE
            except (OSError, ValueError, KeyError, psutil.Error):
                alive = False
            if not alive:
                try: marker.unlink()
                except OSError: pass
                continue
            run_dir = marker.parent
            log_path = Path(data["log_path"])
            with self._lock:
                if self._alive_locked():
                    return False
                self._begin_locked(run_dir, log_path, Path(data["halt_file"]), float(data.get("gallery_since", 0.0)),
                                   data.get("output_name", ""))
                self._popen = None
                self._ps = ps
                self._halt_requested = bool(data.get("halt_requested"))
                self.state = "paused" if data.get("paused") else ("halting" if self._halt_requested else "running")
            self.console.clear()
            self.console.append(f"🔌 Reattached to a training run that kept going while the app was closed: "
                                f"{run_dir.parent.name}/{run_dir.name}")
            # show recent history, then follow the file from its current end
            try:
                size = log_path.stat().st_size
                with open(log_path, "rb") as f:
                    f.seek(max(0, size - 256 * 1024))
                    recent = f.read(size - f.tell())
                for line in iter_log_lines([recent]):
                    self._handle_line(line)
            except OSError:
                size = 0
            threading.Thread(target=self._tail, args=(log_path, size), daemon=True, name="train-log-tail").start()
            return True
        return False

    # ---------- output following ----------
    def _handle_line(self, line: str) -> None:
        if not line:
            return
        m = STEP_RE.match(line)
        if m:
            step = (int(m.group(1)), int(m.group(2)))
            lm = LOSS_RE.search(line)
            with self._lock:
                self.step = step
                if lm:
                    try:
                        loss = float(lm.group(1))
                        last = self.losses[-1][0] if self.losses else -1
                        if step[0] == last:      # tqdm redraws a step several times; keep the latest value
                            self.losses[-1] = (step[0], loss)
                            self.loss_version += 1
                        elif step[0] > last:     # older steps (replayed after reattach) are already in the history
                            self.losses.append((step[0], loss))
                            self.loss_version += 1
                    except ValueError:
                        pass
        if HALTED_RE.search(line):
            with self._lock:
                self._saw_halted = True
        if any(skip_word in line for skip_word in LOG_BLACKLIST):
            return
        self.console.add_process_line(line)

    def _tail(self, log_path: Path, offset: int) -> None:
        def chunks():
            try:
                f = open(log_path, "rb")
            except OSError as e:
                self.console.append(f"⚠️ Could not open trainer log {log_path}: {e}")
                return
            with f:
                f.seek(offset)
                while True:
                    data = f.read(65536)
                    if data:
                        yield data
                        continue
                    with self._lock:
                        alive = self._alive_locked()
                    if not alive:
                        rest = f.read()  # output written just before exit
                        if rest:
                            yield rest
                        return
                    time.sleep(0.2)
        try:
            for line in iter_log_lines(chunks()):
                self._handle_line(line)
        except Exception as e:
            self.console.append(f"⚠️ Log reader error: {e}")
        finally:
            self._finish(log_path)

    def _finish(self, log_path: Path) -> None:
        rc = None
        with self._lock:
            popen, ps = self._popen, self._ps
        try:
            if popen is not None:
                rc = popen.wait()
            elif ps is not None:
                rc = ps.wait(timeout=5)  # exit code when the OS provides it for a non-child; else None
        except Exception:
            rc = None
        with self._lock:
            final_lora = None
            if self.run_dir is not None and self.output_name:
                final_lora = self.run_dir / f"{self.output_name}.safetensors"
            step_txt = f"{self.step[0]}/{self.step[1]}" if self.step else "?"
            if self._stop_requested:
                self.state, msg = "stopped", "🛑 Training stopped by user."
            elif self._saw_halted and rc in (0, None):
                self.state, msg = "halted", f"💾 Halted at step {step_txt}. LoRA and resume state saved — press ↩ Resume Run to continue."
            elif rc == 0 or (rc is None and final_lora is not None and final_lora.exists()):
                self.state, msg = "finished", "✅ Training finished."
            elif rc is None:
                self.state, msg = "failed", f"❌ Trainer ended without a final LoRA (exit code unavailable). Full log: {log_path}"
            else:
                self.state, msg = "failed", f"❌ Trainer exited with code {rc}. Full log: {log_path}"
            if self.run_dir is not None:
                try: (self.run_dir / TRAINER_MARKER).unlink()
                except OSError: pass
            self._popen = None
            self._ps = None
        self.console.append(msg)

    # ---------- controls ----------
    def pause(self) -> str:
        with self._lock:
            if self.state != "running":
                return "ℹ️ Nothing to pause." if self.state not in ("paused", "halting") else "ℹ️ Already paused or halting."
            tree = self._process_tree()
            if not tree:
                return "ℹ️ Not running."
            for p in tree:  # trainer, accelerate launcher and dataloader workers
                try: p.suspend()
                except psutil.NoSuchProcess: pass
            self.state = "paused"
            self._write_marker_locked()
        return "⏸ Paused. GPU work is frozen but VRAM stays allocated. Press ▶ Continue to carry on."

    def _unpause_locked(self) -> None:
        for p in self._process_tree():
            try: p.resume()
            except psutil.NoSuchProcess: pass

    def unpause(self) -> str:
        with self._lock:
            if self.state != "paused":
                return "ℹ️ Not paused."
            self._unpause_locked()
            self.state = "running"
            self._write_marker_locked()
        return "▶ Continuing."

    def halt(self) -> str:
        with self._lock:
            if self.state == "halting":
                return "ℹ️ Halt already requested."
            if self.state not in ("running", "paused") or not self._process_tree():
                return "ℹ️ Not running."
            if self.state == "paused":
                self._unpause_locked()
            try:
                self.halt_file.parent.mkdir(parents=True, exist_ok=True)
                self.halt_file.write_text("halt", encoding="utf-8")
            except OSError as e:
                return f"⚠️ Could not request halt: {e}"
            self._halt_requested = True
            self.state = "halting"
            self._write_marker_locked()
        return "💾 Halt requested: finishing the current step, then saving the LoRA and resume state..."

    def stop(self) -> str:
        with self._lock:
            if not self._alive_locked() or self._ps is None:
                return "ℹ️ Not running."
            if self.state == "paused":
                self._unpause_locked()  # a suspended process can't act on terminate
            self._stop_requested = True
            self.state = "stopping"
            parent = self._ps
        try:
            children = parent.children(recursive=True)
            for child in children:
                try: child.terminate()
                except psutil.NoSuchProcess: pass
            _, alive = psutil.wait_procs(children, timeout=3)
            for survivor in alive:
                try: survivor.kill()
                except psutil.NoSuchProcess: pass
            parent.terminate()
            try:
                parent.wait(timeout=3)
            except psutil.TimeoutExpired:
                parent.kill()
            return "🛑 Stopping training... (Clearing VRAM)"
        except psutil.NoSuchProcess:
            return "ℹ️ Process already finished."
        except Exception as e:
            return f"⚠️ Error during stop: {str(e)}"


training_manager = TrainingManager(console)


# ==========================================
# BACKGROUND TOOL JOBS
# Bucketing, tagging and dataset inspection run in a background thread, like training,
# so a page refresh doesn't cut them off. Their progress goes to the shared console.
# ==========================================
class ToolRunner:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.current: str | None = None
        self.folder: str | None = None

    def start(self, name: str, gen_fn, *args, folder: str | None = None) -> str:
        with self._lock:
            if self.current is not None:
                return f"⚠️ {self.current} is still running; wait for it to finish."
            self.current, self.folder = name, folder

        def run():
            try:
                for _ in gen_fn(*args):
                    pass
            except Exception as e:
                console.append(f"❌ {name} crashed: {e}")
            finally:
                with self._lock:
                    self.current, self.folder = None, None

        threading.Thread(target=run, daemon=True, name=f"tool-{name}").start()
        return ""

    def busy(self) -> str | None:
        with self._lock:
            return self.current

    def busy_info(self) -> Tuple[str | None, str | None]:
        with self._lock:
            return self.current, self.folder


tool_runner = ToolRunner()
READ_ONLY_TOOLS = {"Dataset inspection"}
PREVIEW_GRID_TOOL = "Preview grid"   # renders images with a run's saved LoRAs: needs the GPU to itself, touches no dataset
GPU_TOOLS = {"Bucketing", "Auto-captioning"}


def same_folder(a, b) -> bool:
    try:
        return os.path.normcase(os.path.realpath(str(a))) == os.path.normcase(os.path.realpath(str(b)))
    except Exception:
        return False


def run_dataset_dir(run_dir: Path | None) -> Path | None:
    """The image folder a run trains on, from its dataset config."""
    if run_dir is None:
        return None
    for cfg in sorted((Path(run_dir) / "configs").glob("*_dataset.toml")):
        try:
            return Path(toml.load(str(cfg))["datasets"][0]["subsets"][0]["image_dir"])
        except Exception:
            continue
    return None


def training_uses_folder(folder) -> bool:
    """True while a trainer is running on this dataset folder (or on one we can't identify, to be safe)."""
    if not training_manager.is_running():
        return False
    used = run_dataset_dir(training_manager.snapshot()["run_dir"])
    return used is None or same_folder(used, folder)


def tool_blocks_training(dataset_dir) -> Tuple[str | None, str | None]:
    """(reason training can't start now, warning to show). A dataset tool that moves or rewrites files in the
    folder about to be trained on must finish first; one on another folder only competes for VRAM."""
    name, folder = tool_runner.busy_info()
    if name is None or name in READ_ONLY_TOOLS:
        return None, None
    if name == PREVIEW_GRID_TOOL:
        return "⚠️ A preview grid is being generated on the GPU — wait for it to finish or press ⏹ Stop, then start training.", None
    if folder is None or dataset_dir is None or same_folder(folder, dataset_dir):
        return f"⚠️ {name} is still running on this dataset — wait for it to finish, then start training.", None
    if name in GPU_TOOLS:
        return None, f"⚠️ {name} is running on another dataset and shares the GPU: training may run out of VRAM."
    return None, None


def start_tool(name: str, gen_fn, *args, folder: str | None = None) -> str:
    if name in GPU_TOOLS and training_manager.is_running() and not training_uses_folder(folder):
        console.append(f"⚠️ Training is running: {name} will share the GPU with it and may run out of VRAM.")
    msg = tool_runner.start(name, gen_fn, *args, folder=folder)
    if msg:
        console.append(msg)
    return console.text()


# ==========================================
# OUTPUT LAYOUT
# training/output/<keyword>/<YYYYmmdd_HHMMSS>/  -> one folder per run:
#   <name>-step00000300.safetensors, <name>.safetensors, <name>-step00000300-state/,
#   sample/, configs/, logs/, run.json
# ==========================================
_WIN_RESERVED = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}


def project_folder_name(trigger_word: str) -> str:
    """Filesystem-safe folder/file name for a keyword. Keeps non-Latin text (only characters Windows
    forbids are replaced), so e.g. a Japanese keyword gets its own folder instead of 'untitled'."""
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', '_', (trigger_word or "").strip())
    name = re.sub(r'\s+', '_', name).strip(' ._')
    if not name:
        return "untitled"
    if name.split('.')[0].upper() in _WIN_RESERVED:
        name = "_" + name
    return name[:100]


def new_run_dir(project_dir: Path) -> Path:
    base = time.strftime("%Y%m%d_%H%M%S")
    run_dir, n = project_dir / base, 2
    while run_dir.exists():
        run_dir, n = project_dir / f"{base}_{n}", n + 1
    return run_dir


def read_state_step(state_dir: Path) -> int | None:
    """Step stored in an sd-scripts state folder, or None if the folder is incomplete. accelerate writes
    the RNG file last, so its presence means the save finished."""
    ts = state_dir / "train_state.json"
    if not ts.is_file() or not any(state_dir.glob("random_states_*.pkl")):
        return None
    try:
        with open(ts, "r", encoding="utf-8") as f:
            return int(json.load(f)["current_step"])
    except Exception:
        return None


def find_resume_point(project_dir: Path) -> dict | None:
    """The keyword's newest run, with its newest complete saved state, if that run is unfinished and has one.
    Only the newest run that was actually started (it has configs) is considered: when it finished, or was stopped
    before its first resume point, older runs behind it are treated as abandoned, not resumed silently."""
    if not project_dir.is_dir():
        return None
    for run_dir in sorted((d for d in project_dir.iterdir() if d.is_dir()), key=lambda d: d.name, reverse=True):
        configs = run_dir / "configs"
        training_tomls = sorted(configs.glob("*_training.toml"))
        dataset_tomls = sorted(configs.glob("*_dataset.toml"))
        if not training_tomls or not dataset_tomls:
            continue
        try:
            cfg = toml.load(str(training_tomls[0]))
            max_steps = int(cfg.get("max_train_steps", 0))
        except Exception:
            continue
        # sd-scripts writes <output_name>.safetensors only when a run completes
        if (run_dir / f"{cfg.get('output_name', '')}.{cfg.get('save_model_as', 'safetensors')}").exists():
            return None
        best = None
        for state_dir in run_dir.glob("*-state"):  # step states and the end-of-run <name>-state
            step = read_state_step(state_dir)
            if step is not None and step < max_steps and (best is None or step > best[0]):
                best = (step, state_dir)
        if not best:
            return None
        return {"run_dir": run_dir, "state_dir": best[1], "step": best[0], "max_steps": max_steps,
                "training_toml": training_tomls[0], "dataset_toml": dataset_tomls[0]}
    return None


def train_script_for(model_family: str) -> Path:
    return MOSS_TRAIN_SCRIPT if model_family == MODEL_MOSS else TRAIN_SCRIPT


def build_train_command(training_toml: Path, dataset_toml: Path, extra_args: Tuple[str, ...] = (), script: Path | None = None) -> List[str]:
    return [
        str(PORTABLE_PYTHON.resolve()), "-m", "accelerate.commands.launch", "--num_processes=1", "--mixed_precision=bf16", "--dynamo_backend=no",
        Path(script or TRAIN_SCRIPT).resolve().as_posix(),
        "--config_file", Path(training_toml).resolve().as_posix(),
        "--dataset_config", Path(dataset_toml).resolve().as_posix(),
        *extra_args,
    ]


def build_train_env() -> dict:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(TRAIN_DIR.resolve()) + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONWARNINGS"] = "ignore"
    env["TORCH_CPP_LOG_LEVEL"] = "ERROR"
    env["KMP_WARNINGS"] = "0"
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env["ACCELERATE_USE_CPU"] = "False"
    return env


CUDA_ERROR = (
    "❌ ERROR: NVIDIA GPU not detected or CUDA drivers are not installed!\n\n"
    "Technical details:\n"
    "- PyTorch cannot initialize CUDA.\n"
    "- Training on CPU is extremely slow and is not supported by this script.\n\n"
    "Please update your NVIDIA drivers and restart the app."
)


DEFAULT_SETTINGS = {
    "trigger_word": "",
    "dataset_path": "",
    "dit_path": str(ROOT / "models" / "anima" / "dit" / "anima-base-v1.0.safetensors"),  # the model card says to train LoRAs on base
    "qwen_path": str(ROOT / "models" / "anima" / "text_encoder" / "qwen_3_06b_base.safetensors"),
    "vae_path": str(ROOT / "models" / "anima" / "vae" / "qwen_image_vae.safetensors"),
    "network_rank": 32,
    "learning_rate": "1.0", # Prodigy default
    "optimizer": "Prodigy", # Prodigy default
    "training_steps": 2400,
    "save_steps": 300,
    "sample_steps": 300,
    "pos_prompt": "",
    "neg_prompt": "worst quality, low quality, score_1, score_2, score_3, artist name",
    "width": 1024,
    "height": 1024,
    "sample_steps_gen": 30,
    "sample_cfg": 4.0,
    "sample_seed": 42,
    "train_seed": 42,
    "train_batch_size": 1,
    "gradient_accumulation_steps": 1,
    "side_min": 512,
    "side_max": 768,
    "tagger_gen_thresh": 0.35,
    "tagger_char_thresh": 0.85,
    "tagger_overwrite": False,
    "save_resume_state": True,
    "blocks_to_swap": 0,
    "convert_other_formats": True,
    "use_embedded_tags": True,
    "set_duplicates_aside": True,
    "network_alpha": 0,  # 0 = same as rank. Keep new keys at the end: settings are zipped with the UI components in order
    # --- MOSS-Image. The defaults suit an 11-12 GB card: pre-quantized ConvRot INT8 files plus block swap. ---
    "model_family": MODEL_ANIMA,
    "moss_dit_path": str(ROOT / "models" / "moss_image" / "dit" / "moss_image_base_int8_convrot.safetensors"),
    "moss_te_path": str(ROOT / "models" / "moss_image" / "text_encoder" / "qwen3.5_9b_int8_convrot.safetensors"),
    "moss_vae_path": str(ROOT / "models" / "moss_image" / "vae" / "flux2-vae.safetensors"),
    "moss_tokenizer_dir": "",  # empty: sd-scripts downloads the tokenizer (about 20 MB) from Hugging Face on first use
    "moss_caption_source": DEFAULT_CAPTION_SOURCE,
    "moss_convrot_int8": True,
    "moss_convrot_int8_te": True,
    "moss_blocks_to_swap": 20,
    "moss_h2d_only": True,
    "moss_te_blocks_to_swap": 0,
    # previews: the official pipeline's defaults (50 steps, CFG 3, empty negative prompt)
    "moss_neg_prompt": "",
    "moss_sample_steps_gen": 50,
    "moss_sample_cfg": 3.0,
    "tagger_model": DEFAULT_TAGGER,
    "tagger_add_below": 0,     # Auto-Caption: captions with fewer tags than this get the tagger's added. 0 = off
}
_settings_lock = threading.Lock()


def load_settings():
    settings = DEFAULT_SETTINGS.copy()
    if SETTINGS_FILE.exists():
        try:
            with open(SETTINGS_FILE, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            if not isinstance(loaded, dict):
                raise ValueError("not a JSON object")
            settings.update(loaded)
        except Exception as e:
            # Keep the unreadable file: otherwise the next auto-save would replace it with these defaults.
            kept = SETTINGS_FILE.with_name(f"{SETTINGS_FILE.stem}.unreadable_{time.strftime('%Y%m%d_%H%M%S')}.json")
            try:
                with _settings_lock:
                    os.replace(SETTINGS_FILE, kept)
                console.append(f"⚠️ settings.json could not be read ({e}). Defaults were loaded; "
                               f"the old file was kept as training/{kept.name}.")
            except OSError as move_err:
                console.append(f"⚠️ settings.json could not be read ({e}) or set aside ({move_err}). Defaults were loaded.")
    settings["moss_caption_source"] = caption_source_labels(settings.get("moss_caption_source"))   # up to 1.18: one of three texts
    if settings.get("tagger_model") not in TAGGERS:
        settings["tagger_model"] = DEFAULT_TAGGER
    settings["tagger_add_below"] = max(0, whole_number(settings.get("tagger_add_below"), 0))
    return settings

def save_settings(settings_dict):
    # Write a temporary file and swap it in, so the app being closed mid-write can't leave a truncated settings.json.
    with _settings_lock:
        tmp = SETTINGS_FILE.with_name(SETTINGS_FILE.name + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(settings_dict, f, indent=4)
            f.flush()
            os.fsync(f.fileno())
        for attempt in range(5):
            try:
                os.replace(tmp, SETTINGS_FILE)
                return
            except PermissionError:  # Windows: briefly held open by a virus scanner or indexer
                if attempt == 4:
                    raise
                time.sleep(0.1)

def auto_save_state(*args):
    keys = list(DEFAULT_SETTINGS.keys())
    current_state = dict(zip(keys, args))
    save_settings(current_state)


HIDDEN_SETTINGS = {
    "lr_scheduler": "cosine",
    "mixed_precision": "bf16",
    "save_precision": "bf16",
    "gradient_checkpointing": True,
    "network_module": "networks.lora_anima",
    "network_train_unet_only": True,
    "timestep_sampling": "sigmoid",
    "discrete_flow_shift": 1.0,
    "cache_latents": True,
    "cache_latents_to_disk": True,
    "cache_text_encoder_outputs_to_disk": True,
    "cache_text_encoder_outputs": True,
    "sdpa": True,
    "weighting_scheme": "logit_normal",
    "max_data_loader_n_workers": 4,
    "persistent_data_loader_workers": True,
    "max_grad_norm": 1.0,
    "vae_batch_size": 1,
    "sigmoid_scale": 1.3,
}

MOSS_HIDDEN_SETTINGS = {
    "network_module": "networks.lora_generic",
    # The timestep distribution of MOSS-Image's own pre-training (sd-scripts docs/moss_image_train_network.md, 7.2).
    "timestep_sampling": "truncated_logit_normal",
    "logit_mean": -1.09,
    "logit_std": 0.95,
    "discrete_flow_shift": 1.0,
    "attn_mode": "torch",
    # The same guide's note for Windows: few workers, kept alive between epochs.
    "max_data_loader_n_workers": 2,
    "persistent_data_loader_workers": True,
}


def analyze_dataset_resolution(dataset_path: str) -> Tuple[int, int]:
    path = Path(dataset_path)
    if not path.exists(): return 512, 768

    valid_exts = VALID_IMAGE_EXTS
    image_files = [f for f in path.glob('*') if f.is_file() and f.suffix.lower() in valid_exts]
    if not image_files: return 512, 768

    max_area = 0
    max_side = 0

    for img_path in image_files:
        try:
            with Image.open(img_path) as img:
                w, h = img.size
                max_area = max(max_area, w * h)
                max_side = max(max_side, w, h)
        except Exception: continue

    # Calculate the side of the square that covers the area of the largest bucket
    # If the largest is 512x768, this yields 640.
    base_res = int(math.ceil(math.sqrt(max_area) / 64.0) * 64)
    max_bucket = int(math.ceil(max_side / 64.0) * 64)

    return base_res, max_bucket


def create_sample_prompts(project_name, trigger_word, pos_prompt, neg_prompt, width, height, steps_gen, cfg, seed, out_dir,
                          model_family=MODEL_ANIMA):
    prompt_path = out_dir / f"{project_name}_prompts.txt"
    trigger = trigger_word.strip()
    # One preview prompt per line (sd-scripts reads the file line by line; '#' lines are comments).
    user_prompts = [line.strip() for line in (pos_prompt or "").splitlines() if line.strip()] or [""]

    actual_neg = (neg_prompt or "").strip().replace("\n", " ")
    lines = []
    for user_prompt in user_prompts:
        if model_family == MODEL_MOSS:
            # Natural-language prompts: the trigger counts as present when it appears as a word anywhere.
            has_trigger = caption_has_trigger(user_prompt, trigger, natural_language=True)
        else:
            # Tag match, not a text prefix: trigger "cat" must still be added to "catgirl, smile".
            has_trigger = trigger.lower() in (t.lower() for t in split_tags(user_prompt))
        if trigger and not has_trigger:
            actual_pos = f"{trigger}, {user_prompt}" if user_prompt else trigger
        else:
            actual_pos = user_prompt if user_prompt else trigger
        # MOSS-Image's default negative prompt is the empty prompt: leave --n out rather than write an empty one.
        neg_part = "" if (model_family == MODEL_MOSS and not actual_neg) else f" --n {actual_neg}"
        lines.append(f"{actual_pos}{neg_part} --w {int(width)} --h {int(height)} --l {float(cfg)} --s {int(steps_gen)} --d {int(seed)}")
    with open(prompt_path, "w", encoding="utf-8") as f: f.write("\n".join(lines) + "\n")
    return str(prompt_path)

def create_dataset_toml(project_name, dataset_path, trigger_word, base_res, max_bucket, out_dir, max_steps, batch_size, grad_acc, add_prefix=True):
    config_path = out_dir / f"{project_name}_dataset.toml"
    # sd-scripts builds `caption_prefix + " " + caption`, so no trailing space here ("trigger, tags", not "trigger,  tags")
    prefix = f"{trigger_word.strip()}," if trigger_word.strip() and add_prefix else None

    path = Path(dataset_path)
    valid_exts = VALID_IMAGE_EXTS
    num_images = len([f for f in path.glob('*') if f.is_file() and f.suffix.lower() in valid_exts])

    if num_images == 0: num_images = 1

    effective_batch = int(batch_size) * int(grad_acc)
    calculated_repeats = (int(max_steps) * effective_batch) / num_images
    final_repeats = max(1, math.ceil(calculated_repeats))

    dataset_config = {
        "general": {
            "enable_bucket": True, 
            "min_bucket_reso": 256, 
            "max_bucket_reso": max_bucket, 
            "bucket_reso_steps": 64, 
            "bucket_no_upscale": True
        },
        "datasets": [{
            "resolution": base_res, 
            "subsets": [{
                "image_dir": Path(dataset_path).resolve().as_posix(), 
                "caption_extension": ".txt", 
                "num_repeats": final_repeats,
                "caption_prefix": prefix, 
                "keep_tokens": 1, 
                "caption_dropout_rate": 0.05
            }]
        }]
    }
    with open(config_path, "w", encoding="utf-8") as f: 
        toml.dump(dataset_config, f)
    return str(config_path)

def caption_has_trigger(caption: str, trigger: str, natural_language: bool) -> bool:
    """Tag captions: the trigger is one of the comma-separated tags. Natural language: it appears as a whole word."""
    trig = (trigger or "").strip().lower()
    if not trig:
        return True
    if natural_language:
        return re.search(r"(?<!\w)" + re.escape(trig) + r"(?!\w)", caption.lower()) is not None
    return trig in (t.lower() for t in split_tags(caption))


def read_moss_captions(img: Path, source) -> List[Tuple[str, bool]]:
    """The caption candidates of one image for a MOSS-Image run, as (text, is_natural_language), in the order of
    caption_files.CAPTION_KINDS (natural language first). See read_caption_kinds."""
    return [(text, KIND[key].natural_language) for key, text in read_caption_kinds(img, caption_files.kinds_from(source))]


def read_caption_kinds(img: Path, keys: List[str]) -> List[Tuple[str, str]]:
    """(kind, text) for each of the chosen caption kinds this image has. Tag captions keep sd-scripts' rule for .txt
    files: only the first line is the caption. A natural-language caption is used whole, line breaks included. An
    empty or unreadable file counts as missing."""
    found = []
    for key in keys:
        f = caption_file(img, key)
        try:
            text = f.read_text(encoding="utf-8", errors="ignore") if f.is_file() else ""
        except OSError:
            text = ""
        text = text.strip() if KIND[key].natural_language else text.split("\n")[0].strip()
        if text:
            found.append((key, text))
    return found


def build_moss_metadata(dataset_path, trigger_word: str, source) -> Tuple[dict, dict]:
    """sd-scripts metadata for a MOSS-Image run: {image path: {"caption": text or [candidates], "image_size": [w, h]}}.

    sd-scripts' folder datasets read one caption file per image. A metadata file lets a run take its captions from any
    of the caption files of caption_files.py (<name>.toriigate.txt, <name>.txt, <name>.joycaption.txt, …), or from
    several: each image then carries one candidate per kind it has, sd-scripts caches the text-encoder output of each
    and picks one at random at every step. The trigger word is added here, to each candidate that doesn't contain it
    yet, so no caption gets it twice.

    source: a list of caption kinds (keys or labels), or one of the three choices versions up to 1.18 had.
    Returns (metadata, stats). stats["missing"] lists images with none of the chosen captions, stats["complete"]
    counts images that have all of them, stats["lacking"][kind] lists images that train without that kind."""
    keys = caption_files.kinds_from(source)
    if not keys:
        raise ValueError("no caption source chosen")
    path = Path(dataset_path)
    trigger = (trigger_word or "").strip()
    images = sorted(f for f in path.glob("*") if f.is_file() and f.suffix.lower() in VALID_IMAGE_EXTS)
    metadata: dict = {}
    stats = {"images": len(images), "kinds": keys, "missing": [], "complete": 0, "lacking": {k: [] for k in keys},
             "prefixed": 0, "candidates": 0}
    for img in images:
        by_kind = read_caption_kinds(img, keys)
        if not by_kind:
            stats["missing"].append(img.name)
            continue
        have = {k for k, _ in by_kind}
        if len(have) == len(keys):
            stats["complete"] += 1
        for k in keys:
            if k not in have:
                stats["lacking"][k].append(img.name)
        found = [(text, KIND[k].natural_language) for k, text in by_kind]
        captions = []
        for text, natural_language in found:
            if any(line.startswith(MOSS_CAPTION_SEPARATOR) for line in text.split("\n")):
                raise ValueError(f"the caption of {img.name} has a line starting with {MOSS_CAPTION_SEPARATOR}, which sd-scripts "
                                 f"reads as the divider between caption candidates. Remove that line.")
            if trigger and not caption_has_trigger(text, trigger, natural_language):
                text = f"{trigger}, {text}"
                stats["prefixed"] += 1
            captions.append(text)
        stats["candidates"] += len(captions)
        with Image.open(img) as im:
            width, height = im.size  # as stored, like sd-scripts reads it (no EXIF rotation)
        metadata[img.resolve().as_posix()] = {"caption": captions if len(captions) > 1 else captions[0], "image_size": [width, height]}
    return metadata, stats


def write_moss_metadata(metadata: dict, metadata_path: Path) -> None:
    tmp = Path(metadata_path).with_name(Path(metadata_path).name + ".tmp")
    tmp.write_text(json.dumps(metadata, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, metadata_path)


def create_moss_dataset_toml(project_name, dataset_path, metadata_path, n_images, base_res, max_bucket, out_dir, max_steps, batch_size, grad_acc):
    config_path = out_dir / f"{project_name}_dataset.toml"
    effective_batch = int(batch_size) * int(grad_acc)
    final_repeats = max(1, math.ceil((int(max_steps) * effective_batch) / max(1, int(n_images))))
    dataset_config = {
        "general": {
            "enable_bucket": True,
            "min_bucket_reso": 256,
            "max_bucket_reso": max_bucket,
            "bucket_reso_steps": 64,  # MOSS-Image needs multiples of 16
            "bucket_no_upscale": True
        },
        "datasets": [{
            "resolution": base_res,
            "subsets": [{
                "image_dir": Path(dataset_path).resolve().as_posix(),  # also how the app finds a run's dataset folder
                "metadata_file": Path(metadata_path).resolve().as_posix(),
                "num_repeats": final_repeats,
                "caption_dropout_rate": 0.05,
                # the whole caption is used, line breaks included; a list of captions is a set of candidates
                "enable_multiline_caption": True,
            }]
        }]
    }
    with open(config_path, "w", encoding="utf-8") as f:
        toml.dump(dataset_config, f)
    return str(config_path)


def safetensors_keys(file_path) -> List[str]:
    """Tensor names of a .safetensors file, from its header alone (8 bytes of length, then JSON)."""
    with open(file_path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        if not 0 < n < 512 * 1024 * 1024:
            raise ValueError("not a safetensors file")
        return [k for k in json.loads(f.read(n).decode("utf-8")) if k != "__metadata__"]


def is_convrot_int8_file(file_path) -> bool:
    """A ComfyUI pre-quantized ConvRot INT8 checkpoint (its quantized layers carry a .comfy_quant entry).
    sd-scripts detects these itself, so --convrot_int8 isn't passed for them."""
    try:
        return any(k.endswith(".comfy_quant") for k in safetensors_keys(file_path))
    except Exception:
        return False


SHARD_RE = re.compile(r"^(.*?)(\d+)-of-(\d+)\.safetensors$")


def missing_shards(file_path) -> List[str]:
    """For a split checkpoint (…-00001-of-00003.safetensors) sd-scripts is given the first file and loads the rest
    from the same folder. Returns the names that aren't there; a file that isn't the first part is reported too."""
    name = os.path.basename(str(file_path))
    m = SHARD_RE.match(name)
    if not m:
        return []
    prefix, count, width = name[:m.start(2)], int(m.group(3)), len(m.group(2))
    if int(m.group(2)) != 1:
        return [f"{name} is part {int(m.group(2))} of {count}: give the first part, {prefix}{1:0{width}d}-of-{m.group(3)}.safetensors"]
    folder = os.path.dirname(str(file_path))
    names = [f"{prefix}{i + 1:0{width}d}-of-{m.group(3)}.safetensors" for i in range(count)]
    return [n for n in names if not os.path.isfile(os.path.join(folder, n))]


def moss_model_errors(dit_p, te_p, vae_p, tokenizer_dir="") -> List[str]:
    errors = []
    for label, value in (("MOSS-Image DiT", dit_p), ("Qwen3.5-9B text encoder", te_p), ("FLUX.2 VAE", vae_p)):
        if not value or not os.path.isfile(value):
            errors.append(f"❌ {label} file not found: {value}")
            continue
        gone = missing_shards(value)
        if gone:
            errors.append(f"❌ {label}: " + (gone[0] if " is part " in gone[0] else f"split checkpoint is incomplete, missing {', '.join(gone)}"))
    if te_p and "w4a8" in os.path.basename(str(te_p)).lower():
        errors.append("❌ The W4A8 GPTQ text encoder (qwen3.5_9b_w4a8_gptq.safetensors) isn't supported by sd-scripts: "
                      "use qwen3.5_9b_int8_convrot.safetensors or the official model-00001-of-00004.safetensors.")
    if tokenizer_dir and not os.path.isdir(tokenizer_dir):
        errors.append(f"❌ Tokenizer folder not found: {tokenizer_dir} (leave it empty to download the tokenizer automatically)")
    return errors


def run_model_family(run_dir: Path | None, cfg: dict | None = None) -> str:
    """Which model a run trains: from its run.json, else from its training config (runs made before MOSS-Image
    support have neither marker and are Anima)."""
    try:
        family = json.loads((Path(run_dir) / "run.json").read_text(encoding="utf-8")).get("model_family")
        if family in MODEL_FAMILIES:
            return family
    except Exception:
        pass
    if cfg and (cfg.get("network_module") == MOSS_HIDDEN_SETTINGS["network_module"] or "text_encoder" in cfg):
        return MODEL_MOSS
    return MODEL_ANIMA


def model_file_keys(model_family: str) -> Tuple[str, ...]:
    """The training-config keys that hold a run's model files."""
    return ("pretrained_model_name_or_path", "text_encoder", "vae") if model_family == MODEL_MOSS else ("pretrained_model_name_or_path", "qwen3", "vae")


def refresh_moss_metadata(run_dir: Path, dataset_toml: Path) -> str | None:
    """Before a MOSS-Image run is continued: rebuild its metadata file from the captions as they are now, the way an
    Anima run reads its .txt files afresh at every launch. Returns an error message, or None."""
    try:
        subset = toml.load(str(dataset_toml))["datasets"][0]["subsets"][0]
        metadata_path, dataset_dir = Path(subset["metadata_file"]), subset["image_dir"]
        info = json.loads((Path(run_dir) / "run.json").read_text(encoding="utf-8"))
        source = info.get("caption_source") or CAPTIONS_NL    # a list of kinds; up to 1.18 one of three texts
        if not os.path.isdir(dataset_dir):
            return f"❌ Dataset folder not found: {dataset_dir}"
        metadata, stats = build_moss_metadata(dataset_dir, info.get("keyword", ""), source)
    except Exception as e:
        return f"❌ Could not rebuild this run's captions: {e}"
    if stats["missing"]:
        return (f"❌ {len(stats['missing'])} image(s) have no caption for this run's caption source "
                f"({describe_caption_source(stats['kinds'])}): {_examples(stats['missing'])}")
    if not metadata:
        return f"❌ No images found in {dataset_dir}"
    try:
        write_moss_metadata(metadata, metadata_path)
    except OSError as e:
        return f"❌ Could not write {metadata_path}: {e}"
    return None


def resolve_network_alpha(rank, alpha) -> float:
    """0 or empty = same as rank (LoRA output scale alpha/rank = 1.0, the app's behaviour before this setting)."""
    try:
        a = float(alpha)
    except (TypeError, ValueError):
        a = 0.0
    return float(int(rank)) if a <= 0 else a


def create_training_toml(project_name, config_save_dir, actual_output_dir, rank, lr, optimizer, max_steps, save_steps, sample_steps, models, prompt_path, train_seed, batch_size, grad_acc, halt_request_file, save_resume_state, blocks_to_swap=0, network_alpha=0,
                         model_family=MODEL_ANIMA, moss=None):
    """`models`: Anima {"dit_path", "qwen_path", "vae_path"}; MOSS-Image {"dit_path", "te_path", "vae_path"}.
    `moss`: MOSS-Image memory options {"convrot_int8", "convrot_int8_te", "h2d_only", "te_blocks_to_swap", "tokenizer_dir"}."""
    config_path = config_save_dir / f"{project_name}_training.toml"

    network_rank = int(rank)
    network_alpha = resolve_network_alpha(network_rank, network_alpha)
    
    opt_args = ["weight_decay=0.01"]
    if optimizer == "Prodigy":
        scheduler = "constant"
        opt_args = ["decouple=True", "weight_decay=0.01", "d_coef=1.0", "use_bias_correction=True", "safeguard_warmup=True", "betas=0.9,0.99"]
    else:
        scheduler = "cosine"

    training_config = {
        "pretrained_model_name_or_path": Path(models["dit_path"]).resolve().as_posix(),
        "qwen3": Path(models["qwen_path"]).resolve().as_posix() if model_family != MODEL_MOSS else None,  # Anima's text encoder
        "vae": Path(models["vae_path"]).resolve().as_posix(),
        "network_module": HIDDEN_SETTINGS["network_module"],
        "network_dim": int(rank),
        "network_alpha": network_alpha,
        "network_train_unet_only": HIDDEN_SETTINGS["network_train_unet_only"],
        "gradient_checkpointing": HIDDEN_SETTINGS["gradient_checkpointing"],
        "max_grad_norm": 1.0,
        "learning_rate": float(lr),
        "optimizer_type": optimizer,
        "optimizer_args": opt_args,
        "lr_scheduler": scheduler,
        "max_train_steps": int(max_steps),
        "train_batch_size": int(batch_size),
        "gradient_accumulation_steps": int(grad_acc),
        "mixed_precision": HIDDEN_SETTINGS["mixed_precision"],
        "output_dir": actual_output_dir.resolve().as_posix(),
        "output_name": project_name,
        "sample_prompts": Path(prompt_path).resolve().as_posix(),
        "sample_sampler": "euler",
        "timestep_sampling": HIDDEN_SETTINGS["timestep_sampling"],
        "discrete_flow_shift": HIDDEN_SETTINGS["discrete_flow_shift"],
        "sigmoid_scale": HIDDEN_SETTINGS["sigmoid_scale"],
        "weighting_scheme": HIDDEN_SETTINGS["weighting_scheme"],
        "cache_latents": True,
        "cache_latents_to_disk": True,
        "cache_text_encoder_outputs": True,
        "cache_text_encoder_outputs_to_disk": True,
        "attn_mode": "sdpa",
        "save_model_as": "safetensors",
        "save_precision": "bf16",
        "max_data_loader_n_workers": 4,
        "vae_chunk_size": 32,
        "vae_disable_cache": True,
        "seed": int(train_seed),
        # Halt & save: the trainer polls for this file once per step (see train_network.py, [TrainFlow]).
        "halt_request_file": Path(halt_request_file).resolve().as_posix(),
    }
    if model_family == MODEL_MOSS:
        moss = moss or {}
        # Anima-only keys out, MOSS-Image's in. The text encoder always runs in bf16 (or INT8) and the VAE in fp32.
        for key in ("qwen3", "sigmoid_scale", "weighting_scheme", "vae_chunk_size", "vae_disable_cache"):
            training_config.pop(key, None)
        training_config.update({
            "text_encoder": Path(models["te_path"]).resolve().as_posix(),
            "network_module": MOSS_HIDDEN_SETTINGS["network_module"],
            "timestep_sampling": MOSS_HIDDEN_SETTINGS["timestep_sampling"],
            "logit_mean": MOSS_HIDDEN_SETTINGS["logit_mean"],
            "logit_std": MOSS_HIDDEN_SETTINGS["logit_std"],
            "discrete_flow_shift": MOSS_HIDDEN_SETTINGS["discrete_flow_shift"],
            "attn_mode": MOSS_HIDDEN_SETTINGS["attn_mode"],
            "max_data_loader_n_workers": MOSS_HIDDEN_SETTINGS["max_data_loader_n_workers"],
            "persistent_data_loader_workers": MOSS_HIDDEN_SETTINGS["persistent_data_loader_workers"],
            "vae_batch_size": 1,
        })
        # ConvRot INT8 halves the weights' VRAM. Pre-quantized files are detected by sd-scripts and need no option.
        if moss.get("convrot_int8") and not is_convrot_int8_file(models["dit_path"]):
            training_config["convrot_int8"] = True
        if moss.get("convrot_int8_te") and not is_convrot_int8_file(models["te_path"]):
            training_config["convrot_int8_text_encoder"] = True
        if int(blocks_to_swap or 0) > 0 and moss.get("h2d_only"):
            # LoRA training only: the frozen base stays on the CPU and is only ever copied to the GPU.
            training_config["block_swap_h2d_only"] = True
        if int(moss.get("te_blocks_to_swap") or 0) > 0:
            # Text-encoder layers streamed from the CPU while captions are cached, instead of the whole model on the GPU.
            training_config["text_encoder_blocks_to_swap"] = int(moss["te_blocks_to_swap"])
        if (moss.get("tokenizer_dir") or "").strip():
            training_config["tokenizer_cache_dir"] = Path(moss["tokenizer_dir"].strip()).resolve().as_posix()
    # 0 (or less) disables the interval; sd-scripts would otherwise divide by zero.
    if int(save_steps) > 0:
        training_config["save_every_n_steps"] = int(save_steps)
        if save_resume_state:
            # Resumable state (weights + optimizer + scheduler + RNG + step) next to each checkpoint;
            # older states are pruned so only the two most recent remain.
            training_config["save_state"] = True
            training_config["save_last_n_steps_state"] = int(save_steps)
    if int(sample_steps) > 0:
        training_config["sample_every_n_steps"] = int(sample_steps)
    if int(blocks_to_swap or 0) > 0:
        # Low VRAM: keep this many of the DiT's transformer blocks in system RAM and stream them in (slower).
        training_config["blocks_to_swap"] = int(blocks_to_swap)
    with open(config_path, "w", encoding="utf-8") as f: toml.dump(training_config, f)
    return str(config_path)


def get_latest_images(sample_dir, since: float = 0.0):
    """Sample images in sample_dir, newest first. `since` hides images left over from earlier runs."""
    if sample_dir is None or not sample_dir.exists(): return []
    images = glob.glob(str(sample_dir / "*.png")) + glob.glob(str(sample_dir / "*.jpg")) + glob.glob(str(sample_dir / "*.webp"))
    stamped = []
    for img in images:
        try:
            mtime = os.path.getmtime(img)
        except OSError:
            continue  # deleted between glob and stat
        if mtime >= since - 1.0:
            stamped.append((mtime, img))
    stamped.sort(reverse=True)

    def caption(img):
        m = SAMPLE_NAME_RE.search(Path(img).name)
        return f"step {int(m.group(1))} · prompt {int(m.group(2)) + 1}" if m else Path(img).name
    return [(img, caption(img)) for _, img in stamped]


# ==========================================
# CROPPER CLASS (U2Net Head-First + Buckets)
# ==========================================
class SmartCropper:
    def __init__(self) -> None:
        self.session: rt.InferenceSession | None = None
        self.model_path: Path = ROOT / "models" / "u2net" / "u2net.onnx"

    def load_model(self) -> str:
        if self.session is not None: 
            return "Already loaded"
        providers = [('CUDAExecutionProvider', {'device_id': 0}), 'CPUExecutionProvider']
        self.session = rt.InferenceSession(str(self.model_path), providers=providers)
        return "GPU" if "CUDA" in self.session.get_providers()[0] else "CPU"

    def get_valid_buckets(self, side_min: int, side_max: int) -> List[Tuple[int, int]]:
        s_min, s_max = int(side_min), int(side_max)
        buckets = {(s_min, s_min)} 
        for s in range(s_min + 64, s_max + 64, 64):
            buckets.add((s_min, s))
            buckets.add((s, s_min))
        return sorted(list(buckets), key=lambda x: (x[0] * x[1]))

    def get_best_bucket(self, w: int, h: int, buckets: List[Tuple[int, int]]) -> Tuple[Tuple[int, int], str]:
        orig_ar = w / h
        log_orig = math.log(orig_ar)
        best_b = buckets[0]
        min_diff = float('inf')
        
        for b in buckets:
            b_ar = b[0] / b[1]
            diff = abs(math.log(b_ar) - log_orig)
            if diff < min_diff:
                min_diff = diff
                best_b = b
        
        reason = f"AR: {orig_ar:.2f} -> {best_b[0]/best_b[1]:.2f}"
        return best_b, reason

    def process_image(self, original_img: np.ndarray, tw: int, th: int) -> np.ndarray:
        """Crop/resize an upright RGB image to (tw, th), keeping the U2Net-detected subject's top in frame."""
        h_orig, w_orig = original_img.shape[:2]

        if abs((w_orig / h_orig) - (tw / th)) < 0.01:
            return cv2.resize(original_img, (tw, th), interpolation=cv2.INTER_AREA)

        low_res_scale = 1024 / max(h_orig, w_orig)
        img_sm = cv2.resize(original_img, (int(w_orig*low_res_scale), int(h_orig*low_res_scale)), interpolation=cv2.INTER_AREA)

        input_size = 320
        img_inp = cv2.resize(img_sm, (input_size, input_size), interpolation=cv2.INTER_AREA)
        img_inp = img_inp.astype(np.float32) / 255.0
        # ImageNet mean/std in RGB order, as rembg feeds U2Net (the input used to be BGR from cv2.imread)
        img_inp -= [0.485, 0.456, 0.406]
        img_inp /= [0.229, 0.224, 0.225]
        input_tensor = np.expand_dims(np.transpose(img_inp, (2, 0, 1)), 0)

        mask = self.session.run(None, {self.session.get_inputs()[0].name: input_tensor})[0][0][0]
        mask = cv2.resize(mask, (img_sm.shape[1], img_sm.shape[0]))

        y_idx, x_idx = np.where(mask > 0.15)
        if len(y_idx) > 0:
            top_y = int(np.min(y_idx) / low_res_scale)
            center_x = int(np.mean(x_idx) / low_res_scale)
        else:
            top_y, center_x = h_orig // 4, w_orig // 2

        scale = max(tw / w_orig, th / h_orig)
        cw, ch = int(tw / scale), int(th / scale)
        y1 = max(0, min(top_y - int(ch * 0.05), h_orig - ch))
        x1 = max(0, min(center_x - cw // 2, w_orig - cw))

        return cv2.resize(original_img[y1:y1+ch, x1:x1+cw], (tw, th), interpolation=cv2.INTER_AREA)

    def unload_model(self) -> None:
        self.session = None

smart_cropper = SmartCropper()

def generate_bucket_summary(bucket_counts: dict) -> List[str]:
    """Generates a nicely formatted text report on image distribution."""
    if not bucket_counts:
        return []
        
    lines = ["", "📊 Bucket Distribution Summary:"]
    total = 0
    # Sort keys (WxH tuples) by area for pretty printing
    for bkt in sorted(bucket_counts.keys(), key=lambda x: x[0] * x[1]):
        count = bucket_counts[bkt]
        total += count
        lines.append(f"  ├─ {bkt[0]}x{bkt[1]}: {count} images")
    lines.append(f"  └─ Total Dataset Size: {total} images")
    lines.append("")
    return lines

EXIF_ORIENTATION_TAG = 0x0112
BUCKET_MANIFEST = "bucketing_manifest.json"


def exif_orientation(img: Image.Image) -> int:
    try:
        return int(img.getexif().get(EXIF_ORIENTATION_TAG, 1) or 1)
    except Exception:
        return 1


def oriented_size(img: Image.Image) -> Tuple[int, int]:
    """(width, height) as the image is meant to be displayed. EXIF orientations 5-8 are rotated by 90°,
    which is how phones store portrait photos (landscape pixels + a rotate flag)."""
    w, h = img.size
    return (h, w) if exif_orientation(img) in (5, 6, 7, 8) else (w, h)


def _flatten_rgb(im: Image.Image) -> np.ndarray:
    """Flatten any transparency onto white; RGB uint8 array."""
    if im.mode in ("RGBA", "LA", "PA") or (im.mode == "P" and "transparency" in im.info):
        im = im.convert("RGBA")
        canvas = Image.new("RGBA", im.size, (255, 255, 255, 255))
        canvas.alpha_composite(im)
        im = canvas
    return np.asarray(im.convert("RGB"))


def load_rgb_upright(img_path: Path) -> np.ndarray:
    """Decode with PIL (non-ASCII paths work on Windows, unlike cv2.imread), apply the EXIF orientation,
    and flatten any transparency onto white. Returns an RGB uint8 array."""
    with Image.open(img_path) as im:
        return _flatten_rgb(ImageOps.exif_transpose(im))


# ---------- videos / GIFs / AVIF / JXL / other formats -> PNG original ----------
def _pil_middle_frame(path: Path) -> Tuple[np.ndarray, str]:
    ext = path.suffix.lower()
    if ext == ".jxl" and not JXL_PLUGIN:
        raise ValueError("JPEG XL needs pillow-jxl-plugin: re-run Install_Requirements.bat")
    if ext in (".heic", ".heif", ".hif") and not HEIF_PLUGIN:
        raise ValueError("HEIC/HEIF needs pillow-heif: re-run Install_Requirements.bat")
    with Image.open(path) as im:
        n = max(1, int(getattr(im, "n_frames", 1) or 1))
        animated = n > 1 and im.format in ANIMATED_PIL_FORMATS
        if animated:
            idx = n // 2
            im.seek(idx)  # Pillow composites GIF frames (disposal, partial updates) into full frames
            frame = im.copy()
            what = f"frame {idx + 1} of {n}"
        else:
            frame = ImageOps.exif_transpose(im)  # stills: honour EXIF orientation like any photo
            what = ("converted" if n == 1 else f"converted (first page of {n})" if im.format == "TIFF"
                    else "converted (flattened image, not the separate layers)" if im.format == "PSD"
                    else f"converted (main image of {n})" if im.format == "HEIF"
                    else f"converted (first of {n} images)")
        rgb = _flatten_rgb(frame)
    return rgb, what


def _open_video(path: Path, allow_copy: bool = True):
    """cv2.VideoCapture, with fallbacks for paths OpenCV/FFmpeg can't open on Windows (non-ASCII names):
    the 8.3 short path, then a temporary ASCII-named copy. Returns (capture, path_used, temp_copy_or_None)."""
    cap = cv2.VideoCapture(str(path))
    if cap.isOpened():
        return cap, str(path), None
    cap.release()
    if str(path).isascii():
        return None, None, None
    if platform.system() == "Windows":
        try:
            import ctypes
            buf = ctypes.create_unicode_buffer(32768)
            if ctypes.windll.kernel32.GetShortPathNameW(str(path), buf, 32768) and buf.value.isascii():
                cap = cv2.VideoCapture(buf.value)
                if cap.isOpened():
                    return cap, buf.value, None
                cap.release()
        except Exception:
            pass
    if not allow_copy:
        return None, None, None
    import tempfile
    for base in (tempfile.gettempdir(), os.environ.get("SystemDrive", "C:") + os.sep if platform.system() == "Windows" else "/tmp"):
        if not base.isascii():
            continue
        try:
            tmp_dir = Path(tempfile.mkdtemp(prefix="trainflow_", dir=base))
            tmp = tmp_dir / ("video" + path.suffix.lower())
            shutil.copyfile(path, tmp)
            cap = cv2.VideoCapture(str(tmp))
            if cap.isOpened():
                return cap, str(tmp), tmp
            cap.release()
            shutil.rmtree(tmp_dir, ignore_errors=True)
        except OSError:
            continue
    return None, None, None


def _video_middle_frame(path: Path) -> Tuple[np.ndarray, str]:
    cap, src, tmp = _open_video(path)
    if cap is None:
        raise ValueError("can't open the video (unsupported codec, damaged file, or a path OpenCV can't read)")
    try:
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        frame, idx = None, None
        if n > 0:
            idx = n // 2
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok:
                frame = None
        if frame is None:
            # Frame count missing or seek failed: count by decoding, then decode again up to the middle.
            cap.release()
            cap = cv2.VideoCapture(src)
            n = 0
            while cap.grab():
                n += 1
            cap.release()
            if n == 0:
                raise ValueError("no decodable frames")
            idx = n // 2
            cap = cv2.VideoCapture(src)
            for _ in range(idx):
                cap.grab()
            ok, frame = cap.read()
            if not ok or frame is None:
                raise ValueError(f"couldn't decode frame {idx + 1} of {n}")
        # OpenCV (4.5+, FFmpeg backend) applies a phone video's rotation flag itself.
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), f"frame {idx + 1} of {n}"
    finally:
        cap.release()
        if tmp is not None:
            shutil.rmtree(tmp.parent, ignore_errors=True)


def extract_media_frame(path: Path, kind: str | None = None) -> Tuple[np.ndarray, str]:
    """RGB still for a video / GIF / AVIF / JXL / other format: the middle frame of anything animated."""
    if (kind or ("video" if path.suffix.lower() in VIDEO_EXTS else "image")) == "video":
        return _video_middle_frame(path)
    return _pil_middle_frame(path)


def _probe(path: Path) -> Tuple[str, str] | None:
    """(kind, label) if Pillow or OpenCV can decode this file, else None. Reads headers only."""
    try:
        with Image.open(path) as im:
            return "image", im.format or path.suffix.lstrip(".").upper()
    except Exception:
        pass
    cap = None
    try:
        cap, _, _ = _open_video(path, allow_copy=False)
        if cap is not None and int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0) > 0:  # audio-only files have no width
            if int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) > 0 or cap.read()[0]:
                return "video", "video"
    except Exception:
        pass
    finally:
        if cap is not None:
            cap.release()
    return None


def find_convertible(folder: Path, probe_unknown: bool = True) -> Tuple[List[Tuple[Path, str, str]], List[Path]]:
    """Files in the dataset folder that bucketing turns into PNG originals, as (path, kind, label), and the
    unknown files that nothing could decode. Known video/GIF/AVIF/JXL extensions always count; with
    probe_unknown, so does any other file Pillow or OpenCV can decode (TIFF, TGA, PSD, .jfif, .jpg_large, ...)."""
    found, undecodable = [], []
    if not folder.is_dir():
        return found, undecodable
    for f in sorted(folder.iterdir()):
        if not f.is_file():
            continue
        ext, name = f.suffix.lower(), f.name.lower()
        if ext in VIDEO_EXTS:
            found.append((f, "video", "video"))
        elif ext in PIL_CONVERT_EXTS:
            found.append((f, "image", ext.lstrip(".").upper()))
        elif (probe_unknown and ext not in VALID_IMAGE_EXTS and ext not in NEVER_PROBE_EXTS
              and name not in NEVER_PROBE_NAMES and not name.startswith(".")):
            hit = _probe(f)
            if hit:
                found.append((f, *hit))
            else:
                undecodable.append(f)
    return found, undecodable


def unconverted_media(folder: Path) -> List[Path]:
    """Files bucketing would still convert (videos, GIFs, AVIF, JXL, other decodable formats)."""
    return [f for f, _, _ in find_convertible(folder)[0]]


def trainer_skips(f: Path) -> bool:
    """sd-scripts can't read this file as-is (it reads .jxl itself when pillow_jxl is installed)."""
    return not (f.suffix.lower() == ".jxl" and JXL_PLUGIN)


def _file_fingerprint(p: Path) -> dict:
    st = p.stat()
    return {"bytes": st.st_size, "mtime_ns": st.st_mtime_ns}


def _load_manifest(backup_dir: Path) -> dict:
    mf = backup_dir / BUCKET_MANIFEST
    if mf.exists():
        try:
            with open(mf, "r", encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}
    return {}


def _save_manifest(backup_dir: Path, manifest: dict) -> None:
    mf = backup_dir / BUCKET_MANIFEST
    tmp = mf.with_name(mf.name + ".part")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1, ensure_ascii=False)
    os.replace(tmp, mf)


# ---------- duplicate check ----------
# Exact duplicates: same SHA-256. Likely duplicates (re-saved, resized, recompressed, watermarked or mirrored
# copies) must pass every check:
#   - 64-bit difference hash within DUP_DHASH_MAX bits and aspect ratio within DUP_ASPECT_TOL (fast pre-filter);
#   - colour: 90th percentile of per-pixel colour difference between 16x16 thumbnails <= DUP_THUMB_MAX. Tells anime
#     colour variants (same composition, different hair colour) apart, which a grayscale hash can't;
#   - structure: correlation of contrast-normalised 64x64 grayscale >= DUP_NCC_MIN. Tells different line-art
#     sketches apart, which thumbnails can't (thin lines vanish when shrunk);
#   - images with no structure at all (solid fills) only match within DUP_FLAT_MAX levels of colour.
# Measured on real photos, near-identical flat artworks, same-pose sketches and solid colours: no false positives in
# 12,346 pairs; re-saves (resize, JPEG/WebP, watermark, mirror) caught; brightness edits and crops aren't flagged.
DUPLICATES_DIR = "duplicates"
DUPLICATES_LOG = "duplicates.log"  # not .txt: in a dataset folder that would be read as a caption
DUP_CACHE = ".duplicate_check_cache.json"
DUP_DHASH_MAX = 10
DUP_THUMB_MAX = 18.0
DUP_NCC_MIN = 0.93     # re-saved sketches >= 0.982; closest different sketches 0.857
DUP_FLAT_STD = 2.0     # 64x64 grayscale std below this = no structure
DUP_FLAT_MAX = 4
DUP_ASPECT_TOL = 0.02


def _image_signature(path: Path) -> dict:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    with Image.open(path) as im:
        w, h_ = oriented_size(im)
        if im.format == "JPEG":
            im.draft("RGB", (128, 128))  # decode at reduced size; plenty for a 16x16 thumbnail
        rgb = Image.fromarray(_flatten_rgb(ImageOps.exif_transpose(im)))
    import base64
    gray = np.asarray(rgb.convert("L").resize((9, 8), Image.LANCZOS), np.int16)
    bits = lambda a: int("".join("1" if b else "0" for b in (a[:, 1:] > a[:, :-1]).flatten()), 2)
    thumb = np.asarray(rgb.resize((16, 16), Image.BOX), np.uint8)
    g64 = np.asarray(rgb.convert("L").resize((64, 64), Image.BOX), np.uint8)
    return {"v": 2, "sha": h.hexdigest(), "w": w, "h": h_, "dh": bits(gray), "dhm": bits(gray[:, ::-1]),
            "thumb": thumb.tobytes().hex(), "g64": base64.b64encode(g64.tobytes()).decode("ascii")}


def dataset_items(path: Path) -> dict:
    """{stem: original file} for every image in the dataset: its original in original_images/ when there is one,
    otherwise the file in the dataset folder (not bucketed yet, or a PNG bucketing kept in place)."""
    backup = path / "original_images"
    items: dict = {}
    if backup.is_dir():
        for f in sorted(backup.iterdir()):
            if f.is_file() and f.suffix.lower() in VALID_IMAGE_EXTS:
                items.setdefault(f.stem, f)
    for f in sorted(path.iterdir()):
        if f.is_file() and f.suffix.lower() in VALID_IMAGE_EXTS:
            items.setdefault(f.stem, f)
    return items


def find_duplicates(path: Path, write_cache: bool = True) -> List[dict]:
    """Groups of duplicates among the dataset's images, each {"keep": stem, "drop": [(stem, reason)], "info": {...}}.
    write_cache=False leaves the folder untouched (the inspector only reads)."""
    items = dataset_items(path)
    if len(items) < 2:
        return []
    cache_dir = path / "original_images" if (path / "original_images").is_dir() else path
    cache_file = cache_dir / DUP_CACHE
    try:
        cache = json.loads(cache_file.read_text(encoding="utf-8")) if cache_file.exists() else {}
    except Exception:
        cache = {}
    sigs, fresh = {}, {}
    for stem, f in items.items():
        key = str(f.relative_to(path))
        st = f.stat()
        rec = cache.get(key)
        if not (rec and rec.get("v") == 2 and rec.get("bytes") == st.st_size and rec.get("mtime_ns") == st.st_mtime_ns):
            try:
                rec = dict(_image_signature(f), bytes=st.st_size, mtime_ns=st.st_mtime_ns)
            except Exception:
                continue  # unreadable files are reported by bucketing itself
        fresh[key] = rec
        sigs[stem] = rec
    if write_cache and fresh != cache:  # don't touch the file when nothing changed
        try:
            tmp = cache_file.with_name(cache_file.name + ".part")
            tmp.write_text(json.dumps(fresh), encoding="utf-8")
            os.replace(tmp, cache_file)
        except OSError:
            pass

    stems = list(sigs)
    n = len(stems)
    parent = list(range(n))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    match: dict = {}  # (i, j) -> reason
    by_sha: dict = {}
    for i, s in enumerate(stems):
        by_sha.setdefault(sigs[s]["sha"], []).append(i)
    for idx in by_sha.values():
        for j in idx[1:]:
            parent[find(j)] = find(idx[0]); match[(idx[0], j)] = "identical file"
    dh = np.array([sigs[s]["dh"] for s in stems], np.uint64)
    dhm = np.array([sigs[s]["dhm"] for s in stems], np.uint64)
    thumbs = np.stack([np.frombuffer(bytes.fromhex(sigs[s]["thumb"]), np.uint8).reshape(16, 16, 3) for s in stems]).astype(np.int16)
    aspect = np.array([sigs[s]["w"] / max(1, sigs[s]["h"]) for s in stems])
    import base64
    g64 = np.stack([np.frombuffer(base64.b64decode(sigs[s]["g64"]), np.uint8).reshape(64, 64) for s in stems]).astype(np.float32)
    flat = g64.reshape(n, -1).std(axis=1) < DUP_FLAT_STD
    z = g64 - g64.mean(axis=(1, 2), keepdims=True)
    z /= np.maximum(np.linalg.norm(z.reshape(n, -1), axis=1), 1e-6)[:, None, None]
    mean_rgb = thumbs.mean(axis=(1, 2))
    popcount = np.bitwise_count if hasattr(np, "bitwise_count") else (lambda x: np.array([bin(int(v)).count("1") for v in x]))
    for i in range(n - 1):
        j = np.arange(i + 1, n)
        ok_aspect = np.abs(aspect[j] / aspect[i] - 1) <= DUP_ASPECT_TOL
        for flipped, hashes, label in ((False, dh, "same picture"), (True, dhm, "mirrored copy")):
            cand = j[ok_aspect & (popcount(dh[i] ^ hashes[j]) <= DUP_DHASH_MAX)]
            if cand.size == 0:
                continue
            if flat[i]:   # no structure: only another flat image of (almost) the same colour
                close = cand[flat[cand] & (np.abs(mean_rgb[cand] - mean_rgb[i]).max(axis=1) <= DUP_FLAT_MAX)]
            else:
                cand = cand[~flat[cand]]
                other = thumbs[cand][:, :, ::-1] if flipped else thumbs[cand]
                worst = np.abs(other - thumbs[i]).max(axis=3).reshape(len(cand), -1)  # per-pixel worst channel
                cand = cand[np.percentile(worst, 90, axis=1) <= DUP_THUMB_MAX] if len(cand) else cand
                zo = z[cand][:, :, ::-1] if flipped else z[cand]
                close = cand[(zo * z[i]).sum(axis=(1, 2)) >= DUP_NCC_MIN] if len(cand) else cand
            for k in close:
                k = int(k)
                if (i, k) not in match:
                    match[(i, k)] = label
                parent[find(k)] = find(i)
    groups: dict = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    out = []
    for members in groups.values():
        if len(members) < 2:
            continue
        def score(i):
            s = stems[i]
            return (sigs[s]["w"] * sigs[s]["h"], (path / f"{s}.txt").exists(), sigs[s]["bytes"], -i)
        keep = max(members, key=score)
        drop = []
        for i in members:
            if i == keep:
                continue
            reason = (match.get((min(i, keep), max(i, keep)))
                      or ("identical file" if sigs[stems[i]]["sha"] == sigs[stems[keep]]["sha"] else "same picture (via another copy)"))
            drop.append((stems[i], reason))
        out.append({"keep": stems[keep], "drop": drop,
                    "info": {stems[i]: (items[stems[i]].name, sigs[stems[i]]["w"], sigs[stems[i]]["h"]) for i in members}})
    return sorted(out, key=lambda g: g["keep"].lower())


def _set_aside(path: Path, stem: str, manifest: dict) -> List[Tuple[Path, Path]]:
    """Move everything tied to an image (dataset files, original, source, sidecars) into duplicates/.
    Returns the (from, to) pairs."""
    moved: List[Tuple[Path, Path]] = []
    for src_dir, dest_dir in ((path, path / DUPLICATES_DIR), (path / "original_images", path / DUPLICATES_DIR / "original_images")):
        if not src_dir.is_dir():
            continue
        key = stem.casefold()  # Windows: cat.png's caption may be saved as Cat.txt
        for f in sorted(src_dir.iterdir()):
            if not f.is_file() or f.name in (BUCKET_MANIFEST, DUP_CACHE):
                continue
            base = f.name[:-4] if f.suffix.lower() == ".xmp" else None
            comp = companion_of(f.name)   # image.toriigate.txt, image.wd.txt, …: a model's caption of this image
            if (f.stem.casefold() == key or (base is not None and key in (base.casefold(), Path(base).stem.casefold()))
                    or (comp is not None and comp[0].casefold() == key)):
                dest_dir.mkdir(parents=True, exist_ok=True)
                dest, n = dest_dir / f.name, 2
                while dest.exists():
                    dest, n = dest_dir / f"{f.stem}_{n}{f.suffix}", n + 1
                shutil.move(str(f), str(dest))
                moved.append((f, dest))
    manifest.pop(f"{stem}.png", None)
    return moved


def _write_duplicates_log(path: Path, groups: List[dict], set_aside: bool, moved: dict, carried: dict | None = None) -> Path | None:
    """Append this check's groups to <dataset>/duplicates.log. A report-only result identical to the last one
    isn't appended again."""
    log_file = path / DUPLICATES_LOG
    rel = lambda p: str(p.relative_to(path)).replace(os.sep, "/")
    items = dataset_items(path)  # after any set-aside: kept images are still here
    rows = []
    for g in groups:
        name, w, h = g["info"][g["keep"]]
        keep_path = items.get(g["keep"])
        rows.append(f"KEEP  {name}  {w}x{h}" + (f"  {rel(keep_path)}" if keep_path is not None else "")
                    + (f"  (caption copied from {carried[g['keep']]})" if carried and g["keep"] in carried else ""))
        for s, why in g["drop"]:
            n, w2, h2 = g["info"][s]
            line = f"COPY  {n}  {w2}x{h2}  {why}"
            if set_aside:
                # point at the original (what you'd move back), not the cropped copy that shares its name
                pairs = sorted(moved.get(s, []), key=lambda sd: (sd[0].name != n, sd[0].parent.name != "original_images"))
                dests = [d for _, d in pairs]
                if dests:
                    line += f"  -> {rel(dests[0])}"
            elif items.get(s) is not None:
                line += f"  {rel(items[s])}"
            rows.append(line)
        rows.append("")
    n_drop = sum(len(g["drop"]) for g in groups)
    summary = (f"{len(groups)} group(s), {n_drop} extra cop{'y' if n_drop == 1 else 'ies'} — "
               + ("set aside to duplicates/" if set_aside else "not moved (Set duplicates aside is off)"))
    body = summary + "\n" + "\n".join(rows)
    try:
        previous = log_file.read_text(encoding="utf-8") if log_file.exists() else ""
        if not set_aside and previous.rstrip().endswith(body.rstrip()):
            return log_file  # same report-only result as last time
        with open(log_file, "a", encoding="utf-8") as fh:
            fh.write(("\n" if previous else "") + f"=== {time.strftime('%Y-%m-%d %H:%M:%S')}  {body}")
        return log_file
    except OSError:
        return None


def report_duplicates(path: Path, set_aside: bool, manifest: dict | None = None) -> Generator[str, None, None]:
    console.append("🔍 Checking for duplicates...")
    yield console.text()
    groups = find_duplicates(path)
    if not groups:
        console.replace_last_if("🔍 Duplicate check: none found.", "Checking for duplicates")
        yield console.text()
        return
    n_drop = sum(len(g["drop"]) for g in groups)
    console.replace_last_if(f"🔍 Duplicate check: {len(groups)} group(s), {n_drop} extra cop{'y' if n_drop == 1 else 'ies'}:", "Checking for duplicates")
    for g in groups[:30]:
        name, w, h = g["info"][g["keep"]]
        drops = ", ".join(f"{g['info'][s][0]} ({g['info'][s][1]}×{g['info'][s][2]}, {why})" for s, why in g["drop"])
        console.append(f"   kept {name} ({w}×{h}) — {'set aside' if set_aside else 'duplicates'}: {drops}")
    if len(groups) > 30:
        console.append(f"   … and {len(groups) - 30} more group(s)")
    moved: dict = {}
    carried: dict = {}
    if set_aside:
        for g in groups:
            # The largest copy is kept. If only a copy being set aside has a caption, the kept one takes it over
            # (copied: the set-aside copy keeps its own).
            keep_txt = path / f"{g['keep']}.txt"
            if not keep_txt.is_file():
                by_size = sorted(g["drop"], key=lambda d: -(g["info"][d[0]][1] * g["info"][d[0]][2]))
                donor = next((path / f"{s}.txt" for s, _ in by_size if (path / f"{s}.txt").is_file()), None)
                if donor is not None:
                    try:
                        shutil.copy2(donor, keep_txt)
                        carried[g["keep"]] = donor.name
                        console.append(f"   📝 {g['info'][g['keep']][0]} had no caption: copied {donor.name} to {keep_txt.name}.")
                    except OSError as e:
                        console.append(f"   ⚠️ Could not copy {donor.name} to {keep_txt.name}: {e}")
            for kind in COMPANION_KINDS:      # the captions the captioner's models wrote, each kind on its own
                keep_nl = path / f"{g['keep']}{kind.suffix}"
                if keep_nl.is_file():
                    continue
                by_size = sorted(g["drop"], key=lambda d: -(g["info"][d[0]][1] * g["info"][d[0]][2]))
                nl_donor = next((path / f"{s}{kind.suffix}" for s, _ in by_size if (path / f"{s}{kind.suffix}").is_file()), None)
                if nl_donor is not None:
                    try:
                        shutil.copy2(nl_donor, keep_nl)
                        console.append(f"   📝 copied {nl_donor.name} to {keep_nl.name}.")
                    except OSError as e:
                        console.append(f"   ⚠️ Could not copy {nl_donor.name} to {keep_nl.name}: {e}")
            for s, _ in g["drop"]:
                moved[s] = _set_aside(path, s, manifest if manifest is not None else {})
        files = sum(len(v) for v in moved.values())
        console.append(f"   Moved {n_drop} image(s) ({files} files: captions, originals and sidecars too) to {DUPLICATES_DIR}/. Move them back to restore.")
    else:
        console.append("   Nothing moved (Set duplicates aside is off).")
    log_file = _write_duplicates_log(path, groups, set_aside, moved, carried)
    if log_file is not None:
        console.append(f"   📝 Full list in {log_file.name}")
    yield console.text()


def run_smart_crop_ui(dataset_dir: str, side_min: float, side_max: float, convert_other: bool = True,
                      set_aside_duplicates: bool = True) -> Generator[str, None, None]:
    """Bucket the dataset. Originals live in <dataset>/original_images and are never overwritten; the
    dataset folder holds one <stem>.png per original, generated from it. Re-running with different sizes
    regenerates those PNGs from the originals instead of treating them as new originals."""
    path = Path(dataset_dir) if dataset_dir else None

    if path is None or not path.is_dir():
        console.append("❌ Error: Dataset path invalid!")
        yield console.text()
        return
    if training_uses_folder(path):
        console.append("⚠️ Bucketing: training is running on this dataset and reads these files — stop or wait for it first.")
        yield console.text()
        return

    backup_dir = path / "original_images"
    valid_exts = VALID_IMAGE_EXTS

    # Bucket sides must be multiples of 64 (sd-scripts' bucket step). Round Min up and Max down so the
    # buckets stay inside what was entered.
    try:
        entered_min, entered_max = int(side_min), int(side_max)
    except (TypeError, ValueError):
        console.append("❌ Min Side and Max Side must be numbers.")
        yield console.text()
        return
    side_lo = max(64, -(-entered_min // 64) * 64)
    side_hi = max(64, entered_max // 64 * 64)
    if (side_lo, side_hi) != (entered_min, entered_max):
        console.append(f"ℹ️ Bucket sides are multiples of 64: using Min Side {side_lo} and Max Side {side_hi} "
                       f"(entered {entered_min} and {entered_max}).")
    if side_lo > side_hi:
        console.append(f"❌ Min Side ({side_lo}) is larger than Max Side ({side_hi}). Nothing was changed.")
        yield console.text()
        return

    available_buckets = smart_cropper.get_valid_buckets(side_lo, side_hi)
    console.append(f"📋 Buckets configured: {len(available_buckets)}")
    yield console.text()

    manifest = _load_manifest(backup_dir)
    # Names are compared ignoring letter case: Windows treats Cat.png and cat.png as the same file, so two
    # originals that differ only in case would be bucketed onto one output and share one caption.
    backup_files = sorted(f for f in backup_dir.iterdir() if f.is_file() and f.suffix.lower() in valid_exts) if backup_dir.is_dir() else []
    backup_by_key: dict = {}
    for f in backup_files:
        backup_by_key.setdefault(f.stem.casefold(), []).append(f)
    backup_stems = {f.stem for f in backup_files}
    clashes = [", ".join(f"original_images/{f.name}" for f in files) for files in backup_by_key.values() if len(files) > 1]

    # 1. Classify what is in the dataset folder.
    #    <stem>.png next to an original named <stem> is what bucketing wrote for it. If it no longer matches
    #    what bucketing wrote (per the manifest), someone edited or replaced it: leave it alone rather than
    #    overwrite it. Any other file whose name matches an original is a new file that would collide with it.
    new_originals: List[Path] = []
    convertible, undecodable = find_convertible(path, probe_unknown=bool(convert_other))
    media = [f for f, _, _ in convertible]
    kinds = {f: (kind, label) for f, kind, label in convertible}
    edited: set = set()
    for f in sorted(path.iterdir()):
        if not f.is_file() or f.suffix.lower() not in valid_exts:
            continue
        key = f.stem.casefold()
        if key in backup_by_key:
            if f.stem in backup_stems and f.suffix.lower() == ".png":
                rec = manifest.get(f.name)
                if rec is not None and {"bytes": rec.get("bytes"), "mtime_ns": rec.get("mtime_ns")} != _file_fingerprint(f):
                    edited.add(f.name)
                continue  # produced by an earlier run (or pre-manifest output): regenerate from the original if needed
            clashes.append(f"{f.name} (an original named '{backup_by_key[key][0].name}' is already in original_images/)")
            continue
        new_originals.append(f)

    # Two new originals with the same name (cat.jpg + cat.png, cat.mp4 + cat.gif, Cat.png + cat.jpg) would both
    # become cat.png. A video/GIF/other format whose name matches an existing original would replace it.
    stems: dict = {}
    for f in new_originals + media:
        stems.setdefault(f.stem.casefold(), []).append(f.name)
    clashes += [", ".join(names) for names in stems.values() if len(names) > 1]
    clashes += [f"{f.name} (an original named '{backup_by_key[f.stem.casefold()][0].name}' is already in original_images/)"
                for f in media if f.stem.casefold() in backup_by_key]
    if clashes:
        console.append("❌ Bucketing aborted, nothing was changed. These files share a name and would overwrite each other:")
        for names in clashes:
            console.append(f"  • {names}")
        console.append("  Rename them (and their .txt captions) and run again.")
        yield console.text()
        return

    # 1b. Videos / GIFs / AVIF: save a PNG original (middle frame, or the decoded image) in original_images/,
    #     then move the source file there too. The crop step below treats the PNG like any other original.
    if media:
        console.append(f"🎞️ Converting {len(media)} video/GIF/other-format file(s) to PNG originals...")
        yield console.text()
        converted, failed_media = 0, 0
        for f in media:
            try:
                rgb, what = extract_media_frame(f, kinds[f][0])
                backup_dir.mkdir(parents=True, exist_ok=True)
                frame_png = backup_dir / f"{f.stem}.png"
                tmp = frame_png.with_name(frame_png.name + ".part")
                Image.fromarray(rgb).save(tmp, format="PNG", compress_level=4)
                os.replace(tmp, frame_png)
                dest, n = backup_dir / f.name, 2
                while dest.exists():  # keep every source; never overwrite one
                    dest, n = backup_dir / f"{f.stem}_{n}{f.suffix}", n + 1
                try:
                    shutil.move(str(f), str(dest))
                except Exception:
                    # Undo the PNG original: the source stays where it was, so the next run converts it again
                    # instead of finding a clash with its own leftover frame.
                    frame_png.unlink(missing_ok=True)
                    raise
                converted += 1
                console.append(f"   {kinds[f][1]} {f.name} → {what}, {rgb.shape[1]}×{rgb.shape[0]}")
            except Exception as e:
                failed_media += 1
                console.append(f"⚠️ {f.name}: {e} — left in the dataset folder, unchanged.")
            yield console.text()
        console.append(f"🎞️ Converted {converted}" + (f", ❌ failed {failed_media}" if failed_media else "")
                       + (". Sources moved to original_images/." if converted else "."))
        yield console.text()
    if undecodable:
        console.append(f"ℹ️ Left {len(undecodable)} file(s) that aren't images or videos Pillow/OpenCV can read: {_examples([f.name for f in undecodable])}")
    if not convert_other:
        console.append("ℹ️ Converting other formats is off: only videos, GIF, AVIF, JXL and HEIC were converted.")

    # 2. Move new originals aside. A PNG that is already upright and exactly bucket-sized is kept in place.
    moved = 0
    for f in new_originals:
        try:
            if f.suffix.lower() == '.png':
                with Image.open(f) as img:
                    if img.size in available_buckets and exif_orientation(img) == 1:
                        continue
        except Exception:
            pass
        backup_dir.mkdir(parents=True, exist_ok=True)
        dest = backup_dir / f.name
        if dest.exists():  # unreachable given the stem check above; never overwrite an original
            console.append(f"⚠️ {f.name}: already exists in original_images, left untouched.")
            continue
        shutil.move(str(f), str(dest))
        moved += 1
    if moved:
        console.append(f"📦 Moved {moved} new originals to original_images/")

    # 2b. Duplicates among all originals (new and from earlier runs); extra copies go to duplicates/.
    try:
        yield from report_duplicates(path, bool(set_aside_duplicates), manifest)
        if set_aside_duplicates and backup_dir.is_dir():
            _save_manifest(backup_dir, manifest)
    except Exception as e:
        console.append(f"⚠️ Duplicate check failed: {e}")

    # 3. Task preparation (Idempotency + Statistics collection)
    originals = sorted(f for f in backup_dir.glob('*') if f.is_file() and f.suffix.lower() in valid_exts) if backup_dir.is_dir() else []
    tasks = []
    bucket_counts = {}
    skipped = 0
    kept_edited = []
    unreadable = []

    for orig in originals:
        try:
            with Image.open(orig) as img:
                w, h = oriented_size(img)
            (tw, th), reason = smart_cropper.get_best_bucket(w, h, available_buckets)
            out_p = path / f"{orig.stem}.png"

            if out_p.name in edited:
                kept_edited.append(out_p.name)
                continue
            if out_p.exists():
                with Image.open(out_p) as check:
                    if check.size == (tw, th):
                        skipped += 1
                        bucket_counts[(tw, th)] = bucket_counts.get((tw, th), 0) + 1
                        continue
            tasks.append((orig, out_p, tw, th))
        except Exception as e:
            unreadable.append(f"{orig.name}: {e}")

    # PNGs that were already bucket-sized stay in the dataset folder as their own original: count them too.
    backup_now = {f.stem for f in originals}
    for f in path.iterdir():
        if f.is_file() and f.suffix.lower() == ".png" and f.stem not in backup_now:
            try:
                with Image.open(f) as im:
                    if im.size in available_buckets:
                        bucket_counts[im.size] = bucket_counts.get(im.size, 0) + 1
            except Exception:
                pass

    for name in unreadable:
        console.append(f"⚠️ Could not read original {name}")
    if kept_edited:
        console.append(f"✋ Kept {len(kept_edited)} image(s) unchanged because they were modified after bucketing: {', '.join(kept_edited[:10])}{' …' if len(kept_edited) > 10 else ''}")
        console.append("   Delete one to have it regenerated from its original.")

    if not tasks:
        console.append(f"✅ All {skipped} images are already bucketed correctly.")
        console.extend(generate_bucket_summary(bucket_counts))
        yield console.text()
        return

    # 4. Multi-threaded inference
    processed = 0
    failed = 0
    try:
        console.append(f"🚀 Model: {smart_cropper.load_model()}")
        console.append(f"⚙️ Processing {len(tasks)} images (Skipped: {skipped})...")
        yield console.text()

        lock = threading.Lock()

        def worker(task_data: Tuple[Path, Path, int, int]) -> str | None:
            in_p, out_p, tw, th = task_data
            nonlocal processed, failed
            try:
                img = load_rgb_upright(in_p)
                res = smart_cropper.process_image(img, tw, th)
                tmp = out_p.with_name(out_p.name + ".part")
                Image.fromarray(res).save(tmp, format="PNG", compress_level=4)
                os.replace(tmp, out_p)  # never leave a half-written PNG in the dataset
                fp = _file_fingerprint(out_p)
                with lock:
                    processed += 1
                    bucket_counts[(tw, th)] = bucket_counts.get((tw, th), 0) + 1
                    manifest[out_p.name] = {"source": in_p.name, "size": [tw, th], **fp}
                return None
            except Exception as e:
                with lock:
                    failed += 1
                return f"⚠️ {in_p.name}: {str(e)}"

        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = [executor.submit(worker, t) for t in tasks]

            for future in as_completed(futures):
                err = future.result()
                if err: console.append(err)

                done = processed + failed
                if done % 5 == 0 or done == len(tasks):
                    msg = f"🔄 Progress: {done}/{len(tasks)}"
                    console.replace_last_if(msg, "Progress:")
                    yield console.text()

        console.append(f"✅ Done! Processed: {processed}" + (f" | ❌ Failed: {failed} (their originals are untouched in original_images/)" if failed else ""))

    except Exception as e:
        console.append(f"❌ Error: {str(e)}")
    finally:
        smart_cropper.unload_model()
        try:
            if backup_dir.is_dir():
                _save_manifest(backup_dir, manifest)
        except Exception as e:
            console.append(f"⚠️ Could not save {BUCKET_MANIFEST}: {e}")
        console.extend(generate_bucket_summary(bucket_counts))
        yield console.text()


# ==========================================
# EMBEDDED TAGS: see embedded_tags.py (shared with tools/toriigate-captioner)
# ==========================================
import embedded_tags  # noqa: E402
from embedded_tags import KAOMOJIS, EmbeddedTagIndex, NL_CAPTION_SUFFIX  # noqa: E402
assert embedded_tags.BUCKET_MANIFEST == BUCKET_MANIFEST


# ==========================================
# TAGGERS: see taggers.py (shared with tools/toriigate-captioner)
# ==========================================
class WDTagger(OnnxTagger):
    """A tagger from taggers.py with its files under this app's models/ folder. The WD model by default: the name is
    the one this class has always had."""
    def __init__(self, key: str = DEFAULT_TAGGER):
        super().__init__(key, ROOT / "models")


wd_tagger = WDTagger()
_taggers = {DEFAULT_TAGGER: wd_tagger}


def tagger_for(key: str) -> OnnxTagger:
    if key not in TAGGERS:
        raise ValueError(f"unknown tagger: {key!r}")
    if key not in _taggers:
        _taggers[key] = WDTagger(key)
    return _taggers[key]

# ==========================================
# GUI EXECUTOR FUNCTIONS
# ==========================================

def tag_key(tag: str) -> str:
    """What makes two spellings the same tag: letter case, _ or space, and \\( or ( don't."""
    return re.sub(r"\s+", " ", tag.replace("\\(", "(").replace("\\)", ")").replace("_", " ")).strip().lower()


def add_new_tags(caption: str, more: List[str]) -> Tuple[str, List[str]]:
    """(the caption with those of `more` it doesn't have yet appended, the tags that were appended). What the caption
    holds stays as it is, in its place; with nothing to add, the caption comes back unchanged."""
    have = {tag_key(t) for t in split_tags(caption)}
    added = []
    for t in more:
        if tag_key(t) and tag_key(t) not in have:
            have.add(tag_key(t))
            added.append(t)
    if not added:
        return caption, []
    base = caption.strip().rstrip(",").rstrip()
    return (base + ", " if base else "") + ", ".join(added), added


def run_auto_tagging(dataset_dir, gen_thresh, char_thresh, overwrite, use_embedded=True, tagger_model=DEFAULT_TAGGER,
                     add_below=0):
    """Write <name>.txt, the tag caption training reads, for images that have none: from tags embedded in the image
    where there are any, from the chosen tagger for the rest. (The captioner writes each model's captions to a file of
    their own; here the result is the training caption whichever tagger made it.)

    add_below > 0: a caption with fewer tags than that, one that was already there or one just made from embedded
    tags, also gets the tagger's tags, appended after its own. What it held is kept, and the captions as they were
    go to caption_additions_<time>.json first."""
    add_below = max(0, whole_number(add_below, 0))
    try:
        tagger = tagger_for(tagger_model or DEFAULT_TAGGER)
    except ValueError as e:
        console.append(f"❌ Tagger Error: {e}")
        yield console.text()
        return
    tagger_name = tagger.spec.short

    if not dataset_dir or not os.path.exists(dataset_dir):
        console.append("❌ Tagger Error: Dataset path invalid!")
        yield console.text()
        return

    valid_exts = VALID_IMAGE_EXTS
    all_files = [f for f in Path(dataset_dir).glob('*') if f.is_file() and f.suffix.lower() in valid_exts]
    
    image_files = []
    short_files = []      # captions with fewer than add_below tags: the tagger adds to them
    skipped = 0
    for f in all_files:
        if f.with_suffix('.txt').exists() and not overwrite:
            if add_below:
                try:
                    n_tags = len(split_tags(f.with_suffix('.txt').read_text(encoding="utf-8", errors="replace")))
                except OSError:
                    n_tags = add_below      # unreadable: left alone
                if n_tags < add_below:
                    short_files.append(f)
                    continue
            skipped += 1
        else:
            image_files.append(f)
    n_short_existing = len(short_files)

    media = unconverted_media(Path(dataset_dir))
    if not image_files and not short_files and skipped == 0:
        console.append("❌ Tagger Error: No images found!" + (f" ({len(media)} video/GIF/other-format file(s) found: run ✂️ Start Bucketing first to turn them into images.)" if media else ""))
        yield console.text()
        return
    if media:
        console.append(f"ℹ️ Skipping {len(media)} video/GIF/other-format file(s): ✂️ Start Bucketing turns them into images, which can then be captioned.")
        
    if not image_files and not short_files and skipped > 0:
        console.append(f"ℹ️ All images already have captions" + (f" with {add_below} tags or more" if add_below else "") + f". Skipped: {skipped}")
        yield console.text()
        return

    if n_short_existing:
        console.append(f"🏷️ {n_short_existing} existing caption(s) have fewer than {add_below} tags: the {tagger_name} adds its tags to them.")
    from_embedded = 0
    if use_embedded and image_files:
        console.append(f"🔎 Looking for tags embedded in {len(image_files)} image(s) (Grabber/exiftool/Windows keywords)...")
        yield console.text()
        index = EmbeddedTagIndex(Path(dataset_dir))
        remaining, by_source, example = [], {}, None
        for n, f in enumerate(image_files, start=1):
            try:
                caption, src = index.caption_for(f)
            except Exception:
                caption, src = "", ""
            if caption:
                tmp = f.with_name(f.stem + ".txt.part")
                tmp.write_text(caption, encoding="utf-8")
                os.replace(tmp, f.with_suffix(".txt"))
                from_embedded += 1
                by_source[src] = by_source.get(src, 0) + 1
                example = example or (f.name, caption)
                if add_below and len(split_tags(caption)) < add_below:
                    short_files.append(f)
            else:
                remaining.append(f)
            if n % 25 == 0:
                console.replace_last_if(f"🔎 Embedded tags: checked {n}/{len(image_files)}", "Embedded tags: checked")
                yield console.text()
        image_files = remaining
        if from_embedded:
            console.append(f"🏷️ Captioned {from_embedded} image(s) from embedded tags ("
                           + ", ".join(f"{k}: {v}" for k, v in sorted(by_source.items())) + ").")
            console.append(f"   e.g. {example[0]}: {example[1][:160]}{'…' if len(example[1]) > 160 else ''}")
        else:
            console.append("ℹ️ No embedded tags found.")
        if len(short_files) > n_short_existing:
            console.append(f"🏷️ {len(short_files) - n_short_existing} of the captions from embedded tags have fewer than {add_below} tags: "
                           f"the {tagger_name} adds its tags to them.")
        if not image_files and not short_files:
            console.append(f"✅ Tagging complete! From embedded tags: {from_embedded} | Skipped: {skipped} ({tagger_name} not needed)")
            yield console.text()
            return
        if image_files:
            console.append(f"🏷️ {len(image_files)} image(s) without embedded tags go to the {tagger_name}.")

    console.append(f"🏷️ Initializing {'WD-Tagger' if tagger.spec.key == 'wd' else tagger.spec.label} (Multi-threaded)...")
    yield console.text()
    
    try:
        if tagger.model is None and tagger.missing_files():
            console.append(f"⬇ {tagger.spec.label} isn't in {tagger.model_dir} yet: downloading it from huggingface.co/{tagger.spec.repo} …")

            def show(name, done, total):
                console.replace_last_if(f"⬇ {name}: {done / 2**20:,.0f} / {total / 2**20:,.0f} MB", f"⬇ {name}:")
            tagger.ensure_files(show)
        if not tagger.spec.has_characters:
            console.append(f"ℹ️ {tagger.spec.label} has general tags only: no character names, and the Character Tags Threshold isn't used.")
        mode = tagger.load_model()
        console.append(f"🚀 Model loaded using: {mode}")
        # What the short captions held, written down before any of them is changed.
        before = {}
        for f in short_files:
            try:
                before[f.with_suffix(".txt").name] = f.with_suffix(".txt").read_text(encoding="utf-8", errors="replace")
            except OSError:
                pass
        short_files = [f for f in short_files if f.with_suffix(".txt").name in before]
        record_file = None
        if before:
            stamp, n = time.strftime('%Y%m%d_%H%M%S'), 1
            record_file = Path(dataset_dir) / f"caption_additions_{stamp}.json"
            while record_file.exists():           # a second run within the same second: never replace an earlier record
                n += 1
                record_file = Path(dataset_dir) / f"caption_additions_{stamp}_{n}.json"
            record = {"what": "Auto-Caption added tagger tags to captions with fewer tags than 'fewer_than'. "
                              "'before' is each caption as it was.",
                      "tagger": tagger.spec.label, "fewer_than": add_below, "before": before}
            record_file.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
            console.append(f"📝 The {len(before)} caption(s) as they are now: {record_file.name}")
        console.append(f"⚙️ Processing {len(image_files) + len(short_files)} images in 4 threads... (Skipped: {skipped})")
        yield console.text()

        processed_count = 0
        total_to_process = len(image_files) + len(short_files)
        lock = threading.Lock()
        added_to, tags_added, nothing_new, example_added = 0, 0, 0, None
        adding = {f for f in short_files}

        def process_single_image(img_path):
            nonlocal processed_count, added_to, tags_added, nothing_new, example_added
            try:
                with Image.open(img_path) as img:
                    upright = ImageOps.exif_transpose(img)  # tag what the photo actually shows
                    tags = tagger.predict(upright, gen_thresh, char_thresh)
                if img_path in adding:
                    txt = img_path.with_suffix('.txt')
                    caption, added = add_new_tags(before[txt.name], split_tags(tags))
                    if added:
                        tmp = txt.with_name(txt.stem + ".txt.part")
                        tmp.write_text(caption, encoding="utf-8")
                        os.replace(tmp, txt)
                    with lock:
                        processed_count += 1
                        if added:
                            added_to += 1
                            tags_added += len(added)
                            example_added = example_added or (img_path.name, len(split_tags(before[txt.name])), added)
                        else:
                            nothing_new += 1
                    return None
                with open(img_path.with_suffix('.txt'), 'w', encoding='utf-8') as f:
                    f.write(tags)
                with lock:
                    processed_count += 1
                return None
            except Exception as e:
                return f"⚠️ Error {img_path.name}: {str(e)}"

        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = [executor.submit(process_single_image, path) for path in image_files + short_files]
            
            for future in as_completed(futures):
                error_msg = future.result()
                if error_msg: console.append(error_msg)
                
                if processed_count % 5 == 0 or processed_count == total_to_process:
                    msg = f"🔄 Tag Progress: {processed_count}/{total_to_process} images."
                    console.replace_last_if(msg, "Tag Progress:")
                    yield console.text()

        if short_files:
            console.append(f"➕ Tags added to {added_to} caption(s) that had fewer than {add_below}: {tags_added} tag(s) in all"
                           + (f"; {nothing_new} got none (the {tagger_name} found nothing they lacked)" if nothing_new else "") + ".")
            if example_added:
                shown = ", ".join(example_added[2])
                console.append(f"   e.g. {example_added[0]} ({example_added[1]} tag(s) before): + {shown[:160]}{'…' if len(shown) > 160 else ''}")
            if record_file is not None and not added_to:
                record_file.unlink(missing_ok=True)      # nothing was changed: no record needed
        console.append(f"✅ Tagging complete! Processed: {processed_count - added_to - nothing_new}"
                       + (f" | Tags added to: {added_to}" if short_files else "")
                       + (f" | From embedded tags: {from_embedded}" if from_embedded else "") + f" | Skipped: {skipped}")
        
    except Exception as e:
        console.append(f"❌ Critical Tagger Error: {str(e)}")
        
    finally:
        tagger.unload_model()
        console.append("🧹 VRAM cleared.")
        yield console.text()


def rename_dataset_sequential(dataset_dir: str) -> Generator[str, None, None]:
    """Rename every image (and everything tied to it) to 001, 002, ... in filename order: the image, its caption,
    its original and source in original_images/, .xmp sidecars, and bucketing's manifest. Writes the old->new map
    to rename_map_<time>.json first, and refuses (changing nothing) if a new name would replace an unrelated file.
    Files belong to an image regardless of letter case (Cat.txt is cat.png's caption on Windows). If any rename
    fails part-way (a file locked by another program), everything already renamed is put back."""
    path = Path(dataset_dir) if dataset_dir else None
    if path is None or not path.is_dir():
        console.append("❌ Rename: Dataset path invalid!")
        yield console.text()
        return
    if training_uses_folder(path):
        console.append("⚠️ Rename: training is running on this dataset and reads these files — stop or wait for it first.")
        yield console.text()
        return
    backup = path / "original_images"
    folders = [d for d in (path, backup) if d.is_dir()]
    stems = sorted({f.stem for f in path.iterdir() if f.is_file() and f.suffix.lower() in VALID_IMAGE_EXTS | MEDIA_EXTS},
                   key=lambda s: (s.lower(), s))
    if not stems:
        console.append("❌ Rename: no images in the dataset folder.")
        yield console.text()
        return
    by_key: dict = {}
    for st in stems:
        by_key.setdefault(st.casefold(), []).append(st)
    case_twins = [names for names in by_key.values() if len(names) > 1]
    if case_twins:
        console.append("❌ Rename aborted, nothing was changed. These images' names differ only in letter case, so on "
                       "Windows they share one caption — rename one of each pair by hand first:")
        console.extend([f"  • {' / '.join(names)}" for names in case_twins[:10]])
        yield console.text()
        return
    width = max(3, len(str(len(stems))))
    new_stem = {st: f"{i:0{width}d}" for i, st in enumerate(stems, start=1)}
    if all(st == n for st, n in new_stem.items()):
        console.append(f"✅ Rename: already numbered 1–{len(stems)}.")
        yield console.text()
        return
    stem_by_key = {st.casefold(): st for st in stems}

    def owner(f: Path) -> Tuple[str, int] | None:
        """(image stem this file belongs to, length of the part of its name that is that stem)."""
        if f.suffix.lower() == ".xmp":                 # image.jpg.xmp or image.xmp
            base = f.name[:-4]
            for cand in (base, Path(base).stem):
                if cand.casefold() in stem_by_key:
                    return stem_by_key[cand.casefold()], len(cand)
            return None
        st = stem_by_key.get(f.stem.casefold())
        if st is not None:
            return st, len(f.stem)
        comp = companion_of(f.name)                    # image.toriigate.txt, image.wd.txt, … (a model's caption)
        if comp is not None and comp[0].casefold() in stem_by_key:
            return stem_by_key[comp[0].casefold()], len(comp[0])
        return None

    moves = []  # (old, new)
    for d in folders:
        for f in sorted(d.iterdir()):
            o = owner(f) if f.is_file() and f.name != BUCKET_MANIFEST else None
            if o is not None and new_stem[o[0]] != f.name[:o[1]]:
                moves.append((f, d / (new_stem[o[0]] + f.name[o[1]:])))
    moving = {old for old, _ in moves}
    # Any other file already using a new name would get attached to the renamed image (an orphan 002.txt would
    # become 002.jpg's caption), so it blocks the rename, whatever its extension.
    targets = {new_stem[st] for st in stems if new_stem[st] != st}
    def stem_of(f: Path) -> str:
        if f.suffix.lower() == ".xmp":
            base = f.name[:-4]
            return base if base in targets else Path(base).stem
        comp = companion_of(f.name)
        if comp is not None and f.stem not in targets:
            return comp[0]
        return f.stem
    blocked = [f for d in folders for f in sorted(d.iterdir())
               if f.is_file() and f not in moving and f.name != BUCKET_MANIFEST and stem_of(f) in targets]
    if blocked:
        console.append("❌ Rename aborted, nothing was changed. These files already use the new names and would get attached to the wrong image:")
        console.extend([f"  • {b.relative_to(path)}" for b in blocked[:10]])
        yield console.text()
        return

    stamp = time.strftime("%Y%m%d_%H%M%S")
    map_file = path / f"rename_map_{stamp}.json"
    with open(map_file, "w", encoding="utf-8") as fh:
        json.dump({str(o.relative_to(path)): str(n.relative_to(path)) for o, n in moves}, fh, indent=1, ensure_ascii=False)
    # Two phases through hidden temporary names, so 002 -> 001 and 001 -> 002 can't collide. Where each file is
    # and every completed step are tracked, so a failure part-way (a file locked by another program) is undone.
    where = {i: old for i, (old, _) in enumerate(moves)}
    done: List[Tuple[int, Path, Path]] = []
    try:
        for i, (old, new) in enumerate(moves):
            tmp = old.with_name(f".tf_rename_{stamp}_{i}{old.suffix}")
            os.replace(old, tmp)
            where[i] = tmp
            done.append((i, old, tmp))
        for i, (old, new) in enumerate(moves):
            tmp = where[i]
            os.replace(tmp, new)
            where[i] = new
            done.append((i, tmp, new))
    except OSError as e:
        for i, src, dst in reversed(done):
            if where[i] != dst:
                continue  # an earlier undo step for this file failed; it stays where it is
            if any(where[j] == src for j in where if j != i):
                continue  # another file still sits there (its undo failed): never overwrite it
            try:
                os.replace(dst, src)
                where[i] = src
            except OSError:
                pass
        # A file whose old name was still taken by another file can follow once that one has moved back.
        progress = True
        while progress:
            progress = False
            for i, (old, _) in enumerate(moves):
                if where[i] != old and not any(where[j] == old for j in where if j != i):
                    try:
                        os.replace(where[i], old)
                        where[i] = old
                        progress = True
                    except OSError:
                        pass
        # What's left must be fixed by hand: list the steps in an order that never overwrites a file
        # (a file waits until whoever sits on its old name has moved; a cycle goes through a spare name).
        pending = {where[i]: old for i, (old, _) in enumerate(moves) if where[i] != old}
        stuck: List[Tuple[Path, Path]] = []
        while pending:
            ready = [(cur, dst) for cur, dst in pending.items() if dst not in pending]
            if not ready:
                cur, dst = next(iter(pending.items()))
                spare = cur.with_name(f".tf_rename_{stamp}_spare_{len(stuck)}{cur.suffix}")
                stuck.append((cur, spare))
                del pending[cur]
                pending[spare] = dst
                continue
            for cur, dst in ready:
                stuck.append((cur, dst))
                del pending[cur]
        if not stuck:
            map_file.unlink(missing_ok=True)
            console.append(f"❌ Rename failed and was undone, nothing changed: {e}")
            console.append("   Close any program that has these files open (image viewer, editor, sync client) and try again.")
        else:
            console.append(f"❌ Rename failed ({e}) and some files could not be put back. Rename them by hand, in this order:")
            console.extend([f"  • {now.relative_to(path)} → {was.relative_to(path)}" for now, was in stuck])
            console.append(f"   The intended old → new names are in {map_file.name}.")
        yield console.text()
        return

    manifest = _load_manifest(backup) if backup.is_dir() else {}
    if manifest:
        def renamed(st: str) -> str:
            owner_stem = stem_by_key.get(st.casefold())
            return new_stem[owner_stem] if owner_stem is not None else st
        renamed_manifest = {}
        for key, rec in manifest.items():
            k = Path(key)
            nk = renamed(k.stem) + k.suffix
            if isinstance(rec, dict) and "source" in rec:
                src = Path(rec["source"])
                rec = dict(rec, source=renamed(src.stem) + src.suffix)
            renamed_manifest[nk] = rec
        _save_manifest(backup, renamed_manifest)
    console.append(f"🔢 Renamed {len(stems)} image(s) to {'0' * (width - 1)}1–{len(stems):0{width}d} ({len(moves)} files, including captions, originals and sidecars).")
    console.append(f"   Old → new names saved in {map_file.name}. Latent caches are rebuilt on the next training run.")
    yield console.text()


def start_rename(dataset_dir):
    return start_tool("Renaming", rename_dataset_sequential, dataset_dir, folder=dataset_dir)


def start_bucketing(dataset_dir, side_min, side_max, convert_other=True, set_aside_duplicates=True):
    return start_tool("Bucketing", run_smart_crop_ui, dataset_dir, side_min, side_max, convert_other, set_aside_duplicates,
                      folder=dataset_dir)


def start_tagging(dataset_dir, gen_thresh, char_thresh, overwrite, use_embedded=True, tagger_model=DEFAULT_TAGGER, add_below=0):
    return start_tool("Auto-captioning", run_auto_tagging, dataset_dir, gen_thresh, char_thresh, overwrite, use_embedded,
                      tagger_model, add_below, folder=dataset_dir)


def tagger_changed(tagger_model):
    """Another tagger: its own suggested threshold, and the character threshold only if it has character tags."""
    spec = TAGGERS.get(tagger_model) or TAGGERS[DEFAULT_TAGGER]
    return gr.update(value=spec.general_threshold), gr.update(interactive=spec.has_characters)


def start_inspect(dataset_dir, trigger_word):
    msg = tool_runner.start("Dataset inspection", inspect_dataset, dataset_dir, trigger_word, folder=dataset_dir)
    if msg:
        console.append(msg)
    return console.text()


def open_dataset_folder_ui(dataset_dir):
    if not dataset_dir or not os.path.exists(dataset_dir):
        console.append("❌ Error: Dataset path invalid or empty!")
        return console.text()
    
    target_dir = Path(dataset_dir)
    if platform.system() == "Windows": os.startfile(target_dir)
    else: subprocess.Popen(["xdg-open", str(target_dir)])
    
    console.append(f"📁 Opened Dataset folder.")
    return console.text()


# ==========================================
# TRAINING FUNCTIONS
# ==========================================

# ==========================================
# CAPTIONS / DATASET INSPECTOR
# ==========================================
def split_tags(caption: str) -> List[str]:
    return [t.strip() for t in caption.replace("\n", ",").split(",") if t.strip()]


def trigger_caption_counts(dataset_dir: str, trigger_word: str) -> Tuple[int, int]:
    """(captions that already contain the trigger as a tag, captions read)."""
    trig = trigger_word.strip().lower()
    path = Path(dataset_dir) if dataset_dir else None
    if not trig or path is None or not path.is_dir():
        return 0, 0
    with_trigger = total = 0
    for img in path.iterdir():
        if img.is_file() and img.suffix.lower() in VALID_IMAGE_EXTS:
            txt = img.with_suffix(".txt")
            if txt.is_file():
                total += 1
                try:
                    tags = [t.lower() for t in split_tags(txt.read_text(encoding="utf-8", errors="ignore"))]
                except OSError:
                    continue
                if trig in tags:
                    with_trigger += 1
    return with_trigger, total


def _examples(names: List[str], n: int = 5) -> str:
    return ", ".join(names[:n]) + (f" … (+{len(names) - n})" if len(names) > n else "")


def inspect_dataset(dataset_dir: str, trigger_word: str) -> Generator[str, None, None]:
    path = Path(dataset_dir) if dataset_dir else None
    if path is None or not path.is_dir():
        console.append("❌ Inspect: Dataset path invalid!")
        yield console.text()
        return
    console.append(f"🔎 Inspecting {path} ...")
    yield console.text()

    images = sorted(f for f in path.iterdir() if f.is_file() and f.suffix.lower() in VALID_IMAGE_EXTS)
    media = unconverted_media(path)
    stems = {f.stem for f in images} | {f.stem for f in media}  # a clip.txt next to clip.mp4 isn't an orphan
    keys = {s.casefold() for s in stems}
    all_txts = sorted(f for f in path.iterdir() if f.is_file() and f.suffix.lower() == ".txt")
    # The captioner's files (image.toriigate.txt, image.wd.txt, …) are not tag captions. A file that is exactly some
    # image's .txt stays a tag caption even if its name ends like one of them.
    nl_caps = [f for f in all_txts if f.stem.casefold() not in keys and companion_of(f.name) is not None]
    txts = [f for f in all_txts if f not in nl_caps]
    nl_orphans = [f.name for f in nl_caps if companion_of(f.name)[0].casefold() not in keys]
    missing = [f.name for f in images if not f.with_suffix(".txt").is_file()]
    orphans = [f.name for f in txts if f.stem.casefold() not in keys]
    # Caption named Cat.txt for cat.png: Windows pairs them, Linux doesn't, and renaming tools may lose it.
    case_only = [f.name for f in txts if f.stem not in stems and f.stem.casefold() in keys]
    by_key: dict = {}
    for f in images:
        by_key.setdefault(f.stem.casefold(), []).append(f.name)
    stem_clash = sorted(" + ".join(names) for names in by_key.values() if len(names) > 1)

    trig = trigger_word.strip().lower()
    tag_counts: dict = {}
    empty, dup_tags, escaped, multiline, n_caps, tags_total = [], [], [], [], 0, 0
    trig_in, trig_out = [], []   # captions with / without the trigger word as a tag
    for img in images:
        txt = img.with_suffix(".txt")
        if not txt.is_file():
            continue
        try:
            caption_text = txt.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        tags = split_tags(caption_text)
        if "\\(" in caption_text or "\\)" in caption_text:
            escaped.append(txt.name)
        if len([line for line in caption_text.splitlines() if line.strip()]) > 1:
            multiline.append(txt.name)
        n_caps += 1
        tags_total += len(tags)
        if not tags:
            empty.append(txt.name)
        low = [t.lower() for t in tags]
        if len(set(low)) != len(low):
            dup_tags.append(txt.name)
        if trig:
            (trig_in if trig in low else trig_out).append(txt.name)
        for t in set(low):
            tag_counts[t] = tag_counts.get(t, 0) + 1

    sizes, rotated, oversized, small, unreadable = [], [], [], [], []
    for img in images:
        try:
            with Image.open(img) as im:
                w, h = oriented_size(im)
                if exif_orientation(im) != 1:
                    rotated.append(img.name)
                if im.size[0] >= 2048 or im.size[1] >= 2048:
                    oversized.append(img.name)
            sizes.append((w, h))
            if min(w, h) < 512:
                small.append(img.name)
        except Exception:
            unreadable.append(img.name)

    out = [f"📋 Images: {len(images)} | Captions: {n_caps} | Avg tags per caption: {tags_total / n_caps:.1f}" if n_caps
           else f"📋 Images: {len(images)} | Captions: 0"]
    if sizes:
        out.append(f"📐 Short side {min(min(s) for s in sizes)}–{max(min(s) for s in sizes)}px, "
                   f"long side {min(max(s) for s in sizes)}–{max(max(s) for s in sizes)}px")
    problems = 0
    def flag(cond, line):
        nonlocal problems
        if cond:
            problems += 1
            out.append(line)
    try:
        index = EmbeddedTagIndex(path)
        with_embedded = sum(1 for img in images if index.items_for(img)[0])
    except Exception:
        with_embedded = 0
    if with_embedded:
        out.append(f"🏷️ {with_embedded} of {len(images)} image(s) carry embedded tags (Grabber/exiftool): Auto-Caption uses those instead of the WD tagger.")
    try:
        dups = find_duplicates(path, write_cache=False)
    except Exception:
        dups = []
    flag(dups, f"⚠️ {len(dups)} group(s) of duplicate images ({sum(len(g['drop']) for g in dups)} extra copies) — ✂️ Start Bucketing sets the extra copies aside: "
               + _examples([" = ".join(g["info"][s][0] for s in [g["keep"]] + [d for d, _ in g["drop"]]) for g in dups], 3))
    flag(media, f"⚠️ {len(media)} video/GIF/other-format file(s) not converted yet — ✂️ Start Bucketing turns them into PNG images: {_examples([f.name for f in media])}")
    flag(missing, f"❌ {len(missing)} image(s) without a caption: {_examples(missing)}")
    flag(unreadable, f"❌ {len(unreadable)} image(s) can't be opened: {_examples(unreadable)}")
    flag(stem_clash, f"❌ Same name with a different extension or letter case (they share one caption; bucketing refuses): {_examples(stem_clash)}")
    flag(case_only, f"⚠️ {len(case_only)} caption(s) named with different letter case than their image (only Windows pairs them; 🔢 Rename to Numbers fixes the names): {_examples(case_only)}")
    flag(oversized, f"❌ {len(oversized)} image(s) are 2048px or larger (training refuses them): {_examples(oversized)}")
    flag(empty, f"⚠️ {len(empty)} empty caption(s): {_examples(empty)}")
    flag(orphans, f"⚠️ {len(orphans)} caption file(s) with no image: {_examples(orphans)}")
    if nl_caps:  # information, not a problem
        per_kind = {}
        for f in nl_caps:
            if f.name not in nl_orphans:
                per_kind[companion_of(f.name)[1].key] = per_kind.get(companion_of(f.name)[1].key, 0) + 1
        for kind in COMPANION_KINDS:
            if per_kind.get(kind.key):
                what = "a natural-language caption" if kind.natural_language else "a tag caption"
                out.append(f"ℹ️ {per_kind[kind.key]}/{len(images)} image(s) have {what} from the captioner ({kind.suffix}, {kind.name}).")
        out.append("   MOSS-Image runs can train on these (Caption Source); Anima runs read the .txt tag captions.")
    flag(nl_orphans, f"⚠️ {len(nl_orphans)} captioner file(s) with no image: {_examples(nl_orphans)}")
    flag(rotated, f"⚠️ {len(rotated)} image(s) have an EXIF rotation sd-scripts ignores — bucket them first: {_examples(rotated)}")
    flag(dup_tags, f"⚠️ {len(dup_tags)} caption(s) repeat a tag: {_examples(dup_tags)}")
    flag(multiline, f"⚠️ {len(multiline)} caption(s) have more than one line — training reads only the first line: {_examples(multiline)}")
    flag(escaped, f"⚠️ {len(escaped)} caption(s) contain escaped parentheses \\( \\) — captions are read literally, so write them plain, "
                  f"e.g. 'hatsune miku (cosplay)' (only prompts need the backslash): {_examples(escaped)}")
    flag(small, f"ℹ️ {len(small)} image(s) have a short side under 512px (trained at their own lower resolution): {_examples(small)}")
    if trig and n_caps:
        if len(trig_in) == n_caps:
            out.append(f"ℹ️ Every caption already contains '{trigger_word.strip()}': training won't add it again.")
        elif trig_in:
            problems += 1
            out.append(f"⚠️ {len(trig_in)}/{n_caps} captions already contain '{trigger_word.strip()}' and will get it twice "
                       f"(training adds it to every caption). Remove it from those, or add it to all of them.")
            # Name the smaller group: those are the captions to edit, whichever way it's fixed.
            if len(trig_out) <= len(trig_in):
                out.append(f"   {len(trig_out)} without it: {_examples(trig_out, 30)}")
            else:
                out.append(f"   {len(trig_in)} with it: {_examples(trig_in, 30)}")
    if tag_counts:
        top = sorted(tag_counts.items(), key=lambda kv: (-kv[1], kv[0]))
        everywhere = [t for t, c in top if c == n_caps and t != trig]
        out.append(f"🏷️ {len(tag_counts)} distinct tags. Most frequent:")
        for t, c in top[:20]:
            out.append(f"   {c:>4} ({c * 100 // n_caps:>3}%)  {t}")
        if everywhere:
            out.append(f"ℹ️ In every caption: {_examples(everywhere, 10)} — tags present everywhere tend to get "
                       f"absorbed into the trigger rather than stay promptable.")
    out.append("✅ No problems found." if problems == 0 else f"🔎 Inspection done: {problems} thing(s) to look at.")
    console.extend(out)
    yield console.text()


# ==========================================
# CHECKPOINT COMPARISON
# sd-scripts names previews <output_name>_<step:06d>_<prompt:02d>_<YYYYmmddHHMMSS>[_seed].png
# ==========================================
SAMPLE_NAME_RE = re.compile(r"_(\d{6})_(\d{2})_\d{14}(?:_\d+)?\.(?:png|jpg|webp)$", re.IGNORECASE)


def collect_samples(sample_dir: Path | None) -> dict:
    """{(step, prompt_index): newest image path}."""
    found: dict = {}
    if sample_dir is None or not sample_dir.is_dir():
        return found
    for p in sample_dir.iterdir():
        m = SAMPLE_NAME_RE.search(p.name)
        if not m:
            continue
        key = (int(m.group(1)), int(m.group(2)))
        try:
            mt = p.stat().st_mtime
        except OSError:
            continue
        if key not in found or mt > found[key][0]:
            found[key] = (mt, p)
    return {k: v[1] for k, v in found.items()}


def run_dir_for_keyword(trigger_word: str) -> Path | None:
    """The active run if it belongs to this keyword, else the keyword's newest run."""
    project_dir = OUTPUT_BASE / project_folder_name(trigger_word)
    snap = training_manager.snapshot()
    if snap["run_dir"] is not None and snap["run_dir"].parent == project_dir and snap["run_dir"].exists():
        return snap["run_dir"]
    if project_dir.is_dir():
        runs = sorted((d for d in project_dir.iterdir() if d.is_dir()), key=lambda d: d.name)
        if runs:
            return runs[-1]
    return None


def build_checkpoint_grid(run_dir: Path, max_rows: int = 40) -> Tuple[Path | None, str]:
    samples = collect_samples(run_dir / "sample")
    if not samples:
        return None, f"ℹ️ No previews in {run_dir / 'sample'} yet."
    steps = sorted({s for s, _ in samples})[-max_rows:]
    prompts = sorted({i for _, i in samples})
    try:
        cfg = toml.load(str(sorted((run_dir / "configs").glob("*_training.toml"))[0]))
        name = cfg.get("output_name", "")
    except Exception:
        name = ""
    saved = lambda step: bool(name) and (run_dir / f"{name}-step{step:08d}.safetensors").exists()
    out = render_grid([(f"step {step}", "LoRA saved" if saved(step) else "") for step in steps],
                      [f"prompt {idx + 1}" for idx in prompts],
                      lambda r, c: samples.get((steps[r], prompts[c])), run_dir / "checkpoint_grid.png")
    return out, f"🧮 Checkpoint grid: {len(steps)} step(s) × {len(prompts)} prompt(s) → {out}"


def make_checkpoint_grid(trigger_word):
    run_dir = run_dir_for_keyword(trigger_word)
    if run_dir is None:
        console.append(f"ℹ️ No runs for '{project_folder_name(trigger_word)}' yet.")
        return gr.skip(), console.text()
    try:
        path, msg = build_checkpoint_grid(run_dir)
    except Exception as e:
        path, msg = None, f"❌ Could not build the grid: {e}"
    console.append(msg)
    return (str(path) if path else gr.skip()), console.text()


# ==========================================
# PREVIEW GRID FROM A RUN'S SAVED LORAS
# "Generate new grid" renders the prompts that are in the page now with every LoRA a run has saved, and lays the images
# out as LoRAs × prompts. sd-scripts' own generation scripts do the rendering: they merge the LoRA into the model while
# loading it, so each LoRA is one run of the script, with all prompts in one prompt file. Everything a grid is made of
# goes to <run>/preview_grids/<YYYYmmdd_HHMMSS>/: the prompt file, the full-size images per LoRA, the log, grid.png.
# ==========================================
ANIMA_INFER_SCRIPT = TRAIN_DIR / "anima_minimal_inference.py"
MOSS_INFER_SCRIPT = TRAIN_DIR / "moss_image_minimal_inference.py"
# The previews made during Anima training use a flow shift of 3 (library/anima_train_utils.py); the generation
# script's own default is 5. MOSS-Image uses 5 in both places.
ANIMA_PREVIEW_FLOW_SHIFT = 3.0
PREVIEW_GRID_MAX_LORAS = 40
STEP_LORA_RE = re.compile(r"-step(\d{8})(-final)?\.safetensors$")   # "-final": an earlier final LoRA, kept by Train More


class PreviewGridState:
    """What the page needs to know about grid generation: the newest grid image, and the process to stop."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.version = 0
        self.path: str | None = None
        self.stop_requested = False
        self.proc: subprocess.Popen | None = None

    def publish(self, path: Path) -> None:
        with self._lock:
            self.path, self.version = str(path), self.version + 1

    def snapshot(self) -> Tuple[int, str | None]:
        with self._lock:
            return self.version, self.path

    def begin(self) -> None:
        with self._lock:
            self.stop_requested, self.proc = False, None

    def set_proc(self, proc) -> None:
        with self._lock:
            self.proc = proc

    def request_stop(self):
        with self._lock:
            self.stop_requested = True
            return self.proc

    def stopping(self) -> bool:
        with self._lock:
            return self.stop_requested


preview_grid_state = PreviewGridState()


def preview_script_for(model_family: str) -> Path:
    return MOSS_INFER_SCRIPT if model_family == MODEL_MOSS else ANIMA_INFER_SCRIPT


def run_training_config(run_dir: Path) -> dict | None:
    try:
        return toml.load(str(sorted((Path(run_dir) / "configs").glob("*_training.toml"))[0]))
    except Exception:
        return None


def run_loras(run_dir: Path, cfg: dict) -> List[Tuple[str, str, Path]]:
    """(folder name, label, file) for every LoRA a run has saved, in training order: step checkpoints, then the final one."""
    run_dir, name = Path(run_dir), str(cfg.get("output_name") or "")
    if not name:
        return []
    final = run_dir / f"{name}.safetensors"
    try:
        total = int(cfg.get("max_train_steps") or 0)
    except (TypeError, ValueError):
        total = 0
    steps: dict = {}
    for f in run_dir.glob(f"{glob.escape(name)}-step*.safetensors"):
        m = STEP_LORA_RE.search(f.name)
        if m and f.name == f"{name}-step{m.group(1)}{m.group(2) or ''}.safetensors":
            # A checkpoint saved on a run's last step holds the same weights as that run's final LoRA, which the
            # trainer saves right after it without training in between: one image of such a pair is enough.
            if int(m.group(1)) not in steps or not m.group(2):
                steps[int(m.group(1))] = f
    loras = []
    for step, f in sorted(steps.items()):
        if final.is_file() and total and step == total:
            continue
        loras.append((f"step{step:08d}", f"step {step}", f))
    if final.is_file():
        loras.append(("final", f"step {total} (final)" if total else "final", final))
    return loras


def build_preview_command(model_family: str, cfg: dict, lora: Path, prompts_file: Path, save_dir: Path) -> List[str]:
    """One run of sd-scripts' generation script: this LoRA merged into the run's own model, every prompt of the file."""
    cmd = [str(PORTABLE_PYTHON.resolve()), preview_script_for(model_family).resolve().as_posix(),
           "--dit", str(cfg["pretrained_model_name_or_path"]), "--vae", str(cfg["vae"]),
           "--text_encoder", str(cfg["text_encoder" if model_family == MODEL_MOSS else "qwen3"]),
           "--lora_weight", Path(lora).resolve().as_posix(),
           "--from_file", Path(prompts_file).resolve().as_posix(),
           "--save_path", Path(save_dir).resolve().as_posix()]
    if model_family == MODEL_MOSS:
        # The memory options the run trained with, so that what fitted then fits now.
        if cfg.get("convrot_int8"):
            cmd.append("--convrot_int8")
        if cfg.get("convrot_int8_text_encoder"):
            cmd.append("--convrot_int8_text_encoder")
        if int(cfg.get("blocks_to_swap") or 0) > 0:
            cmd += ["--blocks_to_swap", str(int(cfg["blocks_to_swap"]))]
        if int(cfg.get("text_encoder_blocks_to_swap") or 0) > 0:
            # The text encoder didn't fit on the GPU for caching. The generation script can't stream its layers, so it
            # encodes the prompts on the CPU instead: slower, but it's a handful of prompts.
            cmd.append("--text_encoder_cpu")
        if cfg.get("tokenizer_cache_dir"):
            cmd += ["--tokenizer_cache_dir", str(cfg["tokenizer_cache_dir"])]
    else:
        cmd += ["--flow_shift", str(ANIMA_PREVIEW_FLOW_SHIFT)]
        if cfg.get("vae_chunk_size"):
            cmd += ["--vae_chunk_size", str(int(cfg["vae_chunk_size"]))]
        if cfg.get("vae_disable_cache"):
            cmd.append("--vae_disable_cache")
    return cmd


def kill_process_tree(proc) -> None:
    try:
        parent = psutil.Process(proc.pid)
        family = parent.children(recursive=True) + [parent]
    except psutil.NoSuchProcess:
        return
    for p in family:
        try: p.terminate()
        except psutil.NoSuchProcess: pass
    _, alive = psutil.wait_procs(family, timeout=3)
    for p in alive:
        try: p.kill()
        except psutil.NoSuchProcess: pass


def run_preview_process(cmd: List[str], log_path: Path) -> int | None:
    """Run one generation process to its end, copying its output to the log file and the console.
    Returns its exit code, or None if it was stopped. Output goes through a file, as with the trainer: a pipe
    that nobody reads any more (the app was closed) would leave the process hanging on a full buffer."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    offset = log_path.stat().st_size if log_path.exists() else 0
    env = dict(build_train_env(), PYTHONUNBUFFERED="1")
    with open(log_path, "ab") as handle:
        proc = subprocess.Popen(cmd, stdout=handle, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                cwd=str(TRAIN_DIR.resolve()), env=env, **DETACH_KWARGS)
    preview_grid_state.set_proc(proc)
    stopped = False

    def chunks():
        nonlocal stopped
        with open(log_path, "rb") as f:
            f.seek(offset)
            while True:
                data = f.read(65536)
                if data:
                    yield data
                    continue
                if proc.poll() is not None:
                    rest = f.read()
                    if rest:
                        yield rest
                    return
                if preview_grid_state.stopping() and not stopped:
                    stopped = True
                    kill_process_tree(proc)
                time.sleep(0.25)

    try:
        for line in iter_log_lines(chunks()):
            if line:
                console.add_process_line(line)
    finally:
        if proc.poll() is None:      # the tool thread is going down with an error: don't leave the model in VRAM
            kill_process_tree(proc)
        preview_grid_state.set_proc(None)
    return None if (stopped or preview_grid_state.stopping()) else proc.returncode


def render_grid(rows: List[Tuple[str, str]], columns: List[str], cell, out: Path, cell_w: int = 256,
                footer: List[str] | None = None) -> Path:
    """Draw a grid image: one row per (label, note), one column per header, `cell(row, column)` -> image path or None."""
    from PIL import ImageDraw, ImageFont
    aspect = 1.0
    for r in range(len(rows)):
        first = next((cell(r, c) for c in range(len(columns)) if cell(r, c) is not None), None)
        if first is not None:
            with Image.open(first) as im:
                aspect = im.height / im.width
            break
    cell_h = max(64, int(cell_w * aspect))
    label_w, header_h, pad, line_h = 150, 32, 6, 20
    footer = list(footer or [])
    W = label_w + len(columns) * (cell_w + pad) + pad
    H = header_h + len(rows) * (cell_h + pad) + pad + (len(footer) * line_h + pad if footer else 0)
    grid = Image.new("RGB", (W, H), (24, 26, 33))
    draw = ImageDraw.Draw(grid)
    try:
        font, small_font = ImageFont.load_default(size=18), ImageFont.load_default(size=13)
    except TypeError:  # Pillow < 10.1
        font = small_font = ImageFont.load_default()
    for c, header in enumerate(columns):
        draw.text((label_w + pad + c * (cell_w + pad), 8), header, fill=(220, 220, 230), font=font)
    for r, (label, note) in enumerate(rows):
        y = header_h + pad + r * (cell_h + pad)
        draw.text((10, y + 6), label, fill=(235, 235, 245), font=font)
        if note:
            draw.text((10, y + 30), note, fill=(158, 206, 106), font=small_font)
        for c in range(len(columns)):
            p = cell(r, c)
            if p is None:
                continue
            try:
                with Image.open(p) as im:
                    thumb = ImageOps.contain(im.convert("RGB"), (cell_w, cell_h))
                grid.paste(thumb, (label_w + pad + c * (cell_w + pad), y))
            except Exception:
                continue
    y = header_h + pad + len(rows) * (cell_h + pad)
    for i, text in enumerate(footer):
        draw.text((10, y + i * line_h), text, fill=(170, 175, 190), font=small_font)
    grid.save(out)
    return out


def preview_grid_footer(prompt_lines: List[str], width_chars: int) -> List[str]:
    """What the columns are: each prompt (cut to the grid's width) and the settings every image shares."""
    lines = []
    for i, line in enumerate(prompt_lines):
        text = f"prompt {i + 1}: {line.split(' --')[0].strip()}"
        lines.append(text if len(text) <= width_chars else text[:max(1, width_chars - 1)] + "…")
    return lines


def generate_preview_grid(run_dir: Path, model_family: str, cfg: dict, loras: List[Tuple[str, str, Path]],
                          prompts_file: Path, out_dir: Path, settings_note: str) -> Generator[str, None, None]:
    prompt_lines = [l.strip() for l in Path(prompts_file).read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]
    log_path = out_dir / "generate.log"
    cell_w = 384
    columns = [f"prompt {i + 1}" for i in range(len(prompt_lines))]
    grid_w_chars = max(40, (150 + len(columns) * (cell_w + 6)) // 8)
    footer = preview_grid_footer(prompt_lines, grid_w_chars) + [settings_note.replace("×", "x")]   # the built-in font has no ×
    rows: List[Tuple[str, str]] = []
    images: List[List[Path]] = []
    partials: List[Path] = []
    failed = 0
    started = time.time()
    for i, (folder, label, lora) in enumerate(loras, 1):
        if preview_grid_state.stopping():
            break
        save_dir = out_dir / folder
        console.append(f"🎨 [{i}/{len(loras)}] {label}: {len(prompt_lines)} image(s) with {lora.name}")
        code = run_preview_process(build_preview_command(model_family, cfg, lora, prompts_file, save_dir), log_path)
        if code is None:
            break
        # The script names each image <time, to the millisecond>_<seed>.png and saves them in the order of the prompt file.
        made = sorted(save_dir.glob("*.png")) if save_dir.is_dir() else []
        if code != 0 or len(made) != len(prompt_lines):
            failed += 1
            reason = f"the generation script ended with exit code {code}" if code != 0 else \
                f"it saved {len(made)} image(s) for {len(prompt_lines)} prompt(s), so they can't be matched to their prompts"
            console.append(f"❌ {label}: no row in the grid, {reason}. Its full output is in {log_path}")
            if not rows:
                # Nothing has worked yet: the models, the VRAM or the settings are the problem, and every other LoRA
                # would spend the same minutes failing the same way.
                console.append("🛑 The first LoRA failed, so the others were not tried.")
                break
            continue
        rows.append((label.replace(" (final)", ""), "final LoRA" if folder == "final" else ""))
        images.append(made)
        partial = out_dir / f"grid_{len(rows):02d}.png"
        render_grid(rows, columns, lambda r, c: images[r][c], partial, cell_w=cell_w, footer=footer)
        preview_grid_state.publish(partial)
        partials.append(partial)
        for old in partials[:-2]:      # the page may still be loading the one before this
            old.unlink(missing_ok=True)
        del partials[:-2]
        yield label
    took = time.time() - started
    stopped = preview_grid_state.stopping()
    if rows:
        final_grid = out_dir / "grid.png"
        render_grid(rows, columns, lambda r, c: images[r][c], final_grid, cell_w=cell_w, footer=footer)
        preview_grid_state.publish(final_grid)
        for old in partials:
            old.unlink(missing_ok=True)
        state = "stopped early: " if stopped else ""
        duration = f"{took / 60:.1f} min" if took >= 90 else f"{took:.0f} s"
        console.append(f"🧮 Preview grid {state}{len(rows)} LoRA(s) × {len(columns)} prompt(s) in {duration} → {final_grid}"
                       + (f" ({failed} LoRA(s) failed)" if failed else ""))
        console.append(f"   Full-size images: {out_dir}")
    elif stopped:
        console.append("🛑 Grid generation stopped before the first LoRA finished.")
    yield "done"


def whole_number(value, default: int) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def start_preview_grid(trigger_word, pos, neg, w, h, s_steps_gen, s_cfg, s_seed, moss_neg="", moss_s_steps_gen=50, moss_s_cfg=3.0):
    """Button: render the page's prompts with every LoRA the keyword's run has saved, as a background job."""
    def say(msg):
        console.append(msg)
        return console.text()

    if training_manager.is_running():
        return say("⚠️ Training is using the GPU. Let it finish or 💾 Halt & Save it, then generate the grid.")
    busy = tool_runner.busy()
    if busy:
        return say(f"⚠️ {busy} is still running; wait for it to finish.")
    run_dir = run_dir_for_keyword(trigger_word)
    if run_dir is None:
        return say(f"ℹ️ No runs for '{project_folder_name(trigger_word)}' yet.")
    cfg = run_training_config(run_dir)
    if cfg is None:
        return say(f"❌ {run_dir} has no training config to read the run's models from.")
    model_family = run_model_family(run_dir, cfg)
    loras = run_loras(run_dir, cfg)
    if not loras:
        return say(f"ℹ️ {run_dir.parent.name}/{run_dir.name} hasn't saved a LoRA yet.")
    script = preview_script_for(model_family)
    if not script.is_file():
        return say(f"❌ sd-scripts' generation script is missing: {script}")
    missing = [str(cfg.get(k)) for k in model_file_keys(model_family) if not cfg.get(k) or not Path(str(cfg[k])).exists()]
    if missing:
        return say("❌ The models this run was trained on are no longer where they were: " + ", ".join(missing))
    if not torch.cuda.is_available():
        return say("❌ PyTorch can't see an NVIDIA GPU, which generating images needs.")

    is_moss = model_family == MODEL_MOSS
    multiple = 16 if is_moss else 32          # what each generation script accepts
    width, height = whole_number(w, 1024), whole_number(h, 1024)
    fitted = [max(256, v - v % multiple) for v in (width, height)]
    steps = max(1, whole_number(moss_s_steps_gen if is_moss else s_steps_gen, 50 if is_moss else 30))
    try:
        cfg_scale = float(moss_s_cfg if is_moss else s_cfg)
    except (TypeError, ValueError):
        cfg_scale = 3.0 if is_moss else 4.0
    seed = whole_number(s_seed, 42)
    negative = moss_neg if is_moss else neg

    if len(loras) > PREVIEW_GRID_MAX_LORAS:
        console.append(f"ℹ️ {len(loras)} LoRAs saved: the grid uses the newest {PREVIEW_GRID_MAX_LORAS}.")
        loras = loras[-PREVIEW_GRID_MAX_LORAS:]
    out_dir = new_run_dir(run_dir / "preview_grids")     # <time>, or <time>_2 for a second grid within the same second
    out_dir.mkdir(parents=True)
    prompts_file = create_sample_prompts(str(cfg.get("output_name") or "grid"), trigger_word or "", pos, negative, fitted[0], fitted[1],
                                         steps, cfg_scale, seed, out_dir, model_family=model_family)
    n_prompts = len([l for l in Path(prompts_file).read_text(encoding="utf-8").splitlines() if l.strip()])
    settings_note = f"{model_family} · {fitted[0]}×{fitted[1]} · {steps} steps · CFG {cfg_scale:g} · seed {seed}"

    preview_grid_state.begin()
    refused = tool_runner.start(PREVIEW_GRID_TOOL, generate_preview_grid, run_dir, model_family, cfg, loras, Path(prompts_file),
                                out_dir, settings_note)
    if refused:
        shutil.rmtree(out_dir, ignore_errors=True)
        return say(refused)
    console.append(f"🎨 Generating a preview grid for {run_dir.parent.name}/{run_dir.name}: {len(loras)} LoRA(s) × {n_prompts} prompt(s), "
                   f"{settings_note}")
    if fitted != [width, height]:
        console.append(f"   Size {width}×{height} isn't a multiple of {multiple} on both sides, which {model_family} generation needs: using {fitted[0]}×{fitted[1]}.")
    console.append("   Each LoRA is one load of the model, then its images. The grid in the Checkpoint Grid tab grows row by row; ⏹ Stop ends it.")
    return console.text()


def stop_preview_grid():
    if tool_runner.busy() != PREVIEW_GRID_TOOL:
        console.append("ℹ️ No preview grid is being generated.")
        return console.text()
    proc = preview_grid_state.request_stop()
    console.append("🛑 Stopping grid generation… (the rows already made are kept)")
    if proc is not None:
        kill_process_tree(proc)
    return console.text()


def loss_frame(points: List[Tuple[int, float]], max_points: int = 600) -> pd.DataFrame:
    if len(points) > max_points:
        stride = math.ceil(len(points) / max_points)
        points = points[::stride] + ([points[-1]] if (len(points) - 1) % stride else [])
    return pd.DataFrame(points, columns=["step", "avg_loss"])


# ==========================================
# TRAIN MORE (extend a finished run)
# ==========================================
def find_extend_point(project_dir: Path) -> dict:
    runs = sorted((d for d in project_dir.iterdir() if d.is_dir()), key=lambda d: d.name) if project_dir.is_dir() else []
    if not runs:
        return {"error": f"no runs for '{project_dir.name}' yet"}
    run_dir = runs[-1]
    tomls = sorted((run_dir / "configs").glob("*_training.toml"))
    datasets = sorted((run_dir / "configs").glob("*_dataset.toml"))
    if not tomls or not datasets:
        return {"error": f"{run_dir.name} has no configs"}
    try:
        cfg = toml.load(str(tomls[0]))
    except Exception as e:
        return {"error": f"could not read {tomls[0].name}: {e}"}
    name = cfg.get("output_name", "")
    final = run_dir / f"{name}.safetensors"
    if not final.exists():
        return {"error": f"the newest run ({run_dir.name}) isn't finished — use ↩ Resume Run for it"}
    state_dir = run_dir / f"{name}-state"  # sd-scripts' end-of-run state (save_state)
    step = read_state_step(state_dir)
    if step is None:
        return {"error": f"{run_dir.name} has no end-of-run resume point (it was trained with resume points off)"}
    return {"run_dir": run_dir, "state_dir": state_dir, "step": step, "max_steps": int(cfg.get("max_train_steps", step)),
            "training_toml": tomls[0], "dataset_toml": datasets[0], "cfg": cfg, "name": name, "final": final}


def extend_training(trigger_word, new_total):
    """Continue the newest finished run of this keyword up to `new_total` steps, from its end-of-run state.
    The previous final LoRA is kept (renamed to its step). Prodigy (constant LR) simply continues; with AdamW
    the cosine schedule is re-evaluated over the new length, so the LR rises again and decays to 0 by the end."""
    if training_manager.is_running():
        console.append("⚠️ Training is already running!")
        return console.text()
    project_name = project_folder_name(trigger_word)
    point = find_extend_point(OUTPUT_BASE / project_name)
    if "error" in point:
        console.append(f"ℹ️ Can't train more: {point['error']}.")
        return console.text()
    try:
        new_total = int(new_total)
    except (TypeError, ValueError):
        new_total = 0
    if new_total <= point["step"]:
        console.append(f"ℹ️ Set Training Steps above {point['step']} (what {point['run_dir'].name} already trained), then press ➕ Train More.")
        return console.text()
    cfg = point["cfg"]
    family = run_model_family(point["run_dir"], cfg)
    missing = [f"❌ Model file not found: {cfg.get(k)}" for k in model_file_keys(family) if not cfg.get(k) or not os.path.isfile(cfg.get(k))]
    if missing:
        console.extend(missing)
        return console.text()
    if not torch.cuda.is_available():
        console.extend(CUDA_ERROR.split("\n"))
        return console.text()
    busy, tool_warning = tool_blocks_training(run_dataset_dir(point["run_dir"]))
    if busy:
        console.append(busy)
        return console.text()
    if family == MODEL_MOSS:
        caption_error = refresh_moss_metadata(point["run_dir"], point["dataset_toml"])
        if caption_error:
            console.append(caption_error)
            return console.text()

    run_dir, name, old = point["run_dir"], point["name"], point["step"]
    meta = run_dir / "run.json"
    original_toml = point["training_toml"].read_bytes()
    original_meta = meta.read_bytes() if meta.exists() else None
    kept = None
    backup = point["training_toml"].with_name(f"{name}_training.before_extend_{old}.toml")
    made_backup = False

    def undo() -> List[str]:
        """Put the run back exactly as it was finished (config, final LoRA, run.json)."""
        problems = []
        try:
            point["training_toml"].write_bytes(original_toml)
            if made_backup:
                backup.unlink(missing_ok=True)
        except OSError as e:
            problems.append(f"config: {e}")
        if kept is not None and kept.exists() and not point["final"].exists():
            try:
                os.replace(kept, point["final"])
            except OSError as e:
                problems.append(f"{kept.name} → {point['final'].name}: {e}")
        try:
            if original_meta is None:
                meta.unlink(missing_ok=True)
            else:
                meta.write_bytes(original_meta)
        except OSError as e:
            problems.append(f"run.json: {e}")
        return problems

    try:
        # keep the config this run finished with, then raise the step target
        if not backup.exists():
            shutil.copy2(point["training_toml"], backup)
            made_backup = True
        cfg["max_train_steps"] = new_total
        with open(point["training_toml"], "w", encoding="utf-8") as f:
            toml.dump(cfg, f)
        # keep the old final LoRA; sd-scripts would overwrite <name>.safetensors at the new end
        kept = run_dir / f"{name}-step{old:08d}.safetensors"
        if kept.exists():
            kept = run_dir / f"{name}-step{old:08d}-final.safetensors"
        os.replace(point["final"], kept)
        try:
            info = json.loads(original_meta.decode("utf-8")) if original_meta else {}
        except Exception:
            info = {}
        info.setdefault("extensions", []).append({"from": old, "to": new_total, "at": time.strftime("%Y-%m-%d %H:%M:%S")})
        info["max_train_steps"] = new_total
        meta.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    except Exception as e:
        problems = undo()
        console.append(f"❌ Could not prepare the run for more training: {e}"
                       + (f" — and could not undo: {'; '.join(problems)}" if problems else " — nothing was changed."))
        return console.text()

    halt_file = Path(cfg.get("halt_request_file") or (run_dir / ".halt_request"))
    log_path = run_dir / "logs" / f"train_{time.strftime('%Y%m%d_%H%M%S')}.log"
    cmd = build_train_command(point["training_toml"], point["dataset_toml"],
                              ("--resume", point["state_dir"].resolve().as_posix(), "--skip_until_initial_step"),
                              script=train_script_for(family))
    console.clear()
    console.append(f"➕ Training {project_name} ({family}) — run {run_dir.name} further: step {old} → {new_total}")
    console.append(f"   Previous final LoRA kept as {kept.name}")
    if tool_warning:
        console.append(tool_warning)
    if str(cfg.get("lr_scheduler", "")) == "cosine":
        console.append(f"   Cosine LR: the schedule is rebuilt for {new_total} steps, so the LR jumps back up to where that schedule is at step {old}, then decays to 0 again.")
    console.append(f"📁 Run folder: {run_dir}")
    try:
        launched = training_manager.start(cmd, TRAIN_DIR.resolve(), build_train_env(), run_dir, log_path, halt_file,
                                          gallery_since=0.0, output_name=name)
        error = None if launched else "Training is already running!"
    except Exception as e:
        error = str(e)
    if error:
        problems = undo()
        console.append(f"❌ Error: {error}")
        console.append(f"   The run was put back as it was (final LoRA {point['final'].name}, {old} steps)." if not problems
                       else f"   ⚠️ Could not fully restore the run: {'; '.join(problems)}")
    return console.text()

def start_training(trigger_word, dataset_path, dit_p, qwen_p, vae_p, rank, lr, optimizer, t_steps, save_steps, sample_steps, pos, neg, w, h, s_steps_gen, s_cfg, s_seed, train_seed, batch_size, grad_acc, save_resume_state, blocks_to_swap=0, network_alpha=0,
                   model_family=MODEL_ANIMA, moss_dit_p="", moss_te_p="", moss_vae_p="", moss_tokenizer_dir="",
                   moss_caption_source=CAPTIONS_NL, moss_convrot_int8=True, moss_convrot_int8_te=True, moss_blocks_to_swap=0,
                   moss_h2d_only=True, moss_te_blocks_to_swap=0, moss_neg="", moss_s_steps_gen=50, moss_s_cfg=3.0):
    """Validate, write configs into a fresh run folder and hand the run to training_manager. Returns
    immediately; the trainer keeps running regardless of what happens to the browser tab."""
    if training_manager.is_running():
        console.append("⚠️ Training is already running!")
        return console.text()
    if model_family not in MODEL_FAMILIES:
        console.append(f"❌ Unknown model: {model_family!r}.")
        return console.text()
    is_moss = model_family == MODEL_MOSS
    if is_moss:
        # each model keeps its own preview settings and block-swap count; from here on the names mean this run's
        neg, s_steps_gen, s_cfg, blocks_to_swap = moss_neg, moss_s_steps_gen, moss_s_cfg, moss_blocks_to_swap

    input_errors = []
    def whole(label, value, minimum):
        try:
            v = int(value)
            if v != float(value):
                raise ValueError
        except (TypeError, ValueError):
            input_errors.append(f"❌ {label} must be a whole number (it is {value!r}).")
            return None
        if v < minimum:
            input_errors.append(f"❌ {label} must be at least {minimum} (it is {v}).")
        return v
    whole("Network Rank", rank, 1)
    whole("Training Steps", t_steps, 1)
    whole("Save Every n Steps", save_steps, 0)
    whole("Preview Every n Steps", sample_steps, 0)
    whole("Batch Size", batch_size, 1)
    whole("Gradient Accumulation", grad_acc, 1)
    whole("Preview Width", w, 64)
    whole("Preview Height", h, 64)
    whole("Preview Steps", s_steps_gen, 1)
    whole("Preview Seed", s_seed, -(2 ** 63))
    if is_moss:
        swap = whole("Block Swap", blocks_to_swap or 0, 0)
        if swap is not None and swap > MOSS_SWAPPABLE_BLOCKS:
            input_errors.append(f"❌ Block Swap can be at most {MOSS_SWAPPABLE_BLOCKS} for MOSS-Image (it is {swap}).")
        te_swap = whole("Text Encoder Block Swap", moss_te_blocks_to_swap or 0, 0)
        if te_swap is not None and te_swap > MOSS_TE_LAYERS:
            input_errors.append(f"❌ Text Encoder Block Swap can be at most {MOSS_TE_LAYERS} (it is {te_swap}).")
        try:
            caption_kinds = caption_files.kinds_from(moss_caption_source)
            if not caption_kinds:
                input_errors.append("❌ Caption Source: tick at least one kind of caption to train on.")
        except ValueError as e:
            caption_kinds = []
            input_errors.append(f"❌ {str(e)[0].upper()}{str(e)[1:]}.")
    try:
        if float(lr) <= 0:
            raise ValueError
    except (TypeError, ValueError):
        input_errors.append(f"❌ Learning Rate must be a number above 0 (it is {lr!r}).")
    try:
        float(s_cfg)
    except (TypeError, ValueError):
        input_errors.append(f"❌ Preview CFG must be a number (it is {s_cfg!r}).")
    if input_errors:
        console.extend(input_errors)
        return console.text()
    busy, tool_warning = tool_blocks_training(dataset_path)
    if busy:
        console.append(busy)
        return console.text()

    model_errors = []
    if is_moss:
        model_errors = moss_model_errors(moss_dit_p, moss_te_p, moss_vae_p, (moss_tokenizer_dir or "").strip())
    else:
        if not dit_p or not os.path.isfile(dit_p): model_errors.append(f"❌ DiT file not found: {dit_p}")
        if not qwen_p or not os.path.isfile(qwen_p): model_errors.append(f"❌ Qwen3 file not found: {qwen_p}")
        if not vae_p or not os.path.isfile(vae_p): model_errors.append(f"❌ VAE file not found: {vae_p}")
    
    moss_metadata, moss_stats = {}, {}
    dataset_errors = []
    preflight_warnings = [tool_warning] if tool_warning else []
    if not dataset_path or not os.path.exists(dataset_path): 
        dataset_errors.append(f"❌ Dataset path not found: {dataset_path}")
    else:
        valid_exts = VALID_IMAGE_EXTS
        dataset_path_obj = Path(dataset_path)
        image_files = [f for f in dataset_path_obj.glob('*') if f.is_file() and f.suffix.lower() in valid_exts]
        
        media = [f for f in unconverted_media(dataset_path_obj) if trainer_skips(f)]
        if media:
            preflight_warnings.append(f"⚠️ {len(media)} video/GIF/other-format file(s) won't be trained on: run ✂️ Start Bucketing to turn them into images first, e.g. {', '.join(f.name for f in media[:3])}")
        if not image_files:
            dataset_errors.append(f"❌ No valid images found in the dataset path."
                                  + (" Only videos/GIFs/other formats were found: run ✂️ Start Bucketing first." if media else ""))
        else:
            # Check for missing text files (captions)
            if is_moss:
                try:
                    moss_metadata, moss_stats = build_moss_metadata(dataset_path, trigger_word, caption_kinds) if caption_kinds else ({}, {"missing": []})
                except Exception as e:
                    dataset_errors.append(f"❌ Could not read the captions: {e}")
                    moss_stats = {"missing": []}
                if moss_stats["missing"]:
                    if caption_kinds == ["tags"]:
                        need = "a .txt caption. Please use the 'Auto-Caption Dataset' tool first"
                    elif len(caption_kinds) == 1:
                        need = (f"a {KIND[caption_kinds[0]].suffix} caption — write them with start_captioner.bat "
                                f"(model: {KIND[caption_kinds[0]].name}), or choose another Caption Source")
                    else:
                        need = "any caption (none of " + ", ".join(KIND[k].suffix for k in caption_kinds) + ")"
                    dataset_errors.append(f"❌ Error: Found {len(moss_stats['missing'])} images without {need}: {_examples(moss_stats['missing'])}")
            else:
                missing_captions = [img.name for img in image_files if not img.with_suffix('.txt').exists()]
                if missing_captions:
                    dataset_errors.append(f"❌ Error: Found {len(missing_captions)} images without .txt captions. Please use the 'Auto-Caption Dataset' tool first.")
            
            # Check for oversized images (and EXIF-rotated ones, which sd-scripts would train on unrotated)
            oversized_images = []
            rotated_images = []
            for img_path in image_files:
                try:
                    with Image.open(img_path) as img:
                        w_img, h_img = img.size
                        if w_img >= 2048 or h_img >= 2048:
                            oversized_images.append(img_path.name)
                        if exif_orientation(img) != 1:
                            rotated_images.append(img_path.name)
                except Exception:
                    pass
            
            if rotated_images:
                preflight_warnings.append(f"⚠️ {len(rotated_images)} image(s) carry an EXIF rotation flag (typical for phone photos), which sd-scripts ignores: they would be trained sideways or mirrored. Run ✂️ Start Bucketing to save them upright, e.g. {', '.join(rotated_images[:3])}")

            if oversized_images:
                dataset_errors.append(f"❌ Error: Found {len(oversized_images)} images that are too large (>= 2048px). Please use the 'Smart Aspect Ratio Bucketing' tool to resize them before training.")

    if model_errors or dataset_errors:
        full_error = ""
        if model_errors:
            full_error += "\n".join(model_errors)
            section = "🔧 Paths to MOSS-Image Models <- Set Once" if is_moss else "🔧 Paths to Models <- Set Once"
            full_error += f"\n\n⚠️ ERROR: Please check and set the correct model paths in the section:\n'{section}'\n\n"
        if dataset_errors:
            full_error += "\n".join(dataset_errors)
            
        console.extend(full_error.strip().split("\n"))
        return console.text()

    if not torch.cuda.is_available():
        console.extend(CUDA_ERROR.split("\n"))
        return console.text()
    
    project_name = project_folder_name(trigger_word)
    project_dir = OUTPUT_BASE / project_name
    run_dir = new_run_dir(project_dir)
    sample_dir = run_dir / "sample"
    project_configs_dir = run_dir / "configs"

    for d in [run_dir, sample_dir, project_configs_dir]:
        d.mkdir(parents=True, exist_ok=True)

    console.clear()
    console.append(f"🚀 Preparing: {project_name} ({model_family}) — run {run_dir.name}")
    for warning in preflight_warnings:
        console.append(warning)
    console.append(f"🔍 Analyzing dataset images...")
    base_res, max_bucket = analyze_dataset_resolution(dataset_path)
    console.append(f"📐 Auto-Resolution Set: Base {base_res}px, Max Bucket {max_bucket}px")

    if is_moss:
        add_prefix = False  # the trigger word is already in the captions of the metadata file, where it was missing
        n_cands = moss_stats["candidates"]
        console.append(f"📝 Captions: {describe_caption_source(caption_kinds)} — {len(moss_metadata)} images, {n_cands} caption(s)")
        if len(caption_kinds) > 1:
            every = "both captions" if len(caption_kinds) == 2 else f"all {len(caption_kinds)} captions"
            console.append(f"   {moss_stats['complete']} image(s) have {every} and alternate between them at random; each caption is encoded and cached.")
            for kind in caption_kinds:
                names = moss_stats["lacking"][kind]
                if names:
                    console.append(f"   ⚠️ {len(names)} image(s) have no {KIND[kind].suffix} caption and train on what they have: {_examples(names)}")
        if trigger_word.strip():
            if moss_stats["prefixed"] == 0:
                console.append(f"ℹ️ Every caption already contains '{trigger_word.strip()}', so it isn't added a second time.")
            elif moss_stats["prefixed"] < n_cands:
                console.append(f"ℹ️ '{trigger_word.strip()}' was added to the {moss_stats['prefixed']} caption(s) that didn't contain it; "
                               f"the other {n_cands - moss_stats['prefixed']} already did.")
        dit_int8 = moss_convrot_int8 or is_convrot_int8_file(moss_dit_p)
        te_int8 = moss_convrot_int8_te or is_convrot_int8_file(moss_te_p)
        console.append(f"🧮 DiT: {'ConvRot INT8' if dit_int8 else 'bf16'}"
                       + (" (pre-quantized file)" if is_convrot_int8_file(moss_dit_p) else " (quantized while loading)" if dit_int8 else "")
                       + f" · Text encoder: {'ConvRot INT8' if te_int8 else 'bf16'}"
                       + (" (pre-quantized file)" if is_convrot_int8_file(moss_te_p) else " (quantized while loading)" if te_int8 else ""))
        if (dit_int8 or te_int8) and importlib.util.find_spec("triton") is None:
            console.append("⚠️ Triton isn't installed in this Python: ConvRot INT8 still saves VRAM but runs through sd-scripts' slower "
                           "fallback. On an RTX 30 series or newer card, Install_Triton_for_MOSS.bat installs it; older cards can't use it.")
        if int(blocks_to_swap or 0) > 0:
            console.append(f"🧊 Block swap: {int(blocks_to_swap)} of 42 blocks kept in system RAM (less VRAM, slower steps)"
                           + (", H2D-only." if moss_h2d_only else "."))
        if int(moss_te_blocks_to_swap or 0) > 0:
            console.append(f"🧊 Text encoder block swap: {int(moss_te_blocks_to_swap)} of {MOSS_TE_LAYERS} layers streamed from system RAM while captions are cached.")
    else:
        with_trigger, n_caps = trigger_caption_counts(dataset_path, trigger_word)
        add_prefix = not (n_caps > 0 and with_trigger == n_caps)
        if not add_prefix:
            console.append(f"ℹ️ Every caption already contains '{trigger_word.strip()}', so it isn't added a second time.")
        elif with_trigger:
            console.append(f"⚠️ {with_trigger}/{n_caps} captions already contain '{trigger_word.strip()}' and will get it twice. 🔎 Inspect Dataset lists them.")
        if int(blocks_to_swap or 0) > 0:
            console.append(f"🧊 Block swap: {int(blocks_to_swap)} of 28 blocks kept in system RAM (less VRAM, slower steps).")
    alpha_used = resolve_network_alpha(rank, network_alpha)
    console.append(f"🔧 Network rank {int(rank)}, alpha {alpha_used:g} → LoRA output scale {alpha_used / int(rank):g}"
                   + (" (alpha = rank)" if alpha_used == int(rank) else ""))

    halt_file = run_dir / ".halt_request"
    try:
        prompt_path = create_sample_prompts(project_name, trigger_word, pos, neg, w, h, s_steps_gen, s_cfg, s_seed, project_configs_dir,
                                            model_family=model_family)
        run_info = {"keyword": trigger_word.strip(), "output_name": project_name, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "dataset_path": str(dataset_path), "max_train_steps": int(t_steps), "model_family": model_family}
        if is_moss:
            models = {"dit_path": moss_dit_p, "te_path": moss_te_p, "vae_path": moss_vae_p}
            metadata_path = project_configs_dir / f"{project_name}_metadata.json"
            write_moss_metadata(moss_metadata, metadata_path)
            dataset_toml = create_moss_dataset_toml(project_name, dataset_path, metadata_path, len(moss_metadata), base_res, max_bucket,
                                                    project_configs_dir, t_steps, batch_size, grad_acc)
            moss_options = {"convrot_int8": bool(moss_convrot_int8), "convrot_int8_te": bool(moss_convrot_int8_te),
                            "h2d_only": bool(moss_h2d_only), "te_blocks_to_swap": int(moss_te_blocks_to_swap or 0),
                            "tokenizer_dir": (moss_tokenizer_dir or "").strip()}
            training_toml = create_training_toml(project_name, project_configs_dir, run_dir, rank, lr, optimizer, t_steps, save_steps, sample_steps, models, prompt_path, train_seed, batch_size, grad_acc, halt_file, save_resume_state, blocks_to_swap, network_alpha,
                                                 model_family=MODEL_MOSS, moss=moss_options)
            run_info["caption_source"] = caption_kinds
        else:
            models = {"dit_path": dit_p, "qwen_path": qwen_p, "vae_path": vae_p}
            dataset_toml = create_dataset_toml(project_name, dataset_path, trigger_word, base_res, max_bucket, project_configs_dir, t_steps, batch_size, grad_acc, add_prefix=add_prefix)
            training_toml = create_training_toml(project_name, project_configs_dir, run_dir, rank, lr, optimizer, t_steps, save_steps, sample_steps, models, prompt_path, train_seed, batch_size, grad_acc, halt_file, save_resume_state, blocks_to_swap, network_alpha)
        with open(run_dir / "run.json", "w", encoding="utf-8") as f:
            json.dump(run_info, f, indent=2, ensure_ascii=False)
    except Exception as e:
        console.append(f"❌ Could not write training config: {e}")
        return console.text()

    if not save_resume_state or int(save_steps) <= 0:
        console.append("ℹ️ Periodic resume points are off: only 💾 Halt & Save creates one.")

    log_path = run_dir / "logs" / f"train_{time.strftime('%Y%m%d_%H%M%S')}.log"
    console.append(f"📁 Run folder: {run_dir}")
    try:
        if not training_manager.start(build_train_command(training_toml, dataset_toml, script=train_script_for(model_family)),
                                      TRAIN_DIR.resolve(), build_train_env(),
                                      run_dir, log_path, halt_file, gallery_since=time.time(), output_name=project_name):
            console.append("⚠️ Training is already running!")
    except Exception as e:
        console.append(f"❌ Error: {str(e)}")
    return console.text()


def resume_training(trigger_word):
    """Continue the newest unfinished run of this keyword from its newest saved state, with the settings
    that run was started with (its own configs), not the current UI values."""
    if training_manager.is_running():
        console.append("⚠️ Training is already running!")
        return console.text()

    project_name = project_folder_name(trigger_word)
    point = find_resume_point(OUTPUT_BASE / project_name)
    if point is None:
        console.append(f"ℹ️ Nothing to resume for '{project_name}': its newest run either finished or has no saved state yet ({OUTPUT_BASE / project_name}).")
        return console.text()

    try:
        cfg = toml.load(str(point["training_toml"]))
    except Exception as e:
        console.append(f"❌ Could not read {point['training_toml']}: {e}")
        return console.text()
    family = run_model_family(point["run_dir"], cfg)
    missing = [f"❌ Model file not found: {cfg.get(k)}" for k in model_file_keys(family) if not cfg.get(k) or not os.path.isfile(cfg.get(k))]
    if missing:
        console.extend(missing + ["   This run was configured with these paths; restore the files to resume it."])
        return console.text()
    if not torch.cuda.is_available():
        console.extend(CUDA_ERROR.split("\n"))
        return console.text()
    busy, tool_warning = tool_blocks_training(run_dataset_dir(point["run_dir"]))
    if busy:
        console.append(busy)
        return console.text()
    if family == MODEL_MOSS:
        caption_error = refresh_moss_metadata(point["run_dir"], point["dataset_toml"])
        if caption_error:
            console.append(caption_error)
            return console.text()

    run_dir = point["run_dir"]
    halt_file = Path(cfg.get("halt_request_file") or (run_dir / ".halt_request"))
    log_path = run_dir / "logs" / f"train_{time.strftime('%Y%m%d_%H%M%S')}.log"
    cmd = build_train_command(point["training_toml"], point["dataset_toml"],
                              ("--resume", point["state_dir"].resolve().as_posix(), "--skip_until_initial_step"),
                              script=train_script_for(family))

    console.clear()
    console.append(f"↩ Resuming {project_name} ({family}) — run {run_dir.name} from step {point['step']}/{point['max_steps']}")
    console.append(f"   State: {point['state_dir'].name}")
    if tool_warning:
        console.append(tool_warning)
    console.append(f"📁 Run folder: {run_dir}")
    try:
        if not training_manager.start(cmd, TRAIN_DIR.resolve(), build_train_env(), run_dir, log_path, halt_file, gallery_since=0.0,
                                      output_name=cfg.get("output_name", "")):
            console.append("⚠️ Training is already running!")
    except Exception as e:
        console.append(f"❌ Error: {str(e)}")
    return console.text()


def toggle_pause():
    state = training_manager.snapshot()["state"]
    console.append(training_manager.unpause() if state == "paused" else training_manager.pause())
    return console.text()


def halt_training():
    console.append(training_manager.halt())
    return console.text()


def stop_training():
    console.append(training_manager.stop())
    return console.text()


def open_output_folder(trigger_word):
    project_dir = OUTPUT_BASE / project_folder_name(trigger_word)
    snap = training_manager.snapshot()
    if snap["run_dir"] is not None and snap["run_dir"].parent == project_dir and snap["run_dir"].exists():
        target_dir = snap["run_dir"]
    elif project_dir.is_dir():
        runs = sorted((d for d in project_dir.iterdir() if d.is_dir()), key=lambda d: d.name)
        target_dir = runs[-1] if runs else project_dir
    else:
        target_dir = OUTPUT_BASE
    if platform.system() == "Windows": os.startfile(target_dir)
    else: subprocess.Popen(["xdg-open", str(target_dir)])
    console.append(f"📁 Opened {target_dir}")
    return console.text()


STATUS_TEXT = {
    "idle": "⚪ Idle",
    "running": "🟢 Training",
    "paused": "⏸ Paused — VRAM still allocated",
    "halting": "💾 Halting — finishing the step and saving",
    "halted": "💾 Halted — ↩ Resume Run continues it",
    "stopping": "🛑 Stopping",
    "stopped": "🛑 Stopped",
    "finished": "✅ Finished",
    "failed": "❌ Failed — see log",
}


def status_line(snap: dict) -> str:
    text = STATUS_TEXT.get(snap["state"], snap["state"])
    if snap["step"]:
        text += f" · step {snap['step'][0]}/{snap['step'][1]}"
    if snap["run_dir"] is not None:
        text += f" · {snap['run_dir'].parent.name}/{snap['run_dir'].name}"
    job = tool_runner.busy()
    if job:
        text += f" · ⚙️ {job} running"
    return f"**Status:** {text}"


def poll_ui(seen):
    """Timer callback: send the log / gallery / status only when they changed since this tab last saw them."""
    seen = seen or {}
    version, text = console.snapshot()
    sample_dir, since = training_manager.gallery_source()
    images = get_latest_images(sample_dir, since) if sample_dir is not None else []
    gallery_sig = tuple(img for img, _ in images)
    snap = training_manager.snapshot()
    status = status_line(snap)
    pause_label = "▶ Continue" if snap["state"] == "paused" else "⏸ Pause"

    loss_version, losses = training_manager.loss_snapshot()
    grid_version, grid_path = preview_grid_state.snapshot()

    log_out = text if seen.get("log") != version else gr.skip()
    gallery_out = images if seen.get("gallery") != gallery_sig else gr.skip()
    status_out = status if seen.get("status") != status else gr.skip()
    pause_out = gr.update(value=pause_label) if seen.get("pause") != pause_label else gr.skip()
    loss_out = loss_frame(losses) if seen.get("loss") != loss_version else gr.skip()
    # A grid being generated grows row by row; a tab opened later gets the newest one made since the app started.
    grid_out = grid_path if grid_path and seen.get("grid") != grid_version and Path(grid_path).exists() else gr.skip()
    return log_out, gallery_out, status_out, pause_out, loss_out, grid_out, {"log": version, "gallery": gallery_sig, "status": status,
                                                                             "pause": pause_label, "loss": loss_version,
                                                                             "grid": grid_version}

def handle_optimizer_change(opt, current_lr, saved_adam_lr):
    if opt == "Prodigy": return "1.0", current_lr
    return (saved_adam_lr if current_lr == "1.0" else current_lr), saved_adam_lr


def shown_if(condition):
    """`visible` for a single control that belongs to one model: hidden ones stay in the page ("hidden") instead of
    being left out (False). A control Gradio never put in the page doesn't reliably appear when it's switched on later;
    seen with 6.17.3, where a model's path box and preview fields stayed missing until the page was reloaded."""
    return True if condition else "hidden"


def model_family_visibility(model_family):
    """Show the chosen model's own controls (paths, memory options, preview settings) and hide the other's.
    Order: Anima paths, MOSS paths, Anima block swap, MOSS options, Anima negative/steps/CFG, MOSS negative/steps/CFG.
    The two path boxes and the MOSS options are groups (switched with True/False), the rest single controls."""
    moss = model_family == MODEL_MOSS
    anima_box, moss_box = gr.update(visible=not moss), gr.update(visible=moss)
    anima, other = gr.update(visible=shown_if(not moss)), gr.update(visible=shown_if(moss))
    return anima_box, moss_box, anima, moss_box, anima, anima, anima, other, other, other


# ==========================================
# UI BUILDER
# ==========================================
cs = load_settings()

# A trainer that kept running while the app was closed is picked up again here.
training_manager.reattach(OUTPUT_BASE)

with gr.Blocks(title="Anima TrainFlow: Easy LoRA Trainer for Anima 2B and MOSS-Image") as ui:
    gr.Markdown(
        "# Anima TrainFlow\n"
        '<div class="attribution"><span class="author-text">Created by ThetaCursed</span></div>',
        elem_id="main-header"
    )
    
    saved_adam_lr = gr.State(value="0.00005")
    moss_ui = cs.get("model_family", MODEL_ANIMA) == MODEL_MOSS  # which model's controls are shown at first

    with gr.Group():
        with gr.Row():
            with gr.Column(scale=1):
                model_family_input = gr.Radio(MODEL_FAMILIES, label="Model to train a LoRA for", value=cs.get("model_family", MODEL_ANIMA))
                with gr.Row():
                    trigger_word = gr.Textbox(label="Trigger Word / Project Name", value=cs.get("trigger_word", ""), placeholder="e.g., unique_style")
                    dataset_path = gr.Textbox(label="Dataset Path (Images + captions)", value=cs.get("dataset_path", ""), placeholder="C:/Images/MyDataset")
                with gr.Group(visible=not moss_ui) as anima_paths_box:
                    with gr.Accordion("🔧 Paths to Models <- Set Once", open=False):
                        dit_input = gr.Textbox(label="DiT", value=cs.get("dit_path", ""))
                        qwen_input = gr.Textbox(label="Qwen3", value=cs.get("qwen_path", ""))
                        vae_input = gr.Textbox(label="VAE", value=cs.get("vae_path", ""))
                with gr.Group(visible=moss_ui) as moss_paths_box:
                    with gr.Accordion("🔧 Paths to MOSS-Image Models <- Set Once", open=False):
                        moss_dit_input = gr.Textbox(label="MOSS-Image DiT (Base or SFT; a ComfyUI single file, or the first of the official split files)",
                                                    value=cs.get("moss_dit_path", ""))
                        moss_te_input = gr.Textbox(label="Qwen3.5-9B text encoder (qwen3.5_9b_int8_convrot.safetensors, or model-00001-of-00004.safetensors)",
                                                   value=cs.get("moss_te_path", ""))
                        moss_vae_input = gr.Textbox(label="FLUX.2 VAE (flux2-vae.safetensors)", value=cs.get("moss_vae_path", ""))
                        moss_tokenizer_input = gr.Textbox(label="Tokenizer folder (optional; empty = downloaded from Hugging Face on first use, about 20 MB)",
                                                          value=cs.get("moss_tokenizer_dir", ""))
                status_md = gr.Markdown("**Status:** ⚪ Idle")
                with gr.Row():
                    start_btn = gr.Button("🚀 Start Training", variant="primary")
                    pause_btn = gr.Button("⏸ Pause", variant="secondary")
                    halt_btn = gr.Button("💾 Halt & Save", variant="secondary")
                    stop_btn = gr.Button("🛑 Stop", variant="stop")
                with gr.Row():
                    resume_btn = gr.Button("↩ Resume Run", variant="secondary")
                    extend_btn = gr.Button("➕ Train More (to Training Steps)", variant="secondary")
                    folder_btn = gr.Button("📁 Checkpoint Folder", variant="secondary")
            with gr.Column(scale=1):
                with gr.Row():
                    rank_input = gr.Number(label="Network Rank", value=cs.get("network_rank", 16), precision=0)
                    alpha_input = gr.Number(label="Network Alpha (0 = same as rank)", value=cs.get("network_alpha", 0), minimum=0)
                    lr_input = gr.Textbox(label="Learning Rate", value=cs.get("learning_rate", "1.0"))
                    optimizer_input = gr.Dropdown(label="Optimizer", choices=["Prodigy", "AdamW8bit", "AdamW"], value=cs.get("optimizer", "Prodigy"))
                    train_seed_val = gr.Number(value=cs.get("train_seed", 42), visible=False)
                    batch_size_input = gr.Number(label="Batch Size", value=cs.get("train_batch_size", 1), precision=0)
                with gr.Row():
                    steps_input = gr.Number(label="Training Steps", value=cs.get("training_steps", 2400), precision=0)
                    save_steps_input = gr.Number(label="Save Every n Steps", value=cs.get("save_steps", 300), precision=0)
                    sample_steps_input = gr.Number(label="Preview Every n Steps", value=cs.get("sample_steps", 300), precision=0)
                    grad_acc_input = gr.Number(label="Gradient Accumulation", value=cs.get("gradient_accumulation_steps", 1), precision=0)
                with gr.Row():
                    blocks_swap_input = gr.Slider(
                        0, ANIMA_SWAPPABLE_BLOCKS, value=cs.get("blocks_to_swap", 0), step=1,
                        label="Block Swap (Low VRAM): DiT blocks kept in system RAM — less VRAM, slower steps (0 = off)",
                        visible=shown_if(not moss_ui),
                    )
                    save_resume_state_input = gr.Checkbox(
                        label="Save resume points with each checkpoint (crash recovery, ➕ Train More; uses extra disk)",
                        value=cs.get("save_resume_state", True),
                    )
                with gr.Group(visible=moss_ui) as moss_options_box:
                    moss_caption_input = gr.CheckboxGroup(
                        label="Caption Source — tick one or more; with several, one is picked at random at each step "
                              "(MOSS-Image was trained on natural-language captions; start_captioner.bat writes every kind but .txt)",
                        choices=MOSS_CAPTION_LABELS, value=caption_source_labels(cs.get("moss_caption_source")),
                    )
                    with gr.Row():
                        moss_int8_input = gr.Checkbox(label="ConvRot INT8 DiT (half the VRAM for the weights)", value=cs.get("moss_convrot_int8", True))
                        moss_int8_te_input = gr.Checkbox(label="ConvRot INT8 text encoder (about 16 GB → 8 GB)", value=cs.get("moss_convrot_int8_te", True))
                        moss_h2d_input = gr.Checkbox(label="H2D-only block swap (faster; slightly more VRAM)", value=cs.get("moss_h2d_only", True))
                    with gr.Row():
                        moss_blocks_swap_input = gr.Slider(
                            0, MOSS_SWAPPABLE_BLOCKS, value=cs.get("moss_blocks_to_swap", 20), step=1,
                            label="Block Swap: DiT blocks (of 42) kept in system RAM — less VRAM, slower steps (0 = off)",
                        )
                        moss_te_swap_input = gr.Slider(
                            0, MOSS_TE_LAYERS, value=cs.get("moss_te_blocks_to_swap", 0), step=1,
                            label="Text Encoder Block Swap: layers (of 32) streamed from RAM while captions are cached (0 = off)",
                        )

    with gr.Row():
        with gr.Column(scale=1):
            output_log = gr.Textbox(label="Logs", lines=LOG_BOX__MAX_LINES, max_lines=LOG_BOX__MAX_LINES, interactive=False, autoscroll=True, elem_id="log-container")
            
            with gr.Group():
                gr.Markdown("### Smart Aspect Ratio Bucketing\nAlso extracts the middle frame of videos and GIFs, and converts AVIF, JXL and HEIC images.")
                with gr.Row():
                    side_min_input = gr.Number(label="Min Side (Base)", value=cs.get("side_min", 512), precision=0)
                    side_max_input = gr.Number(label="Max Side (Limit)", value=cs.get("side_max", 768), precision=0)
                convert_other_input = gr.Checkbox(
                    label="Also convert any other format Pillow or OpenCV can read (TIFF, PSD, TGA, .jfif, other videos…)",
                    value=cs.get("convert_other_formats", True),
                )
                dup_aside_input = gr.Checkbox(
                    label="Set duplicates aside: identical files and re-saved, resized or mirrored copies go to duplicates/, keeping the largest",
                    value=cs.get("set_duplicates_aside", True),
                )
                with gr.Row():
                    crop_btn = gr.Button("✂️ Start Bucketing", variant="secondary")
                    open_ds_btn = gr.Button("📂 Open Dataset", variant="secondary")
                    rename_btn = gr.Button("🔢 Rename to Numbers", variant="secondary")
                    
            # --- AUTO CAPTION ---
            with gr.Group():
                gr.Markdown("### Auto-Caption Dataset")
                tagger_model_input = gr.Dropdown(
                    label="Tagger (for images without embedded tags; downloaded on first use)",
                    choices=list(taggers.choices()), value=cs.get("tagger_model", DEFAULT_TAGGER))
                with gr.Row():
                    tagger_gen_thresh = gr.Slider(0.0, 1.0, value=cs.get("tagger_gen_thresh", 0.35), step=0.01, label="General Tags Threshold")
                    tagger_char_thresh = gr.Slider(0.0, 1.0, value=cs.get("tagger_char_thresh", 0.85), step=0.01, label="Character Tags Threshold")
                with gr.Row():
                    tagger_btn = gr.Button("Create .txt captions", variant="secondary")        
                    tagger_overwrite = gr.Checkbox(label="Overwrite existing .txt", value=cs.get("tagger_overwrite", False)) 
                use_embedded_input = gr.Checkbox(
                    label="Use tags embedded in the images first (Grabber / exiftool / Windows keywords), the tagger for the rest",
                    value=cs.get("use_embedded_tags", True),
                )
                tagger_add_below_input = gr.Number(
                    label="Add the tagger's tags to captions with fewer than this many tags (existing .txt and embedded tags; 0 = off)",
                    value=cs.get("tagger_add_below", 0), precision=0, minimum=0)
                with gr.Row():
                    inspect_btn = gr.Button("🔎 Inspect Dataset", variant="secondary")
                
        with gr.Column(scale=1):
            with gr.Tabs():
                with gr.Tab("Previews"):
                    preview_gallery = gr.Gallery(label="Previews", columns=2, rows=2, height=GALLERY_HEIGHT, object_fit="contain")
                with gr.Tab("Checkpoint Grid"):
                    grid_btn = gr.Button("🧮 Build grid for this keyword's run (steps × prompts)", variant="secondary")
                    with gr.Row():
                        gen_grid_btn = gr.Button("🎨 Generate new grid: the prompts below × every saved LoRA", variant="secondary", scale=4)
                        stop_grid_btn = gr.Button("⏹ Stop", variant="secondary", scale=1, min_width=80)
                    grid_image = gr.Image(label="Checkpoint Grid", type="filepath", height=GALLERY_HEIGHT - 100, interactive=False)
                with gr.Tab("Loss"):
                    loss_plot = gr.LinePlot(value=loss_frame([]), x="step", y="avg_loss", title="Moving-average training loss",
                                            x_title="step", y_title="avg loss", height=GALLERY_HEIGHT - 40)
            with gr.Group():
                pos_prompt = gr.Textbox(label="Preview Prompts (one per line; trigger word added automatically)", lines=2, value=cs.get("pos_prompt", ""))
                # Negative prompt, steps and CFG are kept per model: each has its own, and only the chosen model's show.
                neg_prompt = gr.Textbox(label="Negative Prompt", lines=1, value=cs.get("neg_prompt", ""), visible=shown_if(not moss_ui))
                moss_neg_prompt = gr.Textbox(label="Negative Prompt (MOSS-Image; empty is the official default)", lines=1,
                                             value=cs.get("moss_neg_prompt", ""), visible=shown_if(moss_ui))
                with gr.Row():
                    width_input = gr.Number(label="Width", value=cs.get("width", 1024), precision=0, min_width=80)
                    height_input = gr.Number(label="Height", value=cs.get("height", 1024), precision=0, min_width=80)
                    sample_steps_gen_input = gr.Number(label="Steps", value=cs.get("sample_steps_gen", 30), precision=0, min_width=80, visible=shown_if(not moss_ui))
                    sample_cfg_input = gr.Number(label="CFG", value=cs.get("sample_cfg", 4.0), min_width=80, visible=shown_if(not moss_ui))
                    moss_sample_steps_input = gr.Number(label="Steps (MOSS-Image)", value=cs.get("moss_sample_steps_gen", 50), precision=0, min_width=80, visible=shown_if(moss_ui))
                    moss_sample_cfg_input = gr.Number(label="CFG (MOSS-Image)", value=cs.get("moss_sample_cfg", 3.0), min_width=80, visible=shown_if(moss_ui))
                    sample_seed_input = gr.Number(label="Seed", value=cs.get("sample_seed", 42), precision=0, min_width=80)

    training_inputs = [
        trigger_word, dataset_path, dit_input, qwen_input, vae_input,
        rank_input, lr_input, optimizer_input, 
        steps_input, save_steps_input, sample_steps_input,
        pos_prompt, neg_prompt, width_input, height_input,
        sample_steps_gen_input, sample_cfg_input, sample_seed_input, train_seed_val, batch_size_input, grad_acc_input
    ]

    # Order must match DEFAULT_SETTINGS (auto_save_state zips them together).
    # Passed to start_training after the Anima inputs, in this order (its model_family=… parameters).
    moss_inputs = [
        model_family_input, moss_dit_input, moss_te_input, moss_vae_input, moss_tokenizer_input, moss_caption_input,
        moss_int8_input, moss_int8_te_input, moss_blocks_swap_input, moss_h2d_input, moss_te_swap_input,
        moss_neg_prompt, moss_sample_steps_input, moss_sample_cfg_input,
    ]
    all_settings_list = training_inputs + [
        side_min_input, side_max_input, tagger_gen_thresh, tagger_char_thresh, tagger_overwrite, save_resume_state_input,
        blocks_swap_input, convert_other_input, use_embedded_input, dup_aside_input, alpha_input,
    ] + moss_inputs + [tagger_model_input, tagger_add_below_input]
    assert len(all_settings_list) == len(DEFAULT_SETTINGS), "settings keys and UI components are out of sync"

    def load_state_on_refresh():
        current_settings = load_settings()
        return [current_settings.get(k, DEFAULT_SETTINGS[k]) for k in DEFAULT_SETTINGS.keys()]

    family_boxes = [anima_paths_box, moss_paths_box, blocks_swap_input, moss_options_box, neg_prompt, sample_steps_gen_input,
                    sample_cfg_input, moss_neg_prompt, moss_sample_steps_input, moss_sample_cfg_input]
    # A refreshed tab gets the saved settings, then shows the controls of the model those settings name.
    ui.load(fn=load_state_on_refresh, inputs=None, outputs=all_settings_list).then(
        fn=model_family_visibility, inputs=[model_family_input], outputs=family_boxes, show_progress="hidden")
    model_family_input.change(fn=model_family_visibility, inputs=[model_family_input], outputs=family_boxes, show_progress="hidden")

    # Log, previews, status and loss are pulled from the server every second rather than pushed by
    # the button handlers, so a refreshed (or newly opened) tab picks up whatever is running.
    poll_seen = gr.State(value=None)
    poll_timer = gr.Timer(POLL_INTERVAL)
    poll_outputs = [output_log, preview_gallery, status_md, pause_btn, loss_plot, grid_image, poll_seen]
    ui.load(fn=poll_ui, inputs=[poll_seen], outputs=poll_outputs)
    poll_timer.tick(fn=poll_ui, inputs=[poll_seen], outputs=poll_outputs, show_progress="hidden", concurrency_limit=None)

    output_log.change(None, None, None, js=JS_SCROLL)
    optimizer_input.change(fn=handle_optimizer_change, inputs=[optimizer_input, lr_input, saved_adam_lr], outputs=[lr_input, saved_adam_lr])
    
    for comp in all_settings_list: 
        comp.change(fn=auto_save_state, inputs=all_settings_list)

    # Bucketing, tagging and inspection run as background jobs (refresh-safe); progress shows in the log.
    crop_btn.click(fn=start_bucketing, inputs=[dataset_path, side_min_input, side_max_input, convert_other_input, dup_aside_input], outputs=[output_log])
    open_ds_btn.click(fn=open_dataset_folder_ui, inputs=[dataset_path], outputs=[output_log])
    tagger_btn.click(fn=start_tagging, inputs=[dataset_path, tagger_gen_thresh, tagger_char_thresh, tagger_overwrite, use_embedded_input,
                                               tagger_model_input, tagger_add_below_input], outputs=[output_log])
    tagger_model_input.input(fn=tagger_changed, inputs=[tagger_model_input], outputs=[tagger_gen_thresh, tagger_char_thresh],
                             show_progress="hidden")
    rename_btn.click(fn=start_rename, inputs=[dataset_path], outputs=[output_log])
    inspect_btn.click(fn=start_inspect, inputs=[dataset_path, trigger_word], outputs=[output_log])
    
    start_btn.click(fn=start_training, inputs=training_inputs + [save_resume_state_input, blocks_swap_input, alpha_input] + moss_inputs,
                    outputs=[output_log])
    pause_btn.click(fn=toggle_pause, outputs=output_log)
    halt_btn.click(fn=halt_training, outputs=output_log)
    stop_btn.click(fn=stop_training, outputs=output_log)
    resume_btn.click(fn=resume_training, inputs=[trigger_word], outputs=output_log)
    extend_btn.click(fn=extend_training, inputs=[trigger_word, steps_input], outputs=output_log)
    folder_btn.click(fn=open_output_folder, inputs=[trigger_word], outputs=output_log)
    grid_btn.click(fn=make_checkpoint_grid, inputs=[trigger_word], outputs=[grid_image, output_log])
    gen_grid_btn.click(fn=start_preview_grid, outputs=[output_log],
                       inputs=[trigger_word, pos_prompt, neg_prompt, width_input, height_input, sample_steps_gen_input, sample_cfg_input,
                               sample_seed_input, moss_neg_prompt, moss_sample_steps_input, moss_sample_cfg_input])
    stop_grid_btn.click(fn=stop_preview_grid, outputs=[output_log])

if __name__ == "__main__":
     # allowed_paths: previews and the checkpoint grid live under training/output; without this Gradio refuses
     # to serve them when app.py is started from another working folder.
     ui.launch(inbrowser=True, theme=gr.themes.Soft(), css=CSS, allowed_paths=[str(OUTPUT_BASE.resolve())])
