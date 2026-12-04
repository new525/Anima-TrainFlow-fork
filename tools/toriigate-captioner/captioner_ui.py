"""Web UI for the captioner (python captioner_ui.py): ToriiGate, JoyCaption, Gemma 4 (E4B and the 31B Opus distill),
and the WD and Kagami taggers.
The work runs in a background thread, so refreshing or closing the page doesn't stop it; the page polls for progress."""
from __future__ import annotations

import argparse
import atexit
import json
import os
import sys
import threading
import time
import warnings
from dataclasses import asdict, fields
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # the portable Python's ._pth leaves this folder off sys.path
import toriigate_captioner as tc  # noqa: E402  (puts the TrainFlow folder on sys.path too, for embedded_tags)
# Gradio 6.17.3 looks up a status-code name that newer Starlette has renamed, on every button press, and Starlette
# prints a deprecation warning each time. It says nothing about the request; keep it out of the console.
warnings.filterwarnings("ignore", message=r"'HTTP_422_UNPROCESSABLE_ENTITY' is deprecated")
import gradio as gr  # noqa: E402
from PIL import Image  # noqa: E402

SETTINGS = Path(os.environ.get("TG_CAPTIONER_SETTINGS") or tc.HERE / "settings.json")
OPTION_KEYS = [f.name for f in fields(tc.Options) if f.name != "timeout"]
SERVER_KEYS = [f.name for f in fields(tc.ServerConfig)]
UI_KEYS = ["folder", "try_image"] + OPTION_KEYS + SERVER_KEYS
DEFAULTS = {"folder": "", "try_image": "", **asdict(tc.Options()), **asdict(tc.ServerConfig())}
PROMPT_HELP = (
    "Empty boxes use the model's own prompts. **📋 Load** puts the model's prompt for the chosen *Caption format* "
    f"here to edit. In the prompt, `{tc.TAGS_SLOT}` and `{tc.CHARS_SLOT}` are replaced for each image by its tag "
    "hints and its character names; leave one out and that part isn't sent. "
    "Your prompt replaces the format's instructions, so changing *Caption format* afterwards only changes how names "
    "are handled. ToriiGate's card discourages changing its prompts, and JoyCaption only reliably follows its own "
    "(its prompts have no place for tags); Gemma 4 follows whatever you write. Check an edit with 🔍 Try one image; "
    "*Prompt sent to the model* shows what each image got.")


def load_settings() -> dict:
    s = dict(DEFAULTS)
    try:
        saved = json.loads(SETTINGS.read_text(encoding="utf-8"))
        if "captioner" not in saved:
            # Settings from before there was a choice of model: its ToriiGate defaults were saved as if chosen. Left
            # in place they would follow the user to another model (ToriiGate's files, temperature and token limit).
            old = {"temperature": tc.TEMPERATURE, "max_tokens": tc.MAX_TOKENS, "repo": tc.MODEL_REPO,
                   "model": tc.MODEL_FILE, "mmproj": tc.MMPROJ_FILE}
            saved = {k: v for k, v in saved.items() if old.get(k, object()) != v}
        s.update({k: v for k, v in saved.items() if k in DEFAULTS})
    except (OSError, ValueError, AttributeError):
        pass
    if s["captioner"] not in tc.CAPTIONERS:
        s["captioner"] = tc.DEFAULT_CAPTIONER
    return s


def save_settings(values: dict) -> None:
    tmp = SETTINGS.with_name(SETTINGS.name + ".tmp")
    try:
        tmp.write_text(json.dumps(values, indent=2), encoding="utf-8")
        os.replace(tmp, SETTINGS)
    except OSError:
        pass


BUSY = "⚠️ Still working — wait or press ⏹ Stop."


class Job:
    """One background job at a time; keeps the llama-server session between jobs when asked to."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.lines: list = []
        self.version = 0
        self.thread: threading.Thread | None = None
        self.stop_event = threading.Event()
        self.status = "Idle."
        self.progress = ""
        self.preview: Image.Image | None = None
        self.caption = ""
        self.query = ""
        self.session: tc.Session | None = None
        self.session_cfg: dict | None = None

    # --- console
    def log(self, msg: str) -> None:
        with self.lock:
            self.lines.extend(str(msg).splitlines() or [""])
            del self.lines[:-400]
            self.version += 1

    def emit(self, e: tc.Event) -> None:
        if e.kind == "progress":
            with self.lock:
                self.progress = e.message
                self.version += 1
        elif e.kind == "caption":
            self.log(e.message)
            self.show(Path(e.image), e.caption, e.query)
        else:
            self.log(e.message)

    def show(self, image: Path, caption: str, query: str) -> None:
        try:
            with Image.open(image) as im:
                im.thumbnail((768, 768))
                thumb = im.convert("RGB")
        except OSError:
            thumb = None
        with self.lock:
            self.preview, self.caption, self.query = thumb, caption, query
            self.version += 1

    def busy(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    def get_session(self, cfg: tc.ServerConfig) -> tc.Session:
        wanted = asdict(cfg)
        same = self.session is not None and {k: v for k, v in wanted.items() if k != "keep_running"} == \
            {k: v for k, v in (self.session_cfg or {}).items() if k != "keep_running"}
        if not same:
            if self.session is not None:
                self.session.close(force=True)
            self.session = tc.Session(cfg, self.emit)
            self.session_cfg = wanted
        self.session.cfg.keep_running = cfg.keep_running
        return self.session

    def start(self, label: str, fn) -> str:
        if self.busy():
            return BUSY
        self.stop_event = threading.Event()

        def run():
            with self.lock:
                self.status, self.progress = f"⏳ {label}…", ""
            t0 = time.time()
            try:
                fn()
                status = f"✅ {label} finished ({time.time() - t0:.0f} s)."
                if self.stop_event.is_set():
                    status = f"⏹ {label} stopped."
            except tc.SetupError as e:
                self.log(f"❌ {e}")
                status = f"❌ {label} failed: {str(e).splitlines()[0]}"
            except Exception as e:  # keep the UI alive whatever happens
                self.log(f"❌ {type(e).__name__}: {e}")
                status = f"❌ {label} failed: {e}"
            finally:
                if self.session is not None and not self.session.cfg.keep_running:
                    self.session.close()
            with self.lock:
                self.status = status
                self.progress = self.progress.split(" · ")[0]   # no "about N min left" once it has ended
                self.version += 1
        self.thread = threading.Thread(target=run, daemon=True, name="captioner")
        self.thread.start()
        return ""


job = Job()
atexit.register(lambda: job.session.close(force=True) if job.session else None)


def refuse_if_busy() -> bool:
    """True (and a log line) while a job runs. Ask this before job.get_session(): with changed server settings that
    call closes the current session, which would stop the server the running job is using."""
    if job.busy():
        job.log(BUSY)
        return True
    return False


def number_or_none(value, kind=float):
    """A number box left empty means "the model's own"."""
    try:
        return None if value in (None, "") else kind(value)
    except (TypeError, ValueError):
        return None


def split_values(values) -> tuple:
    v = dict(zip(UI_KEYS, values))
    opts = tc.Options(**{k: v[k] for k in OPTION_KEYS})
    if opts.captioner not in tc.CAPTIONERS:
        opts.captioner = tc.DEFAULT_CAPTIONER
    opts.temperature, opts.max_tokens = number_or_none(opts.temperature), number_or_none(opts.max_tokens, int) or None
    opts.general_threshold, opts.character_threshold = number_or_none(opts.general_threshold), number_or_none(opts.character_threshold)
    opts.seed = int(-1 if opts.seed is None else opts.seed)
    opts.length = str(opts.length or "any")
    cfg = tc.ServerConfig(**{k: v[k] for k in SERVER_KEYS})
    cfg.repo, cfg.model, cfg.mmproj = (str(x or "") for x in (cfg.repo, cfg.model, cfg.mmproj))
    cfg.gpu_layers = str(cfg.gpu_layers or "").strip()
    cfg.ctx = int(cfg.ctx or 8192)
    return v, opts, cfg


def start_captioning(*values):
    v, opts, cfg = split_values(values)
    save_settings(v)
    folder = Path(str(v["folder"]).strip().strip('"'))
    if not folder.is_dir():
        job.log(f"❌ Not a folder: {folder}")
        return
    if refuse_if_busy():
        return
    session = job.get_session(cfg)
    msg = job.start("Captioning", lambda: session.caption_folder(folder, opts, job.stop_event))
    if msg:
        job.log(msg)


def try_one(*values):
    v, opts, cfg = split_values(values)
    save_settings(v)
    folder = Path(str(v["folder"]).strip().strip('"'))
    if not folder.is_dir():
        job.log(f"❌ Not a folder: {folder}")
        return
    images = tc.list_images(folder)
    name = str(v["try_image"] or "").strip()
    if name:
        image = next((im for im in images if im.name.lower() == name.lower()), None)
        if image is None:
            job.log(f"❌ {name} isn't an image in this folder.")
            return
    else:
        image = next((im for im in images if not tc.caption_path(im, opts.captioner).exists()), images[0] if images else None)
    if image is None:
        job.log("❌ No images in this folder.")
        return
    if refuse_if_busy():
        return
    session = job.get_session(cfg)
    if not cfg.keep_running:
        job.log("ℹ️ Tip: tick 'Keep the model loaded' to try several settings without reloading it each time.")

    spec = tc.captioner_of(opts)

    def run():
        if spec.kind == "tagger":
            session.prepare_tagger(spec.key)
            res = session.caption_one(image, opts, write=False)
            job.log(f"🔍 {image.name} ({res['seconds']:.1f} s, {spec.key}, {res['note']}) — not saved")
            job.show(image, res["text"], "")
            return
        for w in tc.prompt_warnings(opts):
            job.log(w)
        session.prepare(job.stop_event, spec.key)
        index = tc.EmbeddedTagIndex(folder) if tc.EmbeddedTagIndex is not None else None
        res = session.caption_one(image, opts, index, write=False)
        hints_used = tc.uses_tag_hints(opts)
        hints = (res["source"] or "none") if hints_used or res["source"].endswith("names given") else "not sent"
        job.log(f"🔍 {image.name} ({res['seconds']:.1f} s, hints: {hints}"
                f"{tc.custom_prompt_label(opts).replace(' (', ', ').rstrip(')')}) — not saved"
                + (f"\n   {res['note']}" if res["note"] else ""))
        if not res["source"] and hints_used:   # say what was looked at, so "none" isn't a dead end
            job.log(f"   no tag hints: {tc.why_no_hints(image, index)}")
        job.show(image, res["text"], res["query"])
    msg = job.start(f"Trying {image.name}", run)
    if msg:
        job.log(msg)


def check_hints(*values):
    """Where each image's hints would come from, and why some have none. Reads the files only; no model needed."""
    v, opts, cfg = split_values(values)
    save_settings(v)
    folder = Path(str(v["folder"]).strip().strip('"'))
    if not folder.is_dir():
        job.log(f"❌ Not a folder: {folder}")
        return
    if refuse_if_busy():
        return
    if tc.captioner_of(opts).kind == "tagger":
        job.log(f"ℹ️ {opts.captioner} is a tagger: it looks at the picture only and uses no hints.")
        return

    def run():
        if not tc.uses_tag_hints(opts):
            job.log(f"ℹ️ {opts.captioner}'s prompt has no place for tags, so they aren't sent to it; this is what the other models would get.")
        for line in tc.hint_report(folder, opts, stop_event=job.stop_event):
            job.log(line)
    msg = job.start("Checking hints", run)
    if msg:
        job.log(msg)


def download_now(*values):
    v, opts, cfg = split_values(values)
    save_settings(v)
    if refuse_if_busy():
        return
    session = job.get_session(cfg)

    spec = tc.captioner_of(opts)

    def run():
        if spec.kind == "tagger":
            if tc.taggers is None:
                raise tc.SetupError("taggers.py (in the TrainFlow folder) or its packages weren't found")
            tagger = tc.taggers.OnnxTagger(spec.key)
            try:
                fetched = tagger.ensure_files(session._progress)
            except tc.taggers.TaggerError as e:
                raise tc.SetupError(str(e)) from e
            session.log(f"📦 {tagger.model_dir}" + ("" if fetched else " (already there)"))
            return
        if cfg.mode == "external":
            session.log("ℹ️ Nothing to download: the model runs in the server at the URL you gave.")
            return
        if cfg.mode == "auto" and tc.find_llama_server() is None:
            session.log(f"⬇ Downloading llama.cpp {tc.LLAMA_CPP_TAG}…")
            tc.ensure_llama_server(session._progress)
        repo, model_name, mmproj_name = tc.server_files(cfg, spec)
        for f in (model_name, mmproj_name):
            session.log(f"📦 {tc.model_file(repo, f, session._progress)}")
    msg = job.start("Download", run)
    if msg:
        job.log(msg)


def stop():
    if job.busy():
        job.stop_event.set()
        job.log("⏹ Stopping after the current image…")


def unload():
    if job.busy():
        job.log("⚠️ Still working — stop first.")
    elif job.session is not None and (job.session.server is not None or job.session.tagger is not None):
        job.session.close(force=True)
    else:
        job.log("No model loaded.")


def load_prompt(fmt, captioner=tc.DEFAULT_CAPTIONER, length="any"):
    spec = tc.CAPTIONERS.get(captioner) or tc.CAPTIONERS[tc.DEFAULT_CAPTIONER]
    if spec.kind != "vlm":
        job.log(f"ℹ️ {spec.key} is a tagger: it has no prompt.")
        return gr.skip(), gr.skip()
    fmt = fmt if fmt in spec.formats else spec.default_format
    try:
        template = tc.default_template(fmt, spec.key, length or "any")
    except tc.CaptionError as e:
        job.log(f"❌ {e}")
        return gr.skip(), gr.skip()
    job.log(f"📋 Loaded {spec.key}'s own prompt for '{fmt}'. " + (
        f"Edit it, keeping {tc.TAGS_SLOT} and {tc.CHARS_SLOT} where each image's tags and names should go."
        if tc.TAGS_SLOT in template else
        f"It has no place for tags; add {tc.TAGS_SLOT} or {tc.CHARS_SLOT} if you want them sent, and try it on a few images."))
    return template, spec.system_prompt


def clear_prompt():
    job.log("↺ Back to the model's own prompts.")
    return "", ""


def list_files(repo, captioner=tc.DEFAULT_CAPTIONER):
    spec = tc.CAPTIONERS.get(captioner) or tc.CAPTIONERS[tc.DEFAULT_CAPTIONER]
    repo = (repo or "").strip() or spec.repo
    if not repo:
        job.log(f"ℹ️ {spec.key} is a tagger: its files are fixed.")
        return gr.update(), gr.update()
    try:
        files = tc.list_repo_files(repo)
    except Exception as e:
        job.log(f"❌ {e}")
        return gr.update(), gr.update()
    models = [(f"{n}  ({sz / 2**30:.2f} GB)", n) for n, sz in files if "mmproj" not in n.lower()]
    mmprojs = [(f"{n}  ({sz / 2**30:.2f} GB)", n) for n, sz in files if "mmproj" in n.lower()]
    job.log(f"📃 {repo}: {len(models)} model file(s), {len(mmprojs)} vision projector(s)")
    return gr.update(choices=models), gr.update(choices=mmprojs)


def shown_if(condition):
    """`visible` for a single control: hidden ones stay in the page instead of being left out, because a control
    Gradio 6.17.3 never put in the page doesn't reliably appear when it's switched on later."""
    return True if condition else "hidden"


def model_note(key: str) -> str:
    spec = tc.CAPTIONERS[key]
    return f"Writes `<name>{spec.suffix}` next to each image. {spec.note}"


def captioner_changed(key):
    """Another model: its formats, its files, its caption file, and the controls that apply to it."""
    spec = tc.CAPTIONERS.get(key) or tc.CAPTIONERS[tc.DEFAULT_CAPTIONER]
    vlm = spec.kind == "vlm"
    gen = tc.taggers.TAGGERS[spec.key].general_threshold if not vlm and tc.taggers is not None else None
    return (model_note(spec.key),
            gr.update(choices=[(f"{k} — {v}", k) for k, v in spec.formats.items()], value=spec.default_format),
            gr.update(visible=spec.key == "joycaption"), gr.update(visible=vlm), gr.update(visible=not vlm),
            gr.update(value=spec.repo), gr.update(value=spec.model, choices=[spec.model] if spec.model else []),
            gr.update(value=spec.mmproj, choices=[spec.mmproj] if spec.mmproj else []),
            gr.update(value=spec.gpu_layers),
            gr.update(label=f"Overwrite existing {spec.suffix}"),
            gr.update(value=None, label=f"General tags threshold (empty = the model's own{f': {gen:g}' if gen is not None else ''})"),
            gr.update(value=None, interactive=spec.key != "kagami"),
            gr.update(value=None, label=f"Temperature (empty = the model's own: {spec.temperature:g})" if vlm else "Temperature"),
            gr.update(value=None, label=f"Max new tokens (empty = the model's own: {spec.max_tokens})" if vlm else "Max new tokens"),
            gr.update(placeholder=spec.system_prompt))


def poll(seen):
    with job.lock:
        if seen == job.version:
            return [gr.skip()] * 5 + [seen]
        text = "\n".join(job.lines)
        status = f"**{job.status}** {job.progress}"
        return [text, status, job.preview, job.caption, job.query, job.version]


CSS = (".tg-status p { margin: 0 } #tg-log textarea { font-family: ui-monospace, monospace; font-size: 12px }"
       " .tg-checks .block { min-width: min(200px, 100%) !important }")   # wrap on narrow screens


def build_ui():
    s = load_settings()
    spec = tc.CAPTIONERS[s["captioner"]]
    vlm = spec.kind == "vlm"
    files = tc.server_files(tc.ServerConfig(repo=s["repo"] or "", model=s["model"] or "", mmproj=s["mmproj"] or ""), spec)
    fmt_value = s["format"] if s["format"] in spec.formats else spec.default_format
    with gr.Blocks(title="TrainFlow Captioner") as ui:
        gr.Markdown("## Captioner\nCaptions for a folder of images, from the model you choose. Each model writes its own "
                    "file next to the image (" + ", ".join(f"`{c.suffix}`" for c in tc.CAPTIONERS.values())
                    + "), so you can keep several. Tag captions (`.txt`) are never changed.")
        with gr.Row():
            with gr.Column(scale=3):
                folder = gr.Textbox(label="Image folder", value=s["folder"], placeholder="C:/Images/MyDataset")
                captioner = gr.Dropdown(label="Model", value=spec.key, choices=[(c.label, c.key) for c in tc.CAPTIONERS.values()])
                note = gr.Markdown(model_note(spec.key))
                # The choices change with the model; a format that isn't the model's falls back to its default
                # (tc.format_of), so any value is let through here instead of being refused against a stale list.
                fmt = gr.Dropdown(label="Caption format", value=fmt_value, allow_custom_value=True,
                                  choices=[(f"{k} — {v}", k) for k, v in spec.formats.items()])
                with gr.Group(visible=spec.key == "joycaption") as joy_box:
                    length = gr.Dropdown(label="Length (JoyCaption): any, one of its lengths, or a number of words",
                                         value=s["length"] or "any", choices=tc.joy.LENGTHS, allow_custom_value=True)
                with gr.Group(visible=not vlm) as tagger_box:
                    with gr.Row():
                        general_threshold = gr.Number(label="General tags threshold (empty = the model's own)",
                                                      value=s["general_threshold"], minimum=0, maximum=1, step=0.01)
                        character_threshold = gr.Number(label="Character tags threshold (WD; empty = 0.85)",
                                                        value=s["character_threshold"], minimum=0, maximum=1, step=0.01,
                                                        interactive=spec.key != "kagami")
                overwrite = gr.Checkbox(label=f"Overwrite existing {spec.suffix}", value=s["overwrite"])
                with gr.Group(visible=vlm) as vlm_box:
                    names = gr.Radio(label="Character names", value=s["names"],
                                     choices=[(v, k) for k, v in tc.NAMES_MODES.items()])
                    characters = gr.Textbox(label="Names to use for every image (optional, comma-separated)", value=s["characters"],
                                            placeholder="e.g. your trigger word, or 'hatsune miku'. Empty: Grabber character tags")
                    with gr.Row(elem_classes="tg-checks"):
                        use_tags = gr.Checkbox(label="Give the image's tags as hints", value=s["use_tags"])
                        include_artists = gr.Checkbox(label="Include artist tags", value=s["include_artists"])
                    tag_style = gr.Radio(label="Tag style in the prompt", value=s["tag_style"],
                                         choices=[("plain: long hair, smile", "plain"), ("booru: long_hair smile", "booru")])
                    with gr.Accordion("Prompt", open=bool(s["prompt"].strip() or s["system_prompt"].strip())):
                        gr.Markdown(PROMPT_HELP)
                        with gr.Row():
                            load_prompt_btn = gr.Button("📋 Load the model's prompt for this format", size="sm")
                            clear_prompt_btn = gr.Button("↺ Use the model's own", size="sm")
                        prompt = gr.Textbox(label="Prompt (empty: the model's own)", value=s["prompt"], lines=8,
                                            max_lines=30, placeholder=f"…your instructions…\n{tc.TAGS_SLOT}{tc.CHARS_SLOT}")
                        system_prompt = gr.Textbox(label="System prompt (empty: the model's own)", value=s["system_prompt"],
                                                   lines=2, max_lines=8, placeholder=spec.system_prompt)
                    with gr.Accordion("Generation", open=False):
                        with gr.Row():
                            temperature = gr.Number(label=f"Temperature (empty = the model's own: {spec.temperature:g})" if vlm else "Temperature",
                                                    value=s["temperature"], minimum=0, maximum=2, step=0.05)
                            max_tokens = gr.Number(label=f"Max new tokens (empty = the model's own: {spec.max_tokens})" if vlm else "Max new tokens",
                                                   value=s["max_tokens"], precision=0, minimum=16)
                            seed = gr.Number(label="Seed (-1 = random)", value=s["seed"], precision=0)
                    with gr.Accordion("Model and server", open=False):
                        mode = gr.Radio(label="Run the model with", value=s["mode"], choices=[
                            ("llama.cpp, downloaded automatically (Windows)", "auto"), ("my llama-server", "local"),
                            ("a server that's already running", "external")])
                        with gr.Row():
                            llama_server = gr.Textbox(label="llama-server path (for 'my llama-server')", value=s["llama_server"])
                            url = gr.Textbox(label="Server URL (for 'already running')", value=s["url"], placeholder="http://127.0.0.1:8080")
                        with gr.Row(equal_height=True):
                            repo = gr.Textbox(label="Hugging Face repo (empty: the model's own)", value=files[0], scale=3)
                            list_btn = gr.Button("🔄 List files", scale=1)
                        with gr.Row():
                            model = gr.Dropdown(label="Model file (or a local .gguf path)", value=files[1], choices=[files[1]] if files[1] else [],
                                                allow_custom_value=True)
                            mmproj = gr.Dropdown(label="Vision projector (mmproj)", value=files[2], choices=[files[2]] if files[2] else [],
                                                 allow_custom_value=True)
                        with gr.Row(equal_height=True):
                            gpu_layers = gr.Textbox(label="GPU layers: all, auto (as many as fit) or a number",
                                                    value=tc.server_gpu_layers(tc.ServerConfig(gpu_layers=s["gpu_layers"] or ""), spec))
                            ctx = gr.Number(label="Context size", value=s["ctx"], precision=0, minimum=2048)
                with gr.Row(equal_height=True):
                    keep_running = gr.Checkbox(label="Keep the model loaded between runs", value=s["keep_running"])
                    download_btn = gr.Button("⬇ Download now")
                try_image = gr.Textbox(label="Image to try (file name; empty = the first without a caption)", value=s["try_image"])
                with gr.Row():
                    start_btn = gr.Button("▶ Caption folder", variant="primary")
                    try_btn = gr.Button("🔍 Try one image")
                    hints_btn = gr.Button("🔎 Check hints")
                    stop_btn = gr.Button("⏹ Stop", variant="stop")
                    unload_btn = gr.Button("⏏ Unload model")
                status = gr.Markdown("**Idle.**", elem_classes="tg-status")
                log = gr.Textbox(label="Log", lines=14, max_lines=14, autoscroll=True, interactive=False, elem_id="tg-log")
            with gr.Column(scale=2):
                preview = gr.Image(label="Last image", type="pil", interactive=False, height=420)
                caption = gr.Textbox(label="Caption", lines=10, interactive=False)
                with gr.Accordion("Prompt sent to the model", open=False):
                    query = gr.Textbox(show_label=False, lines=12, interactive=False)
        comps = dict(folder=folder, try_image=try_image, captioner=captioner, format=fmt, length=length, names=names,
                     characters=characters, use_tags=use_tags, tag_style=tag_style, include_artists=include_artists,
                     overwrite=overwrite, temperature=temperature, max_tokens=max_tokens,
                     general_threshold=general_threshold, character_threshold=character_threshold, seed=seed, prompt=prompt,
                     system_prompt=system_prompt, mode=mode, llama_server=llama_server, url=url, repo=repo,
                     model=model, mmproj=mmproj, gpu_layers=gpu_layers, ctx=ctx, keep_running=keep_running)
        assert set(comps) == set(UI_KEYS), set(comps) ^ set(UI_KEYS)
        inputs = [comps[k] for k in UI_KEYS]
        seen = gr.State(-1)
        start_btn.click(start_captioning, inputs, None, api_name="start")
        try_btn.click(try_one, inputs, None, api_name="try_one")
        hints_btn.click(check_hints, inputs, None, api_name="check_hints")
        download_btn.click(download_now, inputs, None, api_name="download")
        stop_btn.click(stop, None, None, api_name="stop")
        unload_btn.click(unload, None, None, api_name="unload")
        list_btn.click(list_files, [repo, captioner], [model, mmproj], api_name="list_files")
        load_prompt_btn.click(load_prompt, [fmt, captioner, length], [prompt, system_prompt], api_name="load_prompt")
        clear_prompt_btn.click(clear_prompt, None, [prompt, system_prompt], api_name="clear_prompt")
        captioner.input(captioner_changed, [captioner],
                        [note, fmt, joy_box, vlm_box, tagger_box, repo, model, mmproj, gpu_layers, overwrite, general_threshold,
                         character_threshold, temperature, max_tokens, system_prompt],
                        show_progress="hidden", api_name="captioner_changed")
        outputs = [log, status, preview, caption, query, seen]
        gr.Timer(1.0).tick(poll, [seen], outputs, show_progress="hidden", concurrency_limit=None, api_name="poll")
        ui.load(poll, [seen], outputs, show_progress="hidden")
    return ui


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Web UI for the captioner (ToriiGate, JoyCaption, Gemma 4, the WD and Kagami taggers)")
    ap.add_argument("--port", type=int, default=None, help="default: the first free port from 7860")
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to open it to your network (no password!)")
    ap.add_argument("--no-browser", action="store_true", help="don't open a browser tab")
    a = ap.parse_args()
    build_ui().launch(server_name=a.host, server_port=a.port, inbrowser=not a.no_browser, theme=gr.themes.Soft(), css=CSS)
