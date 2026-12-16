# Tests

These tests run the real `app.py` without a GPU and without the models. torch is replaced by a stub that reports a GPU, U2Net by a plain resize, and the WD tagger by a fixed caption where needed. The end-to-end test replaces sd-scripts with `e2e/fake_trainer.py`, which writes the same files and prints the same progress lines. Two scripts instead run sd-scripts' real dataset and caching code with stand-in encoders; they need the trainer's packages (`training/sd-scripts/requirements.txt`, CPU PyTorch is enough) and skip without them.

## Running

Use a separate Python 3.10+ environment. The app's `python_embeded` works too, but this keeps the test packages out of it.

```
python -m venv .venv
.venv\Scripts\pip install -r tests\requirements.txt        (Linux/macOS: .venv/bin/pip)
.venv\Scripts\python tests\run_all.py
```

`run_all.py` runs every script in its own process and prints one line per script. It exits with code 1 if anything failed. To run only some scripts, pass part of their name, e.g. `run_all.py rename e2e`. Any single script also runs on its own, e.g. `python tests\test_rename.py`. It prints a `PASS`/`FAIL` line for each check.

| Script | Covers |
|---|---|
| `test_bucketing.py` | Originals preserved on re-runs, phone-photo rotation, name clashes (including names that differ only in letter case), edited outputs kept, Min/Max Side validation |
| `test_duplicates.py` | Duplicate detection (true copies found, look-alikes kept), caption carried over to the kept copy, read-only inspector |
| `test_duplicates_log.py` | `duplicates.log` in report-only and set-aside mode |
| `test_embedded_tags.py` | Grabber/exiftool tags → captions; WD tagger only for untagged images; renaming keeps everything linked |
| `test_tag_additions.py` | Auto-Caption's "add the tagger's tags to captions with fewer than N tags": which captions count as short (existing `.txt`, captions from embedded tags), what is appended and what is kept, no tag twice, the record of the captions as they were, failures, and nothing different with the number at 0 |
| `test_heic.py`, `test_media_*.py`, `test_other_formats.py` | Video/GIF/AVIF/JXL/HEIC/PSD/TIFF… conversion, frame extraction, messages |
| `test_rename.py` | Rename to Numbers: undo when a file is locked part-way, letter-case pairing, training interlock |
| `test_moss.py` | MOSS-Image in the app: caption sources and the trigger word, the files a run writes, model-file checks, memory options, per-model preview settings, Resume Run and Train More choosing the trainer, older `settings.json`, the controls shown for each model |
| `test_preview_grid.py` | 🎨 Generate new grid, with `e2e/fake_infer.py` standing in for sd-scripts' generation scripts: which LoRAs a run has and in which order, the command per model, the prompt file, refusals (training running, no LoRA, models moved), the grid growing row by row, failures of the first or a later LoRA, Stop, the 40-LoRA limit, and the page picking the grid up |
| `test_trainer_preview.py` | The preview grid against sd-scripts' real generation scripts: the app's command lines and prompt files are read by their own parsers and size checks, their own code names the images (the order the grid relies on), and the LoRA key prefix matches. Needs the trainer's packages |
| `test_caption_files.py` | The caption files per model (`caption_files.py`): which file belongs to which image and model; Rename to Numbers, the duplicate check and the inspector carrying all six of the captioner's files; Auto-Caption with either tagger (WD, Kagami) through a stand-in model, including the download on first use and the tagger choice as a setting |
| `test_taggers.py` | `taggers.py`, the two ONNX taggers the trainer and the captioner share: each model is given exactly the input its reference code makes (WD: the app's own code up to 1.18; Kagami: its `predict.py`), the tag list, caption format, download and resume. **With the real models** (`TF_TAGGER_MODELS=<folder with wd-eva02-large-tagger-v3/ and kagami-24k/>`, or the models in `models/`) both are run on the CPU |
| `test_captioner_models.py` | The captioner's six models: each one's file, formats, prompts and request settings (JoyCaption's and Gemma 4's against what their makers publish), the 31B model's GPU layers, time limit and thinking switch, a thinking-only answer refused, what reaches llama-server, one model loaded at a time, the taggers through a stand-in, the command line and the UI's switching. With `TF_TAGGER_MODELS` set, the real taggers run through the captioner. JoyCaption and Gemma 4 themselves are not run |
| `test_install_triton.py` | `tools/install_triton.py`: the Triton version it reads from PyTorch's package record, what it says when PyTorch is missing, incomplete or won't load, the bundled Python's headers, and that nothing is installed for a GPU older than the RTX 30 series |
| `test_trainer_patch.py` | The sd-scripts patch: resume/Train More with gradient accumulation, halt-state cleanup (runs the real trainer code, extracted). Both trainers share this code |
| `test_trainer_moss.py` | sd-scripts' real code for MOSS-Image, with stand-in encoders: the app's configs for both models contain only options the real trainers have, the MOSS-Image trainer's start-up checks pass, both captions of an image are cached and served, edited captions and images are encoded again, Anima and MOSS-Image caches coexist. Needs the trainer's packages, like `test_trainer_cache.py` |
| `test_trainer_cache.py` | sd-scripts' real dataset and caching code: the trigger word reaches the cached captions; edited captions, edited images and renamed datasets are encoded again. Needs the trainer's packages: on Windows it runs itself with `python_embeded\python.exe`, elsewhere it reports SKIP |
| `test_training_flow.py` | Input validation, training ⇄ tool interlock, Train More rollback, which run Resume Run picks, settings.json safety, preview prompts, WD caption format, inspector checks |
| `test_toriigate_captioner.py` | The ToriiGate captioner (`tools/toriigate-captioner`), against `e2e/fake_llama_server.py`, which stands in for llama-server. Covers:<br>• the bundled `prompts.py` is the official file<br>• hints from Grabber tags and `.txt` captions, and name modes<br>• what is said when an image has no hints, and the hint report<br>• your own prompt: the loaded template fills in to exactly the official prompt (3,360 cases), edits, placeholders, the system prompt<br>• image preparation<br>• the llama-server lifecycle<br>• captioning, skip, overwrite, stop<br>• error handling<br>• resumable downloads and the llama.cpp zip<br>• the web UI's buttons during a run<br>• the CLI<br>• TrainFlow's handling of `.toriigate.txt` |
| `test_toriigate_real_llama.py` | Optional: the captioner against a real llama-server and model. Skipped unless `TG_LLAMA_SERVER`, `TG_MODEL` and `TG_MMPROJ` are set; `TG_REAL_MODEL=1` adds caption-content checks for the real ToriiGate model |
| `e2e/test_e2e.py` | The app served by Gradio and driven through its API: the trainer outliving the app, reattach, pause/halt/resume, grid, loss, Train More, a new preview grid from the saved LoRAs (growing in the page, Stop), a MOSS-Image run (start, halt, resume), background tools |
| `e2e/test_captioner_ui.py` | The captioner's web UI served by Gradio and driven through its API. Covers:<br>• caption folder, try one image<br>• a page reload during a run, and stop<br>• keeping the model loaded, and unload<br>• settings surviving a restart |
| `e2e/test_browser.py` | Optional: the UI in a headless browser (tab switching mid-run, loss chart, settings restored after reload, switching between Anima and MOSS-Image) |

## Browser test (optional)

`e2e/test_browser.py` is skipped unless Node.js is installed and `npm install` has been run in `tests/browser`. On Windows or macOS, set `CHROME_PATH` to an installed Chrome or Edge. For example:

```
set CHROME_PATH=C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe
```

On Linux it uses `@sparticuz/chromium` instead.

## Fixtures

`data/grabber/` holds images tagged the way Grabber writes them. `data/make_grabber_fixtures.sh` rebuilds them and needs exiftool. Videos and the other formats are generated on each run by `make_media.py` and `make_other_formats.py`. The real photos used by the duplicate tests come from scikit-image's bundled sample data.
