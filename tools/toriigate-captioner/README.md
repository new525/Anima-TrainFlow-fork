# Captioner

Writes a caption for every image in a folder, with the model you choose. Each model writes to its own file next to the image, so you can keep several side by side and pick which ones to train on.

| Model | Writes | What it is | Download |
|---|---|---|---|
| **ToriiGate 0.5** (default) | `<name>.toriigate.txt` | A 4B vision model for anime art ([Minthy/ToriiGate-0.5](https://huggingface.co/Minthy/ToriiGate-0.5)). Uses your tags and character names as hints. | 5.2 GB + 0.7 GB |
| **JoyCaption Beta One** | `<name>.joycaption.txt` | An 8B captioner for photos and art alike ([fancyfeast](https://huggingface.co/fancyfeast/llama-joycaption-beta-one-hf-llava)). Only follows its own fixed prompts; tags aren't sent to it. | 4.9 GB + 0.9 GB |
| **Gemma 4 E4B** | `<name>.gemma4.txt` | Google's general vision model. It has no captioning prompt of its own: the prompts are TrainFlow's, and it follows whatever you write. | 4.6 GB + 1.0 GB |
| **WD EVA02-Large tagger v3** | `<name>.wd.txt` | Danbooru tags, general and character. The trainer's tagger. | 1.26 GB |
| **Kagami-24k tagger** | `<name>.kagami.txt` | Danbooru tags from a 24,000-tag vocabulary, general tags only: no character names. | 0.66 GB |

- Your tag captions (`<name>.txt`) are never touched, by any model.
- The first three run in [llama.cpp](https://github.com/ggml-org/llama.cpp); the two taggers run in onnxruntime, from the same files the trainer's Auto-Caption uses (`models\` in the TrainFlow folder).
- The tool runs on its own; TrainFlow doesn't need to be open.

It comes with a web UI and a command line. Both use the same code.

> **MOSS-Image runs can train on any of these files; Anima runs read only `<name>.txt`.** In TrainFlow, choose **MOSS-Image** and tick the files to train on under **Caption Source**. With several ticked, one is picked at random at each step. TrainFlow's dataset tools treat every one of these files as part of the image:
> - 🔢 Rename to Numbers renames them with their image.
> - The duplicate check sets them aside with their image, and copies each to the copy that's kept.
> - 🔎 Inspect Dataset counts them per model and leaves them out of the tag checks.

**Which one?** There is no independent comparison of these models on anime art. ToriiGate is built for it and is the only one that takes your tags and character names the way it was trained to. JoyCaption is the one to try for photos and mixed styles. Gemma 4 is for when you want to write the instructions yourself. Try two on a few images with 🔍 Try one image before a whole folder.

## Start

**Web UI:** double-click `start_captioner.bat` in the TrainFlow folder. The page opens in your browser.

- Captioning runs in the background. Reloading or closing the page doesn't stop it, and the page shows the progress again when reopened.
- To stop it, press ⏹ Stop or close the console window.

**Command line** (from this folder):

```
toriigate_cli.bat "C:\Images\MyDataset"
toriigate_cli.bat "C:\Images\MyDataset" --format long --characters "my_trigger"
toriigate_cli.bat "C:\Images\MyDataset" --captioner joycaption                      (writes <name>.joycaption.txt)
toriigate_cli.bat "C:\Images\MyDataset" --captioner joycaption --format descriptive --length short
toriigate_cli.bat "C:\Images\MyDataset" --captioner gemma4 --format long
toriigate_cli.bat "C:\Images\MyDataset" --captioner kagami --general-threshold 0.54   (writes <name>.kagami.txt)
toriigate_cli.bat "C:\Images\MyDataset" --dry-run --limit 3      (prints the prompts, loads nothing)
toriigate_cli.bat --show-prompt --format short > my_prompt.txt   (the model's prompt, to edit; see "Your own prompt")
toriigate_cli.bat "C:\Images\MyDataset" --prompt-file my_prompt.txt
toriigate_cli.bat --help
```

### What the first run downloads

- **`runtime\llama.cpp\`** (in this folder), for ToriiGate, JoyCaption and Gemma 4: llama.cpp release `b12211`, the Windows CUDA 12.4 build, together with its CUDA runtime. That build runs on RTX 20-series cards and newer.
- **The model you chose**, when it is first used. The others aren't downloaded until you choose them.

| Model | Files | From | Stored in |
|---|---|---|---|
| ToriiGate 0.5 | `ToriiGate-0.5_Q8_0.gguf` (5.16 GB), `mmproj_BF16.gguf` | [SleepVeryHard/ToriiGate-0.5_GGUF](https://huggingface.co/SleepVeryHard/ToriiGate-0.5_GGUF) | `models\` in this folder |
| JoyCaption Beta One | `Llama-Joycaption-Beta-One-Hf-Llava-Q4_K.gguf` (4.92 GB), `llama-joycaption-beta-one-llava-mmproj-model-f16.gguf` (0.88 GB) | [concedo/llama-joycaption-beta-one-hf-llava-mmproj-gguf](https://huggingface.co/concedo/llama-joycaption-beta-one-hf-llava-mmproj-gguf) | `models\` in this folder |
| Gemma 4 E4B | `gemma-4-E4B-it-Q4_0.gguf` (4.59 GB), `mmproj-gemma-4-E4B-it-BF16.gguf` (0.99 GB) | [ggml-org/gemma-4-E4B-it-GGUF](https://huggingface.co/ggml-org/gemma-4-E4B-it-GGUF) | `models\` in this folder |
| WD tagger | `model.onnx` (1.26 GB), `selected_tags.csv` | [SmilingWolf/wd-eva02-large-tagger-v3](https://huggingface.co/SmilingWolf/wd-eva02-large-tagger-v3) | `models\wd-eva02-large-tagger-v3\` in the TrainFlow folder, shared with the trainer |
| Kagami tagger | `model_prob.onnx` (0.66 GB), `selected_tags.csv` | [Redstonexs/kagami-24k](https://huggingface.co/Redstonexs/kagami-24k) | `models\kagami-24k\` in the TrainFlow folder, shared with the trainer |

Downloads resume if they're interrupted. ⬇ Download now fetches what the chosen model needs up front. If a Hugging Face download is refused, set `HF_TOKEN` to your token; it's sent when one is set.

**Bigger files for bigger cards:** JoyCaption's and Gemma 4's repos also hold a `Q8_0` file (8.5 GB and 8.0 GB). Under *Model and server*, 🔄 List files shows them.

## Settings

### Model

The **Model** box chooses which of the five captions to write. Changing it changes the caption formats on offer, the files that get loaded, and the file that is written. Only one model is loaded at a time: starting another unloads the one before.

A caption format, a temperature or a model file belongs to the model it was chosen for. Switching models puts each of those back to the new model's own.

### Caption format: ToriiGate

These are the model's own formats. Their instructions come from its `prompts.py`, which is bundled unmodified.

| Format | What you get |
|---|---|
| `short` | A few sentences covering the main things. The best fit for training captions. |
| `long` | 2 to 5 vivid paragraphs |
| `chroma-style` | Summary, numbered parts, a Midjourney-style summary, a commission request |
| `json` | JSON: each character, background, effects, texts, atmosphere |
| `min_structured_json` | Short JSON with tag-like phrases |
| `min_structured_md` | Markdown: thoughts about characters, key details, structured description (needs names) |
| `long_thoughts` | Markdown in 6 parts, starting with reasoning about who is who (needs names) |
| `long_thoughts_v2` | Reasoning, key details, a long description, then each character (needs names) |
| `json_comic` | JSON for comics, frame by frame |
| `md_comic` | Markdown for comics, frame by frame (needs names) |

**Length matters for training:** Anima's text encoder reads at most 512 tokens of a caption. That's sd-scripts' `qwen3_max_token_length`, and TrainFlow doesn't change it. A `long` caption can go past that.

### Caption format: JoyCaption

These are prompts the model's author lists, copied unchanged into `joycaption_prompts.py`. The author calls *Descriptive* and *Straightforward* the most useful and the others "a little less stable".

| Format | What you get |
|---|---|
| `straightforward` (default) | Concise and objective: subject and medium first, concrete details, no mood. The best fit for training captions. |
| `descriptive` | A detailed description in a formal tone |
| `descriptive-casual` | A description in a casual tone |
| `sd-prompt` | Written like a Stable Diffusion prompt: natural language mixed with booru-like tags |
| `danbooru-tags` | Comma-separated Danbooru tags, artist/copyright/character first |
| `booru-like-tags` | A list of booru-like tags, not limited to real booru tags |

**Length** picks the wording: `any` (no length asked for), `very short`, `short`, `medium-length`, `long`, `very long`, or a number of words.

**What JoyCaption is given:**
- **No tags.** Its card says it "is not a general instruction follower", and its prompts have no place for tags.
- **One name.** When exactly one character name is known (from Grabber tags, or typed in), it is passed through the author's own instruction, "If there is a person/character in the image you must refer to them as …". With two or more names known, none is passed, and the log says so.
- Its card's system prompt, temperature 0.6, top-p 0.9 and up to 512 new tokens.

### Caption format: Gemma 4

Gemma 4 is a general model with no captioning prompt of its own. The two prompts here are **TrainFlow's**, written for training captions, not Google's:

| Format | What you get |
|---|---|
| `short` (default) | 2 to 4 sentences |
| `long` | One or two detailed paragraphs |

- The image's tags are passed as hints, with a sentence saying they can be wrong and are to be used only where they match the picture.
- Known character names are passed as names to use. With none known it is told not to name anyone, or with **recognize**, to name only characters it is certain of.
- It runs with Google's recommended sampling: temperature 1.0, top-p 0.95, top-k 64, and up to 512 new tokens.
- It follows instructions, so *Your own prompt* is where this model earns its place. It was not trained on anime art in particular, and it may soften or refuse explicit images.

### WD and Kagami taggers

These write comma-separated tags in the trainer's caption format (spaces instead of underscores, the most confident tag first).

| | WD EVA02-Large v3 | Kagami-24k |
|---|---|---|
| Tags | 8,106 general and 2,751 character | 24,000 general; no character or copyright tags |
| Threshold used when the box is empty | 0.35, and 0.85 for character tags | 0.37 |

- Kagami's card suggests 0.37, or 0.54 for fewer, surer tags. It also says most of its rarer tags are untested: 61% of the vocabulary has fewer than 1,000 training examples.
- A picture with no tag above the threshold gets no file, and the log says so.
- In the **trainer**, the same two taggers are offered under *Auto-Caption Dataset*. There they write `<name>.txt`, the tag caption Anima trains on, whichever you choose. Here they write their own files and leave `<name>.txt` alone.

### Hints: tags and names

This section applies to ToriiGate and Gemma 4, and to the one name JoyCaption can take. The taggers use no hints.

ToriiGate's model card says captions get names right when the model is given the image's tags and characters. For each image the tool looks, in this order, at:

1. **Tags embedded by Grabber** (XMP, IPTC, Windows keywords, `.xmp` sidecars). These are read the same way as TrainFlow's 📥 Extract Embedded Tags.
   - With namespaces (`character:`, `artist:`, `copyright:`…), the tool can tell characters from other tags.
   - Without them, every tag is passed as a plain tag.
2. **The image's tag caption** (`<name>.txt`), first line only. TrainFlow's `@artist` tags are left out.
3. **Names you type** under *Names to use for every image*. These replace any found in the tags; for example, your trigger word.

Some tags are never passed:
- Artist tags, unless you tick *Include artist tags*.
- `score_*` tags.

**When the log says `hints: none`.** No tags were found for that image, and the caption is written from the picture alone. The tool says what it looked at:
- **🔎 Check hints** (command line: `--check-hints`) reads the whole folder without loading the model. It counts the images by where their hints come from, and for those with none it lists what their files do carry.
- 🔍 Try one image and `--dry-run` add a line naming the files that were looked at for that image.
- ▶ Caption folder warns before the model loads when none of the first 20 images has hints, and its last line counts the hints by source.

What the report means:

| It says | What that means |
|---|---|
| `no metadata` for the image and for its original | Nothing was ever written into the file, or it was re-saved by something that drops metadata. With Grabber, check that exiftool is installed where Grabber finds it, and that the file's extension is in Grabber's Exiftool extension list. That list is `jpg jpeg png gif mp4` by default, so `.webp` files get no tags unless you add it. |
| `no other file of that name here or in original_images/` | The image was re-encoded (bucketing does that) and its original isn't in `original_images/` next to it. Tags live in the original. |
| `XMP: dc:description`, `PNG text: parameters`, `EXIF: ImageDescription`… | The file has metadata, but in a field that isn't a tag list. Tags are read from XMP Subject/Keywords, IPTC Keywords and Windows keywords only. In Grabber, set the Exiftool key to `Subject`. |
| `embedded_tags.py isn't next to the captioner` | The captioner was copied out of the TrainFlow folder, so only `.txt` captions can be read. |

**Character names:**
- **known** (default): the model uses names that were given or found, and is told not to guess when there are none.
- **recognize:** with no names known, the model is asked to recognise the characters.
- **none:** the model is told not to name anyone.

The formats marked *needs names* only work with names, so with **none**, or with no names found, those formats ask the model to recognise characters. The log says when that happens.

**Tag style:**
- **plain** (default): underscores become spaces and tags are comma-separated, e.g. `long hair, smile`.
- **booru:** `long_hair smile`.

Both styles are ones ToriiGate's prompt code produces itself. For JoyCaption and Gemma 4, **plain** also writes names with spaces (`hatsune miku`).

### Your own prompt

Under **Prompt** you can edit the prompt sent to ToriiGate, JoyCaption or Gemma 4, and its system prompt. Empty boxes use the model's own.

1. Pick the *Caption format* to start from and press **📋 Load the model's prompt for this format**. Both boxes fill in.
2. Edit the text. For example, add a sentence to the format's instructions, or replace them altogether.
3. Press 🔍 **Try one image**. *Prompt sent to the model* shows exactly what that image got.

In the prompt, two placeholders stand for the parts that differ per image:

| Placeholder | Filled in with, for each image |
|---|---|
| `{tags}` | Its tag hints. For ToriiGate, as the `# Booru tags for the image` section; for the other two, as a sentence listing them as hints. It's empty when the image has none, or with tag hints turned off. |
| `{characters}` | For ToriiGate, the `# Characters on picture:` section; for the other two, a sentence. Either way: the names to use, or the instruction to recognise characters or not to name them, depending on *Character names*. |

- **Moving or removing placeholders:** they can go anywhere. Leave one out and that part isn't sent; the log says so before a run.
- **Unchanged:** a loaded ToriiGate prompt with no edits fills in to exactly what the model's `prompts.py` makes. A test checks this for every format and setting.
- **JoyCaption:** its loaded prompts have no placeholders. You can add `{tags}` or `{characters}`, but this model only reliably follows its own wordings, so try it on a few images.
- **Caption format:** your prompt replaces the format's instructions. After that, changing the *Caption format* only changes how names are handled: the formats marked *needs names* still ask the model to recognise characters when none are known.
- **The log:** each image's line in `toriigate_captions.log` notes `(custom prompt)` and/or `(custom system prompt)`.

**On the command line:**
- `--show-prompt --format <format>` prints the model's prompt as a template, plus its system prompt.
- `--prompt-file` and `--system-prompt-file` use your edited copies.

**A caution for ToriiGate:** the model card says the prompts in `prompts.py` are what the model is built for, that "deviating from them is highly discouraged", and that abilities other than captioning were trained away. Small additions to the instructions are the likeliest to be followed. Check any edit on a few images before a whole folder.

### Generation

Empty boxes use what each model's makers use:

| | Temperature | New tokens, at most | Also sent |
|---|---|---|---|
| ToriiGate | 0.5 | 2048 | |
| JoyCaption | 0.6 | 512 | top-p 0.9 |
| Gemma 4 | 1.0 | 512 | top-p 0.95, top-k 64 |

Each image is scaled to at most 1 megapixel and sent as a JPEG at quality 95, as ToriiGate's reference script does; the same is done for the other two.

Seed `-1` picks a random one each time.

### Model and server

- **llama.cpp, downloaded automatically (Windows):** the default.
- **my llama-server:** the path to a `llama-server` you installed, e.g. on Linux.
- **a server that's already running:** a URL. The tool talks to `/v1/chat/completions` and `/health` the way llama-server provides them.

**Picking another model file:** 🔄 List files shows every `.gguf` in the chosen model's repo with its size. Pick a smaller quant if the model doesn't fit next to other things on the GPU, or a bigger one if you have the room. A local `.gguf` path also works. Empty boxes mean the model's own files.

**GPU layers:**
- **all** (default): the whole model runs on the GPU.
- A number puts only that many layers there.
- **0** runs on the CPU, which is much slower.

**Keep the model loaded** keeps llama-server (or a tagger) loaded between runs and 🔍 Try one image, so trying several settings doesn't reload it each time. ⏏ Unload model frees the VRAM. Choosing another model unloads the one that was loaded.

🔍 **Try one image** captions a single image without saving it, and shows the caption next to the prompt that was sent.
- It uses the file name you enter, or the first image without a caption.
- Use it to check a format or names before a whole run.

## Files it writes

| Where | What |
|---|---|
| next to each image | the caption, in the chosen model's file: `<name>.toriigate.txt`, `<name>.joycaption.txt`, `<name>.gemma4.txt`, `<name>.wd.txt` or `<name>.kagami.txt` |
| the image folder | `toriigate_captions.log`: one line per image with the model (for all but ToriiGate), the format, time, tokens and where the hints came from. Failures are logged too. |
| this folder | `settings.json` (UI settings), `runtime\` (llama.cpp and its log), `models\` (the three llama.cpp models) |
| the TrainFlow folder | `models\wd-eva02-large-tagger-v3\`, `models\kagami-24k\` (the taggers, shared with the trainer) |

Images that already have the chosen model's file are skipped unless *Overwrite* is on, so an interrupted run picks up where it stopped. Another model's file is no reason to skip.

## What has been checked, and what hasn't

**Checked, ToriiGate:**
- The prompts are the model's own `prompts.py` (checksum test).
- A loaded, unedited prompt template fills in to the same prompt, byte for byte, in 3,360 cases. Those cover every format, names mode and tag style, with and without tags and typed names, across every fixture image.
- Requests have the shape of the model's reference script.
- Against a real llama.cpp `b12211` llama-server, using a tiny model with ToriiGate's architecture (Qwen3.5 vision-language) on the CPU:
  - the server starts with the flags this tool passes
  - the image reaches the model, about one token per 32×32 pixels
  - answers come back without a thinking block, and captions are written
- The UI, downloads, stop/resume, and TrainFlow's handling of the files are covered by tests: `tests/test_toriigate_captioner.py` and `tests/e2e/test_captioner_ui.py`.

**Checked, the taggers:**
- **Both real models were run**, on the CPU, through this tool and through the trainer's code (`tests/test_taggers.py`, `tests/test_captioner_models.py` with `TF_TAGGER_MODELS` set).
- WD is given exactly the input the trainer has always given it, and writes the same captions as before, on every test picture.
- Kagami is given exactly the input its own `predict.py` makes. That matters: the two models want different layouts, and a wrong one doesn't fail, it just tags worse.

**Checked, JoyCaption and Gemma 4:**
- JoyCaption's prompts are its author's, copied by a script from the author's demo; the test compares wordings with the published list.
- The files this tool downloads exist under those names and sizes, and each model file carries its own chat template, which llama-server uses.
- Gemma 4 is in the supported-model list of llama.cpp `b12211`, the release this tool downloads.
- What is sent for each model (system prompt, prompt, sampling settings) and which file is written, against the stand-in server: `tests/test_captioner_models.py`.

**Not checked yet:**
- **JoyCaption and Gemma 4 have not been run at all**, on a GPU or otherwise. Everything up to the request is tested; that llama.cpp `b12211` loads these two files and what the captions look like is not. Use 🔍 Try one image first.
- **Gemma 4's prompts** are TrainFlow's own and untried on the real model.
- **Caption quality:** the real model hasn't been run on a GPU.
- **VRAM use** on an 11 GB card.
- **Whether the BF16 vision projector runs at full speed on RTX 20-series cards.** They have no native BF16.

To run the real-model test yourself:

```
set TG_LLAMA_SERVER=...\runtime\llama.cpp\llama-server.exe
set TG_MODEL=...\models\SleepVeryHard__ToriiGate-0.5_GGUF\ToriiGate-0.5_Q8_0.gguf
set TG_MMPROJ=...\models\SleepVeryHard__ToriiGate-0.5_GGUF\mmproj_BF16.gguf
set TG_REAL_MODEL=1
python_embeded\python.exe tests\test_toriigate_real_llama.py
```

Third-party parts and their licences are listed in [THIRD_PARTY.md](THIRD_PARTY.md).
