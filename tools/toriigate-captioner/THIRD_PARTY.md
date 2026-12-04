# Third-party components

## Bundled

### `prompts.py`: ToriiGate 0.5 prompts

| | |
|---|---|
| **From** | [Minthy/ToriiGate-0.5](https://huggingface.co/Minthy/ToriiGate-0.5), file `scripts/prompts.py` |
| **Author** | Minthy |
| **Licence** | MIT, as declared for the model repository |
| **Changes** | None. The file is included byte for byte, and `tests/test_toriigate_captioner.py` checks its checksum. |

MIT licence text:

> Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
> documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
> rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to
> permit persons to whom the Software is furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all copies or substantial portions of
> the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
> WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
> COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
> OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

### `joycaption_prompts.py`: JoyCaption Beta One prompts

| | |
|---|---|
| **From** | The model author's demo, [fancyfeast/joy-caption-beta-one](https://huggingface.co/spaces/fancyfeast/joy-caption-beta-one) (`app.py`: `CAPTION_TYPE_MAP`, `NAME_OPTION`). The same prompts are listed in [fpgaminer/joycaption](https://github.com/fpgaminer/joycaption), "How to Prompt JoyCaption". |
| **Author** | fancyfeast (fpgaminer) |
| **Licence** | Apache-2.0, the licence of the JoyCaption repository |
| **Changes** | Six of the twelve caption types are included, each wording unchanged. The system prompt and the sampling settings are the model card's example. |

## Downloaded on first use (not included in this repository)

| Component | Source | Licence |
|---|---|---|
| llama.cpp `b12211`, Windows CUDA 12.4 build and its CUDA runtime | [ggml-org/llama.cpp releases](https://github.com/ggml-org/llama.cpp/releases/tag/b12211) | llama.cpp: MIT. The CUDA runtime DLLs are NVIDIA's, redistributed in that release. |
| ToriiGate 0.5 GGUF model and vision projector | [SleepVeryHard/ToriiGate-0.5_GGUF](https://huggingface.co/SleepVeryHard/ToriiGate-0.5_GGUF), a conversion of [Minthy/ToriiGate-0.5](https://huggingface.co/Minthy/ToriiGate-0.5) | See the model repositories |
| JoyCaption Beta One GGUF model and vision projector | [concedo/llama-joycaption-beta-one-hf-llava-mmproj-gguf](https://huggingface.co/concedo/llama-joycaption-beta-one-hf-llava-mmproj-gguf), a conversion of [fancyfeast/llama-joycaption-beta-one-hf-llava](https://huggingface.co/fancyfeast/llama-joycaption-beta-one-hf-llava) | The model card names no licence; it says the model is released "free, open weights, no restrictions". Built on Llama 3.1 (Meta's Llama 3.1 Community License) and SigLIP2. |
| Gemma 4 E4B GGUF model and vision projector | [ggml-org/gemma-4-E4B-it-GGUF](https://huggingface.co/ggml-org/gemma-4-E4B-it-GGUF), a conversion of [google/gemma-4-E4B-it](https://huggingface.co/google/gemma-4-E4B-it) | Apache-2.0, as declared for both repositories |
| Gemma 4 31B Claude Opus distill, GGUF model (`Q4_K_M`) and vision projector | [TeichAI/gemma-4-31B-it-Claude-Opus-Distill-GGUF](https://huggingface.co/TeichAI/gemma-4-31B-it-Claude-Opus-Distill-GGUF), a fine-tune of [unsloth/gemma-4-31B-it](https://huggingface.co/unsloth/gemma-4-31B-it) | Apache-2.0, as declared for the repository and in both files |
| WD EVA02-Large tagger v3 (ONNX) | [SmilingWolf/wd-eva02-large-tagger-v3](https://huggingface.co/SmilingWolf/wd-eva02-large-tagger-v3) | Apache-2.0 |
| Kagami-24k tagger (ONNX) | [Redstonexs/kagami-24k](https://huggingface.co/Redstonexs/kagami-24k), derived from the WD tagger above | Apache-2.0 |
