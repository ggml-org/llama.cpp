## MiniCPM-o 5.5

Only the text and vision parts of MiniCPM-o 5.5 are supported for now; the audio and TTS parts of the model are not converted by llama.cpp yet.

### Prepare models and code

Download [MiniCPM-o-5.5](https://huggingface.co/openbmb/MiniCPM-o-5.5) PyTorch model from huggingface to "MiniCPM-o-5.5" folder.

The language model is a Qwen3.5 MoE tower stored under `llm.*`; the vision tower is the same stack as MiniCPM-V 4.6/4.7: a SigLIP encoder, a window-attention `vit_merger` inserted at layer 6 and a final `DownsampleMLP` merger. In the checkpoint `config.json` the architecture is `MiniCPMO5_5ForConditionalGeneration`, with `vision_config` describing the SigLIP tower and `preprocessor_config.json` carrying `scale_resolution` and `max_slice_nums`.

### Build llama.cpp

If there are differences in usage, please refer to the official build [documentation](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md)

Clone llama.cpp:
```bash
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
```

Build llama.cpp using `CMake`:
```bash
cmake -B build
cmake --build build --config Release
```


### Usage of MiniCPM-o 5.5

MiniCPM-o 5.5 is converted directly through `convert_hf_to_gguf.py`. The same script is invoked twice on the original Hugging Face directory: once to produce the language-model GGUF and once with `--mmproj` to produce the multimodal projector GGUF.

```bash
# language model
python ./convert_hf_to_gguf.py ../MiniCPM-o-5.5 --outfile ../MiniCPM-o-5.5/ggml-model-f16.gguf

# multimodal projector (vision tower + window-attention vit_merger + DownsampleMLP merger)
python ./convert_hf_to_gguf.py ../MiniCPM-o-5.5 --mmproj --outfile ../MiniCPM-o-5.5/mmproj-model-f16.gguf

# optional: quantize to Q4_K_M
./build/bin/llama-quantize ../MiniCPM-o-5.5/ggml-model-f16.gguf ../MiniCPM-o-5.5/ggml-model-Q4_K_M.gguf Q4_K_M
```

The default projector merges 16x (4x4 patches into one token). To keep 4x more visual tokens, copy the model dir and set `"downsample_mode": "4x"` in the copy's `preprocessor_config.json` before running the `--mmproj` conversion; the loader reads `clip.vision.projector.scale_factor` to pick the graph.

The converted projector uses the `minicpmo5_5` projector type and the same image preprocessing, canvas M-RoPE layout and prompt markers (`<image_id>`, `<image>`, `</image>`, `<slice>`, `</slice>`) as MiniCPM-V 4.7.

The canvas layout keeps the KV cache position in slot t and puts the image time coordinate in slot z, so the text model GGUF must set `rope.section_order = zyxt` (for example `qwen35moe.rope.section_order = zyxt`). The text conversion writes it automatically.

Inference on Linux or Mac
```bash
# run in single-turn mode
./build/bin/llama-mtmd-cli -m ../MiniCPM-o-5.5/ggml-model-f16.gguf --mmproj ../MiniCPM-o-5.5/mmproj-model-f16.gguf -c 4096 --jinja --image xx.jpg -p "What is in the image?"

# run in conversation mode
./build/bin/llama-mtmd-cli -m ../MiniCPM-o-5.5/ggml-model-Q4_K_M.gguf --mmproj ../MiniCPM-o-5.5/mmproj-model-f16.gguf --jinja
```

The chat template disables thinking by default. Pass `--chat-template-kwargs '{"enable_thinking": true}'` to turn it on.
