# Python

## Prerequisites

- Desktop NVIDIA GPU with a CUDA driver.
- Hub upload needs `uv run hf auth login`.

## Models

| Id             | Hub repo                          |
| :------------- | :-------------------------------- |
| `smollm2-360m` | `sc420/SmolLM2-360M-smasher-onnx` |
| `llama-1b`     | `sc420/Llama-3.2-1B-smasher-onnx` |
| `qwen2.5-1.5b` | `sc420/Qwen2.5-1.5B-smasher-onnx` |
| `qwen2.5-3b`   | `sc420/Qwen2.5-3B-smasher-onnx`   |

## Run

| Command                                   | Does                                                      | Writes                                     |
| :---------------------------------------- | :-------------------------------------------------------- | :----------------------------------------- |
| `uv run export-onnx`                      | Build 4-bit WebGPU ONNX and add packed smash feeds        | `models/patched/` and `web/public/models/` |
| `uv run export-onnx llama-1b`             | Export one model. Ids are in Models                       | that model folder                          |
| `uv run smash`                            | Print healthy ONNX answers, then mute layer 0 and reprint | reads `models/patched/`                    |
| `uv run upload-to-hf llama-1b owner/repo` | Upload one patched model to a Hub repo                    | that Hugging Face model repo               |

## Hub upload

Export first, then upload.

```text
uv run hf auth login
uv run upload-to-hf smollm2-360m sc420/SmolLM2-360M-smasher-onnx
uv run upload-to-hf llama-1b sc420/Llama-3.2-1B-smasher-onnx
uv run upload-to-hf qwen2.5-1.5b sc420/Qwen2.5-1.5B-smasher-onnx
uv run upload-to-hf qwen2.5-3b sc420/Qwen2.5-3B-smasher-onnx
```

Upload creates the Hub repo if it is missing.
