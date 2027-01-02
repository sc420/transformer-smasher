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

| Step | Command                                   | Does                                                             | Reads / writes                                               |
| :--- | :---------------------------------------- | :--------------------------------------------------------------- | :----------------------------------------------------------- |
| 1    | `uv run patch`                            | Patch the ONNX files from baseline models                        | writes `models/`                                             |
| 2    | `uv run print-smash`                      | Print healthy/smashed answers to validate the patched ONNX files | reads `models/`                                              |
| 3    | `uv run copy-to-web`                      | Copy patched ONNX files for local web dev                        | reads `models/patched/`, writes `web/public/models/`         |
| 4    | `uv run upload-to-hf llama-1b owner/repo` | Upload one patched ONNX model to a Hub repo                      | reads `models/patched/`, writes that Hugging Face model repo |

## Hub upload

```text
uv run hf auth login
uv run upload-to-hf smollm2-360m sc420/SmolLM2-360M-smasher-onnx
uv run upload-to-hf llama-1b sc420/Llama-3.2-1B-smasher-onnx
uv run upload-to-hf qwen2.5-1.5b sc420/Qwen2.5-1.5B-smasher-onnx
uv run upload-to-hf qwen2.5-3b sc420/Qwen2.5-3B-smasher-onnx
```

Upload creates the Hub repo if it is missing.
