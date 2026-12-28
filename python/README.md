# Python

## Prerequisites

- Desktop NVIDIA GPU with a CUDA driver.
- Hub upload needs `uv run hf auth login`.

## Run

| Command                          | Does                                                      | Writes                                     |
| :------------------------------- | :-------------------------------------------------------- | :----------------------------------------- |
| `uv run export-onnx`             | Build 4-bit WebGPU ONNX and add `attn_scale`              | `models/patched/` and `web/public/models/` |
| `uv run smash`                   | Print healthy ONNX answers, then mute layer 0 and reprint | reads `models/patched/`                    |
| `uv run upload-to-hf owner/repo` | Upload patched 1B ONNX to an existing Hub repo            | that Hugging Face model repo               |
