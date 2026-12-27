# Python

## Prerequisites

Desktop NVIDIA GPU with a CUDA driver.

## Run

| Command              | Does                                                      | Writes                                     |
| :------------------- | :-------------------------------------------------------- | :----------------------------------------- |
| `uv run export-onnx` | Build 4-bit WebGPU ONNX and add `attn_scale`              | `models/patched/` and `web/public/models/` |
| `uv run smash`       | Print healthy ONNX answers, then mute layer 0 and reprint | reads `models/patched/`                    |
