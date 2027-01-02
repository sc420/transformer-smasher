# Transformer smasher

Smash a real LLM in the browser.

![Transformer smasher](web/public/og.png)

- Demo: <https://sc420.github.io/transformer-smasher/>
- Hugging Face hosting models for demo:
  - [SmolLM2 360M](https://huggingface.co/sc420/SmolLM2-360M-smasher-onnx)
  - [Llama 3.2 1B](https://huggingface.co/sc420/Llama-3.2-1B-smasher-onnx)
  - [Qwen2.5 1.5B](https://huggingface.co/sc420/Qwen2.5-1.5B-smasher-onnx)
  - [Qwen2.5 3B](https://huggingface.co/sc420/Qwen2.5-3B-smasher-onnx)

Built with Llama.

## File structure

| Path      | Does                                                           |
| :-------- | :------------------------------------------------------------- |
| `docs/`   | Hold design docs                                               |
| `models/` | Hold local models                                              |
| `python/` | Patch ONNX, check smash, copy for local web, and upload to Hub |
| `web/`    | Interactive web that reads patched ONNX files for seeing smash |

## Flow

1. `python/` patches ONNX, checks smash, copies for local web, and uploads to Hub. Commands are in [python/README.md](python/README.md).
2. `web/` runs the page. Commands are in [web/README.md](web/README.md).
