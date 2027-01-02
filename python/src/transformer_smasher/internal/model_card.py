"""Build the Hub README.md for a patched browser ONNX repo."""

from transformer_smasher.internal.license.write import card_license
from transformer_smasher.internal.models import ModelSpec


def model_card(model: ModelSpec) -> str:
    """Return a short Hub model card for the patched browser ONNX."""
    tags = "\n".join(f"  - {tag}" for tag in model.tags)
    license_block = card_license(model)
    notice = "Built with Llama.\n\n" if model.license == "llama3.2" else ""
    license_file = (
        "| `LICENSE.txt`                       | Llama 3.2 Community License                      |\n"
        "| `NOTICE`                            | Required Llama attribution                       |\n"
        if model.license == "llama3.2"
        else "| `LICENSE`                           | Base model license                               |\n"
    )
    return f"""---
{license_block}base_model: {model.base_model}
base_model_relation: quantized
library_name: onnxruntime
pipeline_tag: text-generation
tags:
{tags}
---

# {model.display_name} smasher ONNX

{notice}4-bit WebGPU ONNX export of {model.display_name}, with smash inputs
for embedding scale, per-layer scales, RMSNorm skips, residual disconnects, and final RMSNorm. Weights come from [`{model.weights}`](https://huggingface.co/{model.weights}).

## Files

| Path                                | Role                                             |
| :---------------------------------- | :----------------------------------------------- |
| `onnxruntime-genai/model.onnx`      | Graph with packed smash inputs                   |
| `onnxruntime-genai/model.onnx.data` | External weights. Graph asks for this exact name |
| `tokenizer.json`                    | Browser tokenizer                                |
| `tokenizer_config.json`             | Tokenizer config and chat template               |
| `config.json`                       | Layout                                           |
| `generation_config.json`            | EOS ids                                          |
| `chat_template.jinja`               | Chat template, when the repo has that file       |
{license_file}
Keep `model.onnx` and `model.onnx.data` together. Do not rename `.data` to
`.onnx_data`.
"""
