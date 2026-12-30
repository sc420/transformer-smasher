# Models

```text
models/
  base/Llama-3.2-1B-Instruct/                 Hugging Face snapshot
  patched/Llama-3.2-1B-Instruct/
    onnxruntime-genai/                        4-bit ONNX plus packed smash feeds
    huggingface/                              tokenizer and model files for the browser
```

| Folder                                             | Who writes it     | Who reads it           |
| :------------------------------------------------- | :---------------- | :--------------------- |
| `base/Llama-3.2-1B-Instruct/`                      | `huggingface_hub` | `python/`              |
| `patched/Llama-3.2-1B-Instruct/onnxruntime-genai/` | `export-onnx`     | `smash`, `copy_to_web` |
| `patched/Llama-3.2-1B-Instruct/huggingface/`       | `export-onnx`     | `copy_to_web`          |
