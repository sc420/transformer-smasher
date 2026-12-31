# Models

```text
models/
  base/<folder>/                         Hugging Face snapshot
  patched/<folder>/
    onnxruntime-genai/                   4-bit ONNX plus packed smash feeds
    huggingface/                         tokenizer and model files for the browser
```

| Folder                                | Who writes it     | Who reads it           |
| :------------------------------------ | :---------------- | :--------------------- |
| `base/<folder>/`                      | `huggingface_hub` | `python/`              |
| `patched/<folder>/onnxruntime-genai/` | `export-onnx`     | `smash`, `copy_to_web` |
| `patched/<folder>/huggingface/`       | `export-onnx`     | `copy_to_web`          |
