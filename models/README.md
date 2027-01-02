# Models

```text
models/
  base/<folder>/                         Hugging Face snapshot
  patched/<folder>/
    onnxruntime-genai/                   4-bit ONNX plus packed smash feeds
    huggingface/                         tokenizer and model files for the browser
```

| Folder                                | Who writes it     | Who reads it                                 |
| :------------------------------------ | :---------------- | :------------------------------------------- |
| `base/<folder>/`                      | `huggingface_hub` | `python/`                                    |
| `patched/<folder>/onnxruntime-genai/` | `patch`           | `print-smash`, `copy-to-web`, `upload-to-hf` |
| `patched/<folder>/huggingface/`       | `patch`           | `copy-to-web`, `upload-to-hf`                |
