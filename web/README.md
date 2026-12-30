# Web

## Prerequisites

- Desktop Chrome or Edge with WebGPU
- Local override needs `web/public/models/` from `uv run export-onnx`

## Model source

Default load is Hugging Face. No env file needed.

| `VITE_MODEL_SOURCE` | Loads from                                        |
| :------------------ | :------------------------------------------------ |
| unset or `hf`       | `sc420/Llama-3.2-1B-smasher-onnx` on Hugging Face |
| `local`             | `web/public/models/`                              |

To use local model, put this in `web/.env.local`:

```text
VITE_MODEL_SOURCE=local
```

## Run

```text
npm install
npm test
npm run dev
```

Open the local URL Vite prints.

## Hosting

The Pages URL is <https://sc420.github.io/transformer-smasher/>.

GitHub Actions builds `web/` on each push to `main`. In the repo, set `Settings > Pages > Source` to `GitHub Actions`.
