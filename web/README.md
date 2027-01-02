# Web

## Prerequisites

- Desktop Chrome or Edge with WebGPU
- Local override needs `web/public/models/` from `uv run patch` then `uv run copy-to-web`

## Model source

Default load is Hugging Face. No env file needed.

| `VITE_MODEL_SOURCE` | Loads from                                 |
| :------------------ | :----------------------------------------- |
| unset or `hf`       | Hub repos in `web/src/model/model_list.ts` |
| `local`             | `web/public/models/`                       |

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
