# Design: Transformer smasher

Coding decisions following [spec.md](./spec.md).

Prototype first. UI later.

## Prototype gate

Do not jump into building the entire solution. A prototype is the urgent need to verify if the side project is worth doing and see if there are some technical difficulties.

| Step            | Pass condition                                                                                                   |
| :-------------- | :--------------------------------------------------------------------------------------------------------------- |
| Healthy brain   | The patched ONNX prints answers for the [`spec.md`](spec.md) baseline questions. Always pick the top next token. |
| Smash in Python | The same ONNX sets `attn_scale` of one chosen layer to `0`. The printed answer changes.                          |
| Smash in web    | Desktop Chrome or Edge loads that ONNX and the same button changes the answer.                                   |

## Model

One family: **Llama 3.2 Instruct**. 1B and 3B share one layout, so one export script covers both. A later picker only changes the number before the "B", so a bigger number reads as a smarter model.

| Role      | Checkpoint            | Download of the 4-bit model file | Device       | Why                                         |
| :-------- | :-------------------- | :------------------------------- | :----------- | :------------------------------------------ |
| Prototype | Llama 3.2 1B Instruct | ~1.1 GB                          | Desktop      | A failed export is cheaper to retry         |
| Desktop   | Llama 3.2 3B Instruct | ~2.1 GB                          | Desktop      | Use if 1B is too weak on the baseline table |
| Mobile    | Llama 3.2 1B Instruct | ~1.1 GB                          | iPhone, iPad | Untested. A phone tab has about 1.5 to 2 GB |

### Model caveats

- **Use the Instruct chat format.** A raw question often gets a worse answer.
- **Use a public weight copy.** Official Llama files on Hugging Face need a login.

## Smash (draft for prototype)

Each block writes back into the residual stream:

```text
h = skip_attn * x + attn_scale * Attn(RMSNorm(x))
y = skip_mlp  * h + mlp_scale  * MLP(RMSNorm(h))
```

| Knob         | Healthy | Smash                               |
| :----------- | :------ | :---------------------------------- |
| `attn_scale` | `1`     | `0` mute, `-1` invert, `>1` amplify |
| `mlp_scale`  | `1`     | same as attention                   |
| `skip_attn`  | `1`     | `0` sever, only attention survives  |
| `skip_mlp`   | `1`     | `0` sever, only MLP survives        |

Prototype uses `attn_scale` only. Mute means that layer's attention adds nothing, so the residual stream passes through unchanged.

## Tech stack (draft for prototype)

- Python: `uv` project. Spec asks for Python export tooling, and `uv` keeps that env small.
- Web: Vanilla TypeScript and Vite. The prototype stays Vanilla so UI framework work waits until the smash works.

### Runtime details

- **Use `onnxruntime-web` instead of `Transformers.js`.** Transformers.js is a chat helper. It hides the layer internals this toy needs to smash. `onnxruntime-web` runs the patched model file directly.
- **Python smash loads that same patched ONNX.** Healthy and smash both run the exported file, so it tests if the exported file works.
- **Keep the KV cache on GPU.** The model stores previous tokens in a cache so it does not reread the whole prompt every step. Copying that cache out to JavaScript on every token makes generation slow. Leave it on the GPU.
- **Load the ONNX from Hugging Face by default.** `VITE_MODEL_SOURCE=local` reads `web/public/models/` instead. Browser caching of a Hugging Face download can wait. Hugging Face often tells the browser not to keep the file, so a later public page would otherwise re-download ~1 GB on every visit.

## Coding

- Follow the tool docs and starter defaults. Custom code needs a reason.
- Keep the tree small. No extra folders, configs, or comments that the code already shows.
- Commands and paths must run on Mac, Linux, and Windows without OS-specific steps.
