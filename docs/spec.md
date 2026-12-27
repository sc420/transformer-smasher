# Spec: Transformer destroyer

An interactive, 100% client-side WebGPU playground where users smash a real LLM's internals and watch a smart baseline answer fall apart in real time.

## Goals and constraints

- **Primary goal:** Force myself to understand how modern Transformers work (tokenization, residual stream, attention, MLP, LM head) by breaking them.
- **Secondary goal:** Build a fun, memorable blog toy that makes sense to everyone (non-AI friends, beginners, and colleagues in the field).
- **Keep it lean:** Life and work are busy, and AI moves fast. Keep the codebase small, low-commitment, and easy to fork.
- **Mobile friendly:** The UI must work cleanly on phones and tablets. At least one built-in model must run on modern iPhones and iPads (under iOS Safari's ~1.5 to 2 GB per-tab RAM cap).

## Why build this

- Existing browser tools (_Transformer Explainer_, _LLM Visualization_, _TokenPrint_) are **read-only**.
- Existing surgery libraries (_TransformerLens_, _nnsight_) are **Python-only**.
- **The hook:** "Desktop Destroyer" for an LLM brain. Zero backend, zero API bills, runs live in the visitor's browser.

## How a Transformer works (3-layer toy example)

Suppose the input is `"The cat"` and the model predicts the next word `" sat"`:

```text
  Input text: "The cat"
        |
        v
  +-----------+
  | Tokenizer |   Splits text into subword IDs (note: not always 1 word = 1 token)
  +-----------+   "The" -> 464, " cat" -> 3797
        |         Output: [464, 3797] (2 integers)
        v
  +-----------------+
  | Token embedding |   Looks up each ID to get a list of 512 floats (model "width")
  +-----------------+   Output: float[2 x 512] (2 tokens, each 512 numbers wide)
        |
        +=======================================+  <-- Residual stream: float[2 x 512]
        |                                       |      (shape never changes in layers)
        |   +-------------------------------+   |
        +-->| Layer 1: Norm -> attention    |-->+  adds update back to float[2 x 512]
        |   |          Norm -> MLP          |-->+
        |   +-------------------------------+   |
        |                                       |
        |   +-------------------------------+   |
        +-->| Layer 2: Norm -> attention    |-->+  <-- Smash here: mute, scale, invert,
        |   |          Norm -> MLP          |-->+      add noise, or sever the wire
        |   +-------------------------------+   |
        |                                       |
        |   +-------------------------------+   |
        +-->| Layer 3: Norm -> attention    |-->+
        |   |          Norm -> MLP          |-->+
        |   +-------------------------------+   |
        |                                       |
        +<======================================+
        |
        v
  +-------------------+
  | Final Norm +      |  Grabs only the last token's vector: float[512]
  | LM head + Softmax |  Scores all 50,000 vocab tokens -> picks top ID: 3332
  +-------------------+  <-- Smash here: shrink vocab, ban EOS, ban chars
        |
        v
  +-------------+
  | Detokenizer |   Looks up ID 3332 -> " sat" (append and repeat until EOS)
  +-------------+
```

Note: Real models stack 16 to 126+ layers and include details like RoPE and KV caching. This diagram trims it to 3 layers with a toy width of `512` and vocab of `50,000` so the data shapes click.

## Built-in baseline questions

| Tier               | Prompt                                                                         | Answer | What it tests        |
| :----------------- | :----------------------------------------------------------------------------- | :----- | :------------------- |
| Sanity             | What does 1 + 1 equal?                                                         | 2      | Basic math           |
| Sanity             | What is the color of a red apple?                                              | Red    | Trivial recall       |
| Context vs. memory | In this story, grass is purple and the sky is green. What color is grass here? | Purple | Attention vs. MLP    |
| Reasoning trap     | A farmer has 15 sheep. All but 8 run away. How many are left?                  | 8      | Catches weak models  |
| Multi-step logic   | Tom is taller than Amy. Amy is taller than Ken. Who is the shortest?           | Ken    | Clean logic, no trap |

## Architecture

| Folder    | Role                 | Details                                                               |
| :-------- | :------------------- | :-------------------------------------------------------------------- |
| `specs/`  | Design docs          | Ideas, architecture notes, and UI specs.                              |
| `python/` | Build time (offline) | Patch model with control knobs, export to `.onnx`, quantize to 4-bit. |
| `web/`    | Run time (browser)   | Static app that runs `.onnx` on WebGPU with live UI controls.         |

## High-level UI

- **LLM stack:** Clean vertical rack of all Transformer layers, vital wires, and live tensor shapes (e.g. `[2 x 512]`). No heavy node-graph bloat.
- **Input:** Free-text box plus a dropdown of the built-in baseline questions for zero-effort testing.
- **Output:** Live token-by-token text output, with clear feedback when a severed wire causes total collapse.

## Open questions

- **Model choices:** Pick a smart desktop default (e.g. Llama 3.2 3B or Qwen2.5 3B in 4-bit) plus a smaller mobile-safe model (~0.5B to 1B) that will not crash iPhone or iPad Safari.
- **Destroying capabilities:** Pick the highest-fun knobs without over-engineering (layer mute/scale/invert, sever residual wire, channel choke, bit-crush, noise, vocab downgrade, EOS ban, char/byte ban). Decide if layer reordering is worth the extra complexity.
- **UI interaction:** Find the fastest way for any user to break things (one-click presets vs. per-layer sliders), and decide whether output re-runs automatically or on-click.
- **Tech stack:** Pick Python export tooling and the frontend framework (Svelte 5 + Vite vs. Vanilla TS + Vite).
- **Model hosting:** Choose between Hugging Face Hub (free public hosting, native CORS) and Cloudflare R2.
