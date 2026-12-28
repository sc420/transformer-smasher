# Design: Transformer smasher

Coding decisions following [spec.md](./spec.md).

| Doc                  | Owns                                                |
| :------------------- | :-------------------------------------------------- |
| [spec.md](./spec.md) | Goals, baseline questions, frozen product intent    |
| `design.md`          | UI layout, control behavior, smash actions, runtime |
| `.cursor/context/`   | Prototype results                                   |

## Audience paths

### Non-AI friends

1. Open the page. See the healthy stack, default prompt, blank outputs.
2. Hit **Random smash**. Wait through first load if needed.
3. Compare **Healthy output** and **Smashed output**.
4. Hit **Random smash** again, or **Clear all**.

### AI beginners

1. Pick a preset, or type a prompt.
2. Click a smashable block or residual arrow. Edit it in the inspector.
3. Hit **Smash**. Compare the two outputs.

### AI experts

1. Pick a model. Open **Settings** if needed.
2. Stack several smashes. Hit **Smash**. Compare outputs.
3. Reset one target, or hit **Clear all**.

## Page layout

Look here for position and size. Later sections own behavior.

### Desktop

Left column is the toy. Right column is the console. The page fills `100vh`. The page itself does not scroll. Each pane uses inner scroll.

```text
+---------------------------+------------------------------------+
| Title        Status       | [Model picker         ] [Settings] |
| LLM stack (inner scroll)  | [Prompt box            ] [Presets] |
|                           | [Random smash] [Smash] [Clear all] |
| Inspector                 | Healthy output (inner scroll)      |
|                           | Smashed output (inner scroll)      |
+---------------------------+------------------------------------+
```

| Region                         | Position                    | Size                                                                                       |
| :----------------------------- | :-------------------------- | :----------------------------------------------------------------------------------------- |
| Page                           | Viewport                    | `100vh`, no page scroll                                                                    |
| Left column                    | Full height                 | 60% width                                                                                  |
| Title, Status line             | Left top                    | One row                                                                                    |
| LLM stack                      | Left, under Title           | Leftover left height, inner scroll                                                         |
| Inspector                      | Left bottom, pinned         | Fixed height, always visible, inner scroll only on overflow                                |
| Right column                   | Full height                 | 40% width                                                                                  |
| Model picker, Settings         | Right top                   | Same row. Model picker fills leftover width. Settings compact on the right.                |
| Prompt box, Presets            | Right, under model picker   | Same row. Prompt box fills leftover width. Presets compact on the right. Prompt box 3 rows |
| Random smash, Smash, Clear all | Right, under prompt         | One row                                                                                    |
| Healthy output                 | Right, under buttons        | Half of leftover right height, inner scroll                                                |
| Smashed output                 | Right, under Healthy output | Half of leftover right height, inner scroll                                                |
| Settings panel                 | Overlay dialog              | Centered, max 28rem wide, inner scroll                                                     |

### Phone

```text
Title
Status line
[Model picker         ] [Settings]
[Prompt box            ] [Presets]
[Random smash] [Smash] [Clear all]
Healthy output
Smashed output
LLM stack
Inspector
```

| Region                 | Size                                                                                                     |
| :--------------------- | :------------------------------------------------------------------------------------------------------- |
| All regions            | Full width, stacked, page scroll                                                                         |
| Model picker, Settings | Same row. Model picker fills leftover width. Settings compact on the right.                              |
| Prompt box, Presets    | Same row. Prompt box fills leftover width. Presets compact on the right.                                 |
| Outputs                | Full width, under the smash buttons. Healthy output first. Max 8 rows, inner scroll.                     |
| LLM stack              | Compact rows, under the outputs                                                                          |
| Inspector              | Under the stack. Fixed height, inner scroll only on overflow. On select, scroll the inspector into view. |
| Settings panel         | Full-screen sheet                                                                                        |

## Control behavior

| Control         | Does                                                                                                                                                                 |
| :-------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Model picker    | Chooses the built-in model. First paint uses the device default. Changing model aborts any run, resets smashes to healthy, clears both outputs, next run lazy-loads. |
| Presets         | Opens the built-in [spec](./spec.md) questions. Picking one fills the prompt, aborts any run, and clears both outputs.                                               |
| Prompt box      | Free text. Default `What does 1 + 1 equal?`. Edit aborts any run and clears both outputs.                                                                            |
| Random smash    | Clears every smash, applies one smash from the random pool, highlights it, then runs. Button becomes **Stop** and other buttons are disabled until the run ends.     |
| Smash           | Runs the current stack. Does not invent a new smash. Button becomes **Stop** and other buttons are disabled until the run ends.                                      |
| Stop            | The running button, renamed. Click to halt generation. Text already on screen stays.                                                                                 |
| Clear all       | Restores every smash to healthy. Clears **Smashed output**. Leaves **Healthy output**. Disabled while a run is active.                                               |
| Healthy output  | Live healthy answer, streamed token by token. Blank until the first successful run. Scrolls. Phone max 8 rows.                                                       |
| Smashed output  | Live smashed answer, streamed token by token. Blank until a smashed run. Scrolls. Phone max 8 rows.                                                                  |
| Token IDs       | Hidden by default. When **Show token IDs** is on, one plain line under each output.                                                                                  |
| Status line     | Download MB, load stage, ready, running, or error.                                                                                                                   |
| Settings        | Opens the settings panel.                                                                                                                                            |
| Inspector Reset | Restores the selected target only.                                                                                                                                   |

### Token IDs

Plain text.

```text
2

Token IDs: [17]
```

```text
The answer is 2.

Token IDs: [791, 4320, 374, 220, 17, 13]
```

Use a Python / Hugging Face list. That is the format experts already read. The output box scrolls when the answer or the id line is long.

### Run rules

- First **Smash** or **Random smash** downloads and loads the model, then runs.
- Write **Healthy output** only when `healthyComplete` is false for the current model, prompt, and settings. A stopped healthy pass leaves `healthyComplete` false.
- **Smash** on a healthy stack writes only **Healthy output**.
- **Smash** on a smashed stack writes **Smashed output**, plus **Healthy output** if needed.
- **Random smash** writes **Smashed output**, plus **Healthy output** if needed.
- Default generation is greedy. Temperature `0` means greedy.
- Temperature above `0` samples. Same seed repeats the same sample path.
- If every remaining logit is `-Inf`, stop and write `All tokens banned`.
- **Stop**, prompt edit, preset pick, or model change abort the current decode loop. **Clear all** stays disabled until the loop ends.

### Random smash pool

| Click  | Pool                                                              |
| :----- | :---------------------------------------------------------------- |
| 1 to 5 | Curated list below, in order                                      |
| 6+     | Uniform random over smashable layers and the curated action kinds |

| Order | Curated smash                                   |
| :---- | :---------------------------------------------- |
| 1     | Mute attention on layer 0                       |
| 2     | Disconnect the layer 0 attention residual arrow |
| 3     | Mute MLP on the middle layer                    |
| 4     | Ban EOS on the LM head                          |
| 5     | Ban vowels on the LM head                       |

Later random picks use dramatic values only: mute, invert, disconnect, RMSNorm off, or one allowed-token ban.

## Settings panel

In-page overlay. Desktop dialog, phone sheet.

| Setting                 | Default | Does                                                                                                                     |
| :---------------------- | :------ | :----------------------------------------------------------------------------------------------------------------------- |
| Max new tokens          | `64`    | Caps generation length. Range `8` to `256`. Changing it clears both outputs.                                             |
| Show token IDs          | Off     | Shows the `Token IDs:` line under each output.                                                                           |
| Temperature             | `0`     | `0` is greedy. Higher samples more wildly. Changing it clears both outputs.                                              |
| Random seed             | `1`     | Seeds sampling and Gaussian noise. Hint: `Used by sampling and Gaussian noise smashes`. Changing it clears both outputs. |
| Reset settings          | -       | Restores this panel. Leaves smash state and cache. Clears both outputs.                                                  |
| Clear downloaded models | -       | Deletes Cache Storage model files. Next run downloads again.                                                             |

Out of Settings: top-k, top-p, stop strings, system prompt.

## Progress and cache

Download and load stay lazy until the first **Smash** or **Random smash**.

| Status line    | Show                                     |
| :------------- | :--------------------------------------- |
| Downloading    | `Downloading 123 / 1100 MB` plus percent |
| Session        | `Creating the WebGPU session`            |
| Ready          | `Ready`                                  |
| Missing WebGPU | Error, smash buttons stay disabled       |

Cache `model.onnx` and `model.onnx.data` in the Cache Storage API, keyed by model id and file URL. Reload reads cache first, then only pays the GPU session cost. Pass cached bytes into `onnxruntime-web` `externalData`. Fetch the full file. Do not `Cache.put()` a `206` partial response.

## LLM stack

Show every layer of the selected model. Compact vertical rack. Residual arrows and live tensor shapes stay visible.

Device default: viewport `max-width: 767px` uses **SmolLM2 360M Instruct**. Wider viewports use **Llama 3.2 1B Instruct**. The picker can still change the model.

```mermaid
flowchart TB
  prompt[Prompt text]
  tok[Tokenizer]
  emb[Token embedding]
  prompt --> tok --> emb

  subgraph stream [Residual stream]
    direction TB
    r0["shape n x width"]
    attn0[Layer 0 attention]
    addAttn0[Add attention write]
    mlp0[Layer 0 MLP]
    addMlp0[Add MLP write]
    attn1[Layer 1 attention]
    addAttn1[Add attention write]
    mlp1[Layer 1 MLP]
    addMlp1[Add MLP write]
    more[More layers]
    r0 --> attn0 --> addAttn0
    r0 --> addAttn0
    addAttn0 --> mlp0 --> addMlp0
    addAttn0 --> addMlp0
    addMlp0 --> attn1 --> addAttn1
    addMlp0 --> addAttn1
    addAttn1 --> mlp1 --> addMlp1
    addAttn1 --> addMlp1
    addMlp1 --> more
  end

  emb --> r0
  more --> head[Final norm and LM head]
  head --> out[Next token]
```

```text
  |  (residual bus)
  +---> [ L0 Attn  1.0x ] ---+
  |                          |
  +<-------------------------+  (+)
  |
  +---> [ L0 MLP   1.0x ] ---+
  |                          |
  +<-------------------------+  (+)
  |
```

| Draw rule      | Detail                                                            |
| :------------- | :---------------------------------------------------------------- |
| Fold RMSNorm   | RMSNorm lives inside the Attention or MLP block                   |
| Small add      | `+` is a small junction, not a smash target                       |
| Straight spine | Residual bus stays vertical                                       |
| Read-only top  | Tokenizer and Token embedding stay visible, not clickable         |
| Smashable      | Attention block, MLP block, residual arrows, final norm + LM head |

### Hover and select

| Input          | Feedback                                                         |
| :------------- | :--------------------------------------------------------------- |
| Hover, desktop | Highlight plus short tip, `Smash attention` or `Disconnect wire` |
| Tap, phone     | Pressed state                                                    |
| Selected       | Outline until another target is selected or **Clear all**        |
| Smashed        | Broken look plus badge `mute` or `cut` when space allows         |
| Healthy        | Quiet, still looks clickable                                     |

## Inspector

One inspector. One selected target. `Target -> Component tab -> Smash action -> Action parameters`.

| Selection        | Inspector shows                                                                                                                               |
| :--------------- | :-------------------------------------------------------------------------------------------------------------------------------------------- |
| Nothing          | `Click a block or arrow to smash it`                                                                                                          |
| Read-only target | No selection. Tokenizer, Token embedding, prompt/output arrows, side branches into Attention/MLP                                              |
| Node             | Component tabs. Modified tab gets a dot or `*`. Active tab shows current values, presets `Mute` `Invert`, and Reset                           |
| Residual arrow   | Single-select list starting at `None`. Other actions reveal current parameters. `None` restores the wire. Noise and Bit-crush start at `0.5`. |

Inspector edits change smash state only. They run on the next **Smash**.

## Smash actions

```text
h = wire_attn(x) + attn_scale * Attn(norm_attn(x)) + attn_offset
y = wire_mlp(h)  + mlp_scale  * MLP(norm_mlp(h))   + mlp_offset
```

`attn_offset` and `mlp_offset` are scalars, broadcast across width.

### Attention node

| Component tab    | Parameters        | Healthy  | Formula                    | Effect                                 |
| :--------------- | :---------------- | :------- | :------------------------- | :------------------------------------- |
| Attention output | `scale`, `offset` | `1`, `0` | `scale * out + offset`     | Presets: `Mute` (`0`), `Invert` (`-1`) |
| RMSNorm          | `enabled`         | On       | `enabled ? RMSNorm(x) : x` | Off skips normalization                |

### MLP node

| Component tab | Parameters        | Healthy  | Formula                    | Effect                                 |
| :------------ | :---------------- | :------- | :------------------------- | :------------------------------------- |
| MLP output    | `scale`, `offset` | `1`, `0` | `scale * out + offset`     | Presets: `Mute` (`0`), `Invert` (`-1`) |
| RMSNorm       | `enabled`         | On       | `enabled ? RMSNorm(x) : x` | Off skips normalization                |

### Residual arrows

Only `wire_attn` and `wire_mlp`. One action per arrow.

| Action         | Parameters | Healthy | Formula                        | Effect                                                            |
| :------------- | :--------- | :------ | :----------------------------- | :---------------------------------------------------------------- |
| None           | -          | Active  | `x`                            | Passes the residual stream                                        |
| Disconnect     | -          | Off     | `0`                            | Only the block output survives                                    |
| Gaussian noise | `std`      | `0`     | `x + std * noise`              | Shared noise per step, scaled by `std`. Selecting prefills `0.5`. |
| Bit-crush      | `step`     | bypass  | `Floor(x / step + 0.5) * step` | Bypass when healthy or `step <= 0`. Selecting prefills `0.5`.     |

### Final norm + LM head

RMSNorm is an ONNX toggle. Allowed tokens mask logits in JS. A token is banned if it contains any character from a disabled subset. Ban every model EOS id.

| Component tab  | Parameters  | Healthy | Formula                    | Effect                                |
| :------------- | :---------- | :------ | :------------------------- | :------------------------------------ |
| RMSNorm        | `enabled`   | On      | `enabled ? RMSNorm(x) : x` | Off skips final normalization         |
| Allowed tokens | EOS         | On      | EOS logits `-Inf` when Off | Model cannot stop                     |
| Allowed tokens | Digits      | On      | Mask `0-9`                 | Forces spelled numbers or failed math |
| Allowed tokens | Vowels      | On      | Mask `a,e,i,o,u`           | Gibberish                             |
| Allowed tokens | Punctuation | On      | Mask `.,!?:;'"`            | Run-on stream                         |
| Allowed tokens | Spaces      | On      | Mask whitespace            | Glued tokens                          |
| Allowed tokens | Non-ASCII   | On      | Mask char code `> 127`     | Blocks emoji, accents, CJK            |

Out of scope: attention score scale, layer reorder, tokenizer smash, channel choke.

## Models

| Model                 | Layers | Width | Role                                   |
| :-------------------- | -----: | ----: | :------------------------------------- |
| Llama 3.2 1B Instruct |     16 |  2048 | Desktop default. Current working model |
| Llama 3.2 3B Instruct |     28 |  3072 | Heavier desktop option                 |
| SmolLM2 360M Instruct |     32 |   960 | Phone default, untested                |

Use Instruct chat format. Use a public weight copy.

## Runtime details

- Python: `uv` project for export and patch.
- Web: Vanilla TypeScript and Vite.
- Runtime: patched ONNX on `onnxruntime-web`.
- Hugging Face by default. `VITE_MODEL_SOURCE=local` reads `web/public/models/`.
- Layer count, width, and KV heads come from the selected model files.
- Keep the KV cache on GPU with `preferredOutputLocation: "gpu-buffer"`.
- After each decode step, `dispose()` the previous past tensors, logits, and CPU feeds.
- Start every healthy run and every smashed run from an empty past. Dispose leftover past tensors when a run ends or aborts.
- Gaussian noise: JS builds one seeded tensor per step, shape `[1, seq, width]`. Upload that once. ONNX applies each wire `std`.
- Cached model load follows **Progress and cache**.

## Coding

- Follow tool docs and starter defaults. Custom code needs a reason.
- Keep the tree small. No extra folders, configs, or redundant comments.
- Commands and paths must run on Mac, Linux, and Windows without OS-specific steps.
