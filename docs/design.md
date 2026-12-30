# Design: Transformer smasher

## Audience paths

### Non-AI friends

1. Open the page. See the healthy stack, default prompt, blank outputs.
2. Hit **Random smash**. Wait through first load if needed.
3. Compare **Healthy output** and **Smashed output**.
4. Hit **Random smash** again, or **Clear all**.

### AI beginners

1. Pick a Prompt preset, or type a prompt.
2. Click a layer or the Final norm + LM head. Hit a Preset button, or open Advanced.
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
| LLM stack (inner scroll)  | [Prompt box     ] [Prompt presets] |
|                           | [Random smash] [Smash] [Clear all] |
| Inspector                 | Healthy output (inner scroll)      |
|                           | Smashed output (inner scroll)      |
+---------------------------+------------------------------------+
```

| Region                         | Position                    | Size                                                                                              |
| :----------------------------- | :-------------------------- | :------------------------------------------------------------------------------------------------ |
| Page                           | Viewport                    | `100vh`, no page scroll                                                                           |
| Left column                    | Full height                 | 60% width                                                                                         |
| Title, Status line             | Left top                    | One row                                                                                           |
| LLM stack                      | Left, under Title           | Leftover left height, inner scroll                                                                |
| Inspector                      | Left bottom, pinned         | Inner scroll on overflow                                                                          |
| Right column                   | Full height                 | 40% width                                                                                         |
| Model picker, Settings         | Right top                   | Same row. Model picker fills leftover width. Settings compact on the right.                       |
| Prompt box, Prompt presets     | Right, under model picker   | Same row. Prompt box fills leftover width. Prompt presets compact on the right. Prompt box 3 rows |
| Random smash, Smash, Clear all | Right, under prompt         | One row                                                                                           |
| Healthy output                 | Right, under buttons        | Half of leftover right height, inner scroll                                                       |
| Smashed output                 | Right, under Healthy output | Half of leftover right height, inner scroll                                                       |
| Settings panel                 | Overlay dialog              | Centered, max 28rem wide, inner scroll                                                            |

### Phone

```text
Title
Status line
[Model picker         ] [Settings]
[Prompt box     ] [Prompt presets]
[Random smash] [Smash] [Clear all]
Healthy output
Smashed output
LLM stack
Inspector
```

| Region                     | Size                                                                                  |
| :------------------------- | :------------------------------------------------------------------------------------ |
| All regions                | Full width, stacked, page scroll                                                      |
| Model picker, Settings     | Same row. Model picker fills leftover width. Settings compact on the right.           |
| Prompt box, Prompt presets | Same row. Prompt box fills leftover width. Prompt presets compact on the right.       |
| Outputs                    | Full width, under the smash buttons. Healthy output first. Max 8 rows, inner scroll.  |
| LLM stack                  | Compact rows, under the outputs                                                       |
| Inspector                  | Under the stack. Inner scroll on overflow. On select, scroll the inspector into view. |
| Settings panel             | Full-screen sheet                                                                     |

## Control behavior

### Left column

| Control     | Does                                                                                                 |
| :---------- | :--------------------------------------------------------------------------------------------------- |
| Title       | Page name `Transformer smasher`.                                                                     |
| Status line | Download MB, load stage, ready, running, or error. See **Progress and cache**.                       |
| LLM stack   | Vertical list of the selected model. Click a smashable row to open the inspector. See **LLM stack**. |
| Inspector   | Preset buttons, mini-graph, Advanced, and shape for the selection. See **Inspector**.                |

### Right column

| Control        | Does                                                                                            |
| :------------- | :---------------------------------------------------------------------------------------------- |
| Model picker   | Built-in model. Device default on first paint. Change frees the old model and resets the page.  |
| Settings       | Opens the settings panel.                                                                       |
| Settings panel | Desktop dialog, phone sheet. See **Settings panel**.                                            |
| Prompt box     | Default `What does 1 + 1 equal?`. Edit aborts the run and clears outputs. Empty disables smash. |
| Prompt presets | Built-in [proposal](./proposal.md) questions. Pick fills the prompt and clears outputs.         |
| Random smash   | Clear smashes, apply one pool smash, select it, then run. Becomes **Stop**.                     |
| Smash          | Run the current stack. Becomes **Stop** until the run ends.                                     |
| Stop           | Halt generation. Text already shown stays.                                                      |
| Clear all      | Restore healthy smashes. Clear **Smashed output** only.                                         |
| Healthy output | Streamed healthy answer. Token IDs line when **Show token IDs** is on.                          |
| Smashed output | Streamed smashed answer. Token IDs line when **Show token IDs** is on.                          |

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
- Write **Healthy output** only when the current model, prompt, and settings do not already have a complete healthy answer. A stopped healthy pass does not count as complete.
- **Smash** on a healthy stack writes only **Healthy output**.
- **Smash** on a smashed stack writes **Smashed output**, plus **Healthy output** if needed.
- **Random smash** writes **Smashed output**, plus **Healthy output** if needed.
- Generation is greedy, except **Nth best** after bans.
- If **Nth best** is past the last valid token, pick that last valid token.
- If every remaining logit is `-Inf`, stop and write `All tokens banned`.
- **Stop**, prompt edit, Prompt presets pick, or model change abort the current decode loop. **Clear all** stays disabled until the loop ends.

### Random smash pool

| Click  | Pool                                                              |
| :----- | :---------------------------------------------------------------- |
| 1 to 5 | Curated list below, in order                                      |
| 6+     | Uniform random over smashable layers and the curated action kinds |

| Order | Curated smash                      |
| :---- | :--------------------------------- |
| 1     | Mute layer 0                       |
| 2     | Disconnect layer 0 attention `[┃]` |
| 3     | Mute the middle layer              |
| 4     | Ban EOS on the LM head             |
| 5     | Pick 2nd best token                |

Later random picks use dramatic values only: mute layer, invert, disconnect, skip RMSNorm, Ban EOS, or pick 2nd best.

## Settings panel

In-page overlay. Desktop dialog, phone sheet.

| Setting                 | Default | Does                                                                                                                      |
| :---------------------- | :------ | :------------------------------------------------------------------------------------------------------------------------ |
| Max new tokens          | `256`   | Caps generation length. Range `1` to `2048`. Changing it clears both outputs. Ban EOS and smashed loops stop at this cap. |
| Show token IDs          | Off     | Shows the `Token IDs:` line under each output.                                                                            |
| Reset settings          | -       | Restores this panel. Leaves smash state and cache. Clears both outputs.                                                   |
| Clear downloaded models | -       | Deletes downloaded model files. Next run downloads again.                                                                 |

Out of Settings: temperature, random seed, top-k, top-p, stop strings, system prompt.

## Progress and cache

Download and load stay lazy until the first **Smash** or **Random smash**.

| Status line    | Show                                     |
| :------------- | :--------------------------------------- |
| Downloading    | `Downloading 123 / 1100 MB` plus percent |
| Session        | `Creating the WebGPU session`            |
| Ready          | `Ready`                                  |
| Missing WebGPU | Error, smash buttons stay disabled       |

Cache downloaded model files. Reload reads cache first, then only pays the GPU session cost.

## LLM stack

Show every layer of the selected model. Input at the top, because the stack scrolls and scroll starts at the top. Layer internals stay in the mini-graph.

### Computational graph

Learning only. Not used in the UI.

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
  more --> head[Final norm + LM head]
  head --> next[Next token]
  next --> detok[Detokenizer]
```

### Stack

```text
o Tokenizer
|
o Token embedding
|
o [ Layer 0 ]
|
o [ Layer 1 ]
|
...
o [ Final norm + LM head ]
|
o Next token
|
o Detokenizer
```

| ASCII         | UI                                          |
| :------------ | :------------------------------------------ |
| `o Label`     | Read-only node. Plain label                 |
| `o [ Label ]` | Clickable stack row. Pill on the same spine |
| `[ Label ]`   | Clickable block. Pill                       |
| `[┃]`         | Smashable skip wire                         |
| `+`           | Add. Read-only                              |
| `\|`          | Connector                                   |
| `┐` `┘`       | Mini-graph branch out, write back           |
| `[* ... *]`   | Selected pill or `[┃]`                      |

| State    | Look                      | When                                                                      |
| :------- | :------------------------ | :------------------------------------------------------------------------ |
| Healthy  | Muted gray                | Rest                                                                      |
| Disabled | Dark                      | Mute, skip RMSNorm, residual disconnect                                   |
| Smashed  | Vivid orange or red       | Invert, scale, token ban, Nth best pick                                   |
| Selected | Outline                   | Current target. Outline can sit on healthy, disabled, or smashed          |
| Layer    | Dark or vivid, same rules | Dark if every inner smash is disabled. Vivid if any inner smash is active |

| Draw rule          | Detail                                                                            |
| :----------------- | :-------------------------------------------------------------------------------- |
| Stack              | Desktop and phone use this same vertical list                                     |
| One layer, one row | `Layer 0` matches the model files. Attention, MLP, and residual wires stay hidden |
| Read-only          | Tokenizer, Token embedding, Next token, Detokenizer. Hover tip only               |
| Clickable          | `o [ Layer N ]`, `o [ Final norm + LM head ]`                                     |
| No values on rows  | Do not print `1.0x` or other smash numbers on the stack                           |
| Click              | Smashable rows open the inspector. Read-only rows do nothing                      |

### Mini-graph

The mini-graph zooms the selected layer or Final norm + LM head. Colors follow the state table.

#### Layer selected

Click `o [ Layer 0 ]` to open this zoom. Clicking another smashable part switches Advanced. The two `[┃]` rows are one skip wire.

```text
 |---┐
[┃]  | [  RMSNorm    ]
[┃]  | [* Attention *]
 +<--┘
 |---┐
[┃]  | [  RMSNorm    ]
[┃]  | [  MLP        ]
 +<--┘
```

#### Final norm + LM head selected

```text
o [* Final norm *]
|
o [  LM head     ]
|
o    Softmax
```

| Mini-graph rule           | Detail                                                                                                              |
| :------------------------ | :------------------------------------------------------------------------------------------------------------------ |
| Layer zoom                | Skip `[┃]`, RMSNorm, Attention, `+`, then the same for MLP                                                          |
| Final norm + LM head zoom | Final norm, LM head, Softmax. No skip wire                                                                          |
| Clickable                 | Smashable parts only. `[ RMSNorm ]`, `[ Attention ]`, `[ MLP ]`, `[ Final norm ]`, `[ LM head ]`, layer `[┃]`       |
| Read-only                 | Softmax, `+`                                                                                                        |
| Auto-select               | Layer click selects Attention. Final norm + LM head click selects Final norm. Random smash selects the smashed part |
| No tabs                   | Mini-graph clicks replace inspector component tabs                                                                  |

### Hover and select

| Input                           | Feedback                                                                            |
| :------------------------------ | :---------------------------------------------------------------------------------- |
| Hover a smashable part, desktop | Highlight plus short tip, `Open layer 0`, `Smash attention`, or `Disconnect wire`   |
| Hover a read-only part, desktop | Tip only. `Split text into tokens`, `Add`, or `Turn scores into next-token chances` |
| Tap, phone                      | Pressed state on smashable parts                                                    |

## Inspector

One inspector. Four parts. Layout is chosen when coding.

| Part           | Does                                                        |
| :------------- | :---------------------------------------------------------- |
| Preset buttons | One-click smashes for the current selection                 |
| Mini-graph     | Picks the part                                              |
| Advanced       | Expert controls for the selected part                       |
| Shape          | Small input and output line for the selected smashable part |

| Selection            | Preset buttons                              | Advanced                             |
| :------------------- | :------------------------------------------ | :----------------------------------- |
| Nothing              | `Click a layer or the Final norm + LM head` | Hidden                               |
| Layer                | `Mute layer`, `Reset`                       | Attention, MLP, or RMSNorm           |
| Final norm + LM head | `Pick 2nd best`, `Reset`                    | Final norm, or LM head in two groups |
| Residual `[┃]`       | `Disconnect`                                | Empty                                |

| Button          | Does                                        |
| :-------------- | :------------------------------------------ |
| `Mute layer`    | Sets Attention scale and MLP scale to `0`   |
| `Pick 2nd best` | Sets Nth best to `2`                        |
| `Disconnect`    | Toggles that skip                           |
| `Reset`         | Restores that layer or Final norm + LM head |

Inspector edits change smash state only. They run on the next **Smash**. Smash toggles default Off. Blank or invalid scale or Nth best uses the healthy value.

Shape always shows input and output.

| Part                           | Input       | Output      |
| :----------------------------- | :---------- | :---------- |
| RMSNorm, Attention, MLP, `[┃]` | `n x width` | `n x width` |
| Final norm                     | `n x width` | `n x width` |
| LM head                        | `n x width` | `n x vocab` |

`n` is the current token count. `width` and `vocab` come from the selected model.

## Smash actions

```text
h = wire_attn(x) + attn_scale * Attn(norm_attn(x))
y = wire_mlp(h)  + mlp_scale  * MLP(norm_mlp(h))
```

Smash toggles default Off. On means the smash is active.

### Attention

| Mini-graph part | Parameters | Healthy | Formula               | Effect                  |
| :-------------- | :--------- | :------ | :-------------------- | :---------------------- |
| Attention       | `scale`    | `1`     | `scale * out`         | `0` mutes. `-1` inverts |
| RMSNorm         | Skip       | Off     | skip ? x : RMSNorm(x) | On skips normalization  |

### MLP

| Mini-graph part | Parameters | Healthy | Formula               | Effect                  |
| :-------------- | :--------- | :------ | :-------------------- | :---------------------- |
| MLP             | `scale`    | `1`     | `scale * out`         | `0` mutes. `-1` inverts |
| RMSNorm         | Skip       | Off     | skip ? x : RMSNorm(x) | On skips normalization  |

### Skip `[┃]`

Only `wire_attn` and `wire_mlp`. One action per skip.

| Action     | Healthy | Formula | Effect                         |
| :--------- | :------ | :------ | :----------------------------- |
| Disconnect | Off     | `0`     | Only the block output survives |

### Final norm + LM head

Skip final RMSNorm skips final normalization. LM head Advanced uses two groups, **Ban** and **Nth best**.

**Ban** hides tokens from the next pick. A charset ban hits a token if it contains any character from that subset. Ban words are comma-separated. A token is banned if its decoded text contains any custom word, case-insensitive.

**Nth best** picks that rank after bans. `1` is healthy. If fewer than N tokens remain, pick the last valid token.

| Mini-graph part | Group    | Parameters    | Healthy | Formula                       | Effect                                |
| :-------------- | :------- | :------------ | :------ | :---------------------------- | :------------------------------------ |
| Final norm      | -        | Skip          | Off     | skip ? x : RMSNorm(x)         | On skips final normalization          |
| LM head         | Ban      | Ban EOS       | Off     | EOS logits `-Inf` when On     | Model cannot stop                     |
| LM head         | Ban      | Ban digits    | Off     | Mask `0-9`                    | Forces spelled numbers or failed math |
| LM head         | Ban      | Ban vowels    | Off     | Mask `a,e,i,o,u`              | Gibberish                             |
| LM head         | Ban      | Ban punct.    | Off     | Mask `.,!?:;'"`               | Run-on stream                         |
| LM head         | Ban      | Ban spaces    | Off     | Mask whitespace               | Glued tokens                          |
| LM head         | Ban      | Ban non-ASCII | Off     | Mask char code `> 127`        | Blocks emoji, accents, CJK            |
| LM head         | Ban      | Ban words     | empty   | Mask tokens containing a word | Ban `Paris`, `2`, `two`               |
| LM head         | Nth best | Nth best      | `1`     | Pick that rank after bans     | `2` talks like a surrealist           |

Out of scope: attention score scale, layer reorder, tokenizer smash, channel choke, bit-crush, Gaussian noise, block offset.

## Models

| Model                 | Layers | Width | Role                                          |
| :-------------------- | -----: | ----: | :-------------------------------------------- |
| SmolLM2 360M Instruct |     32 |   960 | Phone default if `max-width: 767px`. Untested |
| Llama 3.2 1B Instruct |     16 |  2048 | Desktop default. Current working model        |
| Qwen2.5 1.5B Instruct |     28 |  1536 | Third provider                                |
| Qwen2.5 3B Instruct   |     36 |  2048 | Heavier desktop option                        |

Use Instruct chat format. Use a public weight copy.

## Runtime

- The page runs fully in the browser. No backend.
- First run downloads the selected model from Hugging Face.
- A local model folder is a developer override.
- Keep the KV cache on GPU.
- Start every healthy run and every smashed run from empty model memory.
- Switching models frees the previous model from memory.
- Cached model load follows **Progress and cache**.
- Commands and paths must run on Mac, Linux, and Windows without OS-specific steps.
