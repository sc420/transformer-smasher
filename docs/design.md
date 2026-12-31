# Design: Transformer smasher

## 1. Audience paths

### 1.1 Non-AI friends

1. Open the page. See the healthy stack, Layer 0 already open, default prompt, blank outputs.
2. Hit **Random smash**. Wait through first load if needed.
3. Compare **Healthy output** and **Smashed output**.
4. Hit **Random smash** again, or **Clear all**.

### 1.2 AI beginners

1. Pick a Prompt preset, or type a prompt.
2. Click a layer or the Final RMSNorm + LM head. Hit a Quick action, or use Advanced.
3. Hit **Smash**. Compare the two outputs.

### 1.3 AI experts

1. Pick a model. Open **Settings** if needed.
2. Stack several smashes. Hit **Smash**. Compare outputs.
3. Reset one target, or hit **Clear all**.

## 2. Page layout

Look here for position and size. Later sections own behavior.

### 2.1 Desktop

Model holds the title, LLM stack, and inspector. Console holds the prompt and outputs. Desktop keeps them as two equal columns. The page fills `100dvh`. Each pane uses inner scroll.

```text
+----------------------------------+----------------------------------------------------+
| Title  GitHub                    | [Model picker                         ] [Settings] |
| LLM stack (inner scroll)         | Prompt                              Prompt presets |
|                                  | [Prompt box]                                       |
|                                  | [Random smash] [Smash] [Clear all]          Status |
| Inspector                        | Healthy output (inner scroll)                      |
|                                  | Smashed output (inner scroll)                      |
+----------------------------------+----------------------------------------------------+
```

| Region                         | Position                    | Size                                                                                           |
| :----------------------------- | :-------------------------- | :--------------------------------------------------------------------------------------------- |
| Page                           | Viewport                    | `100dvh`. Each pane uses inner scroll                                                          |
| Model                          | Left, full height           | 50% width                                                                                      |
| Title, GitHub                  | Left top                    | One row. GitHub mark sits beside the title and opens the repo                                  |
| LLM stack                      | Left, under Title           | Leftover left height, inner scroll                                                             |
| Inspector                      | Left bottom, pinned         | Header row spans the inspector. Mini-graph and Advanced sit under it. Inner scroll on overflow |
| Console                        | Right, full height          | 50% width                                                                                      |
| Model picker, Settings         | Right top                   | Same row. Model picker fills leftover width. Settings lines up with the select                 |
| Prompt box, Prompt presets     | Right, under model picker   | Prompt presets is a text trigger on the Prompt label row. Prompt box is full width, 3 rows     |
| Random smash, Smash, Clear all | Right, under prompt         | One row. Status line sits on the right edge of this row                                        |
| Healthy output                 | Right, under buttons        | Half of leftover right height, inner scroll                                                    |
| Smashed output                 | Right, under Healthy output | Half of leftover right height, inner scroll                                                    |
| Settings panel                 | Overlay dialog              | Centered, max 28rem wide, inner scroll                                                         |
| Error details                  | Overlay dialog              | Same dialog pattern as Settings. Shows the error message and stack                             |

### 2.2 Phone

```text
Title
[Model picker                         ] [Settings]
Prompt                              Prompt presets
[Prompt box]
[Random smash] [Smash] [Clear all]          Status
Healthy output
Smashed output
LLM stack
Inspector
```

| Region                     | Size                                                                                |
| :------------------------- | :---------------------------------------------------------------------------------- |
| All regions                | Full width, stacked, page scroll                                                    |
| Model picker, Settings     | Same row. Model picker fills leftover width. Settings lines up with the select      |
| Prompt box, Prompt presets | Prompt presets sits on the Prompt label row. Prompt box is full width               |
| Outputs                    | Full width, under the smash buttons. Healthy output first. Max 8 rows, inner scroll |
| LLM stack                  | Compact rows, under the outputs                                                     |
| Inspector                  | Under the stack. The page scrolls. On select, scroll the inspector into view        |
| Settings panel             | Full-screen sheet                                                                   |

## 3. Control behavior

### 3.1 Model

| Control   | Does                                                                                                   |
| :-------- | :----------------------------------------------------------------------------------------------------- |
| Title     | Page name `Transformer smasher`                                                                        |
| GitHub    | Official GitHub mark beside the title. Opens `https://github.com/sc420/transformer-smasher`            |
| LLM stack | Vertical list of the selected model. Click a smashable row to open the inspector. See **6. LLM stack** |
| Inspector | Target name, Quick actions, mini-graph, Advanced, and shape for the selection. See **7. Inspector**    |

### 3.2 Console

| Control        | Does                                                                                                                                                                                                                           |
| :------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Model picker   | Built-in model. Device default on first paint. Change frees the old model and resets the page                                                                                                                                  |
| Settings       | Opens the settings panel                                                                                                                                                                                                       |
| Settings panel | Desktop dialog, phone sheet. See **4. Settings panel**                                                                                                                                                                         |
| Prompt box     | Default `In this story, grass is purple and the sky is green. What color is grass here?`. Edit aborts the run and clears outputs. Empty disables the run buttons. Ctrl+Enter or Cmd+Enter runs **Smash** when Smash is enabled |
| Prompt presets | Text trigger on the Prompt label row. Opens a dropdown of built-in [proposal](./proposal.md) questions. Pick fills the prompt and clears outputs                                                                               |
| Random smash   | Clear smashes, apply one pool smash, select it, then run. Filled accent                                                                                                                                                        |
| Smash          | Run with the smashes currently applied. Enabled after a smash. Filled accent                                                                                                                                                   |
| Stop           | Halt generation. Text already shown stays. Only the clicked run button becomes **Stop**. The other run button stays disabled                                                                                                   |
| Clear all      | Restore healthy smashes. Clear **Smashed output** only. Returns the buttons to first paint. Label is `Clear all (3)` when three inner nodes are smashed                                                                        |
| Healthy output | Streamed healthy answer. Token IDs line when **Show token IDs** is on. Empty state: `Hit Random smash to see the baseline answer`                                                                                              |
| Smashed output | Streamed smashed answer. Token IDs line when **Show token IDs** is on. Empty state: `Apply a smash or hit Random smash to compare`                                                                                             |
| Output stats   | Right side of each output label. `18.4 tok/s · 42 tok`. At the cap: `18.4 tok/s · 256 tok (max)`. `(max)` opens Settings                                                                                                       |
| Status line    | Short load stage, ready, running, or the error message. Right edge of the smash button row, lined up with Prompt presets and output stats. See **5. Progress and cache**                                                       |
| Error details  | Shown after an error. Opens a dialog with the message and stack. The same error is also written to the console                                                                                                                 |

### 3.3 Token IDs

Plain text.

```text
2

Token IDs: [17]
```

```text
The answer is 2.

Token IDs: [791, 4320, 374, 220, 17, 13]
```

Use a Python / Hugging Face list. That is the format experts already read. The output box wraps long unbroken text, and it scrolls when the answer or the id line is long.

While tokens stream, the box follows the bottom only if the reader is already near the bottom. If they scroll up, the box stays where they left it.

Live numbers use tabular figures, so `Downloading 123 / 1100 MB`, `18.4 tok/s`, and `54 tokens × 2048` keep a steady width as digits change.

### 3.4 Run rules

- First **Smash** or **Random smash** downloads and loads the model, then runs.
- Reuse a complete healthy answer for the current model, prompt, and settings. A stopped healthy pass is incomplete.
- **Smash** stays disabled on a healthy stack.
- **Smash** on a smashed stack writes **Smashed output**, plus **Healthy output** if needed.
- **Random smash** writes **Smashed output**, plus **Healthy output** if needed.
- Generation is greedy, except **Nth best** after bans.
- If **Nth best** is past the last valid token, pick that last valid token.
- If every remaining logit is `-Inf`, stop and write `All tokens banned`.
- **Stop**, prompt edit, Prompt presets pick, or model change abort the current decode loop. **Clear all** stays disabled while a run is active.
- Each load or decode gets a new run id. A later load or decode keeps the newer result.

### 3.5 Random smash pool

| Click  | Pool                                |
| :----- | :---------------------------------- |
| 1 to 5 | Curated list below, in order        |
| 6+     | Uniform random over smashable parts |

| Order | Curated smash                      |
| :---- | :--------------------------------- |
| 1     | Mute layer 0                       |
| 2     | Skip residual on layer 0 attention |
| 3     | Mute the middle layer              |
| 4     | Ban EOS on the LM head             |
| 5     | Pick 2nd best token                |

Later random picks one smashable part. Attention or MLP uses mute or invert. A skip part turns skip on. Final RMSNorm, Ban EOS, and 2nd best each count as one part.

## 4. Settings panel

In-page overlay. Desktop dialog, phone sheet.

| Setting                 | Default | Does                                                                                                                                                                                         |
| :---------------------- | :------ | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Max new tokens          | `256`   | Caps generation length. Range `1` to `2048`. Changing it clears both outputs. Ban EOS and smashed loops stop at this cap. The output stats `(max)` opens this panel                          |
| Show token IDs          | Off     | Shows the `Token IDs:` line under each output. Toggling it updates answers already on the page                                                                                               |
| Reset settings          | -       | Restores this panel. Leaves smash state and cache. Clears both outputs                                                                                                                       |
| Clear downloaded models | -       | Deletes downloaded model files. The loaded model stays in memory. Next reload or model switch downloads again. Disabled when the cache is empty. After a clear, status shows `Cache cleared` |

## 5. Progress and cache

Download and load stay lazy until the first **Smash** or **Random smash**.

| Status line    | Show                                                                               |
| :------------- | :--------------------------------------------------------------------------------- |
| Downloading    | `Downloading 123 / 1100 MB` plus percent                                           |
| Session        | `Creating the WebGPU session`                                                      |
| Ready          | `Ready`                                                                            |
| Missing WebGPU | The error message, smash buttons stay disabled. **Error details** opens the dialog |
| Other error    | The error message. **Error details** opens the dialog                              |

Cache downloaded model files. Reload reads cache first, then only pays the GPU session cost.

## 6. LLM stack

Show every layer of the selected model. Input at the top, because the stack scrolls and scroll starts at the top. Layer internals stay in the mini-graph.

### 6.1 Computational graph

Decode path for reading. The page draws the stack and mini-graph.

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
  more --> head[Final RMSNorm + LM head]
  head --> next[Next token]
  next --> detok[Detokenizer]
```

### 6.2 LLM stack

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
o [ Final RMSNorm + LM head ]
|
o Next token
|
o Detokenizer
```

| ASCII          | UI                                          |
| :------------- | :------------------------------------------ |
| `o Label`      | Read-only node. Plain label                 |
| `o [ Label ]`  | Clickable stack row. Pill on the same spine |
| `[ Label ]`    | Clickable block. Pill                       |
| `[ Residual ]` | Smashable residual pill on the spine        |
| `+`            | Add. Read-only                              |
| `\|`           | Connector                                   |
| `┐` `┘`        | Mini-graph branch out, write back           |
| `[* ... *]`    | Selected pill                               |

| State    | Look         | When                                                                                             |
| :------- | :----------- | :----------------------------------------------------------------------------------------------- |
| Healthy  | Muted gray   | Rest                                                                                             |
| Smashed  | Vivid orange | Any non-default state: mute, skip, skip residual, invert, ban, Nth best, or a scale other than 1 |
| Selected | Outline      | Current target. Outline can sit on healthy or smashed                                            |
| Layer    | Vivid orange | Any inner smash, including mute, skip, and skip residual                                         |

| Draw rule          | Detail                                                                                                |
| :----------------- | :---------------------------------------------------------------------------------------------------- |
| Stack              | Desktop and phone use this same vertical list                                                         |
| One layer, one row | `Layer 0` matches the model files. Attention, MLP, and residual wires stay in the mini-graph          |
| Same row height    | Read-only rows and pills share one row height. 6px gap between rows. The spine runs through every dot |
| Read-only          | Tokenizer, Token embedding, Next token, Detokenizer. Tooltip on the right                             |
| Clickable          | `o [ Layer N ]`, `o [ Final RMSNorm + LM head ]`                                                      |
| First paint        | Layer 0 is selected. Attention is the open part                                                       |
| Last stack row     | The spine stops at the Detokenizer dot                                                                |
| Row text           | Rows show the part name                                                                               |
| Click              | Smashable rows open the inspector                                                                     |

### 6.3 Mini-graph

The mini-graph zooms the selected layer or Final RMSNorm + LM head. Colors follow the state table.

#### Layer selected

Click `o [ Layer 0 ]` to open this zoom. The picture is a crop of the usual decode-only layer diagram. Residual sits on the left spine, centered on that wire. Branch wires go out to the second column, then back to `+`.

```text
      |
      o------------o  [* RMSNorm   *]
      |            |
 [ Residual ]      o  [  Attention  ]
      |            |
      (+)<---------+
      |
      o------------o  [  RMSNorm    ]
      |            |
 [ Residual ]      o  [  MLP        ]
      |            |
      (+)<---------+
      |
```

#### Final RMSNorm + LM head selected

```text
|
o [  Final RMSNorm  ]
|
o [* LM head       *]
|
o    Softmax
|
```

| Mini-graph rule              | Detail                                                                                                                  |
| :--------------------------- | :---------------------------------------------------------------------------------------------------------------------- |
| Layer zoom                   | Residual, RMSNorm, Attention, `+`, then the same for MLP                                                                |
| Final RMSNorm + LM head zoom | Final RMSNorm, LM head, Softmax. Same spine, dots, and top and bottom stubs as the layer zoom                           |
| Spine                        | One vertical spine runs behind each Residual pill from `o` down to `+`. The top `+` joins the bottom `o`                |
| Stubs                        | A short stub enters the top `o` and exits the bottom `+` on both zooms. Hover keeps those stubs                         |
| Wires                        | Horizontal wires meet the vertical wire at the corner. Wires that meet `o` or `+` stop at the circle edge               |
| Circles                      | `o` and `+` sit above the wires                                                                                         |
| Clickable                    | Smashable parts: `[ Residual ]`, `[ RMSNorm ]`, `[ Attention ]`, `[ MLP ]`, `[ Final RMSNorm ]`, `[ LM head ]`          |
| Read-only                    | Softmax, `+`                                                                                                            |
| Auto-select                  | A layer click selects Attention. A Final RMSNorm + LM head click selects LM head. Random smash selects the smashed part |
| Part pick                    | Mini-graph clicks pick the inspector part                                                                               |

### 6.4 Hover and select

| Input                  | Feedback                         |
| :--------------------- | :------------------------------- |
| Hover a smashable part | Highlight the pill               |
| Tap, phone             | Pressed state on smashable parts |

### 6.5 Tooltips

A tooltip names an effect the label leaves out. It sits on the label. Placement keeps it clear of the control.

| Part                       | Tip                                                                             | Placement           |
| :------------------------- | :------------------------------------------------------------------------------ | :------------------ |
| Read-only LLM stack nodes  | What that node does, such as `Split text into tokens`                           | right               |
| Read-only mini-graph nodes | What that node does, such as `Turn scores into next-token chances`              | right               |
| Attention scale, MLP scale | `Multiply the attention write` or `Multiply the MLP write`                      | right, on the label |
| Ban switches               | Friendly hide text first, then the rule in parentheses when that adds precision | right, on the label |
| Output stats `(max)`       | `Open Settings to raise Max new tokens`                                         | left                |
| Random smash               | `Apply one random smash and run`                                                | top                 |
| Smash                      | `Run with the smashes currently applied`                                        | top                 |
| Clear all                  | `Restore every smash and clear Smashed output`                                  | top                 |

## 7. Inspector

One inspector for the current stack target.

### 7.1 Layout

The header row is the stack target, then Quick actions beside it. If the header is narrow, Quick actions wrap under the target name.

Under that, desktop splits into two columns. Left: mini-graph, then shape. Right: Advanced, beside the mini-graph. If the inspector itself is narrower than 480px, or the page is phone width, mini-graph stacks above Advanced.

| Part          | Does                                                                                                                               |
| :------------ | :--------------------------------------------------------------------------------------------------------------------------------- |
| Target name   | Left of the header row. `Layer N` or `Final RMSNorm + LM head`, matching the stack row. 12px to 16px before the first Quick action |
| Quick actions | One-click smashes for the current target. Sit beside the target name. Outline buttons                                              |
| Mini-graph    | Picks the part                                                                                                                     |
| Advanced      | Expert controls for the selected part                                                                                              |
| Shape         | Small input and output line for the selected smashable part                                                                        |

### 7.2 Quick actions

Quick actions stay the same for every part of a target.

| Selection     | Quick actions                            | Advanced             |
| :------------ | :--------------------------------------- | :------------------- |
| Layer part    | `Mute layer`, `Reset layer`              | That part            |
| Residual      | `Mute layer`, `Reset layer`              | `Skip residual`      |
| Final RMSNorm | `Ban EOS`, `Pick 2nd best`, `Reset head` | `Skip final RMSNorm` |
| LM head       | `Ban EOS`, `Pick 2nd best`, `Reset head` | Ban group, Nth best  |

| Button          | Does                                                                 |
| :-------------- | :------------------------------------------------------------------- |
| `Mute layer`    | Sets Attention scale and MLP scale to `0`. Disabled if already muted |
| `Ban EOS`       | Turns Ban EOS on and selects LM head. Disabled if already on         |
| `Pick 2nd best` | Sets Nth best to `2` and selects LM head. Disabled if already `2`    |
| `Reset layer`   | Restores that layer. Disabled if already healthy                     |
| `Reset head`    | Restores Final RMSNorm + LM head. Disabled if already healthy        |

A Quick action stays enabled while it would still change smash state.

### 7.3 Advanced

| Advanced look | Rule                                                                                                                   |
| :------------ | :--------------------------------------------------------------------------------------------------------------------- |
| Part          | Selected part. A mini-graph click changes the pane                                                                     |
| Changed       | Control text turns smash orange. A non-default section heading turns orange too                                        |
| Groups        | 12px gap                                                                                                               |
| Scale         | Label on top. Next row is the number, `Mute (0)`, `Invert (-1)`, and `Reset`. Reset shows when value is other than `1` |
| Skip          | Heading, then the skip switch. `Residual stream`, `Attention RMSNorm`, `MLP RMSNorm`, or `Final RMSNorm`               |
| Ban           | Two columns while the labels fit, then one column. The switch keeps its size                                           |
| Defaults      | Toggles start Off. Blank or invalid scale or Nth best uses the healthy value                                           |

### 7.4 Live sync

Inspector edits change smash state. They run on the next **Smash**.

A scale change updates Mute layer, Reset layer, pill color, and Clear all. An Nth best change updates Pick 2nd best, Reset head, pill color, and Clear all.

### 7.5 Shape

Shape always shows input and output.

```text
Input: 54 tokens × 2048
Output: 54 tokens × 2048
```

LM head output uses vocab scores:

```text
Input: 54 tokens × 2048
Output: 54 tokens × 128256 vocab scores
```

`tokens` is the current token count. Width and vocab come from the selected model.

## 8. Smash actions

The math behind any layer is:

```text
h = wire_attn(x) + attn_scale * Attn(norm_attn(x))
y = wire_mlp(h)  + mlp_scale  * MLP(norm_mlp(h))
```

Smash toggles start Off. On means the smash is active.

### 8.1 Attention

| Mini-graph part | Parameters | Healthy | Formula               | Effect                  |
| :-------------- | :--------- | :------ | :-------------------- | :---------------------- |
| Attention       | `scale`    | `1`     | `scale * out`         | `0` mutes. `-1` inverts |
| RMSNorm         | Skip       | Off     | skip ? x : RMSNorm(x) | On skips normalization  |

### 8.2 MLP

| Mini-graph part | Parameters | Healthy | Formula               | Effect                  |
| :-------------- | :--------- | :------ | :-------------------- | :---------------------- |
| MLP             | `scale`    | `1`     | `scale * out`         | `0` mutes. `-1` inverts |
| RMSNorm         | Skip       | Off     | skip ? x : RMSNorm(x) | On skips normalization  |

### 8.3 Residual

Residual smash is Skip residual on `wire_attn` or `wire_mlp`. One action per residual.

| Action        | Healthy | Formula | Effect                         |
| :------------ | :------ | :------ | :----------------------------- |
| Skip residual | Off     | `0`     | Only the block output survives |

### 8.4 Final RMSNorm + LM head

LM head Advanced uses two groups, **Ban** and **Nth best**.

**Ban** hides tokens from the next pick. A charset ban hits a token if it contains any character from that subset. Vowels match `a, e, i, o, u` in any case. Punctuation is any Unicode punctuation character. Ban words are comma-separated. A token is banned if its decoded text contains any custom word, case-insensitive.

**Nth best** picks that rank after bans. `1` is healthy. If fewer than N tokens remain, pick the last valid token.

| Mini-graph part | Group    | Parameters                  | Healthy | Formula                       | Effect                                |
| :-------------- | :------- | :-------------------------- | :------ | :---------------------------- | :------------------------------------ |
| Final RMSNorm   | -        | Skip                        | Off     | skip ? x : RMSNorm(x)         | On skips final normalization          |
| LM head         | Ban      | Ban EOS                     | Off     | EOS logits `-Inf` when On     | Model cannot stop                     |
| LM head         | Ban      | Ban digits                  | Off     | Mask `0-9`                    | Forces spelled numbers or failed math |
| LM head         | Ban      | Ban vowels                  | Off     | Mask `a,e,i,o,u`, any case    | Gibberish                             |
| LM head         | Ban      | Ban punct.                  | Off     | Mask Unicode punctuation      | Run-on stream                         |
| LM head         | Ban      | Ban spaces                  | Off     | Mask whitespace               | Glued tokens                          |
| LM head         | Ban      | Ban non-ASCII               | Off     | Mask char code `> 127`        | Blocks emoji, accents, CJK            |
| LM head         | Ban      | Ban words (comma-separated) | empty   | Mask tokens containing a word | Ban `purple`, `2`, `two`              |
| LM head         | Nth best | Nth best                    | `1`     | Pick that rank after bans     | `2` talks like a surrealist           |

## 9. Models

| Model                 | Layers | Width | Role                                          |
| :-------------------- | -----: | ----: | :-------------------------------------------- |
| SmolLM2 360M Instruct |     32 |   960 | Phone default if `max-width: 767px`. Untested |
| Llama 3.2 1B Instruct |     16 |  2048 | Desktop default. Current working model        |
| Qwen2.5 1.5B Instruct |     28 |  1536 | Third provider                                |
| Qwen2.5 3B Instruct   |     36 |  2048 | Heavier desktop option                        |

Use Instruct chat format. Use a public weight copy.

## 10. Social preview

The page is a shareable link. Paste it into Discord, Slack, or X and the card should read cleanly.

| Tag              | Value                                                                                            |
| :--------------- | :----------------------------------------------------------------------------------------------- |
| `og:title`       | `Transformer smasher`                                                                            |
| `og:description` | A browser toy for smashing a small language model and comparing the healthy and smashed answers. |
| `og:image`       | A clean screenshot card. Add the image when the page look settles                                |

## 11. Keyboard

| Key                     | Does                                                     |
| :---------------------- | :------------------------------------------------------- |
| Ctrl+Enter or Cmd+Enter | Runs **Smash** from the Prompt box when Smash is enabled |
| Escape                  | Closes the Settings and Error dialogs                    |

## 12. Runtime

- The page runs fully in the browser.
- First run downloads the selected model from Hugging Face.
- A local model folder is a developer override.
- Keep the KV cache on GPU.
- Start every healthy run and every smashed run from empty model memory.
- Switching models frees the previous model from memory.
- Cached model load follows **5. Progress and cache**.
- Commands and paths run on Mac, Linux, and Windows.
