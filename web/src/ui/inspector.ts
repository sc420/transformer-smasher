import {
  bansActive,
  embeddingHealthy,
  headHealthy,
  layerHealthy,
  layerMuted,
  partLook,
  tokenizerHealthy,
  type HeadPart,
  type LayerPart,
  type Selection,
  type Smash,
} from "../state";
import { banWords } from "../model/tokenizer";
import { lookClass, pillButton, plusMark, rail, readOnlyNode, stackRow } from "./graph";

export type InspectorView = {
  smash: Smash;
  selection: Selection;
  tokenCount: number;
  width: number;
  vocab: number;
  locked: boolean;
};

export type SkipPart = "attn_norm" | "mlp_norm" | "wire_attn" | "wire_mlp" | "final_norm";

export type InspectorHandlers = {
  onSelect: (selection: Selection) => void;
  onReset: () => void;
  onSplitChars: (on: boolean) => void;
  onReverseTokens: (on: boolean) => void;
  onScale: (part: "embed" | "attn" | "mlp", raw: string) => void;
  onMuteLayer: () => void;
  onSkip: (part: SkipPart, skip: boolean) => void;
  onBanEos: () => void;
  onPickSecondBest: () => void;
  onBan: (key: "eos" | "digits" | "vowels" | "punct" | "spaces" | "nonAscii", on: boolean) => void;
  onBanWords: (words: string) => void;
  onNthBest: (raw: string) => void;
};

export function drawInspector(
  root: HTMLElement,
  view: InspectorView,
  handlers: InspectorHandlers,
): void {
  root.innerHTML = `
    <div class="inspector-shell">
      <div class="inspector-head">
        <p class="field-label target-name">${targetName(view.selection)}</p>
        <div class="inspector-actions">${quickActions(view)}</div>
      </div>
      <div class="inspector-body">
        <div class="inspector-main">
          <div class="mini">${miniGraph(view)}</div>
          <p class="shape">${shapeLine(view)}</p>
        </div>
        <div class="advanced">${advancedFields(view)}</div>
      </div>
    </div>
  `;
  bindInspector(root, view, handlers);
}

function miniGraph(view: InspectorView): string {
  if (view.selection.kind === "tokenizer") {
    return soloGraph(view, "Tokenizer", "data-tokenizer");
  }
  if (view.selection.kind === "embedding") {
    return soloGraph(view, "Token embedding", "data-embedding");
  }
  if (view.selection.kind === "layer") {
    const layer = view.selection.layer;
    return `
      ${layerBlock(view, layer, "wire_attn", "attn_norm", "RMSNorm", "attn", "Attention", true, false)}
      ${layerBlock(view, layer, "wire_mlp", "mlp_norm", "RMSNorm", "mlp", "MLP", false, true)}
    `;
  }
  return headGraph(view);
}

function layerBlock(
  view: InspectorView,
  layer: number,
  wire: "wire_attn" | "wire_mlp",
  norm: "attn_norm" | "mlp_norm",
  normLabel: string,
  block: "attn" | "mlp",
  blockLabel: string,
  first: boolean,
  last: boolean,
): string {
  const topClass = first ? "spine-cell rail-start join-out" : "spine-cell join-out";
  const plusClass = last ? "spine-cell rail-end join-back" : "spine-cell join-back";
  return `
    <div class="block">
      <div class="node ${topClass}">${rail()}</div>
      ${stackRow(
        pillButton(
          normLabel,
          partLook(view.smash, partSel(layer, norm)),
          isPart(view.selection, norm),
          `data-part="${norm}"`,
        ),
        undefined,
        "branch-start join-in",
      )}
      <div class="node residual-row">
        <span class="rail"></span>
        ${pillButton(
          "Residual",
          partLook(view.smash, partSel(layer, wire)),
          isPart(view.selection, wire),
          `data-part="${wire}"`,
        )}
      </div>
      ${stackRow(
        pillButton(
          blockLabel,
          partLook(view.smash, partSel(layer, block)),
          isPart(view.selection, block),
          `data-part="${block}"`,
        ),
      )}
      <div class="node ${plusClass}"><span class="rail">${plusMark()}</span></div>
      <div class="node branch-end join-back"><span class="rail"></span></div>
    </div>
  `;
}

function soloGraph(view: InspectorView, label: string, data: string): string {
  return `
    <div class="head-graph">
      ${stackRow(
        pillButton(label, partLook(view.smash, view.selection), true, data),
        undefined,
        "rail-start rail-end",
      )}
    </div>
  `;
}

function headGraph(view: InspectorView): string {
  return `
    <div class="head-graph">
      ${stackRow(
        pillButton(
          "Final RMSNorm",
          partLook(view.smash, { kind: "head", part: "final_norm" }),
          isHead(view.selection, "final_norm"),
          `data-head-part="final_norm"`,
        ),
        undefined,
        "rail-start",
      )}
      ${stackRow(
        pillButton(
          "LM head",
          partLook(view.smash, { kind: "head", part: "lm_head" }),
          isHead(view.selection, "lm_head"),
          `data-head-part="lm_head"`,
        ),
      )}
      ${readOnlyNode("Softmax", "Turn scores into next-token chances", "rail-end")}
    </div>
  `;
}

function targetName(selection: Selection): string {
  if (selection.kind === "tokenizer") {
    return "Tokenizer";
  }
  if (selection.kind === "embedding") {
    return "Token embedding";
  }
  if (selection.kind === "layer") {
    return `Layer ${selection.layer}`;
  }
  return "Final RMSNorm + LM head";
}

function quickActions(view: InspectorView): string {
  const { selection, smash, locked } = view;
  if (selection.kind === "tokenizer") {
    const resetOff = locked || tokenizerHealthy(smash) ? "disabled" : "";
    return `<button type="button" class="outline" data-reset ${resetOff}>Reset tokenizer</button>`;
  }
  if (selection.kind === "embedding") {
    const resetOff = locked || embeddingHealthy(smash) ? "disabled" : "";
    return `<button type="button" class="outline" data-reset ${resetOff}>Reset embedding</button>`;
  }
  if (selection.kind === "layer") {
    const muteOff = locked || layerMuted(smash, selection.layer) ? "disabled" : "";
    const resetOff = locked || layerHealthy(smash, selection.layer) ? "disabled" : "";
    return `
      <button type="button" class="outline" data-mute ${muteOff}>Bypass layer</button>
      <button type="button" class="outline" data-reset ${resetOff}>Reset layer</button>
    `;
  }
  const eosOff = locked || smash.bans.eos ? "disabled" : "";
  const secondOff = locked || smash.nthBest === 2 ? "disabled" : "";
  const resetOff = locked || headHealthy(smash) ? "disabled" : "";
  return `
    <button type="button" class="outline" data-ban-eos ${eosOff}>Ban EOS</button>
    <button type="button" class="outline" data-second ${secondOff}>Pick 2nd best</button>
    <button type="button" class="outline" data-reset ${resetOff}>Reset head</button>
  `;
}

function advancedFields(view: InspectorView): string {
  if (view.selection.kind === "tokenizer") {
    return tokenizerFields(view.smash, view.locked);
  }
  if (view.selection.kind === "embedding") {
    return scaleField(
      "Embedding scale",
      view.smash.embedScale,
      "embed",
      "Multiply the token vectors",
      view.locked,
    );
  }
  if (view.selection.kind === "layer") {
    return layerFields(view.smash, view.selection, view.locked);
  }
  return view.selection.part === "final_norm"
    ? skipField("Final RMSNorm", "Bypass RMSNorm", view.smash.finalSkip, "final_norm", view.locked)
    : headFields(view.smash, view.locked);
}

function layerFields(
  smash: Smash,
  selection: Extract<Selection, { kind: "layer" }>,
  locked: boolean,
): string {
  const layer = selection.layer;
  if (selection.part === "attn_norm") {
    return skipField(
      "Attention RMSNorm",
      "Bypass RMSNorm",
      smash.attnSkip[layer],
      "attn_norm",
      locked,
    );
  }
  if (selection.part === "mlp_norm") {
    return skipField("MLP RMSNorm", "Bypass RMSNorm", smash.mlpSkip[layer], "mlp_norm", locked);
  }
  if (selection.part === "attn") {
    return scaleField(
      "Attention scale",
      smash.attnScale[layer],
      "attn",
      "Multiply the attention write",
      locked,
    );
  }
  if (selection.part === "mlp") {
    return scaleField("MLP scale", smash.mlpScale[layer], "mlp", "Multiply the MLP write", locked);
  }
  if (selection.part === "wire_attn") {
    return skipField("Residual stream", "Cut residual", smash.wireAttnOff[layer], "wire_attn", locked);
  }
  return skipField("Residual stream", "Cut residual", smash.wireMlpOff[layer], "wire_mlp", locked);
}

function tokenizerFields(smash: Smash, locked: boolean): string {
  return `
    ${tokenizerSwitch(
      "Split to characters",
      "split-chars",
      smash.splitChars,
      "Encode each prompt character as its own token",
      locked,
    )}
    ${tokenizerSwitch(
      "Reverse tokens",
      "reverse-tokens",
      smash.reverseTokens,
      "Reverse the prompt token order",
      locked,
    )}
  `;
}

function tokenizerSwitch(
  label: string,
  key: "split-chars" | "reverse-tokens",
  on: boolean,
  title: string,
  locked: boolean,
): string {
  return `
    <div class="advanced-block ${on ? "changed" : ""}">
      <label class="${on ? "changed" : ""}" title="${title}" data-tooltip-placement="right">
        <input type="checkbox" role="switch" data-${key} ${on ? "checked" : ""} ${lockAttr(locked)} />
        ${label}
      </label>
    </div>
  `;
}

function headFields(smash: Smash, locked: boolean): string {
  const { bans } = smash;
  const lock = lockAttr(locked);
  return `
    <fieldset class="${bansActive(smash.bans) ? "changed" : ""}">
      <legend>Ban</legend>
      <div class="ban-grid">
        ${banSwitch("Ban EOS", "eos", bans.eos, "Stop the model from ending its answer (model EOS token ids)", locked)}
        ${banSwitch("Ban digits", "digits", bans.digits, "Hide tokens that contain 0-9", locked)}
        ${banSwitch("Ban vowels", "vowels", bans.vowels, "Hide tokens that contain a, e, i, o, or u, any case (/[aeiou]/i)", locked)}
        ${banSwitch("Ban punct.", "punct", bans.punct, "Hide tokens that contain punctuation (/\\p{P}/u)", locked)}
        ${banSwitch("Ban spaces", "spaces", bans.spaces, "Hide tokens that contain whitespace", locked)}
        ${banSwitch("Ban non-ASCII", "nonAscii", bans.nonAscii, "Hide tokens with emoji, accents, or CJK (character code above 127)", locked)}
      </div>
      <label data-field class="${banWords(bans.words).length > 0 ? "changed" : ""}">
        <span title="Hide any token containing a listed word (substring match: 'red' also hides 'tired')" data-tooltip-placement="right">Ban words (comma-separated)</span>
        <input type="text" value="${escapeAttr(bans.words)}" data-words placeholder="purple, 2, two" ${lock} />
      </label>
    </fieldset>
    <fieldset class="${smash.nthBest !== 1 ? "changed" : ""}">
      <legend>Nth best</legend>
      <label data-field class="${smash.nthBest !== 1 ? "changed" : ""}">
        Nth best
        <input type="number" min="1" step="1" value="${smash.nthBest}" data-nth ${lock} />
      </label>
    </fieldset>
  `;
}

function scaleField(
  label: string,
  value: number,
  part: "embed" | "attn" | "mlp",
  title: string,
  locked: boolean,
): string {
  const resetHidden = value === 1 ? "hidden" : "";
  const lock = lockAttr(locked);
  return `
    <div class="scale-row ${value !== 1 ? "changed" : ""}">
      <span class="field-label" title="${title}" data-tooltip-placement="right">${label}</span>
      <div class="scale-controls">
        <input type="number" step="any" value="${value}" data-scale="${part}" ${lock} />
        <button type="button" class="outline small" data-chip-scale="${part}" data-value="0" ${lock}>Cut (0)</button>
        <button type="button" class="outline small" data-chip-scale="${part}" data-value="-1" ${lock}>Invert (-1)</button>
        <button type="button" class="outline small" data-reset-scale="${part}" ${resetHidden} ${lock}>Reset</button>
      </div>
    </div>
  `;
}

function skipField(
  heading: string,
  label: string,
  skip: boolean,
  part: SkipPart,
  locked: boolean,
): string {
  return `
    <div class="advanced-block ${skip ? "changed" : ""}">
      <span class="field-label">${heading}</span>
      <label class="${skip ? "changed" : ""}">
        <input type="checkbox" role="switch" data-skip="${part}" ${skip ? "checked" : ""} ${lockAttr(locked)} />
        ${label}
      </label>
    </div>
  `;
}

function banSwitch(
  label: string,
  key: "eos" | "digits" | "vowels" | "punct" | "spaces" | "nonAscii",
  on: boolean,
  title: string,
  locked: boolean,
): string {
  return `
    <label class="${on ? "changed" : ""}" title="${title}" data-tooltip-placement="right">
      <input type="checkbox" role="switch" data-ban="${key}" ${on ? "checked" : ""} ${lockAttr(locked)} />
      ${label}
    </label>
  `;
}

function lockAttr(locked: boolean): string {
  return locked ? "disabled" : "";
}

function shapeLine(view: InspectorView): string {
  const tokens = `${view.tokenCount} tokens`;
  if (view.selection.kind === "tokenizer") {
    return `Input: prompt text<br>Output: ${tokens}`;
  }
  if (view.selection.kind === "embedding") {
    return `Input: ${tokens}<br>Output: ${tokens} × ${view.width}`;
  }
  if (view.selection.kind === "head" && view.selection.part === "lm_head") {
    return `Input: ${tokens} × ${view.width}<br>Output: ${tokens} × ${view.vocab} vocab scores`;
  }
  return `Input: ${tokens} × ${view.width}<br>Output: ${tokens} × ${view.width}`;
}

function bindInspector(
  root: HTMLElement,
  view: InspectorView,
  handlers: InspectorHandlers,
): void {
  root.querySelector("[data-reset]")?.addEventListener("click", handlers.onReset);
  root.querySelector<HTMLInputElement>("[data-split-chars]")?.addEventListener("change", (event) => {
    handlers.onSplitChars((event.target as HTMLInputElement).checked);
  });
  root.querySelector<HTMLInputElement>("[data-reverse-tokens]")?.addEventListener("change", (event) => {
    handlers.onReverseTokens((event.target as HTMLInputElement).checked);
  });
  for (const input of root.querySelectorAll<HTMLInputElement>("[data-scale]")) {
    input.addEventListener("input", () => {
      handlers.onScale(input.dataset.scale as "embed" | "attn" | "mlp", input.value);
    });
  }
  for (const button of root.querySelectorAll<HTMLButtonElement>("[data-chip-scale]")) {
    button.addEventListener("click", () => {
      handlers.onScale(
        button.dataset.chipScale as "embed" | "attn" | "mlp",
        button.dataset.value ?? "1",
      );
    });
  }
  for (const button of root.querySelectorAll<HTMLButtonElement>("[data-reset-scale]")) {
    button.addEventListener("click", () => {
      handlers.onScale(button.dataset.resetScale as "embed" | "attn" | "mlp", "1");
    });
  }
  for (const button of root.querySelectorAll<HTMLButtonElement>("[data-part]")) {
    button.addEventListener("click", () => {
      if (view.selection.kind !== "layer") {
        return;
      }
      handlers.onSelect({
        kind: "layer",
        layer: view.selection.layer,
        part: button.dataset.part as LayerPart,
      });
    });
  }
  root.querySelector("[data-mute]")?.addEventListener("click", handlers.onMuteLayer);
  for (const input of root.querySelectorAll<HTMLInputElement>("[data-skip]")) {
    input.addEventListener("change", () => {
      handlers.onSkip(input.dataset.skip as SkipPart, input.checked);
    });
  }
  for (const button of root.querySelectorAll<HTMLButtonElement>("[data-head-part]")) {
    button.addEventListener("click", () => {
      handlers.onSelect({
        kind: "head",
        part: button.dataset.headPart as HeadPart,
      });
    });
  }
  root.querySelector("[data-ban-eos]")?.addEventListener("click", handlers.onBanEos);
  root.querySelector("[data-second]")?.addEventListener("click", handlers.onPickSecondBest);
  for (const input of root.querySelectorAll<HTMLInputElement>("[data-ban]")) {
    input.addEventListener("change", () => {
      handlers.onBan(
        input.dataset.ban as "eos" | "digits" | "vowels" | "punct" | "spaces" | "nonAscii",
        input.checked,
      );
    });
  }
  root.querySelector<HTMLInputElement>("[data-words]")?.addEventListener("input", (event) => {
    handlers.onBanWords((event.target as HTMLInputElement).value);
  });
  root.querySelector<HTMLInputElement>("[data-nth]")?.addEventListener("input", (event) => {
    handlers.onNthBest((event.target as HTMLInputElement).value);
  });
}

export function refreshInspectorLooks(
  root: HTMLElement,
  smash: Smash,
  selection: Selection,
): void {
  const tokenizer = root.querySelector<HTMLButtonElement>("[data-tokenizer]");
  if (tokenizer) {
    tokenizer.className = `pill ${lookClass(
      partLook(smash, { kind: "tokenizer" }),
      selection.kind === "tokenizer",
    )}`;
  }
  const embedding = root.querySelector<HTMLButtonElement>("[data-embedding]");
  if (embedding) {
    embedding.className = `pill ${lookClass(
      partLook(smash, { kind: "embedding" }),
      selection.kind === "embedding",
    )}`;
  }
  for (const button of root.querySelectorAll<HTMLButtonElement>("[data-part]")) {
    if (selection.kind !== "layer") {
      continue;
    }
    const part = button.dataset.part as LayerPart;
    button.className = `pill ${lookClass(
      partLook(smash, { kind: "layer", layer: selection.layer, part }),
      selection.part === part,
    )}`;
  }
  for (const button of root.querySelectorAll<HTMLButtonElement>("[data-head-part]")) {
    const part = button.dataset.headPart as HeadPart;
    button.className = `pill ${lookClass(
      partLook(smash, { kind: "head", part }),
      selection.kind === "head" && selection.part === part,
    )}`;
  }
}

function partSel(layer: number, part: LayerPart): Selection {
  return { kind: "layer", layer, part };
}

function isPart(selection: Selection, part: LayerPart): boolean {
  return selection.kind === "layer" && selection.part === part;
}

function isHead(selection: Selection, part: HeadPart): boolean {
  return selection.kind === "head" && selection.part === part;
}

function escapeAttr(value: string): string {
  return value
    .replaceAll("&", "&amp;")
    .replaceAll('"', "&quot;")
    .replaceAll("<", "&lt;");
}
