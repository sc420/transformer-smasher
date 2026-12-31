import {
  bansActive,
  headHealthy,
  layerHealthy,
  layerMuted,
  partLook,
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

export type SkipPart = "attn_norm" | "mlp_norm" | "final_norm" | "wire_attn" | "wire_mlp";

export type InspectorHandlers = {
  onSelect: (selection: Selection) => void;
  onMuteLayer: () => void;
  onReset: () => void;
  onBanEos: () => void;
  onPickSecondBest: () => void;
  onScale: (part: "attn" | "mlp", raw: string) => void;
  onSkip: (part: SkipPart, skip: boolean) => void;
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
        <div class="advanced">${advancedHtml(view)}</div>
      </div>
    </div>
  `;
  bindInspector(root, view, handlers);
}

export function refreshInspectorPart(
  root: HTMLElement,
  view: InspectorView,
  handlers: InspectorHandlers,
): void {
  const pageY = window.scrollY;
  const paneY = root.scrollTop;
  refreshInspectorLooks(root, view.smash, view.selection);
  const shape = root.querySelector(".shape");
  if (shape) {
    shape.innerHTML = shapeLine(view);
  }
  const advanced = root.querySelector(".advanced");
  if (!advanced) {
    return;
  }
  advanced.innerHTML = advancedHtml(view);
  bindAdvanced(root, handlers);
  keepScroll(root, pageY, paneY);
}

function keepScroll(root: HTMLElement, pageY: number, paneY: number): void {
  const apply = (): void => {
    root.scrollTop = paneY;
    window.scrollTo(0, pageY);
  };
  apply();
  requestAnimationFrame(apply); // phone browsers can move scroll again after the replace
}

function advancedHtml(view: InspectorView): string {
  if (view.selection.kind !== "layer") {
    return advancedFields(view);
  }
  return `${layerSizer()}${advancedFields(view)}`;
}

function layerSizer(): string {
  // Hidden scale row keeps layer Advanced height stable when switching nodes.
  return `
    <div class="advanced-sizer" aria-hidden="true">
      ${scaleField("Attention scale", 1, "attn", "Multiply the attention write", false, true)}
    </div>
  `;
}

function miniGraph(view: InspectorView): string {
  if (view.selection.kind === "head") {
    return headGraph(view);
  }
  const layer = view.selection.layer;
  return `
    ${layerBlock(view, layer, "wire_attn", "attn_norm", "RMSNorm", "attn", "Attention", true, false)}
    ${layerBlock(view, layer, "wire_mlp", "mlp_norm", "RMSNorm", "mlp", "MLP", false, true)}
  `;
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
  if (selection.kind === "layer") {
    return `Layer ${selection.layer}`;
  }
  return "Final RMSNorm + LM head";
}

function quickActions(view: InspectorView): string {
  const { selection, smash, locked } = view;
  if (selection.kind === "layer") {
    const muteOff = locked || layerMuted(smash, selection.layer) ? "disabled" : "";
    const resetOff = locked || layerHealthy(smash, selection.layer) ? "disabled" : "";
    return `
      <button type="button" class="outline" data-mute ${muteOff}>Mute layer</button>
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
  if (view.selection.kind === "head") {
    return view.selection.part === "final_norm"
      ? skipField("Final RMSNorm", "Skip final RMSNorm", view.smash.finalSkip, "final_norm", view.locked)
      : headFields(view.smash, view.locked);
  }
  const { smash, selection, locked } = view;
  const layer = selection.layer;
  if (selection.part === "attn_norm") {
    return skipField(
      "Attention RMSNorm",
      "Skip RMSNorm before attention",
      smash.attnSkip[layer],
      "attn_norm",
      locked,
    );
  }
  if (selection.part === "mlp_norm") {
    return skipField("MLP RMSNorm", "Skip RMSNorm before MLP", smash.mlpSkip[layer], "mlp_norm", locked);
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
    return skipField("Residual stream", "Skip residual", smash.wireAttnOff[layer], "wire_attn", locked);
  }
  return skipField("Residual stream", "Skip residual", smash.wireMlpOff[layer], "wire_mlp", locked);
}

function headFields(smash: Smash, locked: boolean): string {
  const { bans } = smash;
  const lock = lockAttr(locked);
  return `
    <fieldset class="${bansActive(smash.bans) ? "changed" : ""}">
      <legend>Ban</legend>
      <div class="ban-grid">
        ${banSwitch("Ban EOS", "eos", bans.eos, "Hide end-of-answer tokens (model EOS token ids)", locked)}
        ${banSwitch("Ban digits", "digits", bans.digits, "Hide tokens that contain 0-9", locked)}
        ${banSwitch("Ban vowels", "vowels", bans.vowels, "Hide tokens that contain a, e, i, o, or u, any case (/[aeiou]/i)", locked)}
        ${banSwitch("Ban punct.", "punct", bans.punct, "Hide tokens that contain punctuation (/\\p{P}/u)", locked)}
        ${banSwitch("Ban spaces", "spaces", bans.spaces, "Hide tokens that contain whitespace", locked)}
        ${banSwitch("Ban non-ASCII", "nonAscii", bans.nonAscii, "Hide tokens with emoji, accents, or CJK (character code above 127)", locked)}
      </div>
      <label data-field class="${banWords(bans.words).length > 0 ? "changed" : ""}">
        Ban words (comma-separated)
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
  part: "attn" | "mlp",
  title: string,
  locked: boolean,
  reserveHeight = false,
): string {
  const resetHidden = !reserveHeight && value === 1 ? "hidden" : "";
  const lock = lockAttr(locked);
  const inputAttrs = reserveHeight ? `tabindex="-1"` : `data-scale="${part}" ${lock}`;
  const muteAttrs = reserveHeight ? `tabindex="-1"` : `data-chip-scale="${part}" data-value="0" ${lock}`;
  const invertAttrs = reserveHeight ? `tabindex="-1"` : `data-chip-scale="${part}" data-value="-1" ${lock}`;
  const resetAttrs = reserveHeight ? `tabindex="-1"` : `data-reset-scale="${part}" ${lock}`;
  return `
    <div class="scale-row ${value !== 1 ? "changed" : ""}">
      <span class="field-label" title="${title}" data-tooltip-placement="right">${label}</span>
      <div class="scale-controls">
        <input type="number" step="any" value="${value}" ${inputAttrs} />
        <button type="button" class="outline small" ${muteAttrs}>Mute (0)</button>
        <button type="button" class="outline small" ${invertAttrs}>Invert (-1)</button>
        <button type="button" class="outline small" ${resetAttrs} ${resetHidden}>Reset</button>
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
  for (const button of root.querySelectorAll<HTMLButtonElement>("[data-head-part]")) {
    button.addEventListener("click", () => {
      handlers.onSelect({
        kind: "head",
        part: button.dataset.headPart as HeadPart,
      });
    });
  }
  root.querySelector("[data-mute]")?.addEventListener("click", handlers.onMuteLayer);
  root.querySelector("[data-reset]")?.addEventListener("click", handlers.onReset);
  root.querySelector("[data-ban-eos]")?.addEventListener("click", handlers.onBanEos);
  root.querySelector("[data-second]")?.addEventListener("click", handlers.onPickSecondBest);
  bindAdvanced(root, handlers);
}

function bindAdvanced(root: HTMLElement, handlers: InspectorHandlers): void {
  for (const input of root.querySelectorAll<HTMLInputElement>("[data-scale]")) {
    input.addEventListener("input", () => {
      handlers.onScale(input.dataset.scale as "attn" | "mlp", input.value);
    });
  }
  for (const button of root.querySelectorAll<HTMLButtonElement>("[data-chip-scale]")) {
    button.addEventListener("click", () => {
      handlers.onScale(button.dataset.chipScale as "attn" | "mlp", button.dataset.value ?? "1");
    });
  }
  for (const button of root.querySelectorAll<HTMLButtonElement>("[data-reset-scale]")) {
    button.addEventListener("click", () => {
      handlers.onScale(button.dataset.resetScale as "attn" | "mlp", "1");
    });
  }
  for (const input of root.querySelectorAll<HTMLInputElement>("[data-skip]")) {
    input.addEventListener("change", () => {
      handlers.onSkip(input.dataset.skip as SkipPart, input.checked);
    });
  }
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
