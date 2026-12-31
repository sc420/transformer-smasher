import "@knadh/oat/oat.min.css";
import "@knadh/oat/oat.min.js";
import "./style.css";
import { loadModelConfig, type ModelConfig } from "./model/config";
import { MAX_NEW_TOKENS, SmashModel } from "./model";
import { BASELINE_PROMPTS, DEFAULT_PROMPT } from "./prompts";
import {
  healthyNumber,
  healthySmash,
  HEALTHY_NTH_BEST,
  HEALTHY_SCALE,
  bansActive,
  headHealthy,
  isHealthy,
  layerHealthy,
  layerMuted,
  muteLayer,
  packFeeds,
  pickSecondBest,
  resetHead,
  resetLayer,
  selectLayer,
  setAttnScale,
  setAttnSkip,
  setBan,
  setFinalSkip,
  setMlpScale,
  setMlpSkip,
  setNthBest,
  setWireOff,
  smashCount,
  type Selection,
  type Smash,
} from "./state";
import { applyRandomSmash } from "./random_smash";
import { banWords, bannedTokenIds, loadTokenizer, type ChatTokenizer } from "./tokenizer";
import { drawInspector, refreshInspectorLooks } from "./ui/inspector";
import {
  showEmpty,
  showText,
  statsLabel,
  HEALTHY_EMPTY,
  SMASHED_EMPTY,
} from "./ui/output";
import { drawLlmStack } from "./ui/llm_stack";

const statusEl = document.querySelector<HTMLParagraphElement>("#status")!;
const errorDetailsEl = document.querySelector<HTMLButtonElement>("#error-details")!;
const errorDialogEl = document.querySelector<HTMLDialogElement>("#error-dialog")!;
const errorBodyEl = document.querySelector<HTMLPreElement>("#error-body")!;
const settingsEl = document.querySelector<HTMLButtonElement>("#settings")!;
const settingsDialogEl = document.querySelector<HTMLDialogElement>("#settings-dialog")!;
const maxTokensEl = document.querySelector<HTMLInputElement>("#max-tokens")!;
const presetMenuEl = document.querySelector<HTMLMenuElement>("#preset-menu")!;
const promptEl = document.querySelector<HTMLTextAreaElement>("#prompt")!;
const randomSmashEl = document.querySelector<HTMLButtonElement>("#random-smash")!;
const smashEl = document.querySelector<HTMLButtonElement>("#smash")!;
const clearAllEl = document.querySelector<HTMLButtonElement>("#clear-all")!;
const outputEl = document.querySelector<HTMLDivElement>("#output")!;
const smashedOutputEl = document.querySelector<HTMLDivElement>("#smashed-output")!;
const healthyStatsEl = document.querySelector<HTMLParagraphElement>("#healthy-stats")!;
const smashedStatsEl = document.querySelector<HTMLParagraphElement>("#smashed-stats")!;
const llmStackEl = document.querySelector<HTMLDivElement>("#llm-stack")!;
const inspectorEl = document.querySelector<HTMLElement>("#inspector")!;

for (const prompt of BASELINE_PROMPTS) {
  const item = document.createElement("button");
  item.type = "button";
  item.className = "ghost";
  item.setAttribute("role", "menuitem");
  item.textContent = prompt;
  item.addEventListener("click", () => {
    promptEl.value = prompt;
    presetMenuEl.hidePopover();
    draw();
  });
  presetMenuEl.append(item);
}
promptEl.value = DEFAULT_PROMPT;

const model = new SmashModel();
let tokenizer: ChatTokenizer | null = null;
let config: ModelConfig | null = null;
let smash: Smash | null = null;
let selection: Selection = selectLayer(0);
let modelReady = false;
let maxNewTokens = MAX_NEW_TOKENS;
let randomClicks = 0;
let running = false;
let healthyAnswer: { prompt: string; maxNewTokens: number; text: string } | null = null;

promptEl.addEventListener("input", () => {
  draw();
});
promptEl.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
    event.preventDefault();
    smashEl.click();
  }
});
randomSmashEl.addEventListener("click", () => {
  void runRandomSmash();
});
smashEl.addEventListener("click", () => {
  void runSmash();
});
clearAllEl.addEventListener("click", () => {
  clearAll();
});
settingsEl.addEventListener("click", () => {
  settingsDialogEl.showModal();
});
maxTokensEl.addEventListener("change", () => {
  maxNewTokens = clampMaxTokens(maxTokensEl.value);
  maxTokensEl.value = String(maxNewTokens);
  healthyAnswer = null;
});
errorDetailsEl.addEventListener("click", () => {
  errorDialogEl.showModal();
});
healthyStatsEl.addEventListener("click", openSettingsFromStats);
smashedStatsEl.addEventListener("click", openSettingsFromStats);
document.addEventListener("keydown", (event) => {
  if (event.key !== "Escape") {
    return;
  }
  for (const dialog of document.querySelectorAll<HTMLDialogElement>("dialog[open]")) {
    dialog.close();
  }
});

function draw(): void {
  if (!config || !tokenizer || !smash) {
    return;
  }
  syncRunButtons();
  syncClearAll();
  drawLlmStack(llmStackEl, smash, selection, choose);
  drawInspector(
    inspectorEl,
    {
      smash,
      selection,
      tokenCount: tokenizer.encodePrompt(promptEl.value).length,
      width: config.hiddenSize,
      vocab: config.vocabSize,
    },
    {
      onSelect: choose,
      onMuteLayer: () => {
        if (selection.kind === "layer") {
          smash = muteLayer(currentSmash(), selection.layer);
          draw();
        }
      },
      onReset: () => {
        if (selection.kind === "layer") {
          smash = resetLayer(currentSmash(), selection.layer);
        } else if (selection.kind === "head") {
          smash = resetHead(currentSmash());
        }
        draw();
      },
      onBanEos: () => {
        selection = { kind: "head", part: "lm_head" };
        smash = setBan(currentSmash(), "eos", true);
        draw();
      },
      onPickSecondBest: () => {
        selection = { kind: "head", part: "lm_head" };
        smash = pickSecondBest(currentSmash());
        draw();
      },
      onScale: (part, raw) => {
        if (selection.kind !== "layer") {
          return;
        }
        const scale = healthyNumber(raw, HEALTHY_SCALE);
        smash = part === "attn"
          ? setAttnScale(currentSmash(), selection.layer, scale)
          : setMlpScale(currentSmash(), selection.layer, scale);
        const input = inspectorEl.querySelector<HTMLInputElement>(`[data-scale="${part}"]`);
        if (input && input.value !== String(scale) && document.activeElement !== input) {
          input.value = String(scale);
        }
        refreshLooks();
        markChanged(`[data-scale="${part}"]`, scale !== HEALTHY_SCALE);
        refreshScaleReset(part, scale);
        refreshLayerActions();
        syncRunButtons();
        syncClearAll();
      },
      onSkip: (part, skip) => {
        if (part === "final_norm") {
          smash = setFinalSkip(currentSmash(), skip);
        } else if (selection.kind === "layer" && part === "attn_norm") {
          smash = setAttnSkip(currentSmash(), selection.layer, skip);
        } else if (selection.kind === "layer" && part === "mlp_norm") {
          smash = setMlpSkip(currentSmash(), selection.layer, skip);
        } else if (selection.kind === "layer" && (part === "wire_attn" || part === "wire_mlp")) {
          smash = setWireOff(currentSmash(), selection.layer, part, skip);
        }
        draw();
      },
      onBan: (key, on) => {
        smash = setBan(currentSmash(), key, on);
        draw();
      },
      onBanWords: (words) => {
        smash = setBan(currentSmash(), "words", words);
        refreshLooks();
        markChanged("[data-words]", banWords(words).length > 0);
        refreshBanHeading();
        refreshHeadActions();
        syncRunButtons();
        syncClearAll();
      },
      onNthBest: (raw) => {
        const nthBest = healthyNumber(raw, HEALTHY_NTH_BEST);
        smash = setNthBest(currentSmash(), nthBest);
        refreshLooks();
        markChanged("[data-nth]", nthBest !== HEALTHY_NTH_BEST);
        inspectorEl.querySelector("[data-nth]")?.closest("fieldset")?.classList.toggle(
          "changed",
          nthBest !== HEALTHY_NTH_BEST,
        );
        refreshHeadActions();
        syncRunButtons();
        syncClearAll();
      },
    },
  );
}

function refreshLooks(): void {
  const pageSmash = currentSmash();
  drawLlmStack(llmStackEl, pageSmash, selection, choose);
  refreshInspectorLooks(inspectorEl, pageSmash, selection);
}

function markChanged(selector: string, changed: boolean): void {
  const host = inspectorEl.querySelector(selector)?.closest("label, .scale-row");
  host?.classList.toggle("changed", changed);
}

function refreshScaleReset(part: "attn" | "mlp", scale: number): void {
  const reset = inspectorEl.querySelector<HTMLButtonElement>(`[data-reset-scale="${part}"]`);
  if (reset) {
    reset.hidden = scale === HEALTHY_SCALE;
  }
}

function refreshLayerActions(): void {
  if (selection.kind !== "layer") {
    return;
  }
  const mute = inspectorEl.querySelector<HTMLButtonElement>("[data-mute]");
  const reset = inspectorEl.querySelector<HTMLButtonElement>("[data-reset]");
  const pageSmash = currentSmash();
  if (mute) {
    mute.disabled = layerMuted(pageSmash, selection.layer);
  }
  if (reset) {
    reset.disabled = layerHealthy(pageSmash, selection.layer);
  }
}

function refreshBanHeading(): void {
  const fieldset = inspectorEl.querySelector("[data-words]")?.closest("fieldset");
  if (!fieldset) {
    return;
  }
  fieldset.classList.toggle("changed", bansActive(currentSmash().bans));
}

function refreshHeadActions(): void {
  if (selection.kind !== "head") {
    return;
  }
  const eos = inspectorEl.querySelector<HTMLButtonElement>("[data-ban-eos]");
  const second = inspectorEl.querySelector<HTMLButtonElement>("[data-second]");
  const reset = inspectorEl.querySelector<HTMLButtonElement>("[data-reset]");
  const pageSmash = currentSmash();
  if (eos) {
    eos.disabled = pageSmash.bans.eos;
  }
  if (second) {
    second.disabled = pageSmash.nthBest === 2;
  }
  if (reset) {
    reset.disabled = headHealthy(pageSmash);
  }
}

function choose(next: Selection): void {
  selection = next;
  draw();
  // Same phone breakpoint as style.css.
  if (window.matchMedia("(max-width: 767px)").matches) {
    inspectorEl.scrollIntoView({ block: "nearest" });
  }
}

async function runRandomSmash(): Promise<void> {
  if (!canRun()) {
    return;
  }
  randomClicks += 1;
  const next = applyRandomSmash(currentSmash(), randomClicks);
  smash = next.smash;
  selection = next.selection;
  draw();
  await runOutputs();
}

async function runSmash(): Promise<void> {
  if (!canRun() || isHealthy(currentSmash())) {
    return;
  }
  await runOutputs();
}

async function runOutputs(): Promise<void> {
  if (!tokenizer || !config) {
    return;
  }
  running = true;
  syncRunButtons();
  syncClearAll();
  setStatus("Running...");
  try {
    await ensureHealthyOutput();
    await writeGenerated(smashedOutputEl, smashedStatsEl, currentSmash());
    setStatus("Ready");
  } catch (error) {
    showError(error);
  } finally {
    running = false;
    syncRunButtons();
    syncClearAll();
  }
}

async function ensureHealthyOutput(): Promise<void> {
  const prompt = promptEl.value;
  if (
    healthyAnswer &&
    healthyAnswer.prompt === prompt &&
    healthyAnswer.maxNewTokens === maxNewTokens &&
    healthyAnswer.text !== ""
  ) {
    showText(outputEl, healthyAnswer.text);
    return;
  }
  const text = await writeGenerated(
    outputEl,
    healthyStatsEl,
    healthySmash(currentSmash().attnScale.length),
  );
  healthyAnswer = { prompt, maxNewTokens, text };
}

async function writeGenerated(
  box: HTMLDivElement,
  statsEl: HTMLParagraphElement,
  runSmashState: Smash,
): Promise<string> {
  if (!tokenizer || !config) {
    return "";
  }
  showText(box, "");
  statsEl.textContent = "";
  const started = performance.now();
  const text = await model.generate(
    tokenizer,
    promptEl.value,
    packFeeds(runSmashState),
    {
      banned: bannedTokenIds(tokenizer.banLists, runSmashState.bans, config.eosTokenIds),
      nthBest: runSmashState.nthBest,
    },
    (partial, tokens) => {
      showText(box, partial);
      writeStats(statsEl, tokens, started);
    },
    maxNewTokens,
  );
  showText(box, text);
  return text;
}

function writeStats(statsEl: HTMLParagraphElement, tokens: number, started: number): void {
  const seconds = Math.max((performance.now() - started) / 1000, 0.001);
  statsEl.innerHTML = statsLabel(tokens, tokens / seconds, tokens >= maxNewTokens);
}

function openSettingsFromStats(event: Event): void {
  if ((event.target as HTMLElement).closest("[data-open-settings]")) {
    settingsDialogEl.showModal();
  }
}

function canRun(): boolean {
  return modelReady && !running && promptEl.value.trim() !== "";
}

function syncRunButtons(): void {
  const ready = canRun();
  const healthy = smash === null || isHealthy(smash);
  randomSmashEl.disabled = !ready;
  smashEl.disabled = !ready || healthy;
}

function syncClearAll(): void {
  const count = smash === null ? 0 : smashCount(smash);
  clearAllEl.disabled = running || count === 0;
  clearAllEl.textContent = count > 0 ? `Clear all (${count})` : "Clear all";
}

function clearAll(): void {
  if (running || !config) {
    return;
  }
  smash = healthySmash(config.numLayers);
  showEmpty(smashedOutputEl, SMASHED_EMPTY);
  smashedStatsEl.textContent = "";
  draw();
}

function setStatus(text: string): void {
  statusEl.textContent = text;
  statusEl.title = "";
  statusEl.classList.remove("error");
  errorDetailsEl.hidden = true;
}

function showError(error: unknown): void {
  console.error(error);
  const message = error instanceof Error ? error.message : String(error);
  const stack = error instanceof Error && error.stack ? error.stack : message;
  errorBodyEl.textContent = stack;
  statusEl.textContent = message;
  statusEl.title = message;
  statusEl.classList.add("error");
  errorDetailsEl.hidden = false;
}

function currentSmash(): Smash {
  if (!smash) {
    throw new Error("Smash state is not ready.");
  }
  return smash;
}

function clampMaxTokens(raw: string): number {
  const value = healthyNumber(raw, MAX_NEW_TOKENS);
  return Math.min(2048, Math.max(1, Math.round(value)));
}

async function start(): Promise<void> {
  try {
    setStatus("Loading model files...");
    config = await loadModelConfig();
    smash = healthySmash(config.numLayers);
    tokenizer = await loadTokenizer(config);
    draw();
    await model.load(config, (text) => {
      setStatus(text === "Model ready." ? "Ready" : "Loading model...");
    });
    modelReady = true;
    syncRunButtons();
    setStatus("Ready");
  } catch (error) {
    showError(error);
  }
}

showEmpty(outputEl, HEALTHY_EMPTY);
showEmpty(smashedOutputEl, SMASHED_EMPTY);
void start();
