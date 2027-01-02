import "@knadh/oat/oat.min.css";
import "@knadh/oat/oat.min.js";
import "./style.css";
import { loadModelConfig, type ModelConfig } from "./model/config";
import { cacheHasModel, cacheIsEmpty, clearModelCache } from "./model/cache";
import {
  defaultModel,
  getModel,
  MODELS,
  type BuiltinModel,
} from "./model/model_list";
import { SmashModel } from "./model/session";
import { modelDirs, type ModelDirs } from "./model/source";
import { BASELINE_PROMPTS, DEFAULT_PROMPT } from "./prompts";
import {
  clampMaxNewTokens,
  defaultSettings,
  type Settings,
} from "./settings";
import {
  bansActive,
  embeddingHealthy,
  headHealthy,
  healthyNumber,
  healthySmash,
  HEALTHY_NTH_BEST,
  HEALTHY_SCALE,
  isHealthy,
  layerHealthy,
  layerMuted,
  muteLayer,
  packFeeds,
  pickSecondBest,
  resetEmbedding,
  resetHead,
  resetLayer,
  resetTokenizer,
  selectLayer,
  setAttnScale,
  setAttnSkip,
  setBan,
  setEmbedScale,
  setFinalSkip,
  setMlpScale,
  setMlpSkip,
  setNthBest,
  setReverseTokens,
  setSplitChars,
  setWireOff,
  smashCount,
  tokenizerHealthy,
  type Selection,
  type Smash,
} from "./state";
import { applyRandomSmash } from "./random_smash";
import { banWords, bannedTokenIds, loadTokenizer, type ChatTokenizer } from "./model/tokenizer";
import { drawInspector, refreshInspectorLooks } from "./ui/inspector";
import {
  formatAnswer,
  healthyEmpty,
  showEmpty,
  showText,
  statsLabel,
  HEALTHY_EMPTY_FIRST,
  SMASHED_EMPTY,
} from "./ui/output";
import { fillSettings, settingsPanel } from "./ui/settings";
import { drawLlmStack } from "./ui/llm_stack";

const statusEl = document.querySelector<HTMLParagraphElement>("#status")!;
const statusTextEl = document.querySelector<HTMLSpanElement>("#status-text")!;
const errorDetailsEl = document.querySelector<HTMLButtonElement>("#error-details")!;
const errorDialogEl = document.querySelector<HTMLDialogElement>("#error-dialog")!;
const errorBodyEl = document.querySelector<HTMLPreElement>("#error-body")!;
const settingsEl = document.querySelector<HTMLButtonElement>("#settings")!;
const settingsUi = settingsPanel();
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
const modelPickerEl = document.querySelector<HTMLSelectElement>("#model-picker")!;

type ShownAnswer = {
  text: string;
  ids: number[];
};

type HealthyAnswer = ShownAnswer & {
  prompt: string;
  maxNewTokens: number;
};

for (const prompt of BASELINE_PROMPTS) {
  const item = document.createElement("button");
  item.type = "button";
  item.className = "ghost";
  item.setAttribute("role", "menuitem");
  item.textContent = prompt;
  item.addEventListener("click", () => {
    promptEl.value = prompt;
    presetMenuEl.hidePopover();
    abortAndClearOutputs();
    draw();
  });
  presetMenuEl.append(item);
}
promptEl.value = DEFAULT_PROMPT;

const model = new SmashModel();
const webgpuOk = Boolean(navigator.gpu);
const phone = window.matchMedia("(max-width: 767px)").matches;
let currentModel: BuiltinModel = defaultModel(phone);
let currentDirs: ModelDirs = modelDirs(currentModel);
let tokenizer: ChatTokenizer | null = null;
let config: ModelConfig | null = null;
let smash: Smash | null = null;
let selection: Selection = selectLayer(0);
let settings: Settings = defaultSettings();
let randomClicks = 0;
let running = false;
let runKind: "random" | "smash" | null = null;
let runId = 0;
let abort: AbortController | null = null;
let cacheEmpty = true;
let currentModelCached = false;
let healthyAnswer: HealthyAnswer | null = null;
let healthyShown: ShownAnswer | null = null;
let smashedShown: ShownAnswer | null = null;

fillModelPicker();
modelPickerEl.addEventListener("change", () => {
  void switchModel(modelPickerEl.value);
});
promptEl.addEventListener("input", () => {
  abortAndClearOutputs();
  draw();
});
promptEl.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
    event.preventDefault();
    if (!running) {
      smashEl.click();
    }
  }
});
randomSmashEl.addEventListener("click", () => {
  if (running && runKind === "random") {
    stopRun();
    return;
  }
  void runRandomSmash();
});
smashEl.addEventListener("click", () => {
  if (running && runKind === "smash") {
    stopRun();
    return;
  }
  void runSmash();
});
clearAllEl.addEventListener("click", () => {
  clearAll();
});
settingsEl.addEventListener("click", () => {
  fillSettings(settingsUi, settings, cacheEmpty);
  settingsUi.dialog.showModal();
});
settingsUi.maxTokens.addEventListener("change", () => {
  settings.maxNewTokens = clampMaxNewTokens(settingsUi.maxTokens.value);
  settingsUi.maxTokens.value = String(settings.maxNewTokens);
  abortAndClearOutputs();
});
settingsUi.showTokenIds.addEventListener("change", () => {
  settings.showTokenIds = settingsUi.showTokenIds.checked;
  redrawAnswers();
});
settingsUi.reset.addEventListener("click", () => {
  settings = defaultSettings();
  fillSettings(settingsUi, settings, cacheEmpty);
  abortAndClearOutputs();
});
settingsUi.clearCache.addEventListener("click", () => {
  void clearDownloadedModels();
});
errorDetailsEl.addEventListener("click", () => {
  errorDialogEl.showModal();
});
healthyStatsEl.addEventListener("click", openSettingsFromStats);
smashedStatsEl.addEventListener("click", openSettingsFromStats);
for (const dialog of document.querySelectorAll<HTMLDialogElement>("dialog")) {
  dialog.querySelector(".dialog-close")?.addEventListener("click", () => {
    dialog.close();
  });
}
document.addEventListener("keydown", (event) => {
  if (event.key !== "Escape") {
    return;
  }
  for (const dialog of document.querySelectorAll<HTMLDialogElement>("dialog[open]")) {
    dialog.close();
  }
});

function clearPageOnModelSwitch(): void {
  llmStackEl.replaceChildren();
  inspectorEl.replaceChildren();
  syncRunButtons();
  syncClearAll();
}

function draw(): void {
  if (!config || !tokenizer || !smash) {
    clearPageOnModelSwitch();
    return;
  }
  syncRunButtons();
  syncClearAll();
  drawLlmStack(llmStackEl, smash, selection, openFromStack);
  drawInspector(
    inspectorEl,
    {
      smash,
      selection,
      tokenCount: tokenizer.encodePrompt(promptEl.value, {
        splitChars: smash.splitChars,
        reverseTokens: smash.reverseTokens,
      }).length,
      width: config.hiddenSize,
      vocab: config.vocabSize,
      locked: running,
    },
    {
      onSelect: choose,
      onReset: () => {
        if (running) {
          return;
        }
        if (selection.kind === "tokenizer") {
          smash = resetTokenizer(currentSmash());
        } else if (selection.kind === "embedding") {
          smash = resetEmbedding(currentSmash());
        } else if (selection.kind === "layer") {
          smash = resetLayer(currentSmash(), selection.layer);
        } else if (selection.kind === "head") {
          smash = resetHead(currentSmash());
        }
        draw();
      },
      onSplitChars: (on) => {
        if (running) {
          return;
        }
        smash = setSplitChars(currentSmash(), on);
        draw();
      },
      onReverseTokens: (on) => {
        if (running) {
          return;
        }
        smash = setReverseTokens(currentSmash(), on);
        draw();
      },
      onScale: (part, raw) => {
        if (running) {
          return;
        }
        const scale = healthyNumber(raw, HEALTHY_SCALE);
        if (part === "embed") {
          if (selection.kind !== "embedding") {
            return;
          }
          smash = setEmbedScale(currentSmash(), scale);
        } else if (selection.kind === "layer") {
          smash = part === "attn"
            ? setAttnScale(currentSmash(), selection.layer, scale)
            : setMlpScale(currentSmash(), selection.layer, scale);
        } else {
          return;
        }
        const input = inspectorEl.querySelector<HTMLInputElement>(`[data-scale="${part}"]`);
        if (input && input.value !== String(scale) && document.activeElement !== input) {
          input.value = String(scale);
        }
        refreshLooks();
        markChanged(`[data-scale="${part}"]`, scale !== HEALTHY_SCALE);
        refreshScaleReset(part, scale);
        refreshLayerActions();
        refreshSoloActions();
        syncRunButtons();
        syncClearAll();
      },
      onMuteLayer: () => {
        if (running || selection.kind !== "layer") {
          return;
        }
        smash = muteLayer(currentSmash(), selection.layer);
        draw();
      },
      onSkip: (part, skip) => {
        if (running) {
          return;
        }
        if (selection.kind === "layer" && part === "attn_norm") {
          smash = setAttnSkip(currentSmash(), selection.layer, skip);
        } else if (selection.kind === "layer" && part === "mlp_norm") {
          smash = setMlpSkip(currentSmash(), selection.layer, skip);
        } else if (selection.kind === "layer" && (part === "wire_attn" || part === "wire_mlp")) {
          smash = setWireOff(currentSmash(), selection.layer, part, skip);
        } else if (part === "final_norm") {
          smash = setFinalSkip(currentSmash(), skip);
        }
        draw();
      },
      onBanEos: () => {
        if (running) {
          return;
        }
        selection = { kind: "head", part: "lm_head" };
        smash = setBan(currentSmash(), "eos", true);
        draw();
      },
      onPickSecondBest: () => {
        if (running) {
          return;
        }
        selection = { kind: "head", part: "lm_head" };
        smash = pickSecondBest(currentSmash());
        draw();
      },
      onBan: (key, on) => {
        if (running) {
          return;
        }
        smash = setBan(currentSmash(), key, on);
        draw();
      },
      onBanWords: (words) => {
        if (running) {
          return;
        }
        smash = setBan(currentSmash(), "words", words);
        refreshLooks();
        markChanged("[data-words]", banWords(words).length > 0);
        refreshBanHeading();
        refreshHeadActions();
        syncRunButtons();
        syncClearAll();
      },
      onNthBest: (raw) => {
        if (running) {
          return;
        }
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
  drawLlmStack(llmStackEl, pageSmash, selection, openFromStack);
  refreshInspectorLooks(inspectorEl, pageSmash, selection);
}

function markChanged(selector: string, changed: boolean): void {
  const host = inspectorEl.querySelector(selector)?.closest("label, .scale-row");
  host?.classList.toggle("changed", changed);
}

function refreshScaleReset(part: "embed" | "attn" | "mlp", scale: number): void {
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

function refreshSoloActions(): void {
  if (selection.kind !== "tokenizer" && selection.kind !== "embedding") {
    return;
  }
  const reset = inspectorEl.querySelector<HTMLButtonElement>("[data-reset]");
  if (!reset) {
    return;
  }
  const pageSmash = currentSmash();
  reset.disabled = selection.kind === "tokenizer"
    ? tokenizerHealthy(pageSmash)
    : embeddingHealthy(pageSmash);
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
  if (!smash) {
    return;
  }

  selection = next;
  draw();
}

function openFromStack(next: Selection): void {
  choose(next);
  // Same phone breakpoint as style.css. Stack sits above the inspector.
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
  await runOutputs("random");
}

async function runSmash(): Promise<void> {
  if (!canRun() || isHealthy(currentSmash())) {
    return;
  }
  await runOutputs("smash");
}

async function runOutputs(kind: "random" | "smash"): Promise<void> {
  if (!tokenizer || !config) {
    return;
  }
  const id = beginRun(kind);
  const runSmash = currentSmash();
  try {
    await ensureLoadedModel(id);
    if (!isCurrent(id)) {
      return;
    }
    setStatus("Running...");
    const healthy = await ensureHealthyOutput(id);
    if (!isCurrent(id) || healthy.stopped) {
      return;
    }
    const smashed = await writeGenerated(
      smashedOutputEl,
      smashedStatsEl,
      runSmash,
      id,
    );
    if (!isCurrent(id)) {
      return;
    }
    smashedShown = { text: smashed.text, ids: smashed.ids };
    if (!smashed.stopped) {
      setStatus("Ready");
    }
  } catch (error) {
    if (isCurrent(id) && !isAbort(error)) {
      showError(error);
    }
  } finally {
    if (isCurrent(id)) {
      endRun();
    }
  }
}

async function ensureLoadedModel(id: number): Promise<void> {
  if (!config || model.loaded) {
    return;
  }
  await model.load(config, currentDirs.onnxDir, setStatus, abort?.signal);
  if (!isCurrent(id)) {
    return;
  }
  cacheEmpty = await cacheIsEmpty();
  currentModelCached = await cacheHasModel(currentDirs.onnxDir);
  fillSettings(settingsUi, settings, cacheEmpty);
}

async function ensureHealthyOutput(id: number): Promise<{ stopped: boolean }> {
  const prompt = promptEl.value;
  if (
    healthyAnswer &&
    healthyAnswer.prompt === prompt &&
    healthyAnswer.maxNewTokens === settings.maxNewTokens
  ) {
    healthyShown = { text: healthyAnswer.text, ids: healthyAnswer.ids };
    showAnswer(outputEl, healthyShown);
    return { stopped: false };
  }
  const result = await writeGenerated(
    outputEl,
    healthyStatsEl,
    healthySmash(currentSmash().attnScale.length),
    id,
  );
  if (!isCurrent(id)) {
    return { stopped: true };
  }
  healthyShown = { text: result.text, ids: result.ids };
  if (!result.stopped && result.text !== "") {
    healthyAnswer = {
      prompt,
      maxNewTokens: settings.maxNewTokens,
      text: result.text,
      ids: result.ids,
    };
  }
  return { stopped: result.stopped };
}

async function writeGenerated(
  box: HTMLDivElement,
  statsEl: HTMLParagraphElement,
  runSmashState: Smash,
  id: number,
): Promise<{ text: string; ids: number[]; stopped: boolean }> {
  if (!tokenizer || !config) {
    return { text: "", ids: [], stopped: true };
  }
  showText(box, "");
  statsEl.textContent = "";
  const started = performance.now();
  const result = await model.generate(
    tokenizer,
    promptEl.value,
    packFeeds(runSmashState),
    {
      banned: bannedTokenIds(tokenizer.banLists, runSmashState.bans, config.eosTokenIds),
      nthBest: runSmashState.nthBest,
    },
    {
      splitChars: runSmashState.splitChars,
      reverseTokens: runSmashState.reverseTokens,
    },
    (partial, tokens, ids) => {
      if (!isCurrent(id)) {
        return;
      }
      const shown = { text: partial, ids: [...ids] };
      rememberShown(box, shown);
      showAnswer(box, shown);
      writeStats(statsEl, tokens, started);
    },
    settings.maxNewTokens,
    abort?.signal,
  );
  if (isCurrent(id)) {
    const shown = { text: result.text, ids: result.ids };
    rememberShown(box, shown);
    showAnswer(box, shown);
  }
  return result;
}

function rememberShown(box: HTMLDivElement, answer: ShownAnswer): void {
  if (box === outputEl) {
    healthyShown = answer;
    return;
  }
  smashedShown = answer;
}

function showAnswer(box: HTMLDivElement, answer: ShownAnswer): void {
  showText(box, formatAnswer(answer.text, answer.ids, settings.showTokenIds));
}

function redrawAnswers(): void {
  if (healthyShown) {
    showAnswer(outputEl, healthyShown);
  }
  if (smashedShown) {
    showAnswer(smashedOutputEl, smashedShown);
  }
}

function writeStats(statsEl: HTMLParagraphElement, tokens: number, started: number): void {
  const seconds = Math.max((performance.now() - started) / 1000, 0.001);
  statsEl.innerHTML = statsLabel(tokens, tokens / seconds, tokens >= settings.maxNewTokens);
}

function openSettingsFromStats(event: Event): void {
  if ((event.target as HTMLElement).closest("[data-open-settings]")) {
    fillSettings(settingsUi, settings, cacheEmpty);
    settingsUi.dialog.showModal();
  }
}

function canRun(): boolean {
  return webgpuOk && Boolean(config && tokenizer && smash) && !running && promptEl.value.trim() !== "";
}

function syncRunButtons(): void {
  const ready = canRun();
  const healthy = smash === null || isHealthy(smash);
  if (running && runKind === "random") {
    randomSmashEl.disabled = false;
    randomSmashEl.textContent = "Stop";
    smashEl.disabled = true;
    smashEl.textContent = "Smash";
    return;
  }
  if (running && runKind === "smash") {
    smashEl.disabled = false;
    smashEl.textContent = "Stop";
    randomSmashEl.disabled = true;
    randomSmashEl.textContent = "Random smash";
    return;
  }
  randomSmashEl.textContent = "Random smash";
  smashEl.textContent = "Smash";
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
  smashedShown = null;
  showEmpty(smashedOutputEl, SMASHED_EMPTY);
  smashedStatsEl.textContent = "";
  draw();
}

function clearOutputs(): void {
  healthyAnswer = null;
  healthyShown = null;
  smashedShown = null;
  showEmpty(outputEl, healthyEmptyText());
  showEmpty(smashedOutputEl, SMASHED_EMPTY);
  healthyStatsEl.textContent = "";
  smashedStatsEl.textContent = "";
}

function abortAndClearOutputs(): void {
  if (running) {
    invalidateRun();
    endRun();
    setStatus("Ready");
  }
  clearOutputs();
}

function beginRun(kind: "random" | "smash"): number {
  invalidateRun();
  abort = new AbortController();
  running = true;
  runKind = kind;
  setStatus(model.loaded ? "Running..." : "Starting...");
  draw();
  return runId;
}

function stopRun(): void {
  if (!running) {
    return;
  }
  invalidateRun();
  endRun();
  setStatus("Ready");
  refreshHealthyEmpty();
}

function invalidateRun(): void {
  abort?.abort();
  abort = null;
  runId += 1;
}

function endRun(): void {
  running = false;
  runKind = null;
  abort = null;
  draw();
}

function isCurrent(id: number): boolean {
  return id === runId;
}

function isAbort(error: unknown): boolean {
  return error instanceof DOMException && error.name === "AbortError";
}

async function clearDownloadedModels(): Promise<void> {
  await clearModelCache();
  cacheEmpty = true;
  currentModelCached = false;
  fillSettings(settingsUi, settings, cacheEmpty);
  setStatus("Cache cleared");
  refreshHealthyEmpty();
}

function setStatus(text: string): void {
  statusTextEl.textContent = text;
  statusEl.title = "";
  statusEl.classList.remove("error");
  setStatusBusy(statusBusy(text));
  errorDetailsEl.hidden = true;
}

function showError(error: unknown): void {
  console.error(error);
  const message = error instanceof Error ? error.message : String(error);
  const stack = error instanceof Error && error.stack ? error.stack : message;
  errorBodyEl.textContent = stack;
  statusTextEl.textContent = message;
  statusEl.title = message;
  statusEl.classList.add("error");
  setStatusBusy(false);
  errorDetailsEl.hidden = false;
}

function statusBusy(text: string): boolean {
  return (
    text === "Starting..." ||
    text.startsWith("Downloading") ||
    text === "Creating the WebGPU session" ||
    text === "Running..."
  );
}

function setStatusBusy(busy: boolean): void {
  if (busy) {
    statusEl.setAttribute("aria-busy", "true");
    statusEl.setAttribute("data-spinner", "small");
    return;
  }
  statusEl.removeAttribute("aria-busy");
  statusEl.removeAttribute("data-spinner");
}

function needsModelDownload(): boolean {
  return !model.loaded && !currentModelCached;
}

function healthyEmptyText(): string {
  return healthyEmpty(needsModelDownload());
}

function refreshHealthyEmpty(): void {
  if (running || healthyShown !== null) {
    return;
  }
  showEmpty(outputEl, healthyEmptyText());
}

function currentSmash(): Smash {
  if (!smash) {
    throw new Error("Smash state is not ready.");
  }
  return smash;
}

function fillModelPicker(): void {
  modelPickerEl.replaceChildren();
  for (const item of MODELS) {
    const option = document.createElement("option");
    option.value = item.id;
    option.textContent = item.displayName;
    modelPickerEl.append(option);
  }
  modelPickerEl.value = currentModel.id;
}

async function switchModel(id: string): Promise<void> {
  const next = getModel(id);
  if (next.id === currentModel.id) {
    return;
  }

  if (running) {
    // Stop the old run without redrawing it or flashing Ready.
    invalidateRun();
    running = false;
    runKind = null;
    abort = null;
  }

  clearOutputs();

  // Point at the next model and drop the old page state.
  currentModel = next;
  currentDirs = modelDirs(next);
  tokenizer = null;
  config = null;
  smash = null;
  selection = selectLayer(0);
  randomClicks = 0;

  // Show Starting and clear the old stack.
  modelPickerEl.disabled = true;
  setStatus("Starting...");
  draw();

  // Free the old session, then load the new model files.
  try {
    await model.unload();
    await start();
  } catch (error) {
    showError(error);
    modelPickerEl.disabled = false;
    syncRunButtons();
  }
}

async function start(): Promise<void> {
  try {
    setStatus("Starting...");
    modelPickerEl.disabled = true;
    currentModelCached = await cacheHasModel(currentDirs.onnxDir);
    refreshHealthyEmpty();
    config = await loadModelConfig(currentDirs.tokenizerDir);
    smash = healthySmash(config.numLayers);
    tokenizer = await loadTokenizer(config, currentDirs.tokenizerDir);
    cacheEmpty = await cacheIsEmpty();
    currentModelCached = await cacheHasModel(currentDirs.onnxDir);
    fillSettings(settingsUi, settings, cacheEmpty);
    refreshHealthyEmpty();
    draw();
    modelPickerEl.disabled = false;
    if (!webgpuOk) {
      throw new Error("WebGPU is not available in this browser.");
    }
    setStatus("Ready");
  } catch (error) {
    showError(error);
    modelPickerEl.disabled = false;
    syncRunButtons();
  }
}

showEmpty(outputEl, HEALTHY_EMPTY_FIRST);
showEmpty(smashedOutputEl, SMASHED_EMPTY);
void start();
