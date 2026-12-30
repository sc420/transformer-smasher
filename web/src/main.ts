import { healthySmashFeeds, muteAttnLayer, type SmashFeeds } from "./model/feeds";
import { loadModelConfig } from "./model/config";
import { MAX_NEW_TOKENS, SmashModel } from "./model";
import { BASELINE_PROMPTS, DEFAULT_PROMPT } from "./prompts";
import { loadTokenizer, type ChatTokenizer } from "./tokenizer";

const app = document.querySelector<HTMLElement>("#app");
if (!app) {
  throw new Error("Missing #app");
}

app.innerHTML = `
  <h1>Transformer smasher prototype</h1>
  <p>Each run stops after ${MAX_NEW_TOKENS} new tokens.</p>
  <p id="status">Starting...</p>
  <label for="preset">Baseline question</label>
  <select id="preset"></select>
  <label for="prompt">Prompt</label>
  <textarea id="prompt"></textarea>
  <div class="row">
    <button id="run" type="button" disabled>Run</button>
    <button id="smash" type="button" disabled>Smash</button>
  </div>
  <div id="output"></div>
`;

const statusEl = document.querySelector<HTMLParagraphElement>("#status")!;
const presetEl = document.querySelector<HTMLSelectElement>("#preset")!;
const promptEl = document.querySelector<HTMLTextAreaElement>("#prompt")!;
const runEl = document.querySelector<HTMLButtonElement>("#run")!;
const smashEl = document.querySelector<HTMLButtonElement>("#smash")!;
const outputEl = document.querySelector<HTMLDivElement>("#output")!;

for (const prompt of BASELINE_PROMPTS) {
  const option = document.createElement("option");
  option.value = prompt;
  option.textContent = prompt;
  presetEl.append(option);
}
presetEl.value = DEFAULT_PROMPT;
promptEl.value = DEFAULT_PROMPT;

presetEl.addEventListener("change", () => {
  promptEl.value = presetEl.value;
});

const model = new SmashModel();
let tokenizer: ChatTokenizer | null = null;
let healthyFeeds: SmashFeeds | null = null;
let smashedFeeds: SmashFeeds | null = null;

function setBusy(busy: boolean): void {
  runEl.disabled = busy;
  smashEl.disabled = busy;
}

async function run(smash: SmashFeeds, label: string): Promise<void> {
  if (!tokenizer) {
    return;
  }
  setBusy(true);
  outputEl.textContent = "";
  statusEl.textContent = `${label}...`;
  try {
    const text = await model.generate(tokenizer, promptEl.value, smash, (partial) => {
      outputEl.textContent = partial;
    });
    outputEl.textContent = text;
    statusEl.textContent = `${label} done.`;
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    statusEl.textContent = message;
  } finally {
    setBusy(false);
  }
}

runEl.addEventListener("click", () => {
  if (healthyFeeds) {
    void run(healthyFeeds, "Healthy run");
  }
});
smashEl.addEventListener("click", () => {
  if (smashedFeeds) {
    void run(smashedFeeds, "Smash");
  }
});

async function start(): Promise<void> {
  try {
    statusEl.textContent = "Loading model files...";
    const config = await loadModelConfig();
    healthyFeeds = healthySmashFeeds(config.numLayers);
    smashedFeeds = muteAttnLayer(healthyFeeds, 0);
    tokenizer = await loadTokenizer(config);
    await model.load(config, (text) => {
      statusEl.textContent = text;
    });
    setBusy(false);
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    statusEl.textContent = message;
  }
}

void start();
