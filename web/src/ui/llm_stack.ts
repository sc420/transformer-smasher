import {
  embeddingLook,
  headLook,
  layerLook,
  selectEmbedding,
  selectHead,
  selectLayer,
  selectTokenizer,
  tokenizerLook,
  type Look,
  type Selection,
  type Smash,
} from "../state";
import { pillButton, readOnlyNode, stackRow } from "./graph";

export function drawLlmStack(
  root: HTMLElement,
  smash: Smash,
  selection: Selection,
  onSelect: (selection: Selection) => void,
): void {
  const top = root.scrollTop;
  const rows = [
    stackRow(
      pillButton("Tokenizer", tokenizerLook(smash), selection.kind === "tokenizer", "data-tokenizer"),
      undefined,
      "rail-start",
    ),
    stackRow(
      pillButton(
        "Token embedding",
        embeddingLook(smash),
        selection.kind === "embedding",
        "data-embedding",
      ),
    ),
  ];
  for (let layer = 0; layer < smash.attnScale.length; layer += 1) {
    rows.push(layerRow(layer, layerLook(smash, layer), isLayerSelected(selection, layer)));
  }
  rows.push(headRow(headLook(smash), selection.kind === "head"));
  rows.push(readOnlyNode("Next token", "Pick one token from the scores"));
  rows.push(readOnlyNode("Detokenizer", "Turn tokens back into text", "rail-end"));
  root.innerHTML = rows.join("");
  root.scrollTop = top;

  root.querySelector("[data-tokenizer]")?.addEventListener("click", () => {
    onSelect(selectTokenizer());
  });
  root.querySelector("[data-embedding]")?.addEventListener("click", () => {
    onSelect(selectEmbedding());
  });
  for (const button of root.querySelectorAll<HTMLButtonElement>("[data-layer]")) {
    button.addEventListener("click", () => {
      onSelect(selectLayer(Number(button.dataset.layer)));
    });
  }
  root.querySelector("[data-head]")?.addEventListener("click", () => {
    onSelect(selectHead());
  });
}

function layerRow(layer: number, look: Look, selected: boolean): string {
  return stackRow(pillButton(`Layer ${layer}`, look, selected, `data-layer="${layer}"`));
}

function headRow(look: Look, selected: boolean): string {
  return stackRow(pillButton("Final RMSNorm + LM head", look, selected, "data-head"));
}

function isLayerSelected(selection: Selection, layer: number): boolean {
  return selection.kind === "layer" && selection.layer === layer;
}
