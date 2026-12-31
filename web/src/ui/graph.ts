import type { Look } from "../state";

export function lookClass(look: Look, selected = false): string {
  return selected ? `${look} selected` : look;
}

export function pillButton(
  label: string,
  look: Look,
  selected: boolean,
  data: string,
): string {
  return `<button type="button" class="pill ${lookClass(look, selected)}" ${data}>${label}</button>`;
}

export function plusMark(): string {
  return `<span class="plus" aria-label="Add"></span>`;
}

export function rail(): string {
  return `<span class="rail"><span class="dot"></span></span>`;
}

export function stackRow(content: string, title?: string, extra = "", placement = ""): string {
  const tip = title ? ` title="${title}"` : "";
  const place = placement ? ` data-tooltip-placement="${placement}"` : "";
  const cls = extra ? `node ${extra}` : "node";
  return `<div class="${cls}"${tip}${place}>${rail()}${content}</div>`;
}

export function readOnlyNode(label: string, title: string, extra = ""): string {
  return stackRow(`<span class="node-label">${label}</span>`, title, extra, "right");
}
