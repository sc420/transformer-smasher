export const HEALTHY_EMPTY = "Hit Random smash to see the baseline answer";
export const SMASHED_EMPTY = "Apply a smash or hit Random smash to compare";

const NEAR_BOTTOM_PX = 32;

export function statsLabel(tokens: number, tokPerSec: number, maxed: boolean): string {
  const speed = `${tokPerSec.toFixed(1)} tok/s`;
  const count = `${tokens} tok`;
  if (!maxed) {
    return `${speed} · ${count}`;
  }
  return `${speed} · ${count} <button type="button" class="text-trigger" data-open-settings title="Open Settings to raise Max new tokens" data-tooltip-placement="left">(max)</button>`;
}

export function followIfNearBottom(box: HTMLElement): void {
  const gap = box.scrollHeight - box.scrollTop - box.clientHeight;
  if (gap <= NEAR_BOTTOM_PX) {
    box.scrollTop = box.scrollHeight;
  }
}

export function showEmpty(box: HTMLElement, text: string): void {
  box.textContent = text;
  box.classList.add("placeholder");
}

export function showText(box: HTMLElement, text: string): void {
  box.textContent = text;
  box.classList.remove("placeholder");
  followIfNearBottom(box);
}
