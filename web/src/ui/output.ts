export const HEALTHY_EMPTY = "Hit Random smash to see the baseline answer.";
export const HEALTHY_EMPTY_FIRST = "Hit Random smash to see the baseline answer. First run downloads the model.";
export const SMASHED_EMPTY = "Apply a smash or hit Random smash to compare";

export function healthyEmpty(needsDownload: boolean): string {
  if (needsDownload) {
    return HEALTHY_EMPTY_FIRST;
  }
  return HEALTHY_EMPTY;
}

const NEAR_BOTTOM_PX = 32;

export function statsLabel(tokens: number, tokPerSec: number, maxed: boolean): string {
  const speed = `${tokPerSec.toFixed(1)} tok/s`;
  const count = `${tokens} tok`;
  if (!maxed) {
    return `${speed} · ${count}`;
  }
  return `${speed} · ${count} <button type="button" class="text-trigger" data-open-settings title="Open Settings to raise Max new tokens" data-tooltip-placement="left">(max)</button>`;
}

export function formatAnswer(
  text: string,
  ids: readonly number[],
  showTokenIds: boolean,
): string {
  if (!showTokenIds) {
    return text;
  }
  return `${text}\n\nToken IDs: [${ids.join(", ")}]`;
}

export function showEmpty(box: HTMLElement, text: string): void {
  box.textContent = text;
  box.classList.add("placeholder");
}

export function showText(box: HTMLElement, text: string): void {
  const follow = nearBottom(box);
  const top = box.scrollTop;
  box.textContent = text;
  box.classList.remove("placeholder");
  if (follow) {
    box.scrollTop = box.scrollHeight;
    return;
  }
  box.scrollTop = top;
}

function nearBottom(box: HTMLElement): boolean {
  const gap = box.scrollHeight - box.scrollTop - box.clientHeight;
  return gap <= NEAR_BOTTOM_PX;
}
