import type { Settings } from "../settings";

export type SettingsPanel = {
  dialog: HTMLDialogElement;
  maxTokens: HTMLInputElement;
  showTokenIds: HTMLInputElement;
  reset: HTMLButtonElement;
  clearCache: HTMLButtonElement;
};

export function settingsPanel(): SettingsPanel {
  return {
    dialog: document.querySelector<HTMLDialogElement>("#settings-dialog")!,
    maxTokens: document.querySelector<HTMLInputElement>("#max-tokens")!,
    showTokenIds: document.querySelector<HTMLInputElement>("#show-token-ids")!,
    reset: document.querySelector<HTMLButtonElement>("#reset-settings")!,
    clearCache: document.querySelector<HTMLButtonElement>("#clear-cache")!,
  };
}

export function fillSettings(
  panel: SettingsPanel,
  settings: Settings,
  cacheEmpty: boolean,
): void {
  panel.maxTokens.value = String(settings.maxNewTokens);
  panel.showTokenIds.checked = settings.showTokenIds;
  panel.clearCache.disabled = cacheEmpty;
}
