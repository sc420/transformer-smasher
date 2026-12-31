import { healthyNumber } from "./state";

export const DEFAULT_MAX_NEW_TOKENS = 256;
export const MIN_MAX_NEW_TOKENS = 1;
export const MAX_MAX_NEW_TOKENS = 2048;

export type Settings = {
  maxNewTokens: number;
  showTokenIds: boolean;
};

export function defaultSettings(): Settings {
  return {
    maxNewTokens: DEFAULT_MAX_NEW_TOKENS,
    showTokenIds: false,
  };
}

export function clampMaxNewTokens(raw: string): number {
  const value = healthyNumber(raw, DEFAULT_MAX_NEW_TOKENS);
  return Math.min(MAX_MAX_NEW_TOKENS, Math.max(MIN_MAX_NEW_TOKENS, Math.round(value)));
}
