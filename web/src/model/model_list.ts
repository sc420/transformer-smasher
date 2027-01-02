export type BuiltinModel = {
  id: string;
  displayName: string;
  folder: string;
  hubRepo: string;
  desktopDefault: boolean;
  phoneDefault: boolean;
};

export const MODELS: readonly BuiltinModel[] = [
  {
    id: "smollm2-360m",
    displayName: "SmolLM2 360M Instruct",
    folder: "SmolLM2-360M-Instruct",
    hubRepo: "sc420/SmolLM2-360M-smasher-onnx",
    desktopDefault: false,
    phoneDefault: true,
  },
  {
    id: "llama-1b",
    displayName: "Llama 3.2 1B Instruct",
    folder: "Llama-3.2-1B-Instruct",
    hubRepo: "sc420/Llama-3.2-1B-smasher-onnx",
    desktopDefault: true,
    phoneDefault: false,
  },
  {
    id: "qwen2.5-1.5b",
    displayName: "Qwen2.5 1.5B Instruct",
    folder: "Qwen2.5-1.5B-Instruct",
    hubRepo: "sc420/Qwen2.5-1.5B-smasher-onnx",
    desktopDefault: false,
    phoneDefault: false,
  },
  {
    id: "qwen2.5-3b",
    displayName: "Qwen2.5 3B Instruct",
    folder: "Qwen2.5-3B-Instruct",
    hubRepo: "sc420/Qwen2.5-3B-smasher-onnx",
    desktopDefault: false,
    phoneDefault: false,
  },
];

export function defaultModel(phone: boolean): BuiltinModel {
  const picked = MODELS.find((model) => (phone ? model.phoneDefault : model.desktopDefault));
  if (!picked) {
    throw new Error("Model list is missing a default.");
  }
  return picked;
}

export function getModel(modelId: string): BuiltinModel {
  const picked = MODELS.find((model) => model.id === modelId);
  if (!picked) {
    throw new Error(`Unknown model ${modelId}.`);
  }
  return picked;
}
