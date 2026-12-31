import type { BuiltinModel } from "./model/model_list";

export type ModelDirs = {
  onnxDir: string;
  tokenizerDir: string;
};

export function modelDirs(
  model: BuiltinModel,
  source: string | undefined = import.meta.env.VITE_MODEL_SOURCE,
): ModelDirs {
  const resolved = source ?? "hf";
  if (resolved === "hf") {
    const root = `https://huggingface.co/${model.hubRepo}/resolve/main`;
    return {
      onnxDir: `${root}/onnxruntime-genai`,
      tokenizerDir: root,
    };
  }
  if (resolved === "local") {
    const root = `${import.meta.env.BASE_URL}models/${model.folder}`;
    return {
      onnxDir: `${root}/onnxruntime-genai`,
      tokenizerDir: `${root}/huggingface`,
    };
  }
  throw new Error(`VITE_MODEL_SOURCE must be hf or local, got ${resolved}`);
}
