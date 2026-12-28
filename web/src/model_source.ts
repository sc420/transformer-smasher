const HF_REPO = "https://huggingface.co/sc420/Llama-3.2-1B-smasher-onnx/resolve/main";
const LOCAL_ROOT = `${import.meta.env.BASE_URL}models/Llama-3.2-1B-Instruct`;

export type ModelDirs = {
  onnxDir: string;
  tokenizerDir: string;
};

export function modelDirs(
  source: string | undefined = import.meta.env.VITE_MODEL_SOURCE,
): ModelDirs {
  const resolved = source ?? "hf";
  if (resolved === "hf") {
    return {
      onnxDir: `${HF_REPO}/onnxruntime-genai`,
      tokenizerDir: HF_REPO,
    };
  }
  if (resolved === "local") {
    return {
      onnxDir: `${LOCAL_ROOT}/onnxruntime-genai`,
      tokenizerDir: `${LOCAL_ROOT}/huggingface`,
    };
  }
  throw new Error(`VITE_MODEL_SOURCE must be hf or local, got ${resolved}`);
}

export const MODEL_DIRS = modelDirs();
