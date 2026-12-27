import { defineConfig } from "vite";

const crossOriginHeaders = {
  // onnxruntime-web WebGPU needs these for threaded WASM.
  "Cross-Origin-Opener-Policy": "same-origin",
  "Cross-Origin-Embedder-Policy": "require-corp",
};

export default defineConfig({
  server: {
    headers: crossOriginHeaders,
  },
  preview: {
    headers: crossOriginHeaders,
  },
});
