import { defineConfig } from "vite";

const crossOriginHeaders = {
  // onnxruntime-web WebGPU needs these for threaded WASM.
  "Cross-Origin-Opener-Policy": "same-origin",
  "Cross-Origin-Embedder-Policy": "require-corp",
};

export default defineConfig(({ mode }) => ({
  // Project Pages live at /<repo>/. Keep `/` for local `npm run dev`.
  base: mode === "production" ? "/transformer-smasher/" : "/",
  server: {
    headers: crossOriginHeaders,
  },
  preview: {
    headers: crossOriginHeaders,
  },
}));
