import { resolve } from 'path';
import { defineConfig } from 'vite';

export default defineConfig({
  optimizeDeps: {
    // onnxruntime-web resolves its .wasm via `new URL(..., import.meta.url)`.
    // Pre-bundling breaks that resolution in dev, so exclude it.
    exclude: ['onnxruntime-web', '@mujoco/mujoco'],
  },
  build: {
    target: 'esnext',
    rollupOptions: {
      input: resolve(__dirname, 'unitree-go2-sim.html'),
    },
  },
});
