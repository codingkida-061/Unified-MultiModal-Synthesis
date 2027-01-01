import { defineConfig } from 'vite';

// These two headers let the browser use several CPU threads for the models.
const headers = {
  'Cross-Origin-Opener-Policy': 'same-origin',
  'Cross-Origin-Embedder-Policy': 'require-corp',
};

export default defineConfig({
  base: './',
  server: { port: 5183, strictPort: true, headers },
  preview: { port: 5183, strictPort: true, headers },
  worker: { format: 'es' },
  optimizeDeps: { exclude: ['onnxruntime-web'] },
  build: { target: 'es2022', chunkSizeWarningLimit: 900 },
});
