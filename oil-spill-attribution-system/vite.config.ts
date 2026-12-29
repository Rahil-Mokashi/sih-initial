import tailwindcss from '@tailwindcss/vite';
import react from '@vitejs/plugin-react';
import {defineConfig} from 'vite';

// The API is backend/main.py (FastAPI). Proxying it keeps the browser on one
// origin, so the frontend can fetch('/api/...') with no base URL.
const api = {'/api': {target: 'http://127.0.0.1:8000', changeOrigin: true}};

export default defineConfig({
  plugins: [react(), tailwindcss()],
  // Localhost only: this is a single-user prototype with no login.
  server: {host: '127.0.0.1', proxy: api},
  preview: {host: '127.0.0.1', proxy: api},
});
