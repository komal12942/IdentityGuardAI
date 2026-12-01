import process from 'node:process'
import react, { reactCompilerPreset } from '@vitejs/plugin-react'
import babel from '@rolldown/plugin-babel'
import { defineConfig } from 'vite'

// The frontend talks to the FastAPI backend through this same-origin proxy so
// fetch calls and sample-document images never depend on a hardcoded host or
// port. Override the target with VITE_BACKEND_ORIGIN when the API is elsewhere.
const backend = process.env.VITE_BACKEND_ORIGIN || 'http://127.0.0.1:8000'

const proxy = {
  '/api': { target: backend, changeOrigin: true },
  '/auth': { target: backend, changeOrigin: true },
  '/health': { target: backend, changeOrigin: true },
}

export default defineConfig({
  plugins: [
    react(),
    babel({ presets: [reactCompilerPreset()] })
  ],
  server: { proxy },
  preview: { proxy },
})
