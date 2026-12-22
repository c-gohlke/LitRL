/// <reference types="vitest" />
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'
import svgr from '@svgr/rollup';


// https://vitejs.dev/config/
export default defineConfig({
  plugins: [
    svgr(),
    react(),
  ],
  preview: {
    // The Hugging Face Space serves the app from <space>.hf.space; without this
    // `vite preview` answers every request with "403 Blocked request".
    allowedHosts: ['.hf.space'],
  },
  test: {
    // `test` / `expect` are used as globals by the tests and by @testing-library/jest-dom.
    globals: true,
    environment: 'jsdom',
    setupFiles: './src/setupTests.ts',
  },
})
