/// <reference types="vitest/config" />
import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'
import { demoData } from './plugins/demo-data'

/* Two tests of the first version's scripts read inputs that are not in this repo: they run only with ABISS_V1_INPUTS set. */
const V1_INPUT_TESTS = ['scripts/lib/convert.test.ts', 'scripts/lib/traces.test.ts']

export default defineConfig({
  base: './',
  plugins: [react(), tailwindcss(), demoData()],
  build: { chunkSizeWarningLimit: 1500 },
  // the gateway (python -m abiss_gateway, port 8765) answers /api; without it the GUI works as the replay of v2
  server: { proxy: { '/api': 'http://localhost:8765' } },
  test: {
    environment: 'node',
    include: ['src/**/*.test.ts', 'scripts/**/*.test.ts'],
    exclude: ['**/node_modules/**', ...(process.env.ABISS_V1_INPUTS ? [] : V1_INPUT_TESTS)],
  },
})
