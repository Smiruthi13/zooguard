import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig({
  base: './', // relative paths, so the build works from any folder
  plugins: [react()],
  build: {
    assetsInlineLimit: 1000000, // keep Leaflet's small images inside the CSS
    modulePreload: false,
    rollupOptions: { output: { format: 'iife' } }, // classic script: works from file://
  },
});
