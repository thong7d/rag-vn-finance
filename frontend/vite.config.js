import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// https://vite.dev/config/
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    // Proxy /api to backend during local dev (avoids CORS during development)
    proxy: {
      "/readyz": {
        target: process.env.BACKEND_PROXY_TARGET || "http://localhost:8000",
        changeOrigin: true,
      },
      "/api": {
        target: process.env.BACKEND_PROXY_TARGET || "http://localhost:8000",
        changeOrigin: true,
      },
    },
  },
});
