import { fileURLToPath } from "node:url";
import { defineConfig } from "vite";

const fromRoot = (path: string) => fileURLToPath(new URL(path, import.meta.url));
// sivkit comes from the sibling repository, together with its dependencies.
const sivkitPackage = fromRoot("../sivkit/typescript");

// Each host has its own source folder with one folder per page. vii serves its build from the
// Python package, and Capacitor bundles the phone build.
const hosts = {
  vii: { root: "web-app/src/vii", outDir: "assistant/web/_web_app_dist", pages: ["phone-link"] },
  phone: { root: "web-app/src/phone", outDir: "web-app/dist-phone", pages: ["."] },
};
const buildMode = process.env.BUILD_MODE ?? "phone";
if (!(buildMode in hosts)) throw new Error(`unknown BUILD_MODE: ${buildMode}`);
const host = hosts[buildMode as keyof typeof hosts];

export default defineConfig({
  root: fromRoot(host.root),
  build: {
    outDir: fromRoot(host.outDir),
    emptyOutDir: true,
    rolldownOptions: { input: host.pages.map((page) => fromRoot(`${host.root}/${page}/index.html`)) },
  },
  resolve: {
    alias: {
      sivkit: `${sivkitPackage}/src`,
      // Ensure sivkit and vii share one MobX instance when bundled from sibling repos.
      mobx: fromRoot("node_modules/mobx"),
    },
    dedupe: ["mobx"],
  },
  // Lets the dev server serve the shared and the sivkit files.
  server: { fs: { allow: [fromRoot("."), sivkitPackage] } },
});
