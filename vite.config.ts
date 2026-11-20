import { fileURLToPath } from "node:url";
import { defineConfig } from "vite";

const fromRoot = (path: string) => fileURLToPath(new URL(path, import.meta.url));
// sivkit comes from the sibling repository, together with its dependencies.
const sivkitPackage = fromRoot("../sivkit/typescript");

// vii serves its build from the Python package, and Capacitor bundles the phone build.
const outDirs = { vii: "assistant/web/_web_app_dist", phone: "web-app/dist-phone" };
const buildMode = process.env.BUILD_MODE ?? "phone";
if (!(buildMode in outDirs)) throw new Error(`unknown BUILD_MODE: ${buildMode}`);

export default defineConfig({
  root: fromRoot("web-app/src/phone"),
  build: { outDir: fromRoot(outDirs[buildMode as keyof typeof outDirs]), emptyOutDir: true },
  resolve: { alias: { sivkit: `${sivkitPackage}/src` } },
  // Lets the dev server serve the shared and the sivkit files.
  server: { fs: { allow: [fromRoot("."), sivkitPackage] } },
});
