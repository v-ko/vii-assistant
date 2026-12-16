import { fileURLToPath } from "node:url";
import { defineConfig } from "vite";

const fromRoot = (path: string) => fileURLToPath(new URL(path, import.meta.url));
// sivkit and @misli/chat-ui come from sibling repositories, together with their dependencies.
const sivkitPackage = fromRoot("../sivkit/typescript");
const chatUiSrc = fromRoot("../chat-ui/src");

// Each host has its own source folder with one folder per page. vii serves its build from the
// Python package, and the Android host app bundles the phone build.
const hosts = {
  vii: {
    root: "web-app/src/vii",
    outDir: "assistant/web/_web_app_dist",
    pages: ["phone-link", "sessions"],
  },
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
      "@misli/chat-ui/styles.css": `${chatUiSrc}/styles.css`,
      "@misli/chat-ui": `${chatUiSrc}/index.ts`,
      // Ensure sibling packages and vii share single React/MobX/marked/katex instances.
      mobx: fromRoot("node_modules/mobx"),
      marked: fromRoot("node_modules/marked"),
      katex: fromRoot("node_modules/katex"),
      react: fromRoot("node_modules/react"),
      "react-dom": fromRoot("node_modules/react-dom"),
    },
    dedupe: ["mobx", "react", "react-dom"],
  },
  // Lets the dev server serve the shared, sivkit, and chat-ui files.
  server: { fs: { allow: [fromRoot("."), sivkitPackage, fromRoot("../chat-ui")] } },
});
