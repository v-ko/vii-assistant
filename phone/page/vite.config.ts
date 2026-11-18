import { fileURLToPath } from "node:url";
import { defineConfig } from "vite";

// sivkit comes from the sibling repository, together with its dependencies.
const sivkitPackage = fileURLToPath(new URL("../../../sivkit/typescript", import.meta.url));

export default defineConfig({
  resolve: { alias: { sivkit: `${sivkitPackage}/src` } },
  // Lets the dev server serve the sivkit files.
  server: { fs: { allow: [".", sivkitPackage] } },
});
