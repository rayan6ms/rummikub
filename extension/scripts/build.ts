import { cpSync, mkdirSync, rmSync } from "node:fs";
import { resolve } from "node:path";

const root = resolve(import.meta.dir, "..");
const dist = resolve(root, "dist");

rmSync(dist, { recursive: true, force: true });
mkdirSync(resolve(dist, "wasm"), { recursive: true });

// Bundle content script (self-contained IIFE for Chrome MV3 content_scripts).
// Replace wasm-bindgen's unused `import.meta.url` fallback so the IIFE never
// contains ESM syntax (we always pass explicit fetched WASM bytes to initWasm).
const contentBuild = await Bun.build({
  entrypoints: [resolve(root, "src/content.ts")],
  outdir: dist,
  target: "browser",
  format: "iife",
  minify: true,
  sourcemap: "none",
  define: {
    "import.meta.url": '""',
  },
});
if (!contentBuild.success) {
  console.error("Failed to build content.ts:", contentBuild.logs);
  process.exit(1);
}

// Bundle MAIN-world WebGL preserveDrawingBuffer hook
const hookBuild = await Bun.build({
  entrypoints: [resolve(root, "src/webgl-hook.ts")],
  outdir: dist,
  target: "browser",
  format: "iife",
  minify: true,
  sourcemap: "none",
});
if (!hookBuild.success) {
  console.error("Failed to build webgl-hook.ts:", hookBuild.logs);
  process.exit(1);
}

// Copy manifest.json, popup, icons, and compiled WASM binary
cpSync(resolve(root, "manifest.json"), resolve(dist, "manifest.json"));
cpSync(resolve(root, "popup.html"), resolve(dist, "popup.html"));
cpSync(resolve(root, "icons"), resolve(dist, "icons"), { recursive: true });
cpSync(
  resolve(root, "src/wasm-pkg/rummikub_wasm_bg.wasm"),
  resolve(dist, "wasm/rummikub_wasm_bg.wasm"),
);

console.log("Built Manifest V3 extension -> extension/dist/");
