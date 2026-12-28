import initWasm, { detect_only, solve_only } from "./wasm-pkg/rummikub_wasm.js";
import type {
  BoardDetection,
  RunAnalysis,
  SolveOptions,
  SolveResult,
  Tile,
} from "./types";

let wasmReady: Promise<void> | null = null;
let scratchCanvas: HTMLCanvasElement | null = null;
let scratchCtx: CanvasRenderingContext2D | null = null;
let thumbCanvas: HTMLCanvasElement | null = null;
let thumbCtx: CanvasRenderingContext2D | null = null;

export function initEngine(wasmUrl?: string): Promise<void> {
  if (!wasmReady) {
    wasmReady = (async () => {
      const url =
        wasmUrl ??
        (typeof chrome !== "undefined" && chrome.runtime?.getURL
          ? chrome.runtime.getURL("wasm/rummikub_wasm_bg.wasm")
          : "./wasm/rummikub_wasm_bg.wasm");
      const resp = await fetch(url);
      if (!resp.ok) {
        throw new Error(`Failed to fetch WASM (${resp.status}) from ${url}`);
      }
      const bytes = await resp.arrayBuffer();
      await initWasm({ module_or_path: bytes });
    })();
  }
  return wasmReady;
}

export function findGameCanvas(): HTMLCanvasElement | null {
  const byId = document.getElementById("unity-canvas");
  if (byId instanceof HTMLCanvasElement && byId.width > 0 && byId.height > 0) {
    return byId;
  }
  const canvases = Array.from(document.querySelectorAll("canvas"));
  let best: HTMLCanvasElement | null = null;
  let bestArea = 0;
  for (const c of canvases) {
    const area = c.clientWidth * c.clientHeight;
    if (area > bestArea && c.width >= 300 && c.height >= 200) {
      bestArea = area;
      best = c;
    }
  }
  return best;
}

export function captureCanvasRgba(
  canvas: HTMLCanvasElement,
): Promise<{ rgba: Uint8Array; width: number; height: number }> {
  return new Promise((resolve, reject) => {
    requestAnimationFrame(() => {
      try {
        const width = canvas.width;
        const height = canvas.height;
        if (width === 0 || height === 0) {
          reject(new Error("Game canvas has zero dimensions"));
          return;
        }
        if (!scratchCanvas) {
          scratchCanvas = document.createElement("canvas");
          scratchCtx = scratchCanvas.getContext("2d", {
            willReadFrequently: true,
          });
        }
        if (!scratchCtx) {
          reject(new Error("Failed to create 2D capture context"));
          return;
        }
        if (scratchCanvas.width !== width || scratchCanvas.height !== height) {
          scratchCanvas.width = width;
          scratchCanvas.height = height;
        }
        scratchCtx.drawImage(canvas, 0, 0, width, height);
        const imageData = scratchCtx.getImageData(0, 0, width, height);
        resolve({
          rgba: new Uint8Array(
            imageData.data.buffer,
            imageData.data.byteOffset,
            imageData.data.byteLength,
          ),
          width,
          height,
        });
      } catch (err) {
        reject(err);
      }
    });
  });
}

/**
 * Compute a lightweight perceptual fingerprint of the canvas for auto-solve settle detection.
 */
export function computeFrameFingerprint(canvas: HTMLCanvasElement): string {
  if (!thumbCanvas) {
    thumbCanvas = document.createElement("canvas");
    thumbCanvas.width = 24;
    thumbCanvas.height = 14;
    thumbCtx = thumbCanvas.getContext("2d", { willReadFrequently: true });
  }
  if (!thumbCtx || canvas.width === 0 || canvas.height === 0) return "";
  thumbCtx.drawImage(canvas, 0, 0, 24, 14);
  const data = thumbCtx.getImageData(0, 0, 24, 14).data;
  let hash = 2166136261;
  // Quantize to 4-bit channels so minor anti-aliasing/shimmer does not trigger false diffs
  for (let i = 0; i < data.length; i += 4) {
    const q = ((data[i] >> 4) << 8) | ((data[i + 1] >> 4) << 4) | (data[i + 2] >> 4);
    hash ^= q;
    hash = Math.imul(hash, 16777619);
  }
  return (hash >>> 0).toString(16);
}

export async function analyzeCanvas(
  canvas: HTMLCanvasElement,
  options: SolveOptions,
): Promise<RunAnalysis> {
  await initEngine();
  const { rgba, width, height } = await captureCanvasRgba(canvas);

  const t0 = performance.now();
  const detection = detect_only(rgba, width, height) as BoardDetection;
  const t1 = performance.now();

  const tableSets: Tile[][] = detection.table_sets.map((s) =>
    s.tiles.map((t) => t.tile),
  );
  const rack: Tile[] = detection.rack_tiles.map((t) => t.tile);

  const solution = solve_only(tableSets, rack, options) as SolveResult;
  const t2 = performance.now();

  return {
    detection,
    solution,
    visionMs: t1 - t0,
    solveMs: t2 - t1,
  };
}

export async function reSolveBoard(
  tableSets: Tile[][],
  rack: Tile[],
  options: SolveOptions,
): Promise<{ solution: SolveResult; solveMs: number }> {
  await initEngine();
  const t0 = performance.now();
  const solution = solve_only(tableSets, rack, options) as SolveResult;
  const t1 = performance.now();
  return { solution, solveMs: t1 - t0 };
}
