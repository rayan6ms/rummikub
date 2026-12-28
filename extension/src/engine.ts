import initWasm, {
  check_turn_state,
  detect_only,
  recommend_only,
} from "./wasm-pkg/rummikub_wasm.js";
import type {
  BoardDetection,
  GameMode,
  RunAnalysis,
  StrategicAdvice,
  Tile,
  TurnState,
} from "./types";

let wasmReady: Promise<void> | null = null;
let scratchCanvas: HTMLCanvasElement | null = null;
let scratchCtx: CanvasRenderingContext2D | null = null;
let pollCanvas: HTMLCanvasElement | null = null;
let pollCtx: CanvasRenderingContext2D | null = null;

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
    })().catch((err) => {
      // Never leave a rejected promise cached permanently so Retry Scan can recover
      wasmReady = null;
      throw err;
    });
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

const MAX_CAPTURE_WIDTH = 1280;

export function captureCanvasRgba(
  canvas: HTMLCanvasElement,
): Promise<{ rgba: Uint8Array; width: number; height: number }> {
  return new Promise((resolve, reject) => {
    requestAnimationFrame(() => {
      try {
        const srcW = canvas.width;
        const srcH = canvas.height;
        if (srcW === 0 || srcH === 0) {
          reject(new Error("Game canvas has zero dimensions"));
          return;
        }
        // Cap capture resolution on 4K / HiDPI Retina displays to keep vision <10ms
        // while preserving exact aspect ratio (SVG overlay scales via viewBox).
        const scale = srcW > MAX_CAPTURE_WIDTH ? MAX_CAPTURE_WIDTH / srcW : 1;
        const width = Math.round(srcW * scale);
        const height = Math.round(srcH * scale);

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
 * Ultra-fast (<0.2 ms) check for active match & green bottom-left turn ring
 * using a small 240x135 downsampled frame.
 */
export async function checkCanvasTurnState(
  canvas: HTMLCanvasElement,
): Promise<TurnState> {
  if (canvas.width < 64 || canvas.height < 64) {
    return { in_match: false, is_my_turn: false };
  }
  await initEngine();
  const pw = 240;
  const ph = Math.max(120, Math.round((canvas.height / canvas.width) * pw));
  if (!pollCanvas) {
    pollCanvas = document.createElement("canvas");
    pollCtx = pollCanvas.getContext("2d", { willReadFrequently: true });
  }
  if (!pollCtx) return { in_match: false, is_my_turn: false };
  if (pollCanvas.width !== pw || pollCanvas.height !== ph) {
    pollCanvas.width = pw;
    pollCanvas.height = ph;
  }
  pollCtx.drawImage(canvas, 0, 0, pw, ph);
  const img = pollCtx.getImageData(0, 0, pw, ph);
  const rgba = new Uint8Array(
    img.data.buffer,
    img.data.byteOffset,
    img.data.byteLength,
  );
  return check_turn_state(rgba, pw, ph) as TurnState;
}

export async function analyzeCanvas(
  canvas: HTMLCanvasElement,
  mode: GameMode,
  resolveMode?: (detection: BoardDetection, currentMode: GameMode) => GameMode,
): Promise<RunAnalysis> {
  await initEngine();
  const { rgba, width, height } = await captureCanvasRgba(canvas);

  const t0 = performance.now();
  const detection = detect_only(rgba, width, height) as BoardDetection;
  const t1 = performance.now();

  const effectiveMode = resolveMode ? resolveMode(detection, mode) : mode;
  const tableSets: Tile[][] = detection.table_sets.map((s) =>
    s.tiles.map((t) => t.tile),
  );
  const rack: Tile[] = detection.rack_tiles.map((t) => t.tile);

  const advice = recommend_only(tableSets, rack, effectiveMode) as StrategicAdvice;
  const t2 = performance.now();

  return {
    detection,
    advice,
    visionMs: t1 - t0,
    solveMs: t2 - t1,
  };
}

export async function reRecommendBoard(
  tableSets: Tile[][],
  rack: Tile[],
  mode: GameMode,
): Promise<{ advice: StrategicAdvice; solveMs: number }> {
  await initEngine();
  const t0 = performance.now();
  const advice = recommend_only(tableSets, rack, mode) as StrategicAdvice;
  const t1 = performance.now();
  return { advice, solveMs: t1 - t0 };
}
