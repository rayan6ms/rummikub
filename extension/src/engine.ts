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

/**
 * Checks whether an RGBA frame is effectively all-black/cleared (typically happens
 * when the extension was installed/reloaded on an already-open tab after WebGL init).
 */
export function isBlankRgbaFrame(rgba: Uint8Array): boolean {
  const pxCount = rgba.length >> 2;
  if (pxCount === 0) return true;
  const step = Math.max(1, Math.floor(pxCount / 360));
  for (let i = 0; i < pxCount; i += step) {
    const off = i << 2;
    if (rgba[off] + rgba[off + 1] + rgba[off + 2] > 9) {
      return false;
    }
  }
  return true;
}

/**
 * Computes mean per-channel RGB difference across two equal-sized poll thumbnails
 * in the central board region (used to detect when tile slide animations settle).
 */
export function computeBoardFrameDelta(
  a: Uint8Array,
  b: Uint8Array,
  width: number,
  height: number,
): number {
  if (a.length !== b.length || width < 32 || height < 32) return 0;
  const x0 = Math.floor(width * 0.12);
  const x1 = Math.floor(width * 0.88);
  const y0 = Math.floor(height * 0.04);
  const y1 = Math.floor(height * 0.96);
  let sum = 0;
  let count = 0;
  for (let y = y0; y < y1; y += 2) {
    const row = y * width;
    for (let x = x0; x < x1; x += 2) {
      const off = (row + x) << 2;
      sum +=
        Math.abs(a[off] - b[off]) +
        Math.abs(a[off + 1] - b[off + 1]) +
        Math.abs(a[off + 2] - b[off + 2]);
      count += 3;
    }
  }
  return count > 0 ? sum / count : 0;
}

/** Fast 240px thumbnail capture used for turn polling and animation settle checks. */
export function capturePollThumbnail(
  canvas: HTMLCanvasElement,
): { rgba: Uint8Array; width: number; height: number } | null {
  if (canvas.width < 64 || canvas.height < 64) return null;
  const pw = 240;
  const ph = Math.max(120, Math.round((canvas.height / canvas.width) * pw));
  if (!pollCanvas) {
    pollCanvas = document.createElement("canvas");
    pollCtx = pollCanvas.getContext("2d", { willReadFrequently: true });
  }
  if (!pollCtx) return null;
  if (pollCanvas.width !== pw || pollCanvas.height !== ph) {
    pollCanvas.width = pw;
    pollCanvas.height = ph;
  }
  pollCtx.drawImage(canvas, 0, 0, pw, ph);
  const img = pollCtx.getImageData(0, 0, pw, ph);
  return {
    rgba: new Uint8Array(
      img.data.buffer,
      img.data.byteOffset,
      img.data.byteLength,
    ),
    width: pw,
    height: ph,
  };
}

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
        const rgba = new Uint8Array(
          imageData.data.buffer,
          imageData.data.byteOffset,
          imageData.data.byteLength,
        );
        if (isBlankRgbaFrame(rgba)) {
          reject(
            new Error(
              "WebGL canvas frame was blank — refresh this tab once so the extension hooks WebGL capture.",
            ),
          );
          return;
        }
        resolve({ rgba, width, height });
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
  const thumb = capturePollThumbnail(canvas);
  if (!thumb) {
    return { in_match: false, is_my_turn: false };
  }
  await initEngine();
  return check_turn_state(thumb.rgba, thumb.width, thumb.height) as TurnState;
}

/**
 * Lightweight (~8.6 ms) full-frame detection without invoking the solver,
 * used to verify live drag completion for Auto-step advancement.
 */
export async function detectCanvasOnly(
  canvas: HTMLCanvasElement,
): Promise<BoardDetection> {
  await initEngine();
  const { rgba, width, height } = await captureCanvasRgba(canvas);
  return detect_only(rgba, width, height) as BoardDetection;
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
