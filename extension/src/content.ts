import {
  analyzeCanvas,
  computeFrameFingerprint,
  findGameCanvas,
  initEngine,
  reSolveBoard,
} from "./engine";
import { SolverHud } from "./hud";
import { CanvasOverlay } from "./overlay";
import type { BoardDetection, RunAnalysis, SolveOptions, Tile } from "./types";

export interface MountConfig {
  wasmUrl?: string;
}

export function mountRummikubAssistant(config: MountConfig = {}): {
  solve: () => Promise<RunAnalysis | null>;
  destroy: () => void;
} {
  // Prevent duplicate mount
  if (document.getElementById("rummikub-v2-hud")) {
    return {
      solve: async () => null,
      destroy: () => {},
    };
  }

  const overlay = new CanvasOverlay();
  let lastDetection: BoardDetection | null = null;
  let lastVisionMs = 0;
  let busy = false;
  let autoTimer: number | null = null;
  let lastFp = "";
  let pendingFp = "";
  let stableCount = 0;

  const runSolve = async (): Promise<RunAnalysis | null> => {
    if (busy) return null;
    const canvas = findGameCanvas();
    if (!canvas) {
      hud.showError("Game canvas (#unity-canvas) not found yet. Start a match first.");
      return null;
    }
    busy = true;
    hud.setBusy(true);
    try {
      await initEngine(config.wasmUrl);
      overlay.attach(canvas);
      const analysis = await analyzeCanvas(canvas, hud.getOptions());
      lastDetection = analysis.detection;
      lastVisionMs = analysis.visionMs;
      overlay.render(analysis.detection, analysis.solution);
      hud.renderAnalysis(analysis);
      return analysis;
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      hud.showError(`Solve error: ${msg}`);
      return null;
    } finally {
      busy = false;
      hud.setBusy(false);
    }
  };

  const reSolveLast = async (
    options: SolveOptions,
    overrideTable?: Tile[][],
    overrideRack?: Tile[],
  ): Promise<void> => {
    if (!lastDetection || busy) return;
    const tableSets =
      overrideTable ??
      lastDetection.table_sets.map((s) => s.tiles.map((t) => t.tile));
    const rack =
      overrideRack ?? lastDetection.rack_tiles.map((t) => t.tile);

    try {
      const { solution, solveMs } = await reSolveBoard(tableSets, rack, options);
      const analysis: RunAnalysis = {
        detection: lastDetection,
        solution,
        visionMs: lastVisionMs,
        solveMs,
      };
      overlay.render(lastDetection, solution);
      hud.renderAnalysis(analysis);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      hud.showError(`Re-solve error: ${msg}`);
    }
  };

  const setAutoMode = (enabled: boolean): void => {
    if (autoTimer !== null) {
      window.clearInterval(autoTimer);
      autoTimer = null;
    }
    if (!enabled) return;

    lastFp = "";
    pendingFp = "";
    stableCount = 0;

    autoTimer = window.setInterval(() => {
      if (busy) return;
      const canvas = findGameCanvas();
      if (!canvas) return;
      const fp = computeFrameFingerprint(canvas);
      if (!fp) return;
      if (fp === lastFp) return;

      if (fp === pendingFp) {
        stableCount += 1;
        // Board remained settled for 2 ticks (~900ms) -> auto-solve!
        if (stableCount >= 2) {
          lastFp = fp;
          stableCount = 0;
          void runSolve();
        }
      } else {
        pendingFp = fp;
        stableCount = 0;
      }
    }, 450);
  };

  const hud = new SolverHud({
    onSolve: () => {
      void runSolve();
    },
    onClear: () => {
      overlay.clear();
      hud.clearResult();
      lastDetection = null;
    },
    onOptionsChange: (options) => {
      void reSolveLast(options);
    },
    onDebugChange: (enabled) => {
      overlay.setDebugMode(enabled);
    },
    onAutoChange: (enabled) => {
      setAutoMode(enabled);
    },
    onHoverSet: (setIdx) => {
      overlay.setHoveredSet(setIdx);
    },
    onManualBoardApply: (tableSets, rack) => {
      void reSolveLast(hud.getOptions(), tableSets, rack);
    },
  });

  const onKeyDown = (e: KeyboardEvent) => {
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    const tag = (e.target as HTMLElement | null)?.tagName;
    if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
    if (e.code === "KeyS") {
      e.preventDefault();
      void runSolve();
    }
  };
  window.addEventListener("keydown", onKeyDown);

  // Pre-warm WASM silently in background
  void initEngine(config.wasmUrl).catch(() => {});

  return {
    solve: runSolve,
    destroy: () => {
      setAutoMode(false);
      window.removeEventListener("keydown", onKeyDown);
      overlay.destroy();
      hud.destroy();
    },
  };
}

// Auto-mount on rummikub-apps.com (or when loaded as a Chrome extension content script)
if (
  typeof window !== "undefined" &&
  !(window as unknown as { __RUMMIKUB_MANUAL_MOUNT__?: boolean })
    .__RUMMIKUB_MANUAL_MOUNT__
) {
  mountRummikubAssistant();
}

// Expose manual mount hook for local verification harness
(
  window as unknown as {
    mountRummikubAssistant?: typeof mountRummikubAssistant;
  }
).mountRummikubAssistant = mountRummikubAssistant;
