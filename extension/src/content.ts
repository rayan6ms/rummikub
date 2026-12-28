import {
  analyzeCanvas,
  computeFrameFingerprint,
  findGameCanvas,
  initEngine,
  reRecommendBoard,
} from "./engine";
import { SolverHud } from "./hud";
import { CanvasOverlay } from "./overlay";
import type { BoardDetection, GameMode, RunAnalysis, Tile } from "./types";

export interface MountConfig {
  wasmUrl?: string;
}

export function mountRummikubAssistant(config: MountConfig = {}): {
  solve: () => Promise<RunAnalysis | null>;
  selectStep: (stepIdx: number | null) => void;
  destroy: () => void;
} {
  if (document.getElementById("rummikub-v2-hud")) {
    return {
      solve: async () => null,
      selectStep: () => {},
      destroy: () => {},
    };
  }

  const overlay = new CanvasOverlay();
  let lastDetection: BoardDetection | null = null;
  let lastAnalysis: RunAnalysis | null = null;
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
      hud.positionNearCanvas(canvas);
      const analysis = await analyzeCanvas(canvas, hud.getMode());
      lastDetection = analysis.detection;
      lastAnalysis = analysis;
      const primaryPlan = analysis.advice.plans[0] ?? null;
      overlay.render(analysis.detection, primaryPlan);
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

  const reRunMode = async (
    mode: GameMode,
    overrideTable?: Tile[][],
    overrideRack?: Tile[],
  ): Promise<void> => {
    if (!lastDetection || !lastAnalysis || busy) return;
    const tableSets =
      overrideTable ??
      lastDetection.table_sets.map((s) => s.tiles.map((t) => t.tile));
    const rack =
      overrideRack ?? lastDetection.rack_tiles.map((t) => t.tile);
    try {
      const { advice, solveMs } = await reRecommendBoard(tableSets, rack, mode);
      const updated: RunAnalysis = {
        detection: lastDetection,
        advice,
        visionMs: lastAnalysis.visionMs,
        solveMs,
      };
      lastAnalysis = updated;
      overlay.render(lastDetection, advice.plans[0] ?? null);
      hud.renderAnalysis(updated);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      hud.showError(`Strategy error: ${msg}`);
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
      if (!fp || fp === lastFp) return;

      if (fp === pendingFp) {
        stableCount += 1;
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
      lastAnalysis = null;
    },
    onModeChange: (mode) => {
      void reRunMode(mode);
    },
    onSelectPlan: (planIdx) => {
      if (!lastDetection || !lastAnalysis) return;
      const plan = lastAnalysis.advice.plans[planIdx] ?? null;
      overlay.render(lastDetection, plan);
    },
    onSelectStep: (stepIdx) => {
      overlay.setActiveStep(stepIdx);
    },
    onHoverStep: (stepIdx) => {
      overlay.setHoveredStep(stepIdx);
    },
    onDebugChange: (enabled) => {
      overlay.setDebugMode(enabled);
    },
    onAutoChange: (enabled) => {
      setAutoMode(enabled);
    },
    onManualBoardApply: (tableSets, rack) => {
      void reRunMode(hud.getMode(), tableSets, rack);
    },
  });

  const onKeyDown = (e: KeyboardEvent) => {
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    const tag = (e.target as HTMLElement | null)?.tagName;
    if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;

    if (e.code === "KeyS") {
      e.preventDefault();
      void runSolve();
    } else if (e.code === "ArrowRight" && lastAnalysis?.advice.playable) {
      e.preventDefault();
      const step = hud.stepBy(1);
      overlay.setActiveStep(step);
    } else if (e.code === "ArrowLeft" && lastAnalysis?.advice.playable) {
      e.preventDefault();
      const step = hud.stepBy(-1);
      overlay.setActiveStep(step);
    } else if (e.code === "Escape") {
      overlay.clear();
      hud.clearResult();
      lastDetection = null;
      lastAnalysis = null;
    }
  };
  window.addEventListener("keydown", onKeyDown);

  const onResize = () => {
    const c = findGameCanvas();
    if (c) hud.positionNearCanvas(c);
  };
  window.addEventListener("resize", onResize, { passive: true });

  // Position cleanly if canvas already exists, and pre-warm WASM silently
  const existingCanvas = findGameCanvas();
  if (existingCanvas) {
    hud.positionNearCanvas(existingCanvas);
  }
  void initEngine(config.wasmUrl).catch(() => {});

  return {
    solve: runSolve,
    selectStep: (stepIdx: number | null) => {
      hud.setActiveStep(stepIdx);
      overlay.setActiveStep(stepIdx);
    },
    destroy: () => {
      setAutoMode(false);
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("resize", onResize);
      overlay.destroy();
      hud.destroy();
    },
  };
}

if (
  typeof window !== "undefined" &&
  !(window as unknown as { __RUMMIKUB_MANUAL_MOUNT__?: boolean })
    .__RUMMIKUB_MANUAL_MOUNT__
) {
  mountRummikubAssistant();
}

(
  window as unknown as {
    mountRummikubAssistant?: typeof mountRummikubAssistant;
  }
).mountRummikubAssistant = mountRummikubAssistant;
