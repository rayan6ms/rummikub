import {
  analyzeCanvas,
  checkCanvasTurnState,
  findGameCanvas,
  initEngine,
  reRecommendBoard,
} from "./engine";
import { SolverHud } from "./hud";
import { CanvasOverlay } from "./overlay";
import type { BoardDetection, GameMode, RunAnalysis, Tile } from "./types";

export interface MountConfig {
  wasmUrl?: string;
  autoTurn?: boolean;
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
  let manualOverride: { tableSets: Tile[][]; rack: Tile[] } | null = null;
  let lastRackCount: number | null = null;
  let busy = false;
  let pollTimer: number | null = null;
  let settleTimer: number | null = null;
  let wasMyTurn = false;
  let wasInMatch = false;
  let userManuallyPickedMode = false;
  let canvasObserver: ResizeObserver | null = null;
  let observedCanvas: HTMLCanvasElement | null = null;
  let shiftedEl: HTMLElement | null = null;
  let appliedShiftPx = 0;

  /**
   * On centered 1280-1440px viewports (like rummikub-apps.com), gently shift the game
   * container into its unused left margin so the 304px dock sits beside the canvas
   * with zero tile overlap and zero canvas scaling.
   */
  const syncDockLayout = (canvas: HTMLCanvasElement): void => {
    const dockNeeded = 320;
    const container =
      document.getElementById("gameContainer") ?? canvas.parentElement;

    if (hud.isCollapsed() || hud.isUserDragged() || !container) {
      if (shiftedEl && appliedShiftPx !== 0) {
        shiftedEl.style.transform = "";
        appliedShiftPx = 0;
        shiftedEl = null;
      }
      hud.positionNearCanvas(canvas);
      overlay.syncRect();
      return;
    }

    // Measure unshifted canvas bounds
    const rect = canvas.getBoundingClientRect();
    const unshiftedLeft = rect.left + appliedShiftPx;
    const unshiftedRight = rect.right + appliedShiftPx;
    const rightSpace = window.innerWidth - unshiftedRight;
    const combinedSpace = unshiftedLeft + rightSpace;

    let desiredShift = 0;
    if (rightSpace < dockNeeded && combinedSpace >= dockNeeded + 12) {
      desiredShift = Math.min(
        Math.max(0, unshiftedLeft - 12),
        Math.ceil(dockNeeded - rightSpace),
      );
    }

    if (desiredShift !== appliedShiftPx || shiftedEl !== container) {
      if (shiftedEl && shiftedEl !== container) {
        shiftedEl.style.transform = "";
      }
      container.style.transform =
        desiredShift > 0 ? `translateX(-${desiredShift}px)` : "";
      shiftedEl = desiredShift > 0 ? container : null;
      appliedShiftPx = desiredShift;
    }

    hud.positionNearCanvas(canvas);
    overlay.syncRect();
  };

  const ensureCanvasObserved = (canvas: HTMLCanvasElement): void => {
    if (observedCanvas === canvas) return;
    canvasObserver?.disconnect();
    observedCanvas = canvas;
    canvasObserver = new ResizeObserver(() => {
      syncDockLayout(canvas);
    });
    canvasObserver.observe(canvas);
    syncDockLayout(canvas);
  };

  const resolveEffectiveMode = (
    detection: BoardDetection,
    currentMode: GameMode,
  ): GameMode => {
    const rackCount = detection.rack_tiles.length;

    // 1. If the table is completely empty on turn 1, a 30pt initial meld is always required
    if (detection.table_sets.length === 0 && currentMode === "smart" && !userManuallyPickedMode) {
      hud.setMode("initial_meld");
      lastRackCount = rackCount;
      return "initial_meld";
    }

    // 2. If we were in 30pt mode and our rack just dropped by >=3 tiles since last turn,
    //    we completed the initial meld -> automatically transition to Smart mode!
    if (
      currentMode === "initial_meld" &&
      detection.table_sets.length > 0 &&
      lastRackCount !== null &&
      lastRackCount - rackCount >= 3
    ) {
      hud.setMode("smart");
      userManuallyPickedMode = false;
      lastRackCount = rackCount;
      return "smart";
    }

    lastRackCount = rackCount;
    return currentMode;
  };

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
      ensureCanvasObserved(canvas);
      const analysis = await analyzeCanvas(
        canvas,
        hud.getMode(),
        resolveEffectiveMode,
      );
      lastDetection = analysis.detection;
      lastAnalysis = analysis;
      manualOverride = null;
      const primaryPlan = analysis.advice.plans[0] ?? null;
      const initialStep = hud.renderAnalysis(analysis);
      syncDockLayout(canvas);
      overlay.render(analysis.detection, primaryPlan);
      overlay.setActiveStep(initialStep);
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
    if (overrideTable && overrideRack) {
      manualOverride = { tableSets: overrideTable, rack: overrideRack };
    }
    const tableSets =
      manualOverride?.tableSets ??
      lastDetection.table_sets.map((s) => s.tiles.map((t) => t.tile));
    const rack =
      manualOverride?.rack ?? lastDetection.rack_tiles.map((t) => t.tile);
    try {
      const { advice, solveMs } = await reRecommendBoard(tableSets, rack, mode);
      const effectiveDetection: BoardDetection = manualOverride
        ? { ...lastDetection, warnings: [] }
        : lastDetection;
      const updated: RunAnalysis = {
        detection: effectiveDetection,
        advice,
        visionMs: lastAnalysis.visionMs,
        solveMs,
      };
      lastAnalysis = updated;
      const initialStep = hud.renderAnalysis(updated);
      overlay.render(effectiveDetection, advice.plans[0] ?? null);
      overlay.setActiveStep(initialStep);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      hud.showError(`Strategy error: ${msg}`);
    }
  };

  const setAutoTurn = (enabled: boolean): void => {
    if (pollTimer !== null) {
      window.clearInterval(pollTimer);
      pollTimer = null;
    }
    if (settleTimer !== null) {
      window.clearTimeout(settleTimer);
      settleTimer = null;
    }
    if (!enabled) return;

    wasMyTurn = false;
    wasInMatch = false;
    pollTimer = window.setInterval(() => {
      if (busy) return;
      const canvas = findGameCanvas();
      if (!canvas) return;
      ensureCanvasObserved(canvas);

      void checkCanvasTurnState(canvas)
        .then((turn) => {
          if (!turn.in_match) {
            if (wasInMatch || wasMyTurn) {
              wasInMatch = false;
              wasMyTurn = false;
              lastRackCount = null;
              manualOverride = null;
              userManuallyPickedMode = false;
              hud.setMode("smart");
              overlay.clear();
              hud.clearResult();
              hud.setCollapsed(true);
            }
            return;
          }

          if (!wasInMatch) {
            wasInMatch = true;
            hud.setCollapsed(false);
            syncDockLayout(canvas);
          }

          if (turn.is_my_turn && !wasMyTurn) {
            // Turn just started! Wait 450ms for animations to settle, then solve ONCE.
            // Never re-triggers mid-turn while you drag tiles or step through arrows.
            wasMyTurn = true;
            if (settleTimer !== null) window.clearTimeout(settleTimer);
            settleTimer = window.setTimeout(() => {
              settleTimer = null;
              void runSolve();
            }, 450);
          } else if (!turn.is_my_turn && wasMyTurn) {
            // Turn ended -> clear stale overlay so opponents' plays stay unobstructed
            wasMyTurn = false;
            if (settleTimer !== null) {
              window.clearTimeout(settleTimer);
              settleTimer = null;
            }
            overlay.clear();
            hud.clearResult();
            lastDetection = null;
            lastAnalysis = null;
          }
        })
        .catch(() => {});
    }, 400);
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
      manualOverride = null;
    },
    onCollapseChange: () => {
      const c = findGameCanvas();
      if (c) syncDockLayout(c);
    },
    onModeChange: (mode) => {
      userManuallyPickedMode = true;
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
      setAutoTurn(enabled);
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
    } else if (
      (e.code === "Space" || e.code === "KeyD" || e.code === "ArrowRight") &&
      lastAnalysis?.advice.playable
    ) {
      e.preventDefault();
      const step = hud.stepBy(1);
      overlay.setActiveStep(step);
    } else if (
      (e.code === "KeyA" || e.code === "ArrowLeft") &&
      lastAnalysis?.advice.playable
    ) {
      e.preventDefault();
      const step = hud.stepBy(-1);
      overlay.setActiveStep(step);
    } else if (e.code === "Escape") {
      overlay.clear();
      hud.clearResult();
      lastDetection = null;
      lastAnalysis = null;
      manualOverride = null;
    }
  };
  window.addEventListener("keydown", onKeyDown);

  const onResize = () => {
    const c = findGameCanvas();
    if (c) syncDockLayout(c);
  };
  window.addEventListener("resize", onResize, { passive: true });

  const existingCanvas = findGameCanvas();
  if (existingCanvas) {
    ensureCanvasObserved(existingCanvas);
  }
  void initEngine(config.wasmUrl)
    .then(() => {
      if (config.autoTurn !== false) {
        setAutoTurn(true);
      }
    })
    .catch(() => {});

  return {
    solve: runSolve,
    selectStep: (stepIdx: number | null) => {
      hud.setActiveStep(stepIdx);
      overlay.setActiveStep(stepIdx);
    },
    destroy: () => {
      setAutoTurn(false);
      canvasObserver?.disconnect();
      if (shiftedEl) {
        shiftedEl.style.transform = "";
        shiftedEl = null;
        appliedShiftPx = 0;
      }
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
