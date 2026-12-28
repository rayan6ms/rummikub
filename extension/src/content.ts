import {
  analyzeCanvas,
  checkCanvasTurnState,
  findGameCanvas,
  initEngine,
  reRecommendBoard,
} from "./engine";
import { SolverHud } from "./hud";
import { CanvasOverlay } from "./overlay";
import { DOCK_NEEDED, EDGE_PAD } from "./step-tracker";
import type { BoardDetection, GameMode, RunAnalysis, Tile } from "./types";

export interface MountConfig {
  wasmUrl?: string;
  autoTurn?: boolean;
}

const PREF_STORAGE_KEY = "rummikub_v2_prefs";

interface StoredPrefs {
  autoTurn?: boolean;
  mode?: GameMode;
}

function loadPrefs(): StoredPrefs {
  try {
    const raw = window.localStorage.getItem(PREF_STORAGE_KEY);
    if (!raw) return {};
    const parsed = JSON.parse(raw) as StoredPrefs;
    return parsed && typeof parsed === "object" ? parsed : {};
  } catch {
    return {};
  }
}

function savePrefs(patch: StoredPrefs): void {
  try {
    const next = { ...loadPrefs(), ...patch };
    window.localStorage.setItem(PREF_STORAGE_KEY, JSON.stringify(next));
  } catch {
    // Ignore storage errors in sandboxed/private contexts
  }
}

function isEditableKeyboardEvent(e: KeyboardEvent): boolean {
  const path = typeof e.composedPath === "function" ? e.composedPath() : [];
  for (const node of path) {
    if (!(node instanceof HTMLElement)) continue;
    const tag = node.tagName;
    if (
      tag === "INPUT" ||
      tag === "TEXTAREA" ||
      tag === "SELECT" ||
      node.isContentEditable
    ) {
      return true;
    }
  }
  const target = e.target as HTMLElement | null;
  if (target) {
    const tag = target.tagName;
    if (
      tag === "INPUT" ||
      tag === "TEXTAREA" ||
      tag === "SELECT" ||
      target.isContentEditable
    ) {
      return true;
    }
  }
  return false;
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

  const savedPrefs = loadPrefs();
  const initialAutoTurn =
    config.autoTurn !== undefined
      ? config.autoTurn
      : (savedPrefs.autoTurn ?? true);
  const initialMode: GameMode =
    savedPrefs.mode === "initial_meld" ||
    savedPrefs.mode === "endgame" ||
    savedPrefs.mode === "smart"
      ? savedPrefs.mode
      : "smart";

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
  let appliedDx = 0;
  let appliedScale = 1;

  const resetContainerTransform = (): void => {
    if (!shiftedEl) return;
    shiftedEl.style.transform = "";
    shiftedEl.style.transformOrigin = "";
    shiftedEl = null;
    appliedDx = 0;
    appliedScale = 1;
  };

  /**
   * Keeps the side dock completely outside the game canvas with zero overlap:
   * - Wide viewports (>= 1440px): zero scaling; shifts `#gameContainer` into its left margin.
   * - Tight viewports (1280×720, zoomed screens): proportionally scales `#gameContainer`
   *   left-anchored so every table tile, sort button, and the `+` Draw/End-Turn button remain
   *   100% uncovered and clickable while `overlay.syncRect()` stays sub-pixel aligned.
   */
  const syncDockLayout = (canvas: HTMLCanvasElement): void => {
    const container =
      document.getElementById("gameContainer") ?? canvas.parentElement;

    if (hud.isCollapsed() || hud.isUserDragged() || !container) {
      resetContainerTransform();
      hud.positionNearCanvas(canvas);
      overlay.syncRect();
      return;
    }

    const cRect = container.getBoundingClientRect();
    const unscaledW = cRect.width / appliedScale;
    const unscaledLeft = cRect.left - appliedDx;
    const unscaledRight = unscaledLeft + unscaledW;
    const rightSpace = window.innerWidth - unscaledRight;
    const combinedSpace = unscaledLeft + rightSpace;

    let desiredScale = 1;
    let desiredDx = 0;

    if (rightSpace >= DOCK_NEEDED) {
      desiredScale = 1;
      desiredDx = 0;
    } else if (combinedSpace >= DOCK_NEEDED + EDGE_PAD) {
      // Shift left into unused margin with zero scaling
      desiredScale = 1;
      const neededShift = Math.ceil(DOCK_NEEDED - rightSpace);
      const maxShift = Math.max(0, unscaledLeft - EDGE_PAD);
      desiredDx = -Math.min(maxShift, neededShift);
    } else if (unscaledW > 0) {
      // Tight viewport (e.g. 1280×720): proportionally scale left so dock never covers canvas
      const availW = Math.max(
        480,
        window.innerWidth - DOCK_NEEDED - EDGE_PAD,
      );
      desiredScale = Math.min(1, availW / unscaledW);
      desiredDx = EDGE_PAD - unscaledLeft;
    }

    const needsTransform =
      Math.abs(desiredDx) > 0.5 || Math.abs(desiredScale - 1) > 0.002;

    if (
      Math.abs(desiredDx - appliedDx) > 0.5 ||
      Math.abs(desiredScale - appliedScale) > 0.002 ||
      shiftedEl !== (needsTransform ? container : null)
    ) {
      if (shiftedEl && shiftedEl !== container) {
        shiftedEl.style.transform = "";
        shiftedEl.style.transformOrigin = "";
      }
      if (needsTransform) {
        container.style.transformOrigin = "left center";
        container.style.transform =
          Math.abs(desiredScale - 1) > 0.002
            ? `translateX(${desiredDx.toFixed(1)}px) scale(${desiredScale.toFixed(4)})`
            : `translateX(${desiredDx.toFixed(1)}px)`;
        shiftedEl = container;
        appliedDx = desiredDx;
        appliedScale = desiredScale;
      } else {
        container.style.transform = "";
        container.style.transformOrigin = "";
        shiftedEl = null;
        appliedDx = 0;
        appliedScale = 1;
      }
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

    // 1. Empty table on turn 1 always requires a 30pt initial meld
    if (
      detection.table_sets.length === 0 &&
      currentMode === "smart" &&
      !userManuallyPickedMode
    ) {
      hud.setMode("initial_meld");
      hud.setModeNotice("Empty table — switched to 30pt opening mode.");
      lastRackCount = rackCount;
      return "initial_meld";
    }

    // 2. Rack dropped by >=3 tiles after 30pt mode -> opening meld done, return to Normal
    if (
      currentMode === "initial_meld" &&
      detection.table_sets.length > 0 &&
      lastRackCount !== null &&
      lastRackCount - rackCount >= 3
    ) {
      hud.setMode("smart");
      hud.setModeNotice("30pt opening done — switched back to Normal mode.");
      userManuallyPickedMode = false;
      lastRackCount = rackCount;
      return "smart";
    }

    hud.setModeNotice(null);
    lastRackCount = rackCount;
    return currentMode;
  };

  const runSolve = async (): Promise<RunAnalysis | null> => {
    if (busy) return null;
    const canvas = findGameCanvas();
    if (!canvas) {
      hud.showError(
        "Game canvas (#unity-canvas) not found yet. Start a match first.",
      );
      return null;
    }
    busy = true;
    hud.setBusy(true);
    hud.setTurnStatus("solving");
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
      const initialStep = hud.renderAnalysis(analysis, false);
      hud.setTurnStatus("ready");
      syncDockLayout(canvas);
      overlay.setVisible(!hud.isCollapsed());
      overlay.render(analysis.detection, primaryPlan);
      overlay.setStepState(initialStep, hud.getCompletedSteps(), false);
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
      const initialStep = hud.renderAnalysis(updated, manualOverride !== null);
      overlay.setVisible(!hud.isCollapsed());
      overlay.render(effectiveDetection, advice.plans[0] ?? null);
      overlay.setStepState(initialStep, hud.getCompletedSteps(), false);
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
    if (!enabled) {
      hud.setTurnStatus("paused");
      return;
    }

    wasMyTurn = false;
    wasInMatch = false;
    hud.setTurnStatus("lobby");
    pollTimer = window.setInterval(() => {
      if (busy) return;
      const canvas = findGameCanvas();
      if (!canvas) return;
      ensureCanvasObserved(canvas);

      void checkCanvasTurnState(canvas)
        .then((turn) => {
          if (!turn.in_match) {
            hud.setTurnStatus("lobby");
            if (wasInMatch || wasMyTurn) {
              wasInMatch = false;
              wasMyTurn = false;
              lastRackCount = null;
              manualOverride = null;
              userManuallyPickedMode = false;
              hud.setMode("smart");
              hud.setModeNotice(null);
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
            wasMyTurn = true;
            hud.setTurnStatus("settling");
            if (settleTimer !== null) window.clearTimeout(settleTimer);
            settleTimer = window.setTimeout(() => {
              settleTimer = null;
              void runSolve();
            }, 450);
          } else if (!turn.is_my_turn && wasMyTurn) {
            wasMyTurn = false;
            hud.setTurnStatus("waiting");
            if (settleTimer !== null) {
              window.clearTimeout(settleTimer);
              settleTimer = null;
            }
            overlay.clear();
            hud.clearResult();
            lastDetection = null;
            lastAnalysis = null;
            manualOverride = null;
          } else if (!turn.is_my_turn) {
            hud.setTurnStatus("waiting");
          }
        })
        .catch(() => {});
    }, 400);
  };

  const hud = new SolverHud(
    {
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
      onCollapseChange: (collapsed) => {
        overlay.setVisible(!collapsed);
        const c = findGameCanvas();
        if (c) syncDockLayout(c);
      },
      onRedock: () => {
        const c = findGameCanvas();
        if (c) syncDockLayout(c);
      },
      onModeChange: (mode) => {
        userManuallyPickedMode = true;
        hud.setModeNotice(null);
        savePrefs({ mode });
        void reRunMode(mode);
      },
      onSelectPlan: (planIdx) => {
        if (!lastDetection || !lastAnalysis) return;
        const plan = lastAnalysis.advice.plans[planIdx] ?? null;
        overlay.render(lastDetection, plan);
      },
      onStepStateChange: (stepIdx, completed, allDone) => {
        overlay.setStepState(stepIdx, completed, allDone);
      },
      onDebugChange: (enabled) => {
        overlay.setDebugMode(enabled);
      },
      onAutoChange: (enabled) => {
        savePrefs({ autoTurn: enabled });
        setAutoTurn(enabled);
      },
      onManualBoardApply: (tableSets, rack) => {
        void reRunMode(hud.getMode(), tableSets, rack);
      },
    },
    {
      initialMode,
      initialAutoTurn,
    },
  );

  const onKeyDown = (e: KeyboardEvent) => {
    if (e.metaKey || e.ctrlKey || e.altKey) return;

    if (isEditableKeyboardEvent(e) || hud.isEditorFocused()) {
      if (e.code === "Escape") {
        e.preventDefault();
        hud.closeEditor();
      }
      return;
    }

    if (e.code === "KeyS") {
      e.preventDefault();
      void runSolve();
    } else if (
      (e.code === "Space" || e.code === "KeyD" || e.code === "ArrowRight") &&
      lastAnalysis?.advice.playable
    ) {
      e.preventDefault();
      hud.stepBy(1);
    } else if (
      (e.code === "KeyA" || e.code === "ArrowLeft") &&
      lastAnalysis?.advice.playable
    ) {
      e.preventDefault();
      hud.stepBy(-1);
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
      if (initialAutoTurn) {
        setAutoTurn(true);
      } else {
        hud.setTurnStatus("paused");
      }
    })
    .catch(() => {});

  return {
    solve: runSolve,
    selectStep: (stepIdx: number | null) => {
      hud.setActiveStep(stepIdx);
    },
    destroy: () => {
      setAutoTurn(false);
      canvasObserver?.disconnect();
      resetContainerTransform();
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
