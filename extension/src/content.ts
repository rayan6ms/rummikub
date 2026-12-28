import {
  analyzeCanvas,
  checkCanvasTurnState,
  findGameCanvas,
  initEngine,
  reRecommendBoard,
} from "./engine";
import { SolverHud } from "./hud";
import { CanvasOverlay } from "./overlay";
import { EDGE_PAD, getDockNeeded } from "./step-tracker";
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
  let prevTurnRackCount: number | null = null;
  let busy = false;
  let pollTimer: number | null = null;
  let settleTimer: number | null = null;
  let retryTimer: number | null = null;
  let wasMyTurn = false;
  let wasInMatch = false;
  let sawLobby = false;
  let turnEndStreak = 0;
  let lobbyMissStreak = 0;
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
    const dockNeeded = getDockNeeded(window.innerWidth);

    let desiredScale = 1;
    let desiredDx = 0;

    if (rightSpace >= dockNeeded) {
      desiredScale = 1;
      desiredDx = 0;
    } else if (combinedSpace >= dockNeeded + EDGE_PAD) {
      // Shift left into unused margin with zero scaling
      desiredScale = 1;
      const neededShift = Math.ceil(dockNeeded - rightSpace);
      const maxShift = Math.max(0, unscaledLeft - EDGE_PAD);
      desiredDx = -Math.min(maxShift, neededShift);
    } else if (unscaledW > 0) {
      // Tight viewport (e.g. 1280×720): proportionally scale left so dock never covers canvas
      const availW = Math.max(
        480,
        window.innerWidth - dockNeeded - EDGE_PAD,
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

  const cancelRetryTimer = (): void => {
    if (retryTimer !== null) {
      window.clearTimeout(retryTimer);
      retryTimer = null;
    }
  };

  /**
   * Patches manual tile edits back onto the detected bounding boxes so overlay arrows
   * still originate from the corrected tile's exact on-screen slot.
   */
  const patchDetectionWithManualTiles = (
    base: BoardDetection,
    tableSets: Tile[][],
    rack: Tile[],
  ): BoardDetection => {
    const patchedTable = tableSets.map((set, sIdx) => {
      const origSet = base.table_sets[sIdx];
      const fallbackTileBBox = origSet?.tiles[origSet.tiles.length - 1]?.bbox ?? {
        x: Math.round(base.width * 0.5),
        y: Math.round(base.rack_top_y * 0.45),
        w: 42,
        h: 56,
      };
      const tiles = set.map((tile, tIdx) => {
        const origTile = origSet?.tiles[tIdx];
        return {
          tile,
          bbox: origTile ? origTile.bbox : fallbackTileBBox,
          confidence: origTile ? origTile.confidence : 1,
          margin: origTile ? origTile.margin : 1,
        };
      });
      const bbox = origSet ? origSet.bbox : fallbackTileBBox;
      return { tiles, bbox };
    });

    const fallbackRackBBox =
      base.rack_tiles[base.rack_tiles.length - 1]?.bbox ?? {
        x: Math.round(base.width * 0.5),
        y: Math.round(base.rack_top_y + 12),
        w: 42,
        h: 56,
      };
    const patchedRack = rack.map((tile, rIdx) => {
      const origTile = base.rack_tiles[rIdx];
      return {
        tile,
        bbox: origTile ? origTile.bbox : fallbackRackBBox,
        confidence: origTile ? origTile.confidence : 1,
        margin: origTile ? origTile.margin : 1,
      };
    });

    return {
      ...base,
      table_sets: patchedTable,
      rack_tiles: patchedRack,
      warnings: [],
    };
  };

  const resolveEffectiveMode = (
    detection: BoardDetection,
    currentMode: GameMode,
    isNewTurn: boolean,
  ): GameMode => {
    const rackCount = detection.rack_tiles.length;

    // 1. Empty table always requires a 30pt initial meld
    if (
      detection.table_sets.length === 0 &&
      currentMode === "smart" &&
      !userManuallyPickedMode
    ) {
      hud.setMode("initial_meld");
      hud.setModeNotice("Empty table — switched to 30pt opening mode.");
      if (isNewTurn || prevTurnRackCount === null) {
        prevTurnRackCount = rackCount;
      }
      return "initial_meld";
    }

    // 2. Only auto-switch 30pt -> Normal at the start of a NEW turn after rack shrunk by >= 3
    //    (prevents mid-opening-turn manual re-scans from prematurely leaving 30pt mode).
    if (
      isNewTurn &&
      currentMode === "initial_meld" &&
      detection.table_sets.length > 0 &&
      prevTurnRackCount !== null &&
      prevTurnRackCount - rackCount >= 3
    ) {
      hud.setMode("smart");
      hud.setModeNotice("30pt opening done — switched back to Normal mode.");
      userManuallyPickedMode = false;
      prevTurnRackCount = rackCount;
      return "smart";
    }

    if (isNewTurn) {
      hud.setModeNotice(null);
      prevTurnRackCount = rackCount;
    } else if (prevTurnRackCount === null) {
      prevTurnRackCount = rackCount;
    }
    return currentMode;
  };

  const runSolve = async (
    opts: { fromAutoTurn?: boolean; allowWarningRetry?: boolean } = {},
  ): Promise<RunAnalysis | null> => {
    if (busy) return null;
    const fromAutoTurn = opts.fromAutoTurn ?? false;
    const allowWarningRetry = opts.allowWarningRetry ?? fromAutoTurn;
    if (!fromAutoTurn) {
      cancelRetryTimer();
    }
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
        (det, curMode) => resolveEffectiveMode(det, curMode, fromAutoTurn),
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

      // If auto-turn caught a tile mid-animation, silently retry once 650ms later
      if (
        allowWarningRetry &&
        analysis.detection.warnings.length > 0 &&
        wasMyTurn
      ) {
        const prevWarnCount = analysis.detection.warnings.length;
        cancelRetryTimer();
        retryTimer = window.setTimeout(() => {
          retryTimer = null;
          if (!wasMyTurn || busy || manualOverride) return;
          void (async () => {
            const c = findGameCanvas();
            if (!c) return;
            try {
              const retry = await analyzeCanvas(c, hud.getMode());
              if (!wasMyTurn || manualOverride) return;
              if (retry.detection.warnings.length < prevWarnCount) {
                lastDetection = retry.detection;
                lastAnalysis = retry;
                const retryPlan = retry.advice.plans[0] ?? null;
                const retryStep = hud.renderAnalysis(retry, false);
                syncDockLayout(c);
                overlay.setVisible(!hud.isCollapsed());
                overlay.render(retry.detection, retryPlan);
                overlay.setStepState(retryStep, hud.getCompletedSteps(), false);
              }
            } catch {
              // Keep original scan result if silent retry fails
            }
          })();
        }, 650);
      }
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
    cancelRetryTimer();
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
        ? patchDetectionWithManualTiles(
            lastDetection,
            manualOverride.tableSets,
            manualOverride.rack,
          )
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

  const clearTurnState = (): void => {
    wasMyTurn = false;
    turnEndStreak = 0;
    cancelRetryTimer();
    if (settleTimer !== null) {
      window.clearTimeout(settleTimer);
      settleTimer = null;
    }
    hud.setTurnStatus("waiting");
    overlay.clear();
    hud.clearResult();
    lastDetection = null;
    lastAnalysis = null;
    manualOverride = null;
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
    cancelRetryTimer();
    if (!enabled) {
      hud.setTurnStatus("paused");
      return;
    }

    wasMyTurn = false;
    wasInMatch = false;
    turnEndStreak = 0;
    lobbyMissStreak = 0;
    hud.setTurnStatus("lobby");
    pollTimer = window.setInterval(() => {
      if (busy) return;
      const canvas = findGameCanvas();
      if (!canvas) return;
      ensureCanvasObserved(canvas);

      void checkCanvasTurnState(canvas)
        .then((turn) => {
          if (!turn.in_match) {
            if (wasInMatch || wasMyTurn) {
              // Debounce 3 polls (1.2s) so brief modals/animations never reset an active match
              lobbyMissStreak += 1;
              if (lobbyMissStreak < 3) return;
              wasInMatch = false;
              wasMyTurn = false;
              sawLobby = true;
              turnEndStreak = 0;
              lobbyMissStreak = 0;
              prevTurnRackCount = null;
              manualOverride = null;
              userManuallyPickedMode = false;
              cancelRetryTimer();
              if (settleTimer !== null) {
                window.clearTimeout(settleTimer);
                settleTimer = null;
              }
              hud.setMode("smart");
              hud.setModeNotice(null);
              hud.setTurnStatus("lobby");
              overlay.clear();
              hud.clearResult();
              hud.setCollapsed(true);
            } else {
              sawLobby = true;
              hud.setTurnStatus("lobby");
              if (!hud.isCollapsed() && !lastAnalysis) {
                hud.setCollapsed(true);
              }
            }
            return;
          }

          lobbyMissStreak = 0;

          if (!wasInMatch) {
            wasInMatch = true;
            hud.setCollapsed(false);
            // Every fresh match starting from the lobby requires a 30pt initial meld,
            // even when an opponent goes first and puts sets on the table before Turn 1!
            if (sawLobby) {
              prevTurnRackCount = null;
              userManuallyPickedMode = false;
              hud.setMode("initial_meld");
              hud.setModeNotice("New match — 30pt opening mode active.");
            }
            syncDockLayout(canvas);
          }

          if (turn.is_my_turn && !wasMyTurn) {
            wasMyTurn = true;
            turnEndStreak = 0;
            hud.setTurnStatus("settling");
            if (settleTimer !== null) window.clearTimeout(settleTimer);
            settleTimer = window.setTimeout(() => {
              settleTimer = null;
              void runSolve({ fromAutoTurn: true, allowWarningRetry: true });
            }, 450);
          } else if (wasMyTurn) {
            if (turn.opponent_turn) {
              // An opponent's green ring lit up: confirm turn end after 2 polls (800ms)
              turnEndStreak += 1;
              if (turnEndStreak >= 2) {
                clearTurnState();
              }
            } else if (turn.is_my_turn || turn.is_low_time) {
              // Keep active plan & arrows alive throughout green AND low-time red countdown!
              turnEndStreak = 0;
            } else {
              // Debounce 4 polls (1.6s) before clearing in case the arc briefly flashed/drained
              turnEndStreak += 1;
              if (turnEndStreak >= 4) {
                clearTurnState();
              }
            }
          } else {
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
        if (!lastAnalysis) return;
        const plan = lastAnalysis.advice.plans[planIdx] ?? null;
        overlay.render(lastAnalysis.detection, plan);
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
      initialCollapsed: initialAutoTurn,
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
      !hud.isCollapsed() &&
      lastAnalysis?.advice.playable
    ) {
      e.preventDefault();
      hud.stepBy(1);
    } else if (
      (e.code === "KeyA" || e.code === "ArrowLeft") &&
      !hud.isCollapsed() &&
      lastAnalysis?.advice.playable
    ) {
      e.preventDefault();
      hud.stepBy(-1);
    } else if (e.code === "Escape") {
      if (hud.handleEscape()) {
        e.preventDefault();
        return;
      }
      cancelRetryTimer();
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
