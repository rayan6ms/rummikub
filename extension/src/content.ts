import {
  patchDetectionWithManualTiles,
  resolveEffectiveModeTransition,
} from "./board-patch";
import {
  analyzeCanvas,
  capturePollThumbnail,
  checkCanvasTurnState,
  computeBoardFrameDelta,
  detectCanvasOnly,
  findGameCanvas,
  initEngine,
  reRecommendBoard,
} from "./engine";
import { SolverHud } from "./hud";
import { CanvasOverlay } from "./overlay";
import {
  EDGE_PAD,
  getDockNeeded,
  isStepCompletedOnLiveBoard,
} from "./step-tracker";
import type { BoardDetection, GameMode, RunAnalysis, Tile } from "./types";

export interface MountConfig {
  wasmUrl?: string;
  autoTurn?: boolean;
  autoStep?: boolean;
}

const PREF_STORAGE_KEY = "rummikub_v2_prefs";

interface StoredPrefs {
  autoTurn?: boolean;
  autoStep?: boolean;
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
  const initialAutoStep =
    config.autoStep !== undefined
      ? config.autoStep
      : (savedPrefs.autoStep ?? true);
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
  let prevTurnTableTileCount: number | null = null;
  let busy = false;
  let autoTurnEnabled = initialAutoTurn;
  let autoStepEnabled = initialAutoStep;
  let autoStepPausedForStep: number | null = null;
  let stepCheckTimer: number | null = null;
  let stepCheckInFlight = false;
  let analysisEpoch = 0;
  let pollEpoch = 0;
  let pollInFlight = false;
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

  const cancelStepCheckTimer = (): void => {
    if (stepCheckTimer !== null) {
      window.clearTimeout(stepCheckTimer);
      stepCheckTimer = null;
    }
  };

  /**
   * After a drag ends on `#unity-canvas`, waits briefly for Unity's tile snap animation
   * to finish and runs a ~8.6ms WASM board scan. If the active step's target set and rack
   * state are satisfied on the live board, automatically checks off the step and advances!
   */
  const scheduleLiveStepCheck = (allowFollowUp = true): void => {
    cancelStepCheckTimer();
    if (
      !autoStepEnabled ||
      busy ||
      stepCheckInFlight ||
      hud.isCollapsed() ||
      hud.isEditorOpen() ||
      manualOverride !== null ||
      !lastAnalysis?.advice.playable
    ) {
      return;
    }
    const plan = hud.getActivePlan();
    if (!plan || !plan.solution.playable || plan.move_plan.steps.length === 0) {
      return;
    }
    const epoch = analysisEpoch;
    stepCheckTimer = window.setTimeout(() => {
      stepCheckTimer = null;
      if (
        epoch !== analysisEpoch ||
        !autoStepEnabled ||
        busy ||
        stepCheckInFlight ||
        hud.isCollapsed() ||
        hud.isEditorOpen() ||
        manualOverride !== null ||
        !lastAnalysis
      ) {
        return;
      }
      const activePlan = hud.getActivePlan();
      if (!activePlan || !activePlan.solution.playable) return;
      const canvas = findGameCanvas();
      if (!canvas) return;

      stepCheckInFlight = true;
      let advanced = false;
      void detectCanvasOnly(canvas)
        .then((liveDet) => {
          if (
            epoch !== analysisEpoch ||
            !autoStepEnabled ||
            hud.isEditorOpen() ||
            manualOverride !== null ||
            !lastAnalysis
          ) {
            return;
          }
          const curPlan = hud.getActivePlan();
          if (!curPlan || !curPlan.solution.playable) return;
          const baseDet = lastAnalysis.detection;
          const activeStep = hud.getActiveStep();
          const completed = hud.getCompletedSteps();

          if (activeStep !== null) {
            if (autoStepPausedForStep === activeStep) return;
            if (
              isStepCompletedOnLiveBoard(
                curPlan,
                activeStep,
                baseDet,
                liveDet,
                completed,
              )
            ) {
              autoStepPausedForStep = null;
              advanced = true;
              hud.stepBy(1);
            }
          } else {
            // Overview mode (<=3 drags / 1-step play): mark all done once every step landed
            const steps = curPlan.move_plan.steps;
            if (steps.length === 0 || completed.size >= steps.length) return;
            const simDone = new Set<number>(completed);
            let allLanded = true;
            for (let i = 0; i < steps.length; i++) {
              if (simDone.has(i)) continue;
              if (
                !isStepCompletedOnLiveBoard(curPlan, i, baseDet, liveDet, simDone)
              ) {
                allLanded = false;
                break;
              }
              simDone.add(i);
            }
            if (allLanded) {
              advanced = true;
              hud.markAllStepsDone();
            }
          }
        })
        .catch(() => {})
        .finally(() => {
          stepCheckInFlight = false;
          // One follow-up check handles slower cross-board Unity tile snap animations
          if (
            !advanced &&
            allowFollowUp &&
            epoch === analysisEpoch &&
            stepCheckTimer === null
          ) {
            scheduleLiveStepCheck(false);
          }
        });
    }, allowFollowUp ? 340 : 420);
  };

  const resolveEffectiveMode = (
    detection: BoardDetection,
    currentMode: GameMode,
    isNewTurn: boolean,
  ): GameMode => {
    const tableTileCount = detection.table_sets.reduce(
      (sum, set) => sum + set.tiles.length,
      0,
    );
    let rackDeadwood = 0;
    let rackHasJoker = false;
    for (const dt of detection.rack_tiles) {
      if (dt.tile.kind === "joker") {
        rackHasJoker = true;
        rackDeadwood += 30;
      } else {
        rackDeadwood += dt.tile.value;
      }
    }
    const transition = resolveEffectiveModeTransition({
      tableSetCount: detection.table_sets.length,
      rackCount: detection.rack_tiles.length,
      currentMode,
      isNewTurn,
      userManuallyPickedMode,
      autoTurnEnabled,
      prevTurnRackCount,
      tableTileCount,
      prevTurnTableTileCount,
      rackDeadwood,
      rackHasJoker,
    });
    prevTurnRackCount = transition.nextPrevRackCount;
    prevTurnTableTileCount = transition.nextPrevTableTileCount;
    if (transition.resetManualPick) {
      userManuallyPickedMode = false;
    }
    if (transition.mode !== currentMode) {
      hud.setMode(transition.mode);
    }
    if (transition.notice !== undefined) {
      hud.setModeNotice(transition.notice);
    }
    return transition.mode;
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
    const epoch = ++analysisEpoch;
    busy = true;
    hud.setBusy(true);
    hud.setTurnStatus("solving");
    try {
      await initEngine(config.wasmUrl);
      if (epoch !== analysisEpoch) return null;
      overlay.attach(canvas);
      ensureCanvasObserved(canvas);
      const analysis = await analyzeCanvas(
        canvas,
        hud.getMode(),
        (det, curMode) => resolveEffectiveMode(det, curMode, fromAutoTurn),
      );
      if (epoch !== analysisEpoch) return null;
      lastDetection = analysis.detection;
      lastAnalysis = analysis;
      manualOverride = null;
      autoStepPausedForStep = null;
      cancelStepCheckTimer();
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
          if (
            epoch !== analysisEpoch ||
            !wasMyTurn ||
            busy ||
            manualOverride ||
            !lastAnalysis
          ) {
            return;
          }
          void (async () => {
            const c = findGameCanvas();
            if (!c) return;
            busy = true;
            try {
              const retry = await analyzeCanvas(
                c,
                hud.getMode(),
                (det, curMode) => resolveEffectiveMode(det, curMode, false),
              );
              if (
                epoch !== analysisEpoch ||
                !wasMyTurn ||
                manualOverride ||
                !lastAnalysis
              ) {
                return;
              }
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
            } finally {
              busy = false;
            }
          })();
        }, 650);
      }
      return analysis;
    } catch (err) {
      if (epoch === analysisEpoch) {
        const msg = err instanceof Error ? err.message : String(err);
        hud.setTurnStatus(
          wasMyTurn ? "ready" : autoTurnEnabled ? "waiting" : "paused",
        );
        hud.showError(`Solve error: ${msg}`);
      }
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
    const epoch = ++analysisEpoch;
    const baseDetection = lastDetection;
    const baseVisionMs = lastAnalysis.visionMs;
    if (overrideTable && overrideRack) {
      manualOverride = { tableSets: overrideTable, rack: overrideRack };
    }
    const activeOverride = manualOverride;
    const tableSets =
      activeOverride?.tableSets ??
      baseDetection.table_sets.map((s) => s.tiles.map((t) => t.tile));
    const rack =
      activeOverride?.rack ?? baseDetection.rack_tiles.map((t) => t.tile);
    busy = true;
    try {
      const { advice, solveMs } = await reRecommendBoard(tableSets, rack, mode);
      if (epoch !== analysisEpoch) return;
      const effectiveDetection: BoardDetection = activeOverride
        ? patchDetectionWithManualTiles(
            baseDetection,
            activeOverride.tableSets,
            activeOverride.rack,
          )
        : baseDetection;
      const updated: RunAnalysis = {
        detection: effectiveDetection,
        advice,
        visionMs: baseVisionMs,
        solveMs,
      };
      lastAnalysis = updated;
      const initialStep = hud.renderAnalysis(updated, activeOverride !== null);
      overlay.setVisible(!hud.isCollapsed());
      overlay.render(effectiveDetection, advice.plans[0] ?? null);
      overlay.setStepState(initialStep, hud.getCompletedSteps(), false);
    } catch (err) {
      if (epoch === analysisEpoch) {
        const msg = err instanceof Error ? err.message : String(err);
        hud.showError(`Strategy error: ${msg}`);
      }
    } finally {
      busy = false;
    }
  };

  const clearTurnState = (): void => {
    analysisEpoch += 1;
    wasMyTurn = false;
    turnEndStreak = 0;
    autoStepPausedForStep = null;
    cancelRetryTimer();
    cancelStepCheckTimer();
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

  let wakePoll: (() => void) | null = null;

  const setAutoTurn = (enabled: boolean): void => {
    autoTurnEnabled = enabled;
    const myPollEpoch = ++pollEpoch;
    pollInFlight = false;
    wakePoll = null;
    if (pollTimer !== null) {
      window.clearTimeout(pollTimer);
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

    /**
     * Waits until consecutive lightweight 240px board thumbnails stop moving (delta <= 1.5)
     * so we never capture mid-slide animation, while triggering faster (~310ms) when still.
     */
    const scheduleSettledSolve = (): void => {
      if (settleTimer !== null) {
        window.clearTimeout(settleTimer);
        settleTimer = null;
      }
      let prevThumb: Uint8Array | null = null;
      let prevW = 0;
      let prevH = 0;
      let checks = 0;
      const maxChecks = 4;

      const tickSettle = (): void => {
        settleTimer = null;
        if (myPollEpoch !== pollEpoch || !wasMyTurn) return;
        const c = findGameCanvas();
        if (!c) return;
        const cur = capturePollThumbnail(c);
        if (cur && prevThumb && cur.width === prevW && cur.height === prevH) {
          const delta = computeBoardFrameDelta(
            prevThumb,
            cur.rgba,
            cur.width,
            cur.height,
          );
          if (delta <= 1.5 || checks >= maxChecks) {
            void runSolve({ fromAutoTurn: true, allowWarningRetry: true });
            return;
          }
        } else if (checks >= maxChecks) {
          void runSolve({ fromAutoTurn: true, allowWarningRetry: true });
          return;
        }
        if (cur) {
          // Copy thumbnail bytes since capturePollThumbnail reuses its canvas buffer
          prevThumb = new Uint8Array(cur.rgba);
          prevW = cur.width;
          prevH = cur.height;
        }
        checks += 1;
        settleTimer = window.setTimeout(tickSettle, 130);
      };

      settleTimer = window.setTimeout(tickSettle, 180);
    };

    const scheduleNextPoll = (delayMs?: number): void => {
      if (myPollEpoch !== pollEpoch || !autoTurnEnabled) return;
      if (pollTimer !== null) {
        window.clearTimeout(pollTimer);
        pollTimer = null;
      }
      if (document.hidden) return;
      const interval = delayMs ?? (wasInMatch ? 400 : 950);
      pollTimer = window.setTimeout(() => {
        pollTimer = null;
        runPollOnce();
      }, interval);
    };

    const runPollOnce = (): void => {
      if (myPollEpoch !== pollEpoch || !autoTurnEnabled) return;
      if (document.hidden) return;
      if (busy || pollInFlight) {
        scheduleNextPoll();
        return;
      }
      const canvas = findGameCanvas();
      if (!canvas) {
        scheduleNextPoll();
        return;
      }
      ensureCanvasObserved(canvas);

      pollInFlight = true;
      void checkCanvasTurnState(canvas)
        .then((turn) => {
          if (myPollEpoch !== pollEpoch) return;
          if (!turn.in_match) {
            if (wasInMatch || wasMyTurn) {
              // Debounce 3 polls (~1.2s) so brief modals/animations never reset an active match
              lobbyMissStreak += 1;
              if (lobbyMissStreak < 3) return;
              analysisEpoch += 1;
              wasInMatch = false;
              wasMyTurn = false;
              sawLobby = true;
              turnEndStreak = 0;
              lobbyMissStreak = 0;
              prevTurnRackCount = null;
              prevTurnTableTileCount = null;
              manualOverride = null;
              userManuallyPickedMode = false;
              cancelRetryTimer();
              if (settleTimer !== null) {
                window.clearTimeout(settleTimer);
                settleTimer = null;
              }
              hud.setMode("smart");
              savePrefs({ mode: "smart" });
              hud.setModeNotice(null);
              hud.setTurnStatus("lobby");
              overlay.clear();
              hud.clearResult();
              lastDetection = null;
              lastAnalysis = null;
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
              prevTurnTableTileCount = null;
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
            scheduleSettledSolve();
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
        .catch(() => {})
        .finally(() => {
          if (myPollEpoch === pollEpoch) {
            pollInFlight = false;
            scheduleNextPoll();
          }
        });
    };

    wakePoll = () => {
      if (!document.hidden && myPollEpoch === pollEpoch && autoTurnEnabled) {
        scheduleNextPoll(150);
      }
    };
    scheduleNextPoll(200);
  };

  const hud = new SolverHud(
    {
      onSolve: () => {
        void runSolve();
      },
      onClear: () => {
        analysisEpoch += 1;
        autoStepPausedForStep = null;
        cancelRetryTimer();
        cancelStepCheckTimer();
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
      onUserDrag: () => {
        resetContainerTransform();
        overlay.syncRect();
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
      onAutoStepChange: (enabled) => {
        autoStepEnabled = enabled;
        autoStepPausedForStep = null;
        savePrefs({ autoStep: enabled });
        if (!enabled) cancelStepCheckTimer();
      },
      onSaveSnapshot: async () => {
        const canvas = findGameCanvas();
        if (!canvas || canvas.width === 0 || canvas.height === 0) {
          hud.showError("No active game canvas to snapshot.");
          return false;
        }
        return new Promise<boolean>((resolve) => {
          requestAnimationFrame(() => {
            canvas.toBlob((blob) => {
              if (!blob) {
                resolve(false);
                return;
              }
              const now = new Date();
              const pad = (n: number) => String(n).padStart(2, "0");
              const stamp = `${now.getFullYear()}${pad(now.getMonth() + 1)}${pad(now.getDate())}-${pad(now.getHours())}${pad(now.getMinutes())}${pad(now.getSeconds())}`;
              const url = URL.createObjectURL(blob);
              const link = document.createElement("a");
              link.href = url;
              link.download = `rummikub-board-${stamp}.png`;
              document.body.appendChild(link);
              link.click();
              link.remove();
              window.setTimeout(() => URL.revokeObjectURL(url), 1000);
              resolve(true);
            }, "image/png");
          });
        });
      },
      onEditorStateChange: (open, selection) => {
        overlay.setPickMode(open, selection, (ref) => {
          hud.selectTileFromCanvas(ref);
        });
      },
      onManualBoardApply: (tableSets, rack) => {
        void reRunMode(hud.getMode(), tableSets, rack);
      },
    },
    {
      initialMode,
      initialAutoTurn,
      initialAutoStep,
      initialCollapsed: initialAutoTurn,
    },
  );

  const onKeyDown = (e: KeyboardEvent) => {
    if (e.metaKey || e.ctrlKey || e.altKey || e.repeat) return;

    if (isEditableKeyboardEvent(e) || hud.isEditorFocused()) {
      if (e.code === "Escape") {
        e.preventDefault();
        hud.closeEditor();
      }
      return;
    }

    if (hud.isEditorOpen()) {
      if (e.code === "Escape") {
        e.preventDefault();
        hud.handleEscape();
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
      autoStepPausedForStep = null;
      hud.stepBy(1);
    } else if (
      (e.code === "KeyA" || e.code === "ArrowLeft") &&
      !hud.isCollapsed() &&
      lastAnalysis?.advice.playable
    ) {
      e.preventDefault();
      const prevStep = hud.stepBy(-1);
      autoStepPausedForStep = prevStep;
    } else if (e.code === "Escape") {
      if (hud.handleEscape()) {
        e.preventDefault();
        return;
      }
      analysisEpoch += 1;
      cancelRetryTimer();
      overlay.clear();
      hud.clearResult();
      lastDetection = null;
      lastAnalysis = null;
      manualOverride = null;
    }
  };
  window.addEventListener("keydown", onKeyDown);

  const onPointerUp = (e: PointerEvent) => {
    const c = findGameCanvas();
    if (!c) return;
    if (e.target === c || c.contains(e.target as Node)) {
      scheduleLiveStepCheck();
    }
  };
  window.addEventListener("pointerup", onPointerUp, { passive: true });

  const onResize = () => {
    const c = findGameCanvas();
    if (c) syncDockLayout(c);
  };
  window.addEventListener("resize", onResize, { passive: true });

  const onVisibilityChange = () => {
    if (!document.hidden) {
      wakePoll?.();
    } else if (pollTimer !== null) {
      window.clearTimeout(pollTimer);
      pollTimer = null;
    }
  };
  document.addEventListener("visibilitychange", onVisibilityChange);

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
      analysisEpoch += 1;
      cancelStepCheckTimer();
      setAutoTurn(false);
      canvasObserver?.disconnect();
      resetContainerTransform();
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("pointerup", onPointerUp);
      window.removeEventListener("resize", onResize);
      document.removeEventListener("visibilitychange", onVisibilityChange);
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
