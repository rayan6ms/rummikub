import {
  HUD_STYLES,
  ICON_CHECK,
  ICON_GEAR,
  ICON_GRIP,
  ICON_JOKER,
  ICON_LEFT,
  ICON_MINUS,
  ICON_PLUS,
} from "./hud-styles";
import {
  buildPlanProvenance,
  DOCK_GAP,
  EDGE_PAD,
  getActiveParkedTiles,
  getDockWidth,
  getPendingRemovals,
  isTransferFromParked,
  shouldStartInSpotlight,
} from "./step-tracker";
import type { PlanProvenance } from "./step-tracker";
import {
  isUncertainTile,
  isValidTileSet,
  parseTileCode,
  setLetter,
  tileAccessibleName,
  tileCode,
  tileColorClass,
  tileColorName,
} from "./types";
import type {
  BoardDetection,
  BoardTileRef,
  GameMode,
  MoveStep,
  RunAnalysis,
  StrategyPlan,
  Tile,
  TileColor,
} from "./types";

export type TurnStatus =
  | "paused"
  | "lobby"
  | "waiting"
  | "settling"
  | "solving"
  | "ready";

export interface HudCallbacks {
  onSolve: () => void;
  onClear: () => void;
  onCollapseChange: (collapsed: boolean) => void;
  onRedock: () => void;
  onUserDrag?: () => void;
  onModeChange: (mode: GameMode) => void;
  onSelectPlan: (planIdx: number) => void;
  onStepStateChange: (
    stepIdx: number | null,
    completedSteps: ReadonlySet<number>,
    allDone: boolean,
  ) => void;
  onDebugChange: (enabled: boolean) => void;
  onAutoChange: (enabled: boolean) => void;
  onAutoStepChange?: (enabled: boolean) => void;
  onSaveSnapshot?: () => Promise<boolean> | boolean;
  onEditorStateChange?: (open: boolean, selection: BoardTileRef | null) => void;
  onManualBoardApply: (tableSets: Tile[][], rack: Tile[]) => void;
}

export interface HudOptions {
  initialMode?: GameMode;
  initialAutoTurn?: boolean;
  initialAutoStep?: boolean;
  initialCollapsed?: boolean;
}

type EditorSelection = BoardTileRef;

export class SolverHud {
  private readonly host: HTMLDivElement;
  private readonly shadow: ShadowRoot;
  private readonly dock: HTMLDivElement;
  private readonly body: HTMLDivElement;
  private readonly footer: HTMLDivElement;
  private readonly solveBtn: HTMLButtonElement;
  private readonly settingsBtn: HTMLButtonElement;
  private readonly collapseBtn: HTMLButtonElement;
  private readonly modeBtns: Map<GameMode, HTMLButtonElement> = new Map();

  private readonly callbacks: HudCallbacks;
  private mode: GameMode;
  private settingsOpen = false;
  private editorOpen = false;
  private editorMode: "visual" | "text" = "visual";
  private debugMode = false;
  private autoMode: boolean;
  private autoStepMode: boolean;
  private userDragged = false;
  private turnStatus: TurnStatus = "lobby";
  private modeNotice: string | null = null;
  private errorMessage: string | null = null;
  private manualActive = false;

  private lastAnalysis: RunAnalysis | null = null;
  private provenance: PlanProvenance | null = null;
  private selectedPlanIdx = 0;
  private activeStepIdx: number | null = null;
  private completedSteps: Set<number> = new Set();
  private allDone = false;

  // Draft editor state preserved across HUD re-renders
  private draftTable: Tile[][] = [];
  private draftRack: Tile[] = [];
  private draftTableText = "";
  private draftRackText = "";
  private draftInvalidTokens: string[] = [];
  private editorSelection: EditorSelection | null = null;
  private pickerColor: TileColor = "Red";
  private showTableInVisual = false;

  constructor(callbacks: HudCallbacks, options: HudOptions = {}) {
    this.callbacks = callbacks;
    this.mode = options.initialMode ?? "smart";
    this.autoMode = options.initialAutoTurn ?? true;
    this.autoStepMode = options.initialAutoStep ?? true;

    this.host = document.createElement("div");
    this.host.id = "rummikub-v2-hud";
    this.shadow = this.host.attachShadow({ mode: "open" });

    const style = document.createElement("style");
    style.textContent = HUD_STYLES;
    this.shadow.appendChild(style);

    this.dock = document.createElement("div");
    this.dock.className = "dock";
    this.dock.setAttribute("role", "region");
    this.dock.setAttribute("aria-label", "Rummikub Tactical Co-Pilot");
    this.shadow.appendChild(this.dock);

    // Two-tier compact header: topbar (Solve + tools) & full-width mode strip
    const header = document.createElement("div");
    header.className = "header";

    const topbar = document.createElement("div");
    topbar.className = "topbar";
    topbar.title = "Drag to move · Double-click to snap back beside board";

    const topLeft = document.createElement("div");
    topLeft.className = "top-left";

    const grip = document.createElement("span");
    grip.className = "drag-grip";
    grip.innerHTML = ICON_GRIP;

    this.solveBtn = document.createElement("button");
    this.solveBtn.type = "button";
    this.solveBtn.className = "solve-btn";
    this.solveBtn.innerHTML = `Solve <span class="kbd">S</span>`;
    this.solveBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      this.setCollapsed(false);
      this.callbacks.onSolve();
    });

    topLeft.append(grip, this.solveBtn);

    const actions = document.createElement("div");
    actions.className = "top-actions";

    this.settingsBtn = document.createElement("button");
    this.settingsBtn.type = "button";
    this.settingsBtn.className = "icon-btn";
    this.settingsBtn.innerHTML = ICON_GEAR;
    this.settingsBtn.title = "Tools & Fix Tiles";
    this.settingsBtn.setAttribute("aria-label", "Tools and Fix Tiles");
    this.settingsBtn.setAttribute("aria-expanded", "false");
    this.settingsBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      if (this.isCollapsed()) {
        this.setCollapsed(false);
        this.settingsOpen = true;
      } else {
        this.settingsOpen = !this.settingsOpen;
      }
      this.settingsBtn.classList.toggle("active", this.settingsOpen);
      this.settingsBtn.setAttribute("aria-expanded", String(this.settingsOpen));
      this.notifyEditorState();
      this.renderBody();
    });

    this.collapseBtn = document.createElement("button");
    this.collapseBtn.type = "button";
    this.collapseBtn.className = "icon-btn";
    this.collapseBtn.innerHTML = ICON_MINUS;
    this.collapseBtn.title = "Minimize panel (keeps current plan)";
    this.collapseBtn.setAttribute("aria-label", "Minimize panel");
    this.collapseBtn.setAttribute("aria-expanded", "true");
    this.collapseBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      this.setCollapsed(!this.dock.classList.contains("collapsed"));
    });

    actions.append(this.settingsBtn, this.collapseBtn);
    topbar.append(topLeft, actions);

    const modeBar = document.createElement("div");
    modeBar.className = "mode-bar";

    const modeSeg = document.createElement("div");
    modeSeg.className = "mode-seg";
    modeSeg.setAttribute("role", "group");
    modeSeg.setAttribute("aria-label", "Game strategy mode");

    const modes: [GameMode, string, string][] = [
      ["initial_meld", "30pt", "Opening turn — 30-point initial meld from rack"],
      ["smart", "Normal", "Balanced play — holds Jokers unless decisive"],
      ["endgame", "Endgame", "Opponent low — dump high points & Jokers now"],
    ];
    for (const [m, label, title] of modes) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = m === this.mode ? "mode-btn active" : "mode-btn";
      btn.textContent = label;
      btn.title = title;
      btn.setAttribute("aria-pressed", String(m === this.mode));
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        if (this.mode === m) return;
        this.mode = m;
        this.syncModeButtons();
        this.callbacks.onModeChange(m);
      });
      this.modeBtns.set(m, btn);
      modeSeg.appendChild(btn);
    }

    modeBar.appendChild(modeSeg);
    header.append(topbar, modeBar);
    this.dock.appendChild(header);
    this.enableDrag(topbar);

    this.body = document.createElement("div");
    this.body.className = "body";
    this.dock.appendChild(this.body);

    this.footer = document.createElement("div");
    this.footer.className = "footer";
    this.footer.innerHTML = `
      <span class="footer-item"><span class="kbd-dark">A</span> Back</span>
      <span class="footer-item"><span class="kbd-dark">Esc</span> Clear</span>
    `;
    this.dock.appendChild(this.footer);

    this.renderBody();
    if (options.initialCollapsed) {
      this.dock.classList.add("collapsed");
      this.collapseBtn.innerHTML = ICON_PLUS;
      this.collapseBtn.title = "Expand panel";
      this.collapseBtn.setAttribute("aria-label", "Expand panel");
      this.collapseBtn.setAttribute("aria-expanded", "false");
    }
    document.documentElement.appendChild(this.host);
  }

  getMode(): GameMode {
    return this.mode;
  }

  setMode(mode: GameMode): void {
    if (this.mode === mode) return;
    this.mode = mode;
    this.syncModeButtons();
  }

  setModeNotice(notice: string | null): void {
    if (this.modeNotice === notice) return;
    this.modeNotice = notice;
    this.renderBody();
  }

  setTurnStatus(status: TurnStatus): void {
    if (this.turnStatus === status) return;
    this.turnStatus = status;
    if (!this.lastAnalysis) {
      this.renderBody();
    }
  }

  getActivePlan(): StrategyPlan | null {
    if (!this.lastAnalysis) return null;
    return this.lastAnalysis.advice.plans[this.selectedPlanIdx] ?? null;
  }

  getActiveStep(): number | null {
    return this.activeStepIdx;
  }

  getCompletedSteps(): ReadonlySet<number> {
    return this.completedSteps;
  }

  isEditorOpen(): boolean {
    return this.editorOpen;
  }

  isEditorFocused(): boolean {
    const active = this.shadow.activeElement;
    if (!(active instanceof HTMLElement)) return false;
    return (
      active.tagName === "INPUT" ||
      active.tagName === "TEXTAREA" ||
      active.tagName === "SELECT"
    );
  }

  closeEditor(): void {
    if (!this.editorOpen) return;
    this.editorOpen = false;
    this.editorSelection = null;
    this.notifyEditorState();
    this.renderBody();
  }

  /**
   * Selects a tile directly clicked on `#unity-canvas` while Fix Tiles is open,
   * opening the inline color/number picker for that exact tile.
   */
  selectTileFromCanvas(ref: BoardTileRef): void {
    if (!this.lastAnalysis) return;
    if (this.editorMode === "text") {
      const parsed = this.parseDraftText();
      if (parsed.invalid.length === 0) {
        this.draftTable = parsed.table;
        this.draftRack = parsed.rack;
      }
      this.editorMode = "visual";
    }
    const tile = this.getDraftTile(ref);
    if (!tile) return;
    this.settingsOpen = true;
    this.editorOpen = true;
    if (ref.zone === "table") {
      this.showTableInVisual = true;
    }
    this.settingsBtn.classList.add("active");
    this.settingsBtn.setAttribute("aria-expanded", "true");
    this.selectEditorTile(ref.zone, ref.setIdx, ref.tileIdx, tile);
    const picker = this.body.querySelector(".picker-box");
    picker?.scrollIntoView({ block: "nearest" });
  }

  private notifyEditorState(): void {
    this.callbacks.onEditorStateChange?.(
      this.editorOpen && this.settingsOpen && this.lastAnalysis !== null,
      this.editorSelection,
    );
  }

  /** Marks all steps in the active plan as complete (used by live Auto-step). */
  markAllStepsDone(): void {
    const plan = this.getActivePlan();
    if (!plan || plan.move_plan.steps.length === 0) return;
    for (let i = 0; i < plan.move_plan.steps.length; i++) {
      this.completedSteps.add(i);
    }
    this.activeStepIdx = null;
    this.allDone = true;
    this.callbacks.onStepStateChange(null, this.completedSteps, true);
    this.renderBody();
  }

  /**
   * Handles Escape progressively so pressing Esc closes pickers/drawers first
   * instead of immediately wiping the current board solution.
   * Returns true if Escape was consumed by a UI drawer/picker.
   */
  handleEscape(): boolean {
    if (this.editorSelection !== null) {
      this.editorSelection = null;
      this.notifyEditorState();
      this.renderBody();
      return true;
    }
    if (this.editorOpen) {
      this.editorOpen = false;
      this.notifyEditorState();
      this.renderBody();
      return true;
    }
    if (this.settingsOpen) {
      this.settingsOpen = false;
      this.settingsBtn.classList.remove("active");
      this.settingsBtn.setAttribute("aria-expanded", "false");
      this.notifyEditorState();
      this.renderBody();
      return true;
    }
    return false;
  }

  /** Position cleanly beside the game canvas using shared responsive layout constants. */
  positionNearCanvas(canvas: HTMLCanvasElement): void {
    if (this.userDragged) {
      this.clampDockBounds();
      return;
    }
    const rect = canvas.getBoundingClientRect();
    const dockW = this.isCollapsed()
      ? this.dock.offsetWidth || 120
      : getDockWidth(window.innerWidth);
    const rightSpace = window.innerWidth - rect.right;
    const leftSpace = rect.left;
    const dockH = this.dock.offsetHeight || 320;
    const maxTop = Math.max(EDGE_PAD, window.innerHeight - dockH - EDGE_PAD);
    const alignedTop = Math.max(EDGE_PAD, Math.min(maxTop, Math.round(rect.top)));

    if (rightSpace >= dockW + DOCK_GAP + EDGE_PAD - 2) {
      const left = Math.min(
        window.innerWidth - dockW - EDGE_PAD,
        Math.round(rect.right + DOCK_GAP),
      );
      this.dock.style.left = `${left}px`;
      this.dock.style.top = `${alignedTop}px`;
      this.dock.style.right = "auto";
    } else if (leftSpace >= dockW + DOCK_GAP + EDGE_PAD - 2) {
      const left = Math.max(EDGE_PAD, Math.round(rect.left - dockW - DOCK_GAP));
      this.dock.style.left = `${left}px`;
      this.dock.style.top = `${alignedTop}px`;
      this.dock.style.right = "auto";
    } else {
      this.dock.style.left = "auto";
      this.dock.style.right = `${EDGE_PAD}px`;
      this.dock.style.top = `${EDGE_PAD}px`;
    }
    this.clampDockBounds();
  }

  /** Keep the dock inside the viewport even after expanding Settings / Fix Tiles / Overview. */
  private clampDockBounds(): void {
    const rect = this.dock.getBoundingClientRect();
    let top = Number.isFinite(rect.top) ? Math.max(EDGE_PAD, Math.round(rect.top)) : EDGE_PAD;
    const availBelow = window.innerHeight - top - EDGE_PAD;
    if (!this.userDragged && this.dock.scrollHeight > availBelow && top > EDGE_PAD) {
      top = Math.max(EDGE_PAD, window.innerHeight - this.dock.scrollHeight - EDGE_PAD);
      this.dock.style.top = `${top}px`;
    }
    const maxH = Math.max(160, window.innerHeight - top - EDGE_PAD);
    this.dock.style.maxHeight = `${maxH}px`;
  }

  setCollapsed(collapsed: boolean): void {
    const prev = this.dock.classList.contains("collapsed");
    this.dock.classList.toggle("collapsed", collapsed);
    this.collapseBtn.innerHTML = collapsed ? ICON_PLUS : ICON_MINUS;
    this.collapseBtn.title = collapsed
      ? "Expand panel"
      : "Minimize panel (keeps current plan)";
    this.collapseBtn.setAttribute(
      "aria-label",
      collapsed ? "Expand panel" : "Minimize panel",
    );
    this.collapseBtn.setAttribute("aria-expanded", String(!collapsed));
    if (prev !== collapsed) {
      this.callbacks.onCollapseChange(collapsed);
    }
  }

  isCollapsed(): boolean {
    return this.dock.classList.contains("collapsed");
  }

  isUserDragged(): boolean {
    return this.userDragged;
  }

  setBusy(busy: boolean): void {
    this.solveBtn.disabled = busy;
    this.solveBtn.innerHTML = busy
      ? "Scanning…"
      : `Solve <span class="kbd">S</span>`;
  }

  setActiveStep(stepIdx: number | null): void {
    this.allDone = false;
    this.activeStepIdx = stepIdx;
    this.callbacks.onStepStateChange(
      this.activeStepIdx,
      this.completedSteps,
      this.allDone,
    );
    this.renderBody();
  }

  stepBy(delta: number): number | null {
    const plan = this.getActivePlan();
    if (!plan || plan.move_plan.steps.length === 0) return null;
    const len = plan.move_plan.steps.length;

    if (this.allDone) {
      if (delta < 0) {
        this.allDone = false;
        this.completedSteps.delete(len - 1);
        this.activeStepIdx = len - 1;
      } else {
        // Restart cleanly from Step 1
        this.allDone = false;
        this.completedSteps.clear();
        this.activeStepIdx = 0;
      }
    } else if (this.activeStepIdx === null) {
      if (len === 1 && delta > 0) {
        this.completedSteps.add(0);
        this.allDone = true;
      } else if (delta > 0) {
        // Resume at the first uncompleted step rather than re-starting an already completed Step 1
        let firstUncompleted = 0;
        while (firstUncompleted < len && this.completedSteps.has(firstUncompleted)) {
          firstUncompleted++;
        }
        this.activeStepIdx = firstUncompleted < len ? firstUncompleted : 0;
      } else {
        this.activeStepIdx = len - 1;
      }
    } else if (delta > 0) {
      this.completedSteps.add(this.activeStepIdx);
      const next = this.activeStepIdx + 1;
      if (next >= len) {
        this.activeStepIdx = null;
        this.allDone = true;
      } else {
        this.activeStepIdx = next;
      }
    } else {
      const prev = this.activeStepIdx - 1;
      if (prev < 0) {
        this.activeStepIdx = null;
      } else {
        this.completedSteps.delete(prev);
        this.activeStepIdx = prev;
      }
    }

    this.callbacks.onStepStateChange(
      this.activeStepIdx,
      this.completedSteps,
      this.allDone,
    );
    this.renderBody();
    return this.activeStepIdx;
  }

  showError(message: string): void {
    this.errorMessage = message;
    this.lastAnalysis = null;
    this.provenance = null;
    this.completedSteps.clear();
    this.allDone = false;
    this.renderBody();
  }

  clearResult(): void {
    this.errorMessage = null;
    this.lastAnalysis = null;
    this.provenance = null;
    this.selectedPlanIdx = 0;
    this.activeStepIdx = null;
    this.completedSteps.clear();
    this.allDone = false;
    this.manualActive = false;
    this.editorOpen = false;
    this.editorSelection = null;
    this.notifyEditorState();
    this.renderBody();
  }

  renderAnalysis(analysis: RunAnalysis, isManualOverride = false): number | null {
    this.errorMessage = null;
    this.lastAnalysis = analysis;
    this.manualActive = isManualOverride;
    this.editorOpen = false;
    this.editorSelection = null;
    this.notifyEditorState();
    this.selectedPlanIdx = 0;
    this.completedSteps.clear();
    this.allDone = false;
    const firstPlan = analysis.advice.plans[0] ?? null;
    this.provenance = firstPlan
      ? buildPlanProvenance(firstPlan.move_plan)
      : null;
    this.syncDraftFromDetection(analysis.detection);
    // Keep simple <=3-drag pure-rack turns in Overview (all arrows at once);
    // spotlight Step 1 immediately on complex or multi-dependency moves.
    this.activeStepIdx = shouldStartInSpotlight(firstPlan) ? 0 : null;
    this.setCollapsed(false);
    this.renderBody();
    return this.activeStepIdx;
  }

  destroy(): void {
    this.host.remove();
  }

  private syncDraftFromDetection(det: BoardDetection): void {
    this.draftTable = det.table_sets.map((s) => s.tiles.map((t) => t.tile));
    this.draftRack = det.rack_tiles.map((t) => t.tile);
    this.syncDraftTextFromTiles();
    this.draftInvalidTokens = [];
    this.editorSelection = null;
  }

  private syncDraftTextFromTiles(): void {
    this.draftTableText = this.draftTable
      .map((s) => s.map((t) => tileCode(t)).join(" "))
      .join("\n");
    this.draftRackText = this.draftRack.map((t) => tileCode(t)).join(" ");
  }

  private openFixTiles(expandTable = false): void {
    this.settingsOpen = true;
    this.editorOpen = true;
    if (expandTable) {
      this.showTableInVisual = true;
    }
    this.settingsBtn.classList.add("active");
    this.settingsBtn.setAttribute("aria-expanded", "true");
    this.notifyEditorState();
    this.renderBody();
  }

  private renderBody(): void {
    this.renderBodyContent();
    this.clampDockBounds();
  }

  private renderBodyContent(): void {
    this.body.replaceChildren();

    if (this.settingsOpen) {
      this.body.appendChild(this.buildSettingsDrawer());
    }

    if (this.modeNotice) {
      const notice = document.createElement("div");
      notice.className = "notice-bar";
      notice.setAttribute("role", "status");
      notice.textContent = this.modeNotice;
      this.body.appendChild(notice);
    }

    if (this.errorMessage) {
      const errBox = document.createElement("div");
      errBox.className = "verdict err";
      errBox.setAttribute("role", "alert");
      errBox.innerHTML = `<div class="verdict-title">Couldn't scan board</div><div class="verdict-sub">${escapeHtml(this.errorMessage)}</div>`;
      const actions = document.createElement("div");
      actions.className = "verdict-actions";
      const retryBtn = document.createElement("button");
      retryBtn.type = "button";
      retryBtn.className = "mini-btn primary";
      retryBtn.textContent = "Retry Scan";
      retryBtn.addEventListener("click", () => this.callbacks.onSolve());
      actions.appendChild(retryBtn);
      errBox.appendChild(actions);
      this.body.appendChild(errBox);
      return;
    }

    const analysis = this.lastAnalysis;
    if (!analysis) {
      this.body.appendChild(this.buildStatusStrip());
      return;
    }

    const { advice, detection } = analysis;

    // Board-scan warnings in amber (not fatal red), showing ALL warnings
    if (detection.warnings && detection.warnings.length > 0) {
      const warnBox = document.createElement("div");
      warnBox.className = "verdict warn";
      warnBox.setAttribute("role", "status");
      const listHtml = detection.warnings
        .map((w) => `<div>${escapeHtml(w)}</div>`)
        .join("");
      warnBox.innerHTML = `<div class="verdict-title">Check board scan</div><div class="verdict-sub">${listHtml}</div>`;
      const actions = document.createElement("div");
      actions.className = "verdict-actions";
      const fixBtn = document.createElement("button");
      fixBtn.type = "button";
      fixBtn.className = "mini-btn active";
      fixBtn.textContent = "Fix Tiles";
      fixBtn.addEventListener("click", () => this.openFixTiles(true));
      actions.appendChild(fixBtn);
      warnBox.appendChild(actions);
      this.body.appendChild(warnBox);
    }

    if (this.manualActive) {
      const manualNotice = document.createElement("div");
      manualNotice.className = "notice-bar";
      manualNotice.textContent =
        "Manual tiles active — edited tiles synced to overlay.";
      this.body.appendChild(manualNotice);
    }

    if (!advice.playable || advice.plans.length === 0) {
      const box = document.createElement("div");
      box.className = "verdict draw";
      box.setAttribute("role", "status");
      box.setAttribute("aria-live", "polite");
      box.innerHTML = `<div class="verdict-title">${escapeHtml(advice.headline)}</div><div class="verdict-sub">${escapeHtml(advice.tip)}</div>`;
      const actions = document.createElement("div");
      actions.className = "verdict-actions";
      const fixBtn = document.createElement("button");
      fixBtn.type = "button";
      fixBtn.className = "mini-btn";
      fixBtn.textContent = "Wrong scan? Fix Tiles";
      fixBtn.addEventListener("click", () => this.openFixTiles());
      actions.appendChild(fixBtn);
      box.appendChild(actions);
      this.body.appendChild(box);
      return;
    }

    const plan = advice.plans[this.selectedPlanIdx] ?? advice.plans[0];
    const isWin = plan.kind === "win";

    // 1. Verdict banner (or celebratory completion card when all steps are done!)
    if (this.allDone) {
      const doneBox = document.createElement("div");
      doneBox.className = `verdict ${isWin ? "win" : "play"}`;
      doneBox.setAttribute("role", "status");
      doneBox.setAttribute("aria-live", "polite");
      const count = plan.move_plan.steps.length;
      doneBox.innerHTML = `
        <div class="verdict-title">${isWin ? "All steps done — finish to win!" : `All ${count} steps done`}</div>
        <div class="verdict-sub">Check your board and tap End Turn when ready.</div>
      `;
      const actions = document.createElement("div");
      actions.className = "verdict-actions";

      const restartBtn = document.createElement("button");
      restartBtn.type = "button";
      restartBtn.className = "mini-btn primary";
      restartBtn.textContent = "Restart Steps";
      restartBtn.addEventListener("click", () => {
        this.allDone = false;
        this.completedSteps.clear();
        this.activeStepIdx = 0;
        this.callbacks.onStepStateChange(0, this.completedSteps, false);
        this.renderBody();
      });

      const clearBtn = document.createElement("button");
      clearBtn.type = "button";
      clearBtn.className = "mini-btn";
      clearBtn.textContent = "Clear";
      clearBtn.addEventListener("click", () => this.callbacks.onClear());

      actions.append(restartBtn, clearBtn);
      doneBox.appendChild(actions);
      this.body.appendChild(doneBox);
    } else {
      const verdict = document.createElement("div");
      const verdictTone = isWin
        ? "win"
        : plan.solution.playable
          ? "play"
          : "draw";
      verdict.className = `verdict ${verdictTone}`;
      verdict.setAttribute("role", "status");
      verdict.setAttribute("aria-live", "polite");
      const deadwoodDrop = Math.max(
        0,
        advice.rack_now.deadwood_points - plan.rack_after.deadwood_points,
      );
      const titleText =
        this.selectedPlanIdx === 0
          ? advice.headline
          : formatSecondaryHeadline(plan, deadwoodDrop);
      const subText =
        this.selectedPlanIdx === 0
          ? advice.tip
          : !plan.solution.playable
            ? `${plan.reason} · ${plan.rack_after.deadwood_points} pts in hand`
            : `${plan.reason} · ${plan.move_plan.total_drags} drag${plan.move_plan.total_drags === 1 ? "" : "s"} · ${plan.rack_after.deadwood_points} pts left`;
      verdict.innerHTML = `<div class="verdict-title">${escapeHtml(titleText)}</div><div class="verdict-sub">${escapeHtml(subText)}</div>`;
      this.body.appendChild(verdict);
    }

    // 2. Plan switcher tabs with explicit drag counts
    if (advice.plans.length > 1) {
      const tabs = document.createElement("div");
      tabs.className = "plan-tabs";
      tabs.setAttribute("role", "tablist");
      tabs.setAttribute("aria-label", "Play options");
      advice.plans.forEach((p, idx) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className =
          idx === this.selectedPlanIdx ? "plan-tab active" : "plan-tab";
        btn.setAttribute("role", "tab");
        btn.setAttribute("aria-selected", String(idx === this.selectedPlanIdx));
        const d = p.move_plan.total_drags;
        const pillText = p.solution.playable
          ? `${d} drag${d === 1 ? "" : "s"}`
          : "draw";
        btn.innerHTML = `${escapeHtml(p.label)} <span class="plan-drag-pill">${pillText}</span>`;
        btn.addEventListener("click", () => {
          if (this.selectedPlanIdx === idx) return;
          this.selectedPlanIdx = idx;
          this.completedSteps.clear();
          this.allDone = false;
          this.provenance = buildPlanProvenance(p.move_plan);
          this.activeStepIdx = shouldStartInSpotlight(p) ? 0 : null;
          this.callbacks.onSelectPlan(idx);
          this.callbacks.onStepStateChange(
            this.activeStepIdx,
            this.completedSteps,
            false,
          );
          this.renderBody();
        });
        tabs.appendChild(btn);
      });
      this.body.appendChild(tabs);
    }

    const steps = plan.move_plan.steps;
    const touchedLabels = new Map<number, string>();
    plan.solution.touched_sets.forEach((setIdx, order) => {
      touchedLabels.set(setIdx, setLetter(order));
    });

    // 3. Parked-on-felt tray (tiles pulled OUT in completed steps awaiting placement)
    if (this.provenance && !this.allDone) {
      const parked = getActiveParkedTiles(this.provenance, this.completedSteps);
      if (parked.length > 0) {
        const tray = document.createElement("div");
        tray.className = "parked-tray";
        const head = document.createElement("div");
        head.className = "parked-head";
        head.textContent = "Parked on felt";
        tray.appendChild(head);

        const plist = document.createElement("div");
        plist.className = "parked-list";
        for (const item of parked) {
          const wrap = document.createElement("span");
          wrap.className = "parked-item";
          wrap.appendChild(makeTileChip(item.tile, "kept", true));
          const dest = document.createElement("span");
          dest.className = "parked-dest";
          dest.textContent =
            item.toStepIdx !== null ? `→ Step ${item.toStepIdx + 1}` : "parked";
          wrap.appendChild(dest);
          plist.appendChild(wrap);
        }
        tray.appendChild(plist);
        this.body.appendChild(tray);
      }
    }

    // 4. Step controls (hidden on 1-step plans to avoid redundant chrome!)
    if (steps.length > 1) {
      const nav = document.createElement("div");
      nav.className = "step-nav";
      const lbl = document.createElement("span");
      lbl.className = "step-nav-label";
      lbl.textContent = this.allDone
        ? `Done (${steps.length}/${steps.length})`
        : this.activeStepIdx === null
          ? `Overview (${steps.length} steps)`
          : `Step ${this.activeStepIdx + 1} of ${steps.length}`;

      const stepper = document.createElement("div");
      stepper.className = "stepper";

      const allBtn = document.createElement("button");
      allBtn.type = "button";
      allBtn.className =
        !this.allDone && this.activeStepIdx === null
          ? "step-btn active"
          : "step-btn";
      allBtn.textContent = "All";
      allBtn.setAttribute(
        "aria-pressed",
        String(!this.allDone && this.activeStepIdx === null),
      );
      allBtn.addEventListener("click", () => {
        this.allDone = false;
        this.activeStepIdx = null;
        this.callbacks.onStepStateChange(null, this.completedSteps, false);
        this.renderBody();
      });

      const prevBtn = document.createElement("button");
      prevBtn.type = "button";
      prevBtn.className = "step-btn icon-only";
      prevBtn.innerHTML = ICON_LEFT;
      prevBtn.title = "Previous step (A or ←)";
      prevBtn.setAttribute("aria-label", "Previous step");
      prevBtn.addEventListener("click", () => {
        this.stepBy(-1);
      });

      const nextBtn = document.createElement("button");
      nextBtn.type = "button";
      nextBtn.className = "step-btn primary";
      const isLast = this.activeStepIdx === steps.length - 1;
      nextBtn.innerHTML = this.allDone
        ? `Restart`
        : isLast
          ? `Finish <span class="kbd">Space</span>`
          : `Next <span class="kbd">Space</span>`;
      nextBtn.title = "Mark step done & advance (Space, D, or →)";
      nextBtn.addEventListener("click", () => {
        this.stepBy(1);
      });

      stepper.append(allBtn, prevBtn, nextBtn);
      nav.append(lbl, stepper);
      this.body.appendChild(nav);
    }

    // Overview legend when in `All` mode on multi-step plans
    if (!this.allDone && this.activeStepIdx === null && steps.length > 1) {
      const legend = document.createElement("div");
      legend.className = "overview-legend";
      const hasDissolved = plan.move_plan.dissolved_sets.length > 0;
      const parts: string[] = [];
      if (hasDissolved) {
        parts.push("Solid = edit in place · Dashed = break up");
      }
      if (plan.move_plan.total_drags > 3) {
        parts.push("Pick any step below for drag arrows.");
      }
      if (parts.length > 0) {
        legend.textContent = parts.join(" · ");
        this.body.appendChild(legend);
      }
    }

    // 5. Compact single-row step progress strip + focused active step card:
    //    - In Spotlight mode: compact clickable pill strip + ONLY the active step + 1-line "Next" peek
    //    - In Overview ("All") mode: concise roadmap rows with actual tile targets
    if (steps.length > 1) {
      this.body.appendChild(this.buildStepProgressStrip(steps, touchedLabels));
    }

    if (steps.length > 0 && !this.allDone) {
      if (steps.length === 1) {
        this.body.appendChild(
          this.buildActiveStepCard(steps[0], 0, touchedLabels),
        );
      } else if (this.activeStepIdx !== null && steps[this.activeStepIdx]) {
        const curIdx = this.activeStepIdx;
        this.body.appendChild(
          this.buildActiveStepCard(steps[curIdx], curIdx, touchedLabels),
        );
        if (curIdx + 1 < steps.length) {
          this.body.appendChild(
            this.buildNextStepPeek(steps[curIdx + 1], curIdx + 1, touchedLabels),
          );
        }
      } else {
        // Overview ("All") mode: show compact roadmap rows
        const list = document.createElement("div");
        list.className = "steps-list";
        steps.forEach((step, idx) => {
          list.appendChild(this.buildCollapsedStepRow(step, idx, touchedLabels));
        });
        this.body.appendChild(list);
      }
    }
  }

  private buildStatusStrip(): HTMLDivElement {
    const bar = document.createElement("div");
    bar.className = "status-bar";
    bar.setAttribute("role", "status");
    bar.setAttribute("aria-live", "polite");

    const left = document.createElement("span");
    left.className = "status-left";
    const dot = document.createElement("span");
    dot.className = "status-dot";
    const text = document.createElement("span");

    switch (this.turnStatus) {
      case "paused":
        text.textContent = "Auto-turn paused · Press S to scan";
        break;
      case "lobby":
        dot.classList.add("live");
        text.textContent = "Ready · Waiting for match";
        break;
      case "waiting":
        dot.classList.add("live");
        text.textContent = "Watching · Waiting for your turn";
        break;
      case "settling":
        dot.classList.add("busy");
        text.textContent = "Your turn — scanning board…";
        break;
      case "solving":
        dot.classList.add("busy");
        text.textContent = "Scanning board…";
        break;
      default:
        dot.classList.add("live");
        text.textContent = "Ready · Press S anytime";
        break;
    }

    left.append(dot, text);
    bar.appendChild(left);
    return bar;
  }

  private buildActiveStepCard(
    step: MoveStep,
    idx: number,
    touchedLabels: Map<number, string>,
  ): HTMLDivElement {
    const card = document.createElement("div");
    card.className = "step-card-active";

    const head = document.createElement("div");
    head.className = "step-head";

    const pendingRemovals =
      step.kind === "modify_set"
        ? getPendingRemovals(
            idx,
            step.removed,
            this.provenance,
            this.completedSteps,
          )
        : [];

    if (step.kind === "modify_set") {
      const letter = touchedLabels.get(step.anchor_set_idx) ?? "?";
      head.innerHTML = `
        <span class="step-num"><span class="num-circle">${idx + 1}</span> Edit <span class="set-tag">${letter}</span></span>
        <span class="step-meta">+${step.added.length} tile${step.added.length === 1 ? "" : "s"}</span>
      `;
    } else {
      head.innerHTML = `
        <span class="step-num"><span class="num-circle">${idx + 1}</span> <span class="set-tag new">New</span></span>
        <span class="step-meta">Open felt</span>
      `;
    }
    card.appendChild(head);

    // Only show Pull Out chips for tiles that have NOT already been moved in an earlier step
    if (pendingRemovals.length > 0) {
      const outBox = document.createElement("div");
      outBox.className = "out-section";
      const outLbl = document.createElement("span");
      outLbl.className = "out-label";
      outLbl.textContent = "Pull out";
      outBox.appendChild(outLbl);

      pendingRemovals.forEach((rem) => {
        const wrap = document.createElement("span");
        wrap.className = "out-chip-wrap";
        wrap.appendChild(makeTileChip(rem.tile, "kept", true));
        if (rem.targetStepIdx !== null) {
          const note = document.createElement("span");
          note.className = "out-arrow-note";
          note.textContent =
            rem.reason === "earlier"
              ? `used in Step ${rem.targetStepIdx + 1}`
              : `park → Step ${rem.targetStepIdx + 1}`;
          wrap.appendChild(note);
        }
        outBox.appendChild(wrap);
      });
      card.appendChild(outBox);
    }

    // Resulting set tile chips with high-contrast 11px source tags
    const row = document.createElement("div");
    row.className = "tile-row";

    if (step.kind === "modify_set") {
      const incoming = step.added.map((tr, i) => ({ tr, idx: i }));
      for (const tile of step.after.tiles) {
        const matchIdx = incoming.findIndex(
          (item) =>
            tileCode(item.tr.tile) === tileCode(tile) ||
            (item.tr.tile.kind === "joker" && tile.kind === "joker"),
        );
        if (matchIdx >= 0) {
          const [{ tr, idx: trIdx }] = incoming.splice(matchIdx, 1);
          const isParked =
            tr.from.kind === "table_set" &&
            isTransferFromParked(idx, trIdx, this.provenance, this.completedSteps);
          const origin =
            tr.from.kind === "rack"
              ? "rack"
              : isParked
                ? "parked"
                : "table";
          const srcLabel =
            tr.from.kind === "rack"
              ? "Rack"
              : isParked
                ? "Parked"
                : touchedLabels.get(tr.from.set_idx) ?? "?";
          row.appendChild(makeTileWithTag(tile, origin, srcLabel));
        } else {
          row.appendChild(makeTileWithTag(tile, "kept", null));
        }
      }
    } else {
      step.transfers.forEach((tr, i) => {
        const isParked =
          tr.from.kind === "table_set" &&
          isTransferFromParked(idx, i, this.provenance, this.completedSteps);
        const origin =
          tr.from.kind === "rack"
            ? "rack"
            : isParked
              ? "parked"
              : "table";
        const srcLabel =
          tr.from.kind === "rack"
            ? "Rack"
            : isParked
              ? "Parked"
              : touchedLabels.get(tr.from.set_idx) ?? "?";
        row.appendChild(makeTileWithTag(tr.tile, origin, srcLabel));
      });
    }

    card.appendChild(row);
    return card;
  }

  private buildStepProgressStrip(
    steps: MoveStep[],
    touchedLabels: Map<number, string>,
  ): HTMLDivElement {
    const strip = document.createElement("div");
    strip.className = "step-strip";
    strip.setAttribute("role", "group");
    strip.setAttribute("aria-label", "Step progress");

    steps.forEach((step, idx) => {
      const isActive = !this.allDone && this.activeStepIdx === idx;
      const isDone = this.completedSteps.has(idx);
      const kindClass = step.kind === "create_set" ? "kind-new" : "kind-edit";
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `step-pill ${kindClass}${isActive ? " active" : isDone ? " done" : ""}`;
      btn.innerHTML = isDone && !isActive ? ICON_CHECK : String(idx + 1);
      const desc = summarizeStepShort(step, touchedLabels);
      btn.title = `Step ${idx + 1}: ${desc}${isDone ? " (done)" : ""}`;
      btn.setAttribute(
        "aria-label",
        `Step ${idx + 1}${isDone ? " completed" : ""}: ${desc}`,
      );
      if (isActive) {
        btn.setAttribute("aria-current", "step");
      }
      btn.addEventListener("click", () => {
        this.allDone = false;
        this.activeStepIdx = idx;
        this.callbacks.onStepStateChange(idx, this.completedSteps, false);
        this.renderBody();
      });
      strip.appendChild(btn);
    });

    return strip;
  }

  private buildNextStepPeek(
    nextStep: MoveStep,
    nextIdx: number,
    touchedLabels: Map<number, string>,
  ): HTMLButtonElement {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "next-peek";
    const desc = summarizeStepShort(nextStep, touchedLabels);
    btn.innerHTML = `<span class="next-peek-label">Up next (${nextIdx + 1})</span><span class="next-peek-val">${escapeHtml(desc)}</span>`;
    btn.title = `Jump to Step ${nextIdx + 1}: ${desc}`;
    btn.addEventListener("click", () => {
      this.allDone = false;
      this.activeStepIdx = nextIdx;
      this.callbacks.onStepStateChange(nextIdx, this.completedSteps, false);
      this.renderBody();
    });
    return btn;
  }

  private buildCollapsedStepRow(
    step: MoveStep,
    idx: number,
    touchedLabels: Map<number, string>,
  ): HTMLButtonElement {
    const isDone = this.completedSteps.has(idx);
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = isDone ? "step-row done" : "step-row";

    const left = document.createElement("span");
    left.className = "step-row-left";

    const num = document.createElement("span");
    num.className = isDone ? "num-circle done" : "num-circle";
    num.innerHTML = isDone ? ICON_CHECK : String(idx + 1);

    left.appendChild(num);

    const right = document.createElement("span");
    right.className = "step-row-right";

    if (step.kind === "modify_set") {
      const letter = touchedLabels.get(step.anchor_set_idx) ?? "?";
      const lbl = document.createElement("span");
      lbl.textContent = "Edit";
      const tag = document.createElement("span");
      tag.className = "set-tag";
      tag.textContent = letter;
      left.append(lbl, tag);

      const addedTxt = step.added
        .map((tr) =>
          tr.tile.kind === "joker"
            ? "+Joker"
            : `+${tr.tile.value} ${tileColorName(tr.tile)}`,
        )
        .join(", ");
      right.textContent = addedTxt;
    } else {
      const tag = document.createElement("span");
      tag.className = "set-tag new";
      tag.textContent = "New";
      left.appendChild(tag);
      const summary = step.after.tiles
        .map((t) => (t.kind === "joker" ? "Joker" : String(t.value)))
        .join("–");
      right.textContent = summary;
    }

    btn.setAttribute(
      "aria-label",
      `Step ${idx + 1}${isDone ? " (completed)" : ""}: ${left.textContent} ${right.textContent}`,
    );
    btn.addEventListener("click", () => {
      this.allDone = false;
      this.activeStepIdx = idx;
      this.callbacks.onStepStateChange(idx, this.completedSteps, false);
      this.renderBody();
    });

    btn.append(left, right);
    return btn;
  }

  private buildSettingsDrawer(): HTMLDivElement {
    const drawer = document.createElement("div");
    drawer.className = "settings-drawer";

    const btns = document.createElement("div");
    btns.className = "settings-btns";

    const autoBtn = document.createElement("button");
    autoBtn.type = "button";
    autoBtn.className = this.autoMode ? "mini-btn active" : "mini-btn";
    autoBtn.textContent = this.autoMode ? "Auto-turn: On" : "Auto-turn: Off";
    autoBtn.setAttribute("aria-pressed", String(this.autoMode));
    autoBtn.title =
      "Automatically solves once when your green turn ring lights up";
    autoBtn.addEventListener("click", () => {
      this.autoMode = !this.autoMode;
      this.callbacks.onAutoChange(this.autoMode);
      this.renderBody();
    });

    const autoStepBtn = document.createElement("button");
    autoStepBtn.type = "button";
    autoStepBtn.className = this.autoStepMode ? "mini-btn active" : "mini-btn";
    autoStepBtn.textContent = this.autoStepMode
      ? "Auto-step: On"
      : "Auto-step: Off";
    autoStepBtn.setAttribute("aria-pressed", String(this.autoStepMode));
    autoStepBtn.title =
      "Automatically checks off the current step once dragged tiles land on the board";
    autoStepBtn.addEventListener("click", () => {
      this.autoStepMode = !this.autoStepMode;
      this.callbacks.onAutoStepChange?.(this.autoStepMode);
      this.renderBody();
    });

    const dbgBtn = document.createElement("button");
    dbgBtn.type = "button";
    dbgBtn.className = this.debugMode ? "mini-btn active" : "mini-btn";
    dbgBtn.textContent = "CV Boxes";
    dbgBtn.setAttribute("aria-pressed", String(this.debugMode));
    dbgBtn.addEventListener("click", () => {
      this.debugMode = !this.debugMode;
      this.callbacks.onDebugChange(this.debugMode);
      this.renderBody();
    });

    const clearBtn = document.createElement("button");
    clearBtn.type = "button";
    clearBtn.className = "mini-btn";
    clearBtn.textContent = "Clear";
    clearBtn.addEventListener("click", () => {
      this.callbacks.onClear();
    });

    btns.append(autoBtn, autoStepBtn, dbgBtn, clearBtn);

    if (this.callbacks.onSaveSnapshot) {
      const snapBtn = document.createElement("button");
      snapBtn.type = "button";
      snapBtn.className = "mini-btn";
      snapBtn.textContent = "Snapshot";
      snapBtn.title = "Download raw #unity-canvas PNG snapshot for fixtures/debugging";
      snapBtn.addEventListener("click", () => {
        const res = this.callbacks.onSaveSnapshot?.();
        void Promise.resolve(res).then((ok) => {
          if (!ok) return;
          snapBtn.textContent = "Saved!";
          snapBtn.classList.add("active");
          window.setTimeout(() => {
            snapBtn.textContent = "Snapshot";
            snapBtn.classList.remove("active");
          }, 1400);
        });
      });
      btns.appendChild(snapBtn);
    }

    if (this.lastAnalysis) {
      const editBtn = document.createElement("button");
      editBtn.type = "button";
      editBtn.className = this.editorOpen ? "mini-btn active" : "mini-btn";
      editBtn.textContent = "Fix Tiles";
      editBtn.setAttribute("aria-pressed", String(this.editorOpen));
      editBtn.addEventListener("click", () => {
        this.editorOpen = !this.editorOpen;
        if (!this.editorOpen) {
          this.editorSelection = null;
        }
        this.notifyEditorState();
        this.renderBody();
      });
      btns.appendChild(editBtn);
    }

    drawer.appendChild(btns);

    if (this.lastAnalysis) {
      const stats = document.createElement("div");
      stats.className = "settings-row";
      const det = this.lastAnalysis.detection;
      const totalTable = det.table_sets.reduce(
        (a, s) => a + s.tiles.length,
        0,
      );
      stats.textContent = `Detected ${totalTable} table · ${det.rack_tiles.length} rack (${this.lastAnalysis.visionMs.toFixed(0)}ms CV · ${this.lastAnalysis.solveMs.toFixed(1)}ms solve)`;
      drawer.appendChild(stats);

      if (this.editorOpen) {
        drawer.appendChild(this.buildFixTilesEditor());
      }
    }

    return drawer;
  }

  private buildFixTilesEditor(): HTMLDivElement {
    const panel = document.createElement("div");
    panel.className = "editor-panel";

    const head = document.createElement("div");
    head.className = "editor-head";
    const title = document.createElement("span");
    title.className = "editor-title";
    title.textContent = "Fix Detected Tiles";

    const toggleMode = document.createElement("button");
    toggleMode.type = "button";
    toggleMode.className = "mini-btn";
    toggleMode.textContent =
      this.editorMode === "visual" ? "Edit as Text" : "Visual Picker";
    toggleMode.addEventListener("click", () => {
      if (this.editorMode === "visual") {
        this.syncDraftTextFromTiles();
        this.draftInvalidTokens = [];
        this.editorMode = "text";
      } else {
        const parsed = this.parseDraftText();
        this.draftInvalidTokens = parsed.invalid;
        if (parsed.invalid.length > 0) {
          this.renderBody();
          return;
        }
        this.draftTable = parsed.table;
        this.draftRack = parsed.rack;
        this.editorSelection = null;
        this.editorMode = "visual";
      }
      this.renderBody();
    });

    head.append(title, toggleMode);
    panel.appendChild(head);

    if (this.editorMode === "visual") {
      const pickHint = document.createElement("div");
      pickHint.className = "editor-help";
      pickHint.textContent =
        "Click any tile directly on the game board or below to fix it.";
      panel.appendChild(pickHint);

      // Visual 2-click tile fixer
      const rackGroup = document.createElement("div");
      rackGroup.className = "visual-group";
      const rackLbl = document.createElement("span");
      rackLbl.className = "editor-label";
      rackLbl.textContent = `Rack (${this.draftRack.length}) — click any tile to edit`;
      rackGroup.appendChild(rackLbl);

      const rackRow = document.createElement("div");
      rackRow.className = "visual-set-row";
      this.draftRack.forEach((tile, tileIdx) => {
        const isSel =
          this.editorSelection?.zone === "rack" &&
          this.editorSelection.tileIdx === tileIdx;
        const chip = makeClickableChip(tile, isSel, () => {
          this.selectEditorTile("rack", 0, tileIdx, tile);
        });
        rackRow.appendChild(chip);
      });

      const addRackBtn = document.createElement("button");
      addRackBtn.type = "button";
      addRackBtn.className = "add-tile-btn";
      addRackBtn.textContent = "+";
      addRackBtn.title = "Add tile to rack";
      addRackBtn.setAttribute("aria-label", "Add tile to rack");
      addRackBtn.addEventListener("click", () => {
        const nextTile: Tile = { kind: "number", color: this.pickerColor, value: 7 };
        this.draftRack.push(nextTile);
        this.syncDraftTextFromTiles();
        this.selectEditorTile(
          "rack",
          0,
          this.draftRack.length - 1,
          nextTile,
        );
      });
      rackRow.appendChild(addRackBtn);
      rackGroup.appendChild(rackRow);
      panel.appendChild(rackGroup);

      // Count all tiles across draft table + rack to flag deck overflows (>2 copies)
      const tileCounts = new Map<string, number>();
      let jokerCount = 0;
      for (const t of [...this.draftTable.flat(), ...this.draftRack]) {
        if (t.kind === "joker") {
          jokerCount++;
        } else {
          const code = tileCode(t);
          tileCounts.set(code, (tileCounts.get(code) ?? 0) + 1);
        }
      }
      const isFlaggedTableSet = (set: Tile[], setIdx: number): boolean => {
        if (set.length > 0 && !isValidTileSet(set)) return true;
        if (
          set.some((t) =>
            t.kind === "joker"
              ? jokerCount > 2
              : (tileCounts.get(tileCode(t)) ?? 0) > 2,
          )
        ) {
          return true;
        }
        const origSet = this.lastAnalysis?.detection.table_sets[setIdx];
        if (origSet && origSet.tiles.some((dt) => isUncertainTile(dt))) {
          return true;
        }
        return false;
      };
      const flaggedCount = this.draftTable.filter((s, idx) =>
        isFlaggedTableSet(s, idx),
      ).length;

      // Collapsible Table Sets visual editor
      const tableToggle = document.createElement("button");
      tableToggle.type = "button";
      tableToggle.className =
        flaggedCount > 0 ? "mini-btn active" : "mini-btn";
      const flagSuffix =
        flaggedCount > 0 ? ` · ${flaggedCount} to check` : "";
      tableToggle.textContent = this.showTableInVisual
        ? `Hide Table Sets (${this.draftTable.length}${flagSuffix})`
        : `Edit Table Sets (${this.draftTable.length}${flagSuffix})`;
      tableToggle.addEventListener("click", () => {
        this.showTableInVisual = !this.showTableInVisual;
        this.renderBody();
      });
      panel.appendChild(tableToggle);

      if (this.showTableInVisual) {
        const tableGroup = document.createElement("div");
        tableGroup.className = "visual-group";
        this.draftTable.forEach((set, setIdx) => {
          const flagged = isFlaggedTableSet(set, setIdx);
          const sRow = document.createElement("div");
          sRow.className = flagged
            ? "visual-set-row flagged"
            : "visual-set-row";
          if (flagged) {
            const badge = document.createElement("span");
            badge.className = "set-flag-badge";
            badge.textContent = !isValidTileSet(set) ? "Invalid" : "Check";
            sRow.appendChild(badge);
          }
          set.forEach((tile, tileIdx) => {
            const isSel =
              this.editorSelection?.zone === "table" &&
              this.editorSelection.setIdx === setIdx &&
              this.editorSelection.tileIdx === tileIdx;
            sRow.appendChild(
              makeClickableChip(tile, isSel, () => {
                this.selectEditorTile("table", setIdx, tileIdx, tile);
              }),
            );
          });
          const addBtn = document.createElement("button");
          addBtn.type = "button";
          addBtn.className = "add-tile-btn";
          addBtn.textContent = "+";
          addBtn.setAttribute("aria-label", `Add tile to set ${setIdx + 1}`);
          addBtn.addEventListener("click", () => {
            const nextTile: Tile = {
              kind: "number",
              color: this.pickerColor,
              value: 7,
            };
            this.draftTable[setIdx].push(nextTile);
            this.syncDraftTextFromTiles();
            this.selectEditorTile(
              "table",
              setIdx,
              this.draftTable[setIdx].length - 1,
              nextTile,
            );
          });
          sRow.appendChild(addBtn);
          tableGroup.appendChild(sRow);
        });

        const addSetBtn = document.createElement("button");
        addSetBtn.type = "button";
        addSetBtn.className = "mini-btn";
        addSetBtn.textContent = "+ Add Table Set";
        addSetBtn.addEventListener("click", () => {
          const newSetIdx = this.draftTable.length;
          const nextTile: Tile = {
            kind: "number",
            color: this.pickerColor,
            value: 7,
          };
          this.draftTable.push([nextTile]);
          this.syncDraftTextFromTiles();
          this.selectEditorTile("table", newSetIdx, 0, nextTile);
        });
        tableGroup.appendChild(addSetBtn);
        panel.appendChild(tableGroup);
      }

      if (this.editorSelection) {
        panel.appendChild(this.buildInlineTilePicker(this.editorSelection));
      }

      const applyBtn = document.createElement("button");
      applyBtn.type = "button";
      applyBtn.className = "mini-btn primary";
      applyBtn.textContent = "Re-solve Board";
      applyBtn.addEventListener("click", () => {
        const cleanedTable = this.draftTable.filter((s) => s.length > 0);
        this.callbacks.onManualBoardApply(cleanedTable, this.draftRack.slice());
      });
      panel.appendChild(applyBtn);
    } else {
      // Validated text editor with labels, syntax guide, and draft persistence
      const help = document.createElement("div");
      help.className = "editor-help";
      help.textContent =
        "Codes: 1–13 + color (K=Black, B=Blue, O/Y=Orange, R=Red) · Jokers: JK or JR";
      panel.appendChild(help);

      const tableLbl = document.createElement("label");
      tableLbl.className = "editor-label";
      tableLbl.textContent = "Table sets (one set per line)";
      const tableInput = document.createElement("textarea");
      tableInput.className = "editor-input";
      tableInput.rows = 4;
      tableInput.value = this.draftTableText;
      tableInput.setAttribute("aria-label", "Table sets, one set per line");
      tableInput.addEventListener("input", () => {
        this.draftTableText = tableInput.value;
      });
      tableLbl.appendChild(tableInput);

      const rackLbl = document.createElement("label");
      rackLbl.className = "editor-label";
      rackLbl.textContent = "Rack tiles (space-separated)";
      const rackInput = document.createElement("input");
      rackInput.className = "editor-input";
      rackInput.type = "text";
      rackInput.value = this.draftRackText;
      rackInput.setAttribute("aria-label", "Rack tiles, space-separated");
      rackInput.addEventListener("input", () => {
        this.draftRackText = rackInput.value;
      });
      rackLbl.appendChild(rackInput);

      panel.append(tableLbl, rackLbl);

      if (this.draftInvalidTokens.length > 0) {
        const err = document.createElement("div");
        err.className = "editor-error";
        err.setAttribute("role", "alert");
        err.textContent = `Unrecognized tile code${this.draftInvalidTokens.length === 1 ? "" : "s"}: ${this.draftInvalidTokens.join(", ")}`;
        panel.appendChild(err);
      }

      const applyBtn = document.createElement("button");
      applyBtn.type = "button";
      applyBtn.className = "mini-btn primary";
      applyBtn.textContent = "Re-solve Edited Board";
      applyBtn.addEventListener("click", () => {
        const parsed = this.parseDraftText();
        this.draftInvalidTokens = parsed.invalid;
        if (parsed.invalid.length > 0) {
          this.renderBody();
          return;
        }
        this.draftTable = parsed.table;
        this.draftRack = parsed.rack;
        this.callbacks.onManualBoardApply(parsed.table, parsed.rack);
      });

      panel.appendChild(applyBtn);
    }

    return panel;
  }

  private selectEditorTile(
    zone: "rack" | "table",
    setIdx: number,
    tileIdx: number,
    tile: Tile,
  ): void {
    this.editorSelection = { zone, setIdx, tileIdx };
    this.pickerColor =
      tile.kind === "joker"
        ? tile.color === "Red"
          ? "Red"
          : "Black"
        : tile.color;
    this.notifyEditorState();
    this.renderBody();
  }

  private buildInlineTilePicker(sel: EditorSelection): HTMLDivElement {
    const box = document.createElement("div");
    box.className = "picker-box";

    const colors: [TileColor, string][] = [
      ["Black", "Black"],
      ["Blue", "Blue"],
      ["Yellow", "Orange"],
      ["Red", "Red"],
    ];
    const colorRow = document.createElement("div");
    colorRow.className = "picker-colors";
    for (const [c, label] of colors) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className =
        this.pickerColor === c ? "color-btn active" : "color-btn";
      btn.textContent = label;
      btn.addEventListener("click", () => {
        this.pickerColor = c;
        const cur = this.getDraftTile(sel);
        if (cur) {
          const updated: Tile =
            cur.kind === "joker"
              ? { kind: "joker", color: c === "Red" ? "Red" : "Black" }
              : { kind: "number", color: c, value: cur.value };
          this.setDraftTile(sel, updated);
        }
        this.renderBody();
      });
      colorRow.appendChild(btn);
    }
    box.appendChild(colorRow);

    const nums = document.createElement("div");
    nums.className = "picker-nums";
    for (let v = 1; v <= 13; v++) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "num-pick-btn";
      btn.textContent = String(v);
      btn.addEventListener("click", () => {
        this.setDraftTile(sel, {
          kind: "number",
          color: this.pickerColor,
          value: v,
        });
        this.renderBody();
      });
      nums.appendChild(btn);
    }
    const jokerBtn = document.createElement("button");
    jokerBtn.type = "button";
    jokerBtn.className = "num-pick-btn";
    jokerBtn.innerHTML = ICON_JOKER;
    jokerBtn.title = "Set as Joker";
    jokerBtn.setAttribute("aria-label", "Set as Joker");
    jokerBtn.addEventListener("click", () => {
      this.setDraftTile(sel, {
        kind: "joker",
        color: this.pickerColor === "Red" ? "Red" : "Black",
      });
      this.renderBody();
    });
    nums.appendChild(jokerBtn);
    box.appendChild(nums);

    const actions = document.createElement("div");
    actions.className = "settings-btns";
    const delBtn = document.createElement("button");
    delBtn.type = "button";
    delBtn.className = "mini-btn danger";
    delBtn.textContent = "Remove Tile";
    delBtn.addEventListener("click", () => {
      if (sel.zone === "rack") {
        this.draftRack.splice(sel.tileIdx, 1);
      } else {
        const set = this.draftTable[sel.setIdx];
        set?.splice(sel.tileIdx, 1);
        if (set && set.length === 0) {
          this.draftTable.splice(sel.setIdx, 1);
        }
      }
      this.editorSelection = null;
      this.syncDraftTextFromTiles();
      this.notifyEditorState();
      this.renderBody();
    });

    const doneBtn = document.createElement("button");
    doneBtn.type = "button";
    doneBtn.className = "mini-btn";
    doneBtn.textContent = "Done";
    doneBtn.addEventListener("click", () => {
      this.editorSelection = null;
      this.notifyEditorState();
      this.renderBody();
    });

    actions.append(delBtn, doneBtn);
    box.appendChild(actions);
    return box;
  }

  private parseDraftText(): {
    table: Tile[][];
    rack: Tile[];
    invalid: string[];
  } {
    const invalid: string[] = [];
    const table: Tile[][] = [];
    for (const line of this.draftTableText.split("\n")) {
      const tokens = line.trim().split(/\s+/).filter(Boolean);
      if (tokens.length === 0) continue;
      const set: Tile[] = [];
      for (const tok of tokens) {
        const t = parseTileCode(tok);
        if (!t) invalid.push(tok);
        else set.push(t);
      }
      if (set.length > 0) table.push(set);
    }
    const rack: Tile[] = [];
    for (const tok of this.draftRackText.trim().split(/\s+/).filter(Boolean)) {
      const t = parseTileCode(tok);
      if (!t) invalid.push(tok);
      else rack.push(t);
    }
    return { table, rack, invalid };
  }

  private getDraftTile(sel: EditorSelection): Tile | null {
    if (sel.zone === "rack") {
      return this.draftRack[sel.tileIdx] ?? null;
    }
    return this.draftTable[sel.setIdx]?.[sel.tileIdx] ?? null;
  }

  private setDraftTile(sel: EditorSelection, tile: Tile): void {
    if (sel.zone === "rack") {
      this.draftRack[sel.tileIdx] = tile;
    } else if (this.draftTable[sel.setIdx]) {
      this.draftTable[sel.setIdx][sel.tileIdx] = tile;
    }
    this.syncDraftTextFromTiles();
  }

  private syncModeButtons(): void {
    for (const [m, btn] of this.modeBtns.entries()) {
      const active = m === this.mode;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-pressed", String(active));
    }
  }

  private enableDrag(handle: HTMLElement): void {
    let dragging = false;
    let offsetX = 0;
    let offsetY = 0;

    handle.addEventListener("dblclick", (e) => {
      if ((e.target as HTMLElement).closest("button")) return;
      this.userDragged = false;
      this.callbacks.onRedock();
    });

    handle.addEventListener("pointerdown", (e) => {
      if ((e.target as HTMLElement).closest("button")) return;
      dragging = true;
      const wasDragged = this.userDragged;
      this.userDragged = true;
      if (!wasDragged) {
        this.callbacks.onUserDrag?.();
      }
      const rect = this.dock.getBoundingClientRect();
      offsetX = e.clientX - rect.left;
      offsetY = e.clientY - rect.top;
      this.dock.style.left = `${rect.left}px`;
      this.dock.style.top = `${rect.top}px`;
      this.dock.style.right = "auto";
      handle.setPointerCapture(e.pointerId);
    });

    handle.addEventListener("pointermove", (e) => {
      if (!dragging) return;
      const dockW = this.dock.offsetWidth || getDockWidth(window.innerWidth);
      const maxX = Math.max(8, window.innerWidth - dockW - 8);
      const x = Math.max(8, Math.min(maxX, e.clientX - offsetX));
      const y = Math.max(
        8,
        Math.min(window.innerHeight - 52, e.clientY - offsetY),
      );
      this.dock.style.left = `${x}px`;
      this.dock.style.top = `${y}px`;
      this.clampDockBounds();
    });

    handle.addEventListener("pointerup", (e) => {
      if (!dragging) return;
      dragging = false;
      handle.releasePointerCapture(e.pointerId);
    });
  }
}

function summarizeStepShort(
  step: MoveStep,
  touchedLabels: Map<number, string>,
): string {
  if (step.kind === "modify_set") {
    const letter = touchedLabels.get(step.anchor_set_idx) ?? "?";
    const added = step.added
      .map((tr) =>
        tr.tile.kind === "joker"
          ? "+Joker"
          : `+${tr.tile.value} ${tileColorName(tr.tile)}`,
      )
      .join(", ");
    return `Edit ${letter} (${added})`;
  }
  const tiles = step.after.tiles
    .map((t) => (t.kind === "joker" ? "Joker" : String(t.value)))
    .join("–");
  return `New ${tiles}`;
}

function formatSecondaryHeadline(
  plan: StrategyPlan,
  deadwoodDrop: number,
): string {
  switch (plan.kind) {
    case "win":
      return "Winning move!";
    case "quick_play":
      return `Quick move — play ${plan.solution.tiles_played} tile${plan.solution.tiles_played === 1 ? "" : "s"}`;
    case "hold_joker":
      return !plan.solution.playable
        ? "Hold Joker — draw a tile"
        : `Hold Joker — play ${plan.solution.tiles_played} tile${plan.solution.tiles_played === 1 ? "" : "s"}`;
    case "use_joker":
      return `Spend Joker — play ${plan.solution.tiles_played} tile${plan.solution.tiles_played === 1 ? "" : "s"}`;
    case "repair_table":
      return "Repair table to finish turn";
    case "max_points":
      return `Shed ${deadwoodDrop} pts (${plan.solution.tiles_played} tile${plan.solution.tiles_played === 1 ? "" : "s"})`;
    default:
      return `Play ${plan.solution.tiles_played} tile${plan.solution.tiles_played === 1 ? "" : "s"} (${plan.solution.points_played} pts)`;
  }
}

function makeTileChip(
  tile: Tile,
  origin: "kept" | "rack" | "table" | "parked",
  mini = false,
): HTMLSpanElement {
  const chip = document.createElement("span");
  const originClass =
    origin === "rack"
      ? " from-rack"
      : origin === "table"
        ? " from-table"
        : origin === "parked"
          ? " from-parked"
          : "";
  chip.className = `tile-chip ${tileColorClass(tile)}${originClass}${mini ? " mini" : ""}`;
  if (tile.kind === "joker") {
    chip.innerHTML = ICON_JOKER;
  } else {
    chip.textContent = String(tile.value);
  }
  chip.title = tileAccessibleName(tile);
  chip.setAttribute("aria-label", tileAccessibleName(tile));
  return chip;
}

function makeClickableChip(
  tile: Tile,
  selected: boolean,
  onClick: () => void,
): HTMLButtonElement {
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = `tile-chip mini clickable ${tileColorClass(tile)}${selected ? " selected" : ""}`;
  if (tile.kind === "joker") {
    btn.innerHTML = ICON_JOKER;
  } else {
    btn.textContent = String(tile.value);
  }
  btn.title = `Edit ${tileAccessibleName(tile)}`;
  btn.setAttribute("aria-label", `Edit ${tileAccessibleName(tile)}`);
  btn.addEventListener("click", onClick);
  return btn;
}

function makeTileWithTag(
  tile: Tile,
  origin: "kept" | "rack" | "table" | "parked",
  tagText: string | null,
): HTMLSpanElement {
  const wrap = document.createElement("span");
  wrap.className = "tile-wrap";
  wrap.appendChild(makeTileChip(tile, origin, false));

  if (tagText) {
    const tag = document.createElement("span");
    tag.className = origin === "rack" ? "src-tag rack" : "src-tag";
    tag.textContent = tagText;
    wrap.appendChild(tag);
  }
  return wrap;
}

function escapeHtml(s: string): string {
  return s
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}
