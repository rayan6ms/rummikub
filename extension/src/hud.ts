import {
  parseTileCode,
  setLetter,
  tileCode,
  tileColorClass,
  tileLabel,
} from "./types";
import type {
  BoardDetection,
  GameMode,
  MoveStep,
  RunAnalysis,
  StrategyPlan,
  Tile,
} from "./types";

export interface HudCallbacks {
  onSolve: () => void;
  onClear: () => void;
  onCollapseChange: (collapsed: boolean) => void;
  onModeChange: (mode: GameMode) => void;
  onSelectPlan: (planIdx: number) => void;
  onSelectStep: (stepIdx: number | null) => void;
  onHoverStep: (stepIdx: number | null) => void;
  onDebugChange: (enabled: boolean) => void;
  onAutoChange: (enabled: boolean) => void;
  onManualBoardApply: (tableSets: Tile[][], rack: Tile[]) => void;
}

const HUD_STYLES = `
:host {
  all: initial;
  font-family: ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  color: #f5f1e8;
}
* { box-sizing: border-box; }

.dock {
  position: fixed;
  top: 16px;
  right: 16px;
  width: 304px;
  max-height: calc(100vh - 32px);
  display: flex;
  flex-direction: column;
  background: #0d192b;
  border: 1px solid rgba(235, 226, 208, 0.16);
  border-radius: 12px;
  box-shadow: 0 16px 40px rgba(0, 0, 0, 0.5);
  z-index: 2147483645;
  overflow: hidden;
  user-select: none;
}
.dock.collapsed {
  width: auto;
  border-radius: 999px;
}

.topbar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 5px;
  padding: 7px 8px;
  background: #13233b;
  border-bottom: 1px solid rgba(235, 226, 208, 0.10);
  cursor: grab;
}
.topbar:active { cursor: grabbing; }
.dock.collapsed .topbar {
  border-bottom: none;
  padding: 6px 8px;
}

.mode-seg {
  display: inline-flex;
  background: #091220;
  border: 1px solid rgba(235, 226, 208, 0.12);
  border-radius: 7px;
  padding: 2px;
  gap: 2px;
}
.dock.collapsed .mode-seg { display: none; }
.mode-btn {
  border: none;
  background: transparent;
  color: #8fa4bf;
  font-size: 11px;
  font-weight: 600;
  padding: 4px 6px;
  border-radius: 5px;
  cursor: pointer;
}
.mode-btn:hover { color: #f5f1e8; }
.mode-btn.active {
  background: #1f3554;
  color: #f5f1e8;
}

.top-actions {
  display: flex;
  align-items: center;
  gap: 4px;
}
.solve-btn {
  border: none;
  border-radius: 7px;
  padding: 5px 10px;
  background: #e9dec8;
  color: #0d192b;
  font-size: 12px;
  font-weight: 800;
  cursor: pointer;
  display: inline-flex;
  align-items: center;
  gap: 5px;
}
.solve-btn:hover { background: #f6efe0; }
.solve-btn:disabled { opacity: 0.6; cursor: wait; }
.kbd {
  font-size: 10px;
  font-weight: 700;
  padding: 0 4px;
  border-radius: 3px;
  background: rgba(13, 25, 43, 0.14);
  font-family: ui-monospace, monospace;
}

.icon-btn {
  width: 26px;
  height: 26px;
  border: 1px solid rgba(235, 226, 208, 0.14);
  background: transparent;
  color: #9fb0c7;
  border-radius: 7px;
  font-size: 13px;
  line-height: 1;
  cursor: pointer;
  display: inline-flex;
  align-items: center;
  justify-content: center;
}
.icon-btn:hover {
  background: rgba(235, 226, 208, 0.08);
  color: #f5f1e8;
}
.icon-btn.active {
  background: rgba(245, 158, 11, 0.18);
  border-color: rgba(245, 158, 11, 0.5);
  color: #fcd34d;
}

.body {
  padding: 10px;
  overflow-y: auto;
  display: flex;
  flex-direction: column;
  gap: 9px;
  scrollbar-width: thin;
  scrollbar-color: rgba(235, 226, 208, 0.22) transparent;
}
.dock.collapsed .body { display: none; }

.verdict {
  padding: 9px 11px;
  border-radius: 9px;
  background: #13233b;
  border: 1px solid rgba(235, 226, 208, 0.12);
}
.verdict.win {
  background: rgba(245, 158, 11, 0.14);
  border-color: rgba(251, 191, 36, 0.48);
}
.verdict.play {
  background: rgba(34, 197, 94, 0.10);
  border-color: rgba(34, 197, 94, 0.34);
}
.verdict.draw {
  background: rgba(148, 163, 184, 0.08);
  border-color: rgba(148, 163, 184, 0.2);
}
.verdict.err {
  background: rgba(239, 68, 68, 0.12);
  border-color: rgba(239, 68, 68, 0.36);
}
.verdict-title {
  font-size: 14px;
  font-weight: 800;
  color: #faf6ee;
  letter-spacing: -0.01em;
}
.verdict.win .verdict-title { color: #fde68a; }
.verdict-sub {
  margin-top: 3px;
  font-size: 11px;
  line-height: 1.38;
  color: #b4c4d8;
}

.plan-tabs {
  display: flex;
  flex-wrap: wrap;
  gap: 4px;
}
.plan-tab {
  border: 1px solid rgba(235, 226, 208, 0.14);
  background: #091220;
  color: #9fb0c7;
  border-radius: 7px;
  padding: 5px 8px;
  font-size: 11px;
  font-weight: 700;
  cursor: pointer;
}
.plan-tab:hover { color: #f5f1e8; }
.plan-tab.active {
  background: #e9dec8;
  border-color: #e9dec8;
  color: #0d192b;
}

.step-nav {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
}
.step-nav-label {
  font-size: 10px;
  font-weight: 800;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  color: #8fa4bf;
}
.stepper {
  display: inline-flex;
  align-items: center;
  gap: 3px;
}
.step-btn {
  border: 1px solid rgba(235, 226, 208, 0.14);
  background: #13233b;
  color: #dce6f2;
  border-radius: 6px;
  padding: 3px 7px;
  font-size: 11px;
  font-weight: 700;
  cursor: pointer;
}
.step-btn:hover { background: #1c3252; }
.step-btn.active {
  background: #f59e0b;
  border-color: #f59e0b;
  color: #0d192b;
}

.step-btn.primary {
  background: #e9dec8;
  border-color: #e9dec8;
  color: #0d192b;
}
.step-btn.primary:hover {
  background: #f6efe0;
}
.step-card.done {
  opacity: 0.56;
}
.step-card.done .num-pill {
  background: rgba(34, 197, 94, 0.24);
  color: #86efac;
}
.out-pill {
  font-size: 10px;
  font-weight: 700;
  color: #fca5a5;
  background: rgba(239, 68, 68, 0.16);
  border: 1px solid rgba(239, 68, 68, 0.34);
  border-radius: 4px;
  padding: 1px 5px;
}

.steps-list {
  display: flex;
  flex-direction: column;
  gap: 5px;
}
.step-card {
  display: flex;
  flex-direction: column;
  gap: 5px;
  padding: 7px 8px;
  border-radius: 8px;
  background: #13233b;
  border: 1px solid rgba(235, 226, 208, 0.10);
  cursor: pointer;
  transition: border-color 0.1s ease, background 0.1s ease;
}
.step-card:hover {
  border-color: rgba(245, 158, 11, 0.45);
  background: #172b47;
}
.step-card.active {
  border-color: #f59e0b;
  background: rgba(245, 158, 11, 0.13);
}
.step-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
  font-size: 11px;
  font-weight: 700;
  color: #e6dfd0;
}
.step-num {
  display: inline-flex;
  align-items: center;
  gap: 5px;
}
.num-pill {
  width: 17px;
  height: 17px;
  border-radius: 4px;
  background: rgba(235, 226, 208, 0.14);
  color: #f5f1e8;
  font-size: 10px;
  font-weight: 800;
  display: inline-flex;
  align-items: center;
  justify-content: center;
}
.step-card.active .num-pill {
  background: #f59e0b;
  color: #0d192b;
}
.set-tag {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  min-width: 17px;
  height: 17px;
  padding: 0 4px;
  border-radius: 4px;
  background: #f59e0b;
  color: #0d192b;
  font-size: 10px;
  font-weight: 900;
}
.set-tag.new {
  background: #22c55e;
  color: #052e16;
}
.step-meta {
  font-size: 10px;
  color: #9fb0c7;
  font-weight: 600;
}

.tile-row {
  display: flex;
  flex-wrap: wrap;
  gap: 4px;
  align-items: center;
}
.tile-wrap {
  display: inline-flex;
  flex-direction: column;
  align-items: center;
  gap: 2px;
}
.tile-chip {
  min-width: 24px;
  height: 29px;
  padding: 0 4px;
  border-radius: 4px;
  background: linear-gradient(180deg, #f7f3ea 0%, #e7e0d0 100%);
  border: 1px solid #c9c0b0;
  box-shadow: 0 2px 0 #9f9686;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  font-size: 13px;
  font-weight: 900;
  line-height: 1;
}
.tile-chip.from-rack {
  box-shadow: 0 0 0 2px #22c55e, 0 2px 4px rgba(34, 197, 94, 0.35);
}
.tile-chip.from-table {
  box-shadow: 0 0 0 2px #f59e0b;
}
.tile-k { color: #161616; }
.tile-b { color: #1356d6; }
.tile-y { color: #e07000; }
.tile-r { color: #cc1f1f; }

.src-tag {
  font-size: 9px;
  font-weight: 800;
  line-height: 1;
  padding: 1px 4px;
  border-radius: 3px;
  background: rgba(245, 158, 11, 0.22);
  color: #fcd34d;
}
.src-tag.rack {
  background: rgba(34, 197, 94, 0.22);
  color: #86efac;
}

.settings-drawer {
  display: flex;
  flex-direction: column;
  gap: 7px;
  padding: 8px;
  border-radius: 8px;
  background: #091220;
  border: 1px solid rgba(235, 226, 208, 0.12);
}
.settings-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  font-size: 11px;
  color: #b4c4d8;
}
.settings-btns {
  display: flex;
  gap: 5px;
  flex-wrap: wrap;
}
.mini-btn {
  border: 1px solid rgba(235, 226, 208, 0.16);
  background: #13233b;
  color: #dce6f2;
  border-radius: 6px;
  padding: 4px 8px;
  font-size: 11px;
  font-weight: 600;
  cursor: pointer;
}
.mini-btn.active {
  background: rgba(245, 158, 11, 0.2);
  border-color: rgba(245, 158, 11, 0.55);
  color: #fde68a;
}
.editor-input {
  width: 100%;
  background: #0d192b;
  border: 1px solid rgba(235, 226, 208, 0.18);
  border-radius: 6px;
  color: #f5f1e8;
  font-family: ui-monospace, monospace;
  font-size: 11px;
  padding: 6px 7px;
  resize: vertical;
}
.hint-text {
  font-size: 11px;
  color: #8fa4bf;
  line-height: 1.4;
}
`;

export class SolverHud {
  private readonly host: HTMLDivElement;
  private readonly shadow: ShadowRoot;
  private readonly dock: HTMLDivElement;
  private readonly body: HTMLDivElement;
  private readonly solveBtn: HTMLButtonElement;
  private readonly settingsBtn: HTMLButtonElement;
  private readonly collapseBtn: HTMLButtonElement;
  private readonly modeBtns: Map<GameMode, HTMLButtonElement> = new Map();

  private readonly callbacks: HudCallbacks;
  private mode: GameMode = "smart";
  private settingsOpen = false;
  private editorOpen = false;
  private debugMode = false;
  private autoMode = true;
  private userDragged = false;

  private lastAnalysis: RunAnalysis | null = null;
  private selectedPlanIdx = 0;
  private activeStepIdx: number | null = null;
  private completedSteps: Set<number> = new Set();

  constructor(callbacks: HudCallbacks) {
    this.callbacks = callbacks;
    this.host = document.createElement("div");
    this.host.id = "rummikub-v2-hud";
    this.shadow = this.host.attachShadow({ mode: "open" });

    const style = document.createElement("style");
    style.textContent = HUD_STYLES;
    this.shadow.appendChild(style);

    this.dock = document.createElement("div");
    this.dock.className = "dock";
    this.shadow.appendChild(this.dock);

    // Top bar
    const topbar = document.createElement("div");
    topbar.className = "topbar";

    const modeSeg = document.createElement("div");
    modeSeg.className = "mode-seg";
    const modes: [GameMode, string, string][] = [
      ["smart", "Smart", "Balanced winning play — holds jokers unless decisive"],
      ["initial_meld", "30pt", "Opening turn — 30-point initial meld from rack"],
      ["endgame", "Endgame", "Opponent low — dump heavy deadwood & jokers now"],
    ];
    for (const [m, label, title] of modes) {
      const btn = document.createElement("button");
      btn.className = m === this.mode ? "mode-btn active" : "mode-btn";
      btn.textContent = label;
      btn.title = title;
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

    const actions = document.createElement("div");
    actions.className = "top-actions";

    this.solveBtn = document.createElement("button");
    this.solveBtn.className = "solve-btn";
    this.solveBtn.innerHTML = `Solve <span class="kbd">S</span>`;
    this.solveBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      this.setCollapsed(false);
      this.callbacks.onSolve();
    });

    this.settingsBtn = document.createElement("button");
    this.settingsBtn.className = "icon-btn";
    this.settingsBtn.textContent = "⚙";
    this.settingsBtn.title = "Tools & board editor";
    this.settingsBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      this.settingsOpen = !this.settingsOpen;
      this.settingsBtn.classList.toggle("active", this.settingsOpen);
      this.renderBody();
    });

    this.collapseBtn = document.createElement("button");
    this.collapseBtn.className = "icon-btn";
    this.collapseBtn.textContent = "−";
    this.collapseBtn.title = "Collapse / Clear (Esc)";
    this.collapseBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      const collapsed = !this.dock.classList.contains("collapsed");
      this.setCollapsed(collapsed);
      if (collapsed) {
        this.callbacks.onClear();
      }
    });

    actions.append(this.solveBtn, this.settingsBtn, this.collapseBtn);
    topbar.append(modeSeg, actions);
    this.dock.appendChild(topbar);
    this.enableDrag(topbar);

    this.body = document.createElement("div");
    this.body.className = "body";
    this.dock.appendChild(this.body);

    this.renderBody();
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

  getActivePlan(): StrategyPlan | null {
    if (!this.lastAnalysis) return null;
    return this.lastAnalysis.advice.plans[this.selectedPlanIdx] ?? null;
  }

  getActiveStep(): number | null {
    return this.activeStepIdx;
  }

  /** Position cleanly outside the game canvas whenever viewport margin allows. */
  positionNearCanvas(canvas: HTMLCanvasElement): void {
    if (this.userDragged) return;
    const rect = canvas.getBoundingClientRect();
    const dockW = 304;
    const rightSpace = window.innerWidth - rect.right;
    const leftSpace = rect.left;

    if (rightSpace >= dockW + 20) {
      this.dock.style.left = `${Math.round(rect.right + 12)}px`;
      this.dock.style.top = `${Math.max(12, Math.round(rect.top))}px`;
      this.dock.style.right = "auto";
    } else if (leftSpace >= dockW + 20) {
      this.dock.style.left = `${Math.round(rect.left - dockW - 12)}px`;
      this.dock.style.top = `${Math.max(12, Math.round(rect.top))}px`;
      this.dock.style.right = "auto";
    } else {
      this.dock.style.left = "auto";
      this.dock.style.right = "12px";
      this.dock.style.top = "12px";
    }
  }

  setCollapsed(collapsed: boolean): void {
    const prev = this.dock.classList.contains("collapsed");
    this.dock.classList.toggle("collapsed", collapsed);
    this.collapseBtn.textContent = collapsed ? "+" : "−";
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
      ? "…"
      : `Solve <span class="kbd">S</span>`;
  }

  setActiveStep(stepIdx: number | null): void {
    this.activeStepIdx = stepIdx;
    this.renderBody();
  }

  stepBy(delta: number): number | null {
    const plan = this.getActivePlan();
    if (!plan || plan.move_plan.steps.length === 0) return null;
    const len = plan.move_plan.steps.length;
    if (this.activeStepIdx === null) {
      this.activeStepIdx = delta > 0 ? 0 : len - 1;
    } else {
      if (delta > 0) {
        this.completedSteps.add(this.activeStepIdx);
      } else {
        this.completedSteps.delete(this.activeStepIdx - 1);
      }
      const next = this.activeStepIdx + delta;
      if (next < 0 || next >= len) {
        this.activeStepIdx = null;
      } else {
        this.activeStepIdx = next;
      }
    }
    this.renderBody();
    return this.activeStepIdx;
  }

  showError(message: string): void {
    this.lastAnalysis = null;
    this.completedSteps.clear();
    this.body.innerHTML = `<div class="verdict err"><div class="verdict-title">Couldn't scan board</div><div class="verdict-sub">${escapeHtml(message)}</div></div>`;
  }

  clearResult(): void {
    this.lastAnalysis = null;
    this.selectedPlanIdx = 0;
    this.activeStepIdx = null;
    this.completedSteps.clear();
    this.renderBody();
  }

  renderAnalysis(analysis: RunAnalysis): number | null {
    this.lastAnalysis = analysis;
    this.selectedPlanIdx = 0;
    this.completedSteps.clear();
    const firstPlan = analysis.advice.plans[0] ?? null;
    // On multi-step moves, immediately spotlight Step 1 so live arrows appear with zero extra clicks
    this.activeStepIdx =
      firstPlan && firstPlan.move_plan.steps.length >= 2 ? 0 : null;
    this.setCollapsed(false);
    this.renderBody();
    return this.activeStepIdx;
  }

  destroy(): void {
    this.host.remove();
  }

  private renderBody(): void {
    this.body.replaceChildren();

    if (this.settingsOpen) {
      this.body.appendChild(this.buildSettingsDrawer());
    }

    const analysis = this.lastAnalysis;
    if (!analysis) {
      const hint = document.createElement("div");
      hint.className = "hint-text";
      hint.textContent =
        "Auto-solves on your turn (or press S). Tap Space / D / A to step through arrows with your left hand while dragging.";
      this.body.appendChild(hint);
      return;
    }

    const { advice, detection } = analysis;

    // Show board-scan warning banner with a 1-click Fix Tiles shortcut if anything looked off
    if (detection.warnings && detection.warnings.length > 0) {
      const warnBox = document.createElement("div");
      warnBox.className = "verdict err";
      warnBox.innerHTML = `<div class="verdict-title">Check board scan</div><div class="verdict-sub">${escapeHtml(detection.warnings[0])}</div>`;
      const fixBtn = document.createElement("button");
      fixBtn.className = "mini-btn active";
      fixBtn.style.marginTop = "6px";
      fixBtn.textContent = "Fix Tiles";
      fixBtn.addEventListener("click", () => {
        this.settingsOpen = true;
        this.editorOpen = true;
        this.settingsBtn.classList.add("active");
        this.renderBody();
      });
      warnBox.appendChild(fixBtn);
      this.body.appendChild(warnBox);
    }

    if (!advice.playable || advice.plans.length === 0) {
      const box = document.createElement("div");
      box.className = "verdict draw";
      box.innerHTML = `<div class="verdict-title">${escapeHtml(advice.headline)}</div><div class="verdict-sub">${escapeHtml(advice.tip)}</div>`;
      this.body.appendChild(box);
      return;
    }

    const plan = advice.plans[this.selectedPlanIdx] ?? advice.plans[0];
    const isWin = plan.kind === "win";

    // 1. Verdict banner
    const verdict = document.createElement("div");
    verdict.className = `verdict ${isWin ? "win" : "play"}`;
    const titleText =
      this.selectedPlanIdx === 0 ? advice.headline : plan.label;
    const subText =
      this.selectedPlanIdx === 0
        ? advice.tip
        : `${plan.reason} · ${plan.move_plan.total_drags} drag${plan.move_plan.total_drags === 1 ? "" : "s"} · ${plan.rack_after.deadwood_points} pts left`;
    verdict.innerHTML = `<div class="verdict-title">${escapeHtml(titleText)}</div><div class="verdict-sub">${escapeHtml(subText)}</div>`;
    this.body.appendChild(verdict);

    // 2. Plan switcher tabs (only when >1 genuinely distinct strategy exists)
    if (advice.plans.length > 1) {
      const tabs = document.createElement("div");
      tabs.className = "plan-tabs";
      advice.plans.forEach((p, idx) => {
        const btn = document.createElement("button");
        btn.className =
          idx === this.selectedPlanIdx ? "plan-tab active" : "plan-tab";
        btn.textContent = p.label;
        btn.addEventListener("click", () => {
          if (this.selectedPlanIdx === idx) return;
          this.selectedPlanIdx = idx;
          this.completedSteps.clear();
          this.activeStepIdx = p.move_plan.steps.length >= 2 ? 0 : null;
          this.callbacks.onSelectPlan(idx);
          this.callbacks.onSelectStep(this.activeStepIdx);
          this.renderBody();
        });
        tabs.appendChild(btn);
      });
      this.body.appendChild(tabs);
    }

    // 3. Step-by-step navigation + interactive step cards
    const steps = plan.move_plan.steps;
    const touchedLabels = new Map<number, string>();
    plan.solution.touched_sets.forEach((setIdx, order) => {
      touchedLabels.set(setIdx, setLetter(order));
    });

    if (steps.length > 0) {
      const nav = document.createElement("div");
      nav.className = "step-nav";
      const lbl = document.createElement("span");
      lbl.className = "step-nav-label";
      lbl.textContent =
        this.activeStepIdx === null
          ? `Steps (${steps.length})`
          : `Step ${this.activeStepIdx + 1} of ${steps.length}`;

      const stepper = document.createElement("div");
      stepper.className = "stepper";

      const allBtn = document.createElement("button");
      allBtn.className =
        this.activeStepIdx === null ? "step-btn active" : "step-btn";
      allBtn.textContent = "All";
      allBtn.addEventListener("click", () => {
        this.activeStepIdx = null;
        this.callbacks.onSelectStep(null);
        this.renderBody();
      });

      const prevBtn = document.createElement("button");
      prevBtn.className = "step-btn";
      prevBtn.textContent = "←";
      prevBtn.title = "Previous step (A or ←)";
      prevBtn.addEventListener("click", () => {
        const next = this.stepBy(-1);
        this.callbacks.onSelectStep(next);
      });

      const nextBtn = document.createElement("button");
      nextBtn.className = "step-btn primary";
      const isLast = this.activeStepIdx === steps.length - 1;
      nextBtn.textContent = isLast ? "Done ␣" : "Next ␣";
      nextBtn.title = "Mark step done & advance (Space, D, or →)";
      nextBtn.addEventListener("click", () => {
        const next = this.stepBy(1);
        this.callbacks.onSelectStep(next);
      });

      stepper.append(allBtn, prevBtn, nextBtn);
      nav.append(lbl, stepper);
      this.body.appendChild(nav);

      const list = document.createElement("div");
      list.className = "steps-list";
      steps.forEach((step, idx) => {
        list.appendChild(this.buildStepCard(step, idx, touchedLabels, detection));
      });
      this.body.appendChild(list);
    }
  }

  private buildStepCard(
    step: MoveStep,
    idx: number,
    touchedLabels: Map<number, string>,
    _detection: BoardDetection,
  ): HTMLDivElement {
    const isActive = this.activeStepIdx === idx;
    const isDone = !isActive && this.completedSteps.has(idx);
    const card = document.createElement("div");
    card.className = isActive
      ? "step-card active"
      : isDone
        ? "step-card done"
        : "step-card";
    card.addEventListener("click", () => {
      const next = this.activeStepIdx === idx ? null : idx;
      this.activeStepIdx = next;
      this.callbacks.onSelectStep(next);
      this.renderBody();
    });
    card.addEventListener("mouseenter", () => {
      this.callbacks.onHoverStep(idx);
    });
    card.addEventListener("mouseleave", () => {
      this.callbacks.onHoverStep(null);
    });

    const head = document.createElement("div");
    head.className = "step-head";

    const row = document.createElement("div");
    row.className = "tile-row";

    const badgeText = isDone ? "✓" : String(idx + 1);

    if (step.kind === "modify_set") {
      const letter = touchedLabels.get(step.anchor_set_idx) ?? "?";
      const outHtml =
        step.removed.length > 0
          ? `<span class="out-pill">out ${step.removed.map((t) => (t.kind === "joker" ? "★" : tileCode(t).replace("_", ""))).join(", ")}</span>`
          : `<span class="step-meta">+${step.added.length}</span>`;
      head.innerHTML = `
        <span class="step-num"><span class="num-pill">${badgeText}</span> Edit <span class="set-tag">${letter}</span></span>
        ${outHtml}
      `;

      // Map incoming tiles so we badge only the newly added tiles inside the resulting set
      const incoming = step.added.slice();
      for (const tile of step.after.tiles) {
        const matchIdx = incoming.findIndex(
          (tr) =>
            tileCode(tr.tile) === tileCode(tile) ||
            (tr.tile.kind === "joker" && tile.kind === "joker"),
        );
        if (matchIdx >= 0) {
          const [tr] = incoming.splice(matchIdx, 1);
          const srcLabel =
            tr.from.kind === "rack"
              ? "Rack"
              : touchedLabels.get(tr.from.set_idx) ?? "?";
          row.appendChild(
            makeTileWithTag(tile, tr.from.kind === "rack" ? "rack" : "table", srcLabel),
          );
        } else {
          row.appendChild(makeTileWithTag(tile, "kept", null));
        }
      }
    } else {
      head.innerHTML = `
        <span class="step-num"><span class="num-pill">${badgeText}</span> <span class="set-tag new">New</span></span>
        <span class="step-meta">${step.transfers.length} tiles</span>
      `;

      for (const tr of step.transfers) {
        const srcLabel =
          tr.from.kind === "rack"
            ? "Rack"
            : touchedLabels.get(tr.from.set_idx) ?? "?";
        row.appendChild(
          makeTileWithTag(
            tr.tile,
            tr.from.kind === "rack" ? "rack" : "table",
            srcLabel,
          ),
        );
      }
    }

    card.append(head, row);
    return card;
  }

  private buildSettingsDrawer(): HTMLDivElement {
    const drawer = document.createElement("div");
    drawer.className = "settings-drawer";

    const btns = document.createElement("div");
    btns.className = "settings-btns";

    const autoBtn = document.createElement("button");
    autoBtn.className = this.autoMode ? "mini-btn active" : "mini-btn";
    autoBtn.textContent = this.autoMode ? "Auto-turn: On" : "Auto-turn: Off";
    autoBtn.title = "Automatically solves once when your green turn ring lights up";
    autoBtn.addEventListener("click", () => {
      this.autoMode = !this.autoMode;
      this.callbacks.onAutoChange(this.autoMode);
      this.renderBody();
    });

    const dbgBtn = document.createElement("button");
    dbgBtn.className = this.debugMode ? "mini-btn active" : "mini-btn";
    dbgBtn.textContent = "CV Boxes";
    dbgBtn.addEventListener("click", () => {
      this.debugMode = !this.debugMode;
      this.callbacks.onDebugChange(this.debugMode);
      this.renderBody();
    });

    const clearBtn = document.createElement("button");
    clearBtn.className = "mini-btn";
    clearBtn.textContent = "Clear";
    clearBtn.addEventListener("click", () => {
      this.callbacks.onClear();
    });

    btns.append(autoBtn, dbgBtn, clearBtn);

    if (this.lastAnalysis) {
      const editBtn = document.createElement("button");
      editBtn.className = this.editorOpen ? "mini-btn active" : "mini-btn";
      editBtn.textContent = "Fix Tiles";
      editBtn.addEventListener("click", () => {
        this.editorOpen = !this.editorOpen;
        this.renderBody();
      });
      btns.append(editBtn);
    }

    drawer.appendChild(btns);

    if (this.lastAnalysis) {
      const stats = document.createElement("div");
      stats.className = "settings-row";
      const det = this.lastAnalysis.detection;
      const totalTable = det.table_sets.reduce((a, s) => a + s.tiles.length, 0);
      stats.textContent = `Detected ${totalTable} table · ${det.rack_tiles.length} rack (${this.lastAnalysis.visionMs.toFixed(1)}ms CV · ${this.lastAnalysis.solveMs.toFixed(1)}ms solve)`;
      drawer.appendChild(stats);

      if (this.editorOpen) {
        const tableInput = document.createElement("textarea");
        tableInput.className = "editor-input";
        tableInput.rows = 4;
        tableInput.value = det.table_sets
          .map((s) => s.tiles.map((t) => tileCode(t.tile)).join(" "))
          .join("\n");

        const rackInput = document.createElement("input");
        rackInput.className = "editor-input";
        rackInput.type = "text";
        rackInput.value = det.rack_tiles.map((t) => tileCode(t.tile)).join(" ");

        const applyBtn = document.createElement("button");
        applyBtn.className = "mini-btn active";
        applyBtn.textContent = "Re-solve Edited Board";
        applyBtn.addEventListener("click", () => {
          const parsedTable: Tile[][] = tableInput.value
            .split("\n")
            .map((line) =>
              line
                .trim()
                .split(/\s+/)
                .map(parseTileCode)
                .filter((t): t is Tile => t !== null),
            )
            .filter((s) => s.length > 0);
          const parsedRack: Tile[] = rackInput.value
            .trim()
            .split(/\s+/)
            .map(parseTileCode)
            .filter((t): t is Tile => t !== null);
          this.callbacks.onManualBoardApply(parsedTable, parsedRack);
        });

        drawer.append(tableInput, rackInput, applyBtn);
      }
    }

    return drawer;
  }

  private syncModeButtons(): void {
    for (const [m, btn] of this.modeBtns.entries()) {
      btn.classList.toggle("active", m === this.mode);
    }
  }

  private enableDrag(handle: HTMLElement): void {
    let dragging = false;
    let offsetX = 0;
    let offsetY = 0;

    handle.addEventListener("pointerdown", (e) => {
      if ((e.target as HTMLElement).closest("button")) return;
      dragging = true;
      this.userDragged = true;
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
      const x = Math.max(
        8,
        Math.min(window.innerWidth - 80, e.clientX - offsetX),
      );
      const y = Math.max(
        8,
        Math.min(window.innerHeight - 44, e.clientY - offsetY),
      );
      this.dock.style.left = `${x}px`;
      this.dock.style.top = `${y}px`;
    });

    handle.addEventListener("pointerup", (e) => {
      if (!dragging) return;
      dragging = false;
      handle.releasePointerCapture(e.pointerId);
    });
  }
}

function makeTileWithTag(
  tile: Tile,
  origin: "kept" | "rack" | "table",
  tagText: string | null,
): HTMLSpanElement {
  const wrap = document.createElement("span");
  wrap.className = "tile-wrap";

  const chip = document.createElement("span");
  const originClass =
    origin === "rack"
      ? " from-rack"
      : origin === "table"
        ? " from-table"
        : "";
  chip.className = `tile-chip ${tileColorClass(tile)}${originClass}`;
  chip.textContent = tileLabel(tile);
  chip.title = tileCode(tile);
  wrap.appendChild(chip);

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
