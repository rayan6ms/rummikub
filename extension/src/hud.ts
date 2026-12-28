import {
  parseTileCode,
  setLetter,
  tileCode,
  tileColorClass,
  tileLabel,
} from "./types";
import type {
  BoardDetection,
  Objective,
  RunAnalysis,
  SolveOptions,
  Tile,
} from "./types";

export interface HudCallbacks {
  onSolve: () => void;
  onClear: () => void;
  onOptionsChange: (options: SolveOptions) => void;
  onDebugChange: (enabled: boolean) => void;
  onAutoChange: (enabled: boolean) => void;
  onHoverSet: (setIdx: number | null) => void;
  onManualBoardApply: (tableSets: Tile[][], rack: Tile[]) => void;
}

const HUD_STYLES = `
:host {
  all: initial;
  font-family: ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  color: #f1f5f9;
}
* { box-sizing: border-box; }
.panel {
  position: fixed;
  top: 14px;
  right: 14px;
  width: 348px;
  max-height: calc(100vh - 28px);
  display: flex;
  flex-direction: column;
  background: rgba(15, 23, 42, 0.92);
  backdrop-filter: blur(14px);
  -webkit-backdrop-filter: blur(14px);
  border: 1px solid rgba(148, 163, 184, 0.22);
  border-radius: 14px;
  box-shadow: 0 18px 48px rgba(0, 0, 0, 0.48);
  z-index: 2147483645;
  overflow: hidden;
  user-select: none;
}
.panel.collapsed {
  width: auto;
}
.header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  padding: 10px 12px;
  background: rgba(30, 41, 59, 0.72);
  border-bottom: 1px solid rgba(148, 163, 184, 0.14);
  cursor: grab;
}
.header:active { cursor: grabbing; }
.title-wrap {
  display: flex;
  align-items: center;
  gap: 8px;
}
.dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: #10b981;
  box-shadow: 0 0 8px rgba(16, 185, 129, 0.7);
}
.title {
  font-size: 13px;
  font-weight: 700;
  letter-spacing: 0.01em;
}
.badge {
  font-size: 10px;
  font-weight: 700;
  padding: 2px 6px;
  border-radius: 999px;
  background: rgba(56, 189, 248, 0.16);
  color: #7dd3fc;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
}
.header-btns {
  display: flex;
  align-items: center;
  gap: 4px;
}
.icon-btn {
  border: 1px solid rgba(148, 163, 184, 0.22);
  background: rgba(15, 23, 42, 0.55);
  color: #cbd5e1;
  border-radius: 7px;
  padding: 4px 8px;
  font-size: 11px;
  font-weight: 600;
  cursor: pointer;
}
.icon-btn:hover {
  background: rgba(51, 65, 85, 0.85);
  color: #ffffff;
}
.body {
  padding: 10px 12px;
  overflow-y: auto;
  display: flex;
  flex-direction: column;
  gap: 9px;
  scrollbar-width: thin;
  scrollbar-color: rgba(148, 163, 184, 0.35) transparent;
}
.body::-webkit-scrollbar { width: 6px; }
.body::-webkit-scrollbar-track { background: transparent; }
.body::-webkit-scrollbar-thumb {
  background: rgba(148, 163, 184, 0.35);
  border-radius: 999px;
}
.panel.collapsed .body { display: none; }
.actions {
  display: flex;
  gap: 6px;
}
.solve-btn {
  flex: 1;
  border: none;
  border-radius: 9px;
  padding: 9px 12px;
  background: linear-gradient(135deg, #10b981, #059669);
  color: #022c22;
  font-size: 13px;
  font-weight: 800;
  cursor: pointer;
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 6px;
  transition: transform 0.08s ease, filter 0.12s ease;
}
.solve-btn:hover { filter: brightness(1.07); }
.solve-btn:active { transform: scale(0.985); }
.solve-btn:disabled { opacity: 0.6; cursor: wait; }
.kbd {
  font-size: 10px;
  font-weight: 700;
  padding: 1px 5px;
  border-radius: 4px;
  background: rgba(2, 44, 34, 0.22);
  color: #022c22;
  font-family: ui-monospace, monospace;
}
.toggles {
  display: flex;
  flex-wrap: wrap;
  gap: 5px;
}
.chip-toggle {
  border: 1px solid rgba(148, 163, 184, 0.22);
  background: rgba(30, 41, 59, 0.55);
  color: #94a3b8;
  border-radius: 7px;
  padding: 4px 8px;
  font-size: 11px;
  font-weight: 600;
  cursor: pointer;
}
.chip-toggle.active {
  background: rgba(56, 189, 248, 0.18);
  border-color: rgba(56, 189, 248, 0.55);
  color: #e0f2fe;
}
.chip-toggle.active-amber {
  background: rgba(245, 158, 11, 0.2);
  border-color: rgba(245, 158, 11, 0.6);
  color: #fef3c7;
}
.metrics {
  display: flex;
  align-items: center;
  justify-content: space-between;
  font-size: 11px;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  color: #94a3b8;
  background: rgba(2, 6, 23, 0.45);
  border: 1px solid rgba(148, 163, 184, 0.12);
  border-radius: 8px;
  padding: 6px 9px;
}
.metrics strong { color: #e2e8f0; }
.section {
  display: flex;
  flex-direction: column;
  gap: 6px;
}
.section-title {
  font-size: 10px;
  font-weight: 800;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: #94a3b8;
  display: flex;
  align-items: center;
  justify-content: space-between;
}
.tile-row {
  display: flex;
  flex-wrap: wrap;
  gap: 4px;
  align-items: center;
}
.tile-chip {
  min-width: 24px;
  height: 29px;
  padding: 0 4px;
  border-radius: 5px;
  background: linear-gradient(180deg, #f7f4ec 0%, #e5dfd1 100%);
  border: 1px solid #c5bcae;
  box-shadow: 0 2px 0 #9f9687;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  font-size: 13px;
  font-weight: 900;
  line-height: 1;
  position: relative;
}
.tile-chip.from-rack {
  box-shadow: 0 0 0 2px #10b981, 0 2px 6px rgba(16, 185, 129, 0.45);
}
.tile-k { color: #111827; }
.tile-b { color: #1d4ed8; }
.tile-y { color: #ea580c; }
.tile-r { color: #dc2626; }
.sets-grid {
  display: flex;
  flex-wrap: wrap;
  gap: 5px;
}
.set-card {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 5px 7px;
  border-radius: 8px;
  background: rgba(30, 41, 59, 0.56);
  border: 1px solid rgba(148, 163, 184, 0.14);
}
.set-card.touched {
  cursor: pointer;
  border-color: rgba(245, 158, 11, 0.35);
}
.set-card.touched:hover {
  background: rgba(245, 158, 11, 0.16);
  border-color: rgba(245, 158, 11, 0.75);
}
.set-letter {
  width: 20px;
  height: 20px;
  border-radius: 5px;
  background: #f59e0b;
  color: #0f172a;
  font-size: 11px;
  font-weight: 900;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
}
.banner {
  border-radius: 9px;
  padding: 10px 12px;
  font-size: 12px;
  font-weight: 600;
  line-height: 1.4;
}
.banner.ok {
  background: rgba(16, 185, 129, 0.14);
  border: 1px solid rgba(16, 185, 129, 0.38);
  color: #a7f3d0;
}
.banner.warn {
  background: rgba(245, 158, 11, 0.14);
  border: 1px solid rgba(245, 158, 11, 0.38);
  color: #fde68a;
}
.banner.err {
  background: rgba(239, 68, 68, 0.14);
  border: 1px solid rgba(239, 68, 68, 0.4);
  color: #fecaca;
}
.editor-box {
  display: flex;
  flex-direction: column;
  gap: 6px;
  padding: 8px;
  border-radius: 8px;
  background: rgba(2, 6, 23, 0.5);
  border: 1px solid rgba(148, 163, 184, 0.18);
}
.editor-input {
  width: 100%;
  background: rgba(15, 23, 42, 0.9);
  border: 1px solid rgba(148, 163, 184, 0.25);
  border-radius: 6px;
  color: #f8fafc;
  font-family: ui-monospace, monospace;
  font-size: 11px;
  padding: 6px 8px;
  resize: vertical;
}
.editor-hint {
  font-size: 10px;
  color: #94a3b8;
}
`;

export class SolverHud {
  private readonly host: HTMLDivElement;
  private readonly shadow: ShadowRoot;
  private readonly panel: HTMLDivElement;
  private readonly body: HTMLDivElement;
  private readonly solveBtn: HTMLButtonElement;
  private readonly metricsEl: HTMLDivElement;
  private readonly contentEl: HTMLDivElement;

  private options: SolveOptions = {
    objective: "max_tiles",
    initial_meld: false,
    minimize_disruption: true,
  };
  private debugMode = false;
  private autoMode = false;
  private editorOpen = false;
  private lastDetection: BoardDetection | null = null;
  private readonly callbacks: HudCallbacks;

  private btnObj: HTMLButtonElement;
  private btnMeld: HTMLButtonElement;
  private btnMinDiff: HTMLButtonElement;
  private btnAuto: HTMLButtonElement;
  private btnDebug: HTMLButtonElement;
  private btnCollapse: HTMLButtonElement;

  constructor(callbacks: HudCallbacks) {
    this.callbacks = callbacks;
    this.host = document.createElement("div");
    this.host.id = "rummikub-v2-hud";
    this.shadow = this.host.attachShadow({ mode: "open" });

    const style = document.createElement("style");
    style.textContent = HUD_STYLES;
    this.shadow.appendChild(style);

    this.panel = document.createElement("div");
    this.panel.className = "panel";
    this.shadow.appendChild(this.panel);

    // Header (draggable)
    const header = document.createElement("div");
    header.className = "header";
    header.innerHTML = `
      <div class="title-wrap">
        <span class="dot"></span>
        <span class="title">Rummikub Solver</span>
        <span class="badge">WASM v2</span>
      </div>
    `;
    const headerBtns = document.createElement("div");
    headerBtns.className = "header-btns";

    const clearBtn = document.createElement("button");
    clearBtn.className = "icon-btn";
    clearBtn.textContent = "Clear";
    clearBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      this.callbacks.onClear();
    });

    this.btnCollapse = document.createElement("button");
    this.btnCollapse.className = "icon-btn";
    this.btnCollapse.textContent = "−";
    this.btnCollapse.addEventListener("click", (e) => {
      e.stopPropagation();
      const collapsed = this.panel.classList.toggle("collapsed");
      this.btnCollapse.textContent = collapsed ? "+" : "−";
    });

    headerBtns.append(clearBtn, this.btnCollapse);
    header.appendChild(headerBtns);
    this.panel.appendChild(header);
    this.enableDrag(header);

    // Body
    this.body = document.createElement("div");
    this.body.className = "body";
    this.panel.appendChild(this.body);

    const actions = document.createElement("div");
    actions.className = "actions";
    this.solveBtn = document.createElement("button");
    this.solveBtn.className = "solve-btn";
    this.solveBtn.innerHTML = `Solve Board <span class="kbd">S</span>`;
    this.solveBtn.addEventListener("click", () => this.callbacks.onSolve());
    actions.appendChild(this.solveBtn);
    this.body.appendChild(actions);

    // Toggles
    const toggles = document.createElement("div");
    toggles.className = "toggles";

    this.btnObj = this.makeToggle("Max Tiles", true, () => {
      const next: Objective =
        this.options.objective === "max_tiles" ? "max_points" : "max_tiles";
      this.options = { ...this.options, objective: next };
      this.syncToggleVisuals();
      this.callbacks.onOptionsChange(this.options);
    });

    this.btnMeld = this.makeToggle("30pt Meld", false, () => {
      this.options = {
        ...this.options,
        initial_meld: !this.options.initial_meld,
      };
      this.syncToggleVisuals();
      this.callbacks.onOptionsChange(this.options);
    });

    this.btnMinDiff = this.makeToggle("Min Diff", true, () => {
      this.options = {
        ...this.options,
        minimize_disruption: !this.options.minimize_disruption,
      };
      this.syncToggleVisuals();
      this.callbacks.onOptionsChange(this.options);
    });

    this.btnAuto = this.makeToggle("Auto", false, () => {
      this.autoMode = !this.autoMode;
      this.syncToggleVisuals();
      this.callbacks.onAutoChange(this.autoMode);
    });

    this.btnDebug = this.makeToggle("Debug CV", false, () => {
      this.debugMode = !this.debugMode;
      this.syncToggleVisuals();
      this.callbacks.onDebugChange(this.debugMode);
    });

    toggles.append(
      this.btnObj,
      this.btnMeld,
      this.btnMinDiff,
      this.btnAuto,
      this.btnDebug,
    );
    this.body.appendChild(toggles);

    this.metricsEl = document.createElement("div");
    this.metricsEl.className = "metrics";
    this.metricsEl.innerHTML = `<span>Ready</span><span>Press <strong>S</strong> to scan</span>`;
    this.body.appendChild(this.metricsEl);

    this.contentEl = document.createElement("div");
    this.contentEl.className = "section";
    this.body.appendChild(this.contentEl);

    this.syncToggleVisuals();
    document.documentElement.appendChild(this.host);
  }

  getOptions(): SolveOptions {
    return { ...this.options };
  }

  setBusy(busy: boolean): void {
    this.solveBtn.disabled = busy;
    this.solveBtn.innerHTML = busy
      ? "Solving…"
      : `Solve Board <span class="kbd">S</span>`;
  }

  showError(message: string): void {
    this.contentEl.innerHTML = `<div class="banner err">${escapeHtml(message)}</div>`;
  }

  clearResult(): void {
    this.lastDetection = null;
    this.metricsEl.innerHTML = `<span>Cleared</span><span>Press <strong>S</strong> to scan</span>`;
    this.contentEl.replaceChildren();
  }

  renderAnalysis(analysis: RunAnalysis): void {
    this.lastDetection = analysis.detection;
    const { detection, solution, visionMs, solveMs } = analysis;
    const totalTable = detection.table_sets.length;
    const keptText = solution.playable
      ? `${solution.kept_sets.length}/${totalTable} kept`
      : `${detection.rack_tiles.length} rack`;

    this.metricsEl.innerHTML = `
      <span>CV <strong>${visionMs.toFixed(1)}ms</strong> · Solve <strong>${solveMs.toFixed(1)}ms</strong></span>
      <span><strong>${keptText}</strong></span>
    `;

    this.contentEl.replaceChildren();

    if (!solution.playable) {
      const msg = this.options.initial_meld
        ? "No valid 30-point initial meld found on your rack — draw a tile."
        : "No playable move found — draw a tile.";
      const banner = document.createElement("div");
      banner.className = "banner warn";
      banner.textContent = msg;
      this.contentEl.appendChild(banner);
    } else {
      const winning = solution.remaining_rack.length === 0;
      const summary = document.createElement("div");
      summary.className = "banner ok";
      summary.textContent = winning
        ? `Winning move! Play all ${solution.tiles_played} rack tiles (${solution.points_played} pts).`
        : `Play ${solution.tiles_played} tile${solution.tiles_played === 1 ? "" : "s"} (${solution.points_played} pts) · touch ${solution.touched_sets.length} table set${solution.touched_sets.length === 1 ? "" : "s"}.`;
      this.contentEl.appendChild(summary);

      // 1. Play from rack
      const rackSec = document.createElement("div");
      rackSec.className = "section";
      rackSec.innerHTML = `<div class="section-title"><span>Play From Rack</span><span>${solution.played_from_rack.length} tiles</span></div>`;
      const rackRow = document.createElement("div");
      rackRow.className = "tile-row";
      for (const t of solution.played_from_rack) {
        rackRow.appendChild(makeTileChip(t, true));
      }
      rackSec.appendChild(rackRow);
      this.contentEl.appendChild(rackSec);

      // 2. Touched table sets (if any)
      if (solution.touched_sets.length > 0) {
        const touchedSec = document.createElement("div");
        touchedSec.className = "section";
        touchedSec.innerHTML = `<div class="section-title"><span>Rearrange Table Sets</span><span>hover to locate</span></div>`;
        const grid = document.createElement("div");
        grid.className = "sets-grid";
        solution.touched_sets.forEach((setIdx, order) => {
          const detSet = detection.table_sets[setIdx];
          if (!detSet) return;
          const card = document.createElement("div");
          card.className = "set-card touched";
          card.addEventListener("mouseenter", () =>
            this.callbacks.onHoverSet(setIdx),
          );
          card.addEventListener("mouseleave", () =>
            this.callbacks.onHoverSet(null),
          );

          const letter = document.createElement("span");
          letter.className = "set-letter";
          letter.textContent = setLetter(order);
          card.appendChild(letter);

          const row = document.createElement("div");
          row.className = "tile-row";
          for (const dt of detSet.tiles) {
            row.appendChild(makeTileChip(dt.tile, false));
          }
          card.appendChild(row);
          grid.appendChild(card);
        });
        touchedSec.appendChild(grid);
        this.contentEl.appendChild(touchedSec);
      }

      // 3. Resulting new sets (highlighting which tiles came from rack!)
      const rackBudget = new Map<string, number>();
      for (const t of solution.played_from_rack) {
        const c = tileCode(t);
        rackBudget.set(c, (rackBudget.get(c) ?? 0) + 1);
      }

      const newSec = document.createElement("div");
      newSec.className = "section";
      newSec.innerHTML = `<div class="section-title"><span>Build These Sets</span><span>green = from rack</span></div>`;
      const newGrid = document.createElement("div");
      newGrid.className = "sets-grid";
      for (const set of solution.new_sets) {
        const card = document.createElement("div");
        card.className = "set-card";
        const row = document.createElement("div");
        row.className = "tile-row";
        for (const t of set.tiles) {
          const c = tileCode(t);
          const rem = rackBudget.get(c) ?? 0;
          const fromRack = rem > 0;
          if (fromRack) rackBudget.set(c, rem - 1);
          row.appendChild(makeTileChip(t, fromRack));
        }
        card.appendChild(row);
        newGrid.appendChild(card);
      }
      newSec.appendChild(newGrid);
      this.contentEl.appendChild(newSec);
    }

    // 4. Collapsible manual correction drawer
    this.appendEditorSection();
  }

  destroy(): void {
    this.host.remove();
  }

  private appendEditorSection(): void {
    const det = this.lastDetection;
    if (!det) return;

    const wrap = document.createElement("div");
    wrap.className = "section";

    const toggleBtn = document.createElement("button");
    toggleBtn.className = "icon-btn";
    toggleBtn.textContent = this.editorOpen
      ? "Hide Board Editor"
      : `Edit Detected Board (${det.table_sets.reduce((a, s) => a + s.tiles.length, 0)} table · ${det.rack_tiles.length} rack)`;
    toggleBtn.addEventListener("click", () => {
      this.editorOpen = !this.editorOpen;
      if (this.lastDetection) {
        // Re-render only editor visibility
        wrap.replaceWith(this.buildEditorWrapper(det));
      }
    });
    wrap.appendChild(toggleBtn);

    if (this.editorOpen) {
      wrap.appendChild(this.buildEditorBox(det));
    }
    this.contentEl.appendChild(wrap);
  }

  private buildEditorWrapper(det: BoardDetection): HTMLDivElement {
    const wrap = document.createElement("div");
    wrap.className = "section";
    const toggleBtn = document.createElement("button");
    toggleBtn.className = "icon-btn";
    toggleBtn.textContent = this.editorOpen
      ? "Hide Board Editor"
      : `Edit Detected Board (${det.table_sets.reduce((a, s) => a + s.tiles.length, 0)} table · ${det.rack_tiles.length} rack)`;
    toggleBtn.addEventListener("click", () => {
      this.editorOpen = !this.editorOpen;
      wrap.replaceWith(this.buildEditorWrapper(det));
    });
    wrap.appendChild(toggleBtn);
    if (this.editorOpen) {
      wrap.appendChild(this.buildEditorBox(det));
    }
    return wrap;
  }

  private buildEditorBox(det: BoardDetection): HTMLDivElement {
    const box = document.createElement("div");
    box.className = "editor-box";

    const tableText = det.table_sets
      .map((s) => s.tiles.map((t) => tileCode(t.tile)).join(" "))
      .join("\n");
    const rackText = det.rack_tiles.map((t) => tileCode(t.tile)).join(" ");

    const tableLabel = document.createElement("div");
    tableLabel.className = "editor-hint";
    tableLabel.textContent = "Table sets (one set per line, e.g. 6_R 7_R 8_R, 0_K/0_R for jokers):";

    const tableInput = document.createElement("textarea");
    tableInput.className = "editor-input";
    tableInput.rows = 5;
    tableInput.value = tableText;

    const rackLabel = document.createElement("div");
    rackLabel.className = "editor-hint";
    rackLabel.textContent = "Rack tiles (space separated):";

    const rackInput = document.createElement("input");
    rackInput.className = "editor-input";
    rackInput.type = "text";
    rackInput.value = rackText;

    const applyBtn = document.createElement("button");
    applyBtn.className = "icon-btn";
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

    box.append(tableLabel, tableInput, rackLabel, rackInput, applyBtn);
    return box;
  }

  private makeToggle(
    label: string,
    active: boolean,
    onClick: () => void,
  ): HTMLButtonElement {
    const btn = document.createElement("button");
    btn.className = active ? "chip-toggle active" : "chip-toggle";
    btn.textContent = label;
    btn.addEventListener("click", onClick);
    return btn;
  }

  private syncToggleVisuals(): void {
    this.btnObj.textContent =
      this.options.objective === "max_tiles" ? "Max Tiles" : "Max Points";
    this.btnObj.className = "chip-toggle active";

    this.btnMeld.className = this.options.initial_meld
      ? "chip-toggle active-amber"
      : "chip-toggle";

    this.btnMinDiff.className = this.options.minimize_disruption
      ? "chip-toggle active"
      : "chip-toggle";

    this.btnAuto.className = this.autoMode
      ? "chip-toggle active"
      : "chip-toggle";

    this.btnDebug.className = this.debugMode
      ? "chip-toggle active-amber"
      : "chip-toggle";
  }

  private enableDrag(handle: HTMLElement): void {
    let dragging = false;
    let offsetX = 0;
    let offsetY = 0;

    handle.addEventListener("pointerdown", (e) => {
      if ((e.target as HTMLElement).closest("button")) return;
      dragging = true;
      const rect = this.panel.getBoundingClientRect();
      offsetX = e.clientX - rect.left;
      offsetY = e.clientY - rect.top;
      this.panel.style.left = `${rect.left}px`;
      this.panel.style.top = `${rect.top}px`;
      this.panel.style.right = "auto";
      handle.setPointerCapture(e.pointerId);
    });

    handle.addEventListener("pointermove", (e) => {
      if (!dragging) return;
      const x = Math.max(8, Math.min(window.innerWidth - 80, e.clientX - offsetX));
      const y = Math.max(8, Math.min(window.innerHeight - 50, e.clientY - offsetY));
      this.panel.style.left = `${x}px`;
      this.panel.style.top = `${y}px`;
    });

    handle.addEventListener("pointerup", (e) => {
      if (!dragging) return;
      dragging = false;
      handle.releasePointerCapture(e.pointerId);
    });
  }
}

function makeTileChip(tile: Tile, fromRack: boolean): HTMLSpanElement {
  const chip = document.createElement("span");
  chip.className = `tile-chip ${tileColorClass(tile)}${fromRack ? " from-rack" : ""}`;
  chip.textContent = tileLabel(tile);
  chip.title = tileCode(tile);
  return chip;
}

function escapeHtml(s: string): string {
  return s
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}
