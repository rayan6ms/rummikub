import { COMPACT_BREAKPOINT, DOCK_W, DOCK_W_COMPACT } from "./step-tracker";

export const ICON_GRIP = `<svg width="10" height="14" viewBox="0 0 10 14" fill="currentColor" aria-hidden="true"><circle cx="3" cy="3" r="1.2"/><circle cx="7" cy="3" r="1.2"/><circle cx="3" cy="7" r="1.2"/><circle cx="7" cy="7" r="1.2"/><circle cx="3" cy="11" r="1.2"/><circle cx="7" cy="11" r="1.2"/></svg>`;
export const ICON_GEAR = `<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 1 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 1 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 1 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9c.26.6.85 1 1.51 1H21a2 2 0 1 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1Z"/></svg>`;
export const ICON_MINUS = `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" aria-hidden="true"><line x1="5" y1="12" x2="19" y2="12"/></svg>`;
export const ICON_PLUS = `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" aria-hidden="true"><line x1="12" y1="5" x2="12" y2="19"/><line x1="5" y1="12" x2="19" y2="12"/></svg>`;
export const ICON_LEFT = `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="15 18 9 12 15 6"/></svg>`;
export const ICON_CHECK = `<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="20 6 9 17 4 12"/></svg>`;
export const ICON_JOKER = `<svg width="15" height="15" viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" aria-hidden="true"><circle cx="10" cy="10" r="7.5"/><circle cx="7.4" cy="8.2" r="1.1" fill="currentColor" stroke="none"/><circle cx="12.6" cy="8.2" r="1.1" fill="currentColor" stroke="none"/><path d="M6.7 11.7c.85 1.8 5.75 1.8 6.6 0"/></svg>`;

export const HUD_STYLES = `
:host {
  all: initial;
  color-scheme: dark;
  font-family: ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  color: #f5f1e8;
}
* { box-sizing: border-box; }

button:focus-visible,
input:focus-visible,
textarea:focus-visible {
  outline: 2px solid #38bdf8;
  outline-offset: 2px;
}

@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after {
    transition: none !important;
    animation: none !important;
  }
}

.dock {
  position: fixed;
  top: 12px;
  right: 12px;
  width: ${DOCK_W}px;
  max-height: calc(100vh - 24px);
  display: flex;
  flex-direction: column;
  background: #0d192b;
  border: 1px solid rgba(235, 226, 208, 0.18);
  border-radius: 12px;
  box-shadow: 0 18px 42px rgba(0, 0, 0, 0.55);
  z-index: 2147483645;
  overflow: hidden;
  user-select: none;
}
@media (max-width: ${COMPACT_BREAKPOINT}px) {
  .dock {
    width: ${DOCK_W_COMPACT}px;
  }
}
.dock.collapsed {
  width: auto;
  border-radius: 999px;
}

.header {
  display: flex;
  flex-direction: column;
  background: #13233b;
  border-bottom: 1px solid rgba(235, 226, 208, 0.12);
}
.dock.collapsed .header {
  border-bottom: none;
}

.topbar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
  padding: 7px 8px 6px;
  cursor: grab;
}
.topbar:active { cursor: grabbing; }
.dock.collapsed .topbar {
  padding: 6px 8px;
}

.top-left {
  display: flex;
  align-items: center;
  gap: 6px;
  min-width: 0;
}
.drag-grip {
  color: #6d85a6;
  display: inline-flex;
  align-items: center;
  padding: 0 1px;
  flex-shrink: 0;
}
.dock.collapsed .drag-grip { display: none; }

.mode-bar {
  padding: 0 8px 7px;
}
.dock.collapsed .mode-bar { display: none; }

.mode-seg {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  align-items: center;
  background: #091220;
  border: 1px solid rgba(235, 226, 208, 0.14);
  border-radius: 8px;
  padding: 2px;
  gap: 2px;
  width: 100%;
  height: 28px;
}
.mode-btn {
  border: none;
  background: transparent;
  color: #a8bbd3;
  font-size: 12px;
  font-weight: 600;
  height: 24px;
  padding: 0 6px;
  border-radius: 6px;
  cursor: pointer;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  white-space: nowrap;
}
.mode-btn:hover { color: #f5f1e8; }
.mode-btn.active {
  background: #233d61;
  color: #faf6ee;
}

.top-actions {
  display: flex;
  align-items: center;
  gap: 5px;
  flex-shrink: 0;
}
.solve-btn {
  border: none;
  border-radius: 8px;
  height: 28px;
  padding: 0 10px;
  background: #ece1cb;
  color: #0d192b;
  font-size: 12px;
  font-weight: 800;
  cursor: pointer;
  display: inline-flex;
  align-items: center;
  gap: 5px;
  white-space: nowrap;
}
.solve-btn:hover { background: #f8f1e3; }
.solve-btn:disabled { opacity: 0.65; cursor: wait; }

.kbd {
  font-size: 11px;
  font-weight: 700;
  line-height: 1;
  padding: 2px 5px;
  border-radius: 4px;
  background: rgba(13, 25, 43, 0.16);
  color: inherit;
  font-family: ui-monospace, monospace;
}
.kbd-dark {
  font-size: 11px;
  font-weight: 700;
  line-height: 1;
  padding: 2px 5px;
  border-radius: 4px;
  background: #1a2f4d;
  border: 1px solid rgba(235, 226, 208, 0.16);
  color: #e6dfd0;
  font-family: ui-monospace, monospace;
}

.icon-btn {
  width: 28px;
  height: 28px;
  border: 1px solid rgba(235, 226, 208, 0.16);
  background: transparent;
  color: #b7c8de;
  border-radius: 8px;
  cursor: pointer;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  padding: 0;
}
.icon-btn:hover {
  background: rgba(235, 226, 208, 0.10);
  color: #faf6ee;
}
.icon-btn.active {
  background: rgba(56, 189, 248, 0.20);
  border-color: rgba(56, 189, 248, 0.62);
  color: #bae6fd;
}

.body {
  padding: 9px;
  overflow-y: auto;
  display: flex;
  flex-direction: column;
  gap: 8px;
  scrollbar-width: thin;
  scrollbar-color: rgba(235, 226, 208, 0.28) transparent;
}
.dock.collapsed .body,
.dock.collapsed .footer { display: none; }

.status-bar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  padding: 7px 10px;
  border-radius: 8px;
  background: #0f1e33;
  border: 1px solid rgba(235, 226, 208, 0.12);
  font-size: 12px;
  color: #c8d6e6;
}
.status-left {
  display: inline-flex;
  align-items: center;
  gap: 7px;
}
.status-dot {
  width: 8px;
  height: 8px;
  border-radius: 999px;
  background: #64748b;
  flex-shrink: 0;
}
.status-dot.live { background: #22c55e; }
.status-dot.busy { background: #f59e0b; }

.notice-bar {
  padding: 7px 10px;
  border-radius: 8px;
  background: rgba(56, 189, 248, 0.14);
  border: 1px solid rgba(56, 189, 248, 0.36);
  font-size: 12px;
  line-height: 1.35;
  color: #e0f2fe;
}

.verdict {
  padding: 10px 12px;
  border-radius: 10px;
  background: #13233b;
  border: 1px solid rgba(235, 226, 208, 0.14);
  display: flex;
  flex-direction: column;
  gap: 4px;
}
.verdict.win {
  background: rgba(245, 158, 11, 0.14);
  border-color: rgba(251, 191, 36, 0.50);
}
.verdict.play {
  background: rgba(34, 197, 94, 0.12);
  border-color: rgba(34, 197, 94, 0.38);
}
.verdict.draw {
  background: #122138;
  border-color: rgba(148, 163, 184, 0.28);
}
.verdict.warn {
  background: rgba(249, 115, 22, 0.16);
  border-color: rgba(251, 146, 60, 0.58);
}
.verdict.err {
  background: rgba(185, 28, 28, 0.20);
  border-color: rgba(248, 113, 113, 0.48);
}
.verdict-title {
  font-size: 15px;
  font-weight: 800;
  color: #faf6ee;
  letter-spacing: -0.01em;
  line-height: 1.25;
}
.verdict.win .verdict-title { color: #fde68a; }
.verdict.warn .verdict-title { color: #fed7aa; }
.verdict-sub {
  font-size: 12px;
  line-height: 1.4;
  color: #cddaec;
}
.verdict-actions {
  display: flex;
  gap: 6px;
  flex-wrap: wrap;
  margin-top: 4px;
}

.plan-tabs {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
}
.plan-tab {
  border: 1px solid rgba(235, 226, 208, 0.16);
  background: #091220;
  color: #c2d1e3;
  border-radius: 8px;
  min-height: 28px;
  padding: 4px 9px;
  font-size: 12px;
  font-weight: 700;
  cursor: pointer;
  display: inline-flex;
  align-items: center;
  gap: 6px;
}
.plan-tab:hover { color: #faf6ee; border-color: rgba(235, 226, 208, 0.32); }
.plan-tab.active {
  background: #ece1cb;
  border-color: #ece1cb;
  color: #0d192b;
}
.plan-drag-pill {
  font-size: 11px;
  font-weight: 700;
  padding: 1px 5px;
  border-radius: 4px;
  background: rgba(255, 255, 255, 0.10);
  color: inherit;
}
.plan-tab.active .plan-drag-pill {
  background: rgba(13, 25, 43, 0.14);
}

.parked-tray {
  padding: 8px 10px;
  border-radius: 9px;
  background: #172336;
  border: 1px dashed rgba(251, 191, 36, 0.55);
  display: flex;
  flex-direction: column;
  gap: 6px;
}
.parked-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  font-size: 12px;
  font-weight: 700;
  color: #fde68a;
}
.parked-list {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  align-items: center;
}
.parked-item {
  display: inline-flex;
  align-items: center;
  gap: 5px;
}
.parked-dest {
  font-size: 11px;
  font-weight: 700;
  color: #d6e2f0;
}

.step-nav {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
}
.step-nav-label {
  font-size: 12px;
  font-weight: 800;
  letter-spacing: 0.02em;
  color: #c5d4e6;
}
.stepper {
  display: inline-flex;
  align-items: center;
  gap: 4px;
}
.step-btn {
  border: 1px solid rgba(235, 226, 208, 0.16);
  background: #13233b;
  color: #e4ecf6;
  border-radius: 7px;
  height: 28px;
  padding: 0 9px;
  font-size: 12px;
  font-weight: 700;
  cursor: pointer;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 5px;
}
.step-btn:hover { background: #1c3252; }
.step-btn.icon-only {
  width: 28px;
  padding: 0;
}
.step-btn.active {
  background: #f59e0b;
  border-color: #f59e0b;
  color: #0d192b;
}
.step-btn.primary {
  background: #ece1cb;
  border-color: #ece1cb;
  color: #0d192b;
}
.step-btn.primary:hover {
  background: #f8f1e3;
}

.overview-legend {
  font-size: 12px;
  line-height: 1.4;
  color: #c2d1e3;
  padding: 6px 9px;
  border-radius: 8px;
  background: #0f1e33;
  border: 1px solid rgba(235, 226, 208, 0.10);
}

.steps-list {
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.step-strip {
  display: flex;
  flex-wrap: wrap;
  gap: 4px;
}
.step-pill {
  position: relative;
  flex: 1 0 28px;
  min-width: 28px;
  height: 28px;
  padding: 0 4px;
  border-radius: 7px;
  border: 1px solid rgba(235, 226, 208, 0.14);
  background: #13233b;
  color: #d6e2f0;
  font-size: 12px;
  font-weight: 800;
  cursor: pointer;
  display: inline-flex;
  align-items: center;
  justify-content: center;
}
.step-pill:hover {
  background: #1c3252;
  border-color: rgba(245, 158, 11, 0.45);
}
.step-pill.active {
  background: #f59e0b;
  border-color: #f59e0b;
  color: #0d192b;
}
.step-pill.done {
  background: #123322;
  border-color: rgba(34, 197, 94, 0.48);
  color: #86efac;
}
.step-pill.kind-new:not(.active):not(.done)::after,
.step-pill.kind-edit:not(.active):not(.done)::after {
  content: "";
  position: absolute;
  bottom: 3px;
  width: 4px;
  height: 4px;
  border-radius: 999px;
}
.step-pill.kind-new:not(.active):not(.done)::after {
  background: #38bdf8;
}
.step-pill.kind-edit:not(.active):not(.done)::after {
  background: #f59e0b;
}

.next-peek {
  width: 100%;
  min-height: 28px;
  padding: 4px 9px;
  border-radius: 7px;
  border: 1px solid rgba(235, 226, 208, 0.10);
  background: #0f1e33;
  color: #b7c8de;
  font-size: 12px;
  font-weight: 600;
  cursor: pointer;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  text-align: left;
  font-family: inherit;
}
.next-peek:hover {
  background: #152842;
  color: #e6dfd0;
  border-color: rgba(245, 158, 11, 0.35);
}
.next-peek-label {
  color: #93a9c4;
  font-weight: 700;
  flex-shrink: 0;
}
.next-peek-val {
  color: #dce7f5;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

.step-card-active {
  display: flex;
  flex-direction: column;
  gap: 8px;
  padding: 10px 11px;
  border-radius: 10px;
  background: #172b47;
  border: 1.5px solid #f59e0b;
  box-shadow: 0 6px 18px rgba(0, 0, 0, 0.28);
}
.step-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
  font-size: 13px;
  font-weight: 700;
  color: #faf6ee;
}
.step-num {
  display: inline-flex;
  align-items: center;
  gap: 6px;
}
.num-circle {
  width: 22px;
  height: 22px;
  border-radius: 999px;
  background: #233a59;
  color: #f5f1e8;
  font-size: 12px;
  font-weight: 800;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
}
.step-card-active .num-circle {
  background: #f59e0b;
  color: #0d192b;
}
.num-circle.done {
  background: #154d2e;
  color: #86efac;
}
.set-tag {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  min-width: 21px;
  height: 21px;
  padding: 0 6px;
  border-radius: 5px;
  background: #f59e0b;
  color: #0d192b;
  font-size: 12px;
  font-weight: 900;
}
.set-tag.new {
  background: #38bdf8;
  color: #082032;
}
.step-action-copy {
  font-size: 12px;
  line-height: 1.4;
  color: #dce7f5;
}
.step-meta {
  font-size: 12px;
  color: #b7c8de;
  font-weight: 600;
}

.out-section {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 6px;
  padding: 6px 8px;
  border-radius: 7px;
  background: rgba(185, 28, 28, 0.16);
  border: 1px solid rgba(248, 113, 113, 0.36);
}
.out-label {
  font-size: 11px;
  font-weight: 800;
  color: #fecaca;
  text-transform: uppercase;
  letter-spacing: 0.04em;
}
.out-chip-wrap {
  display: inline-flex;
  align-items: center;
  gap: 4px;
}
.out-arrow-note {
  font-size: 11px;
  font-weight: 700;
  color: #fee2e2;
}

.step-row {
  width: 100%;
  min-height: 34px;
  padding: 5px 9px;
  border-radius: 8px;
  background: #122238;
  border: 1px solid rgba(235, 226, 208, 0.10);
  color: #e4ecf6;
  cursor: pointer;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  text-align: left;
  font: inherit;
}
.step-row:hover {
  background: #182d4a;
  border-color: rgba(245, 158, 11, 0.42);
}
.step-row.done {
  background: #0f1d30;
  border-color: rgba(34, 197, 94, 0.24);
  color: #9db2cb;
}
.step-row-left {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-size: 12px;
  font-weight: 700;
  min-width: 0;
}
.step-row-right {
  font-size: 12px;
  font-weight: 600;
  color: #b7c8de;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.step-row.done .step-row-right {
  color: #8fa6c2;
}

.tile-row {
  display: flex;
  flex-wrap: wrap;
  gap: 5px;
  align-items: flex-start;
}
.tile-wrap {
  display: inline-flex;
  flex-direction: column;
  align-items: center;
  gap: 3px;
}
.tile-chip {
  position: relative;
  min-width: 30px;
  height: 36px;
  padding: 0 5px;
  border-radius: 5px;
  background: linear-gradient(180deg, #fffdf8 0%, #f5f1e6 100%);
  border: 1px solid #d1c8b8;
  box-shadow: 0 2px 0 #a39988;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  font-size: 15px;
  font-weight: 900;
  line-height: 1;
}
.tile-chip.mini {
  min-width: 23px;
  height: 27px;
  padding: 0 4px;
  font-size: 13px;
}
.tile-chip.clickable {
  cursor: pointer;
}
.tile-chip.selected {
  box-shadow: 0 0 0 2.5px #38bdf8, 0 2px 6px rgba(56, 189, 248, 0.35);
}
.tile-chip.from-rack {
  box-shadow: 0 0 0 2px #22c55e, 0 2px 4px rgba(34, 197, 94, 0.30);
}
.tile-chip.from-table {
  box-shadow: 0 0 0 2px #f59e0b;
}
.tile-chip.from-parked {
  box-shadow: 0 0 0 2px #fbbf24;
  outline: 1px dashed #fde68a;
  outline-offset: 1px;
}
.tile-k { color: #141414; }
.tile-b { color: #1250c4; }
.tile-y { color: #b25000; }
.tile-r { color: #c81e32; }

.src-tag {
  font-size: 11px;
  font-weight: 800;
  line-height: 1.1;
  padding: 1px 5px;
  border-radius: 4px;
  background: #2c2414;
  border: 1px solid rgba(245, 158, 11, 0.45);
  color: #fde68a;
}
.src-tag.rack {
  background: #102a1d;
  border-color: rgba(34, 197, 94, 0.50);
  color: #86efac;
}

.settings-drawer {
  display: flex;
  flex-direction: column;
  gap: 8px;
  padding: 9px;
  border-radius: 9px;
  background: #091220;
  border: 1px solid rgba(235, 226, 208, 0.14);
}
.settings-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  font-size: 12px;
  color: #c2d1e3;
}
.settings-btns {
  display: flex;
  gap: 6px;
  flex-wrap: wrap;
}
.mini-btn {
  border: 1px solid rgba(235, 226, 208, 0.18);
  background: #13233b;
  color: #e4ecf6;
  border-radius: 7px;
  min-height: 28px;
  padding: 4px 9px;
  font-size: 12px;
  font-weight: 600;
  cursor: pointer;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 4px;
}
.mini-btn:hover { background: #1c3252; }
.mini-btn.active {
  background: rgba(56, 189, 248, 0.20);
  border-color: rgba(56, 189, 248, 0.62);
  color: #bae6fd;
}
.mini-btn.primary {
  background: #ece1cb;
  border-color: #ece1cb;
  color: #0d192b;
  font-weight: 800;
}
.mini-btn.danger {
  background: rgba(185, 28, 28, 0.26);
  border-color: rgba(248, 113, 113, 0.55);
  color: #fecaca;
}

.editor-panel {
  display: flex;
  flex-direction: column;
  gap: 8px;
  padding-top: 6px;
  border-top: 1px solid rgba(235, 226, 208, 0.12);
}
.editor-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
}
.editor-title {
  font-size: 12px;
  font-weight: 800;
  color: #faf6ee;
}
.editor-label {
  display: block;
  font-size: 12px;
  font-weight: 700;
  color: #d6e2f0;
  margin-bottom: 4px;
}
.editor-help {
  font-size: 11px;
  line-height: 1.4;
  color: #b7c8de;
}
.editor-error {
  font-size: 12px;
  color: #fecaca;
  background: rgba(185, 28, 28, 0.25);
  border: 1px solid rgba(248, 113, 113, 0.5);
  border-radius: 6px;
  padding: 5px 8px;
}
.editor-input {
  width: 100%;
  background: #0d192b;
  border: 1px solid rgba(235, 226, 208, 0.22);
  border-radius: 7px;
  color: #f5f1e8;
  font-family: ui-monospace, monospace;
  font-size: 12px;
  padding: 7px 8px;
  resize: vertical;
  user-select: text;
}
.visual-group {
  display: flex;
  flex-direction: column;
  gap: 5px;
}
.visual-set-row {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 4px;
  padding: 4px 6px;
  border-radius: 6px;
  background: #0f1d30;
  border: 1px solid transparent;
}
.visual-set-row.flagged {
  background: rgba(245, 158, 11, 0.12);
  border-color: rgba(251, 191, 36, 0.55);
}
.set-flag-badge {
  font-size: 10px;
  font-weight: 800;
  text-transform: uppercase;
  letter-spacing: 0.03em;
  padding: 2px 5px;
  border-radius: 4px;
  background: #f59e0b;
  color: #0d192b;
  margin-right: 2px;
}
.add-tile-btn {
  width: 24px;
  height: 27px;
  border-radius: 5px;
  border: 1px dashed rgba(235, 226, 208, 0.34);
  background: transparent;
  color: #d6e2f0;
  cursor: pointer;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  font-size: 14px;
  font-weight: 800;
}
.add-tile-btn:hover {
  border-color: #f59e0b;
  color: #fde68a;
}
.picker-box {
  padding: 8px;
  border-radius: 8px;
  background: #13233b;
  border: 1px solid rgba(56, 189, 248, 0.45);
  display: flex;
  flex-direction: column;
  gap: 6px;
}
.picker-colors {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 4px;
}
.color-btn {
  height: 26px;
  border-radius: 6px;
  border: 1px solid rgba(235, 226, 208, 0.24);
  background: #0d192b;
  color: #f5f1e8;
  font-size: 11px;
  font-weight: 800;
  cursor: pointer;
}
.color-btn.active {
  border-color: #38bdf8;
  background: #1f3a5c;
}
.picker-nums {
  display: grid;
  grid-template-columns: repeat(7, 1fr);
  gap: 4px;
}
.num-pick-btn {
  height: 26px;
  border-radius: 5px;
  border: 1px solid rgba(235, 226, 208, 0.18);
  background: #0d192b;
  color: #f5f1e8;
  font-size: 12px;
  font-weight: 800;
  cursor: pointer;
}
.num-pick-btn:hover { background: #1e3554; }

.footer {
  padding: 5px 10px;
  background: #0a1423;
  border-top: 1px solid rgba(235, 226, 208, 0.10);
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 12px;
  font-size: 11.5px;
  color: #a8bbd3;
}
.footer-item {
  display: inline-flex;
  align-items: center;
  gap: 4px;
}
`;
