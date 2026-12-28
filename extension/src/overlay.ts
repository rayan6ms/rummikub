import { setLetter, tileCode } from "./types";
import type { BoardDetection, SolveResult } from "./types";

const SVG_NS = "http://www.w3.org/2000/svg";

export class CanvasOverlay {
  private readonly host: HTMLDivElement;
  private readonly svg: SVGSVGElement;
  private canvas: HTMLCanvasElement | null = null;
  private resizeObserver: ResizeObserver | null = null;
  private onReposition: () => void;

  private lastDetection: BoardDetection | null = null;
  private lastSolution: SolveResult | null = null;
  private debugMode = false;
  private hoveredSetIdx: number | null = null;

  constructor() {
    this.host = document.createElement("div");
    this.host.id = "rummikub-v2-overlay";
    Object.assign(this.host.style, {
      position: "fixed",
      pointerEvents: "none",
      zIndex: "2147483640",
      overflow: "visible",
    });

    this.svg = document.createElementNS(SVG_NS, "svg");
    Object.assign(this.svg.style, {
      width: "100%",
      height: "100%",
      display: "block",
      overflow: "visible",
    });
    this.host.appendChild(this.svg);
    document.documentElement.appendChild(this.host);

    this.onReposition = () => this.syncRect();
    window.addEventListener("resize", this.onReposition, { passive: true });
    window.addEventListener("scroll", this.onReposition, { passive: true });
  }

  attach(canvas: HTMLCanvasElement): void {
    if (this.canvas === canvas) {
      this.syncRect();
      return;
    }
    this.resizeObserver?.disconnect();
    this.canvas = canvas;
    this.resizeObserver = new ResizeObserver(() => this.syncRect());
    this.resizeObserver.observe(canvas);
    this.syncRect();
  }

  syncRect(): void {
    if (!this.canvas) return;
    const rect = this.canvas.getBoundingClientRect();
    this.host.style.left = `${rect.left}px`;
    this.host.style.top = `${rect.top}px`;
    this.host.style.width = `${rect.width}px`;
    this.host.style.height = `${rect.height}px`;
  }

  setDebugMode(enabled: boolean): void {
    this.debugMode = enabled;
    this.redraw();
  }

  setHoveredSet(setIdx: number | null): void {
    if (this.hoveredSetIdx === setIdx) return;
    this.hoveredSetIdx = setIdx;
    this.redraw();
  }

  render(detection: BoardDetection, solution: SolveResult): void {
    this.lastDetection = detection;
    this.lastSolution = solution;
    this.syncRect();
    this.redraw();
  }

  clear(): void {
    this.lastDetection = null;
    this.lastSolution = null;
    this.svg.replaceChildren();
  }

  destroy(): void {
    this.resizeObserver?.disconnect();
    window.removeEventListener("resize", this.onReposition);
    window.removeEventListener("scroll", this.onReposition);
    this.host.remove();
  }

  private redraw(): void {
    this.svg.replaceChildren();
    const det = this.lastDetection;
    const sol = this.lastSolution;
    if (!det) return;

    this.svg.setAttribute("viewBox", `0 0 ${det.width} ${det.height}`);

    // Debug CV layer: rack line + every detected tile box + confidence label
    if (this.debugMode) {
      const rackLine = el("line", {
        x1: "0",
        y1: String(det.rack_top_y),
        x2: String(det.width),
        y2: String(det.rack_top_y),
        stroke: "#22d3ee",
        "stroke-width": "2",
        "stroke-dasharray": "8 5",
        opacity: "0.85",
      });
      this.svg.appendChild(rackLine);

      for (const set of det.table_sets) {
        for (const t of set.tiles) {
          this.drawDebugTile(t.bbox.x, t.bbox.y, t.bbox.w, t.bbox.h, tileCode(t.tile), t.confidence, "#38bdf8");
        }
      }
      for (const t of det.rack_tiles) {
        this.drawDebugTile(t.bbox.x, t.bbox.y, t.bbox.w, t.bbox.h, tileCode(t.tile), t.confidence, "#e879f9");
      }
      return;
    }

    if (!sol || !sol.playable) return;

    const touchedOrder = new Map<number, number>();
    sol.touched_sets.forEach((setIdx, order) => touchedOrder.set(setIdx, order));

    // 1. Subtle dim over untouched table sets so touched sets pop immediately
    for (let i = 0; i < det.table_sets.length; i++) {
      if (touchedOrder.has(i)) continue;
      const b = det.table_sets[i].bbox;
      this.svg.appendChild(
        el("rect", {
          x: String(b.x - 2),
          y: String(b.y - 2),
          width: String(b.w + 4),
          height: String(b.h + 4),
          rx: "5",
          fill: "rgba(9, 15, 28, 0.34)",
        }),
      );
    }

    // 2. Highlight touched table sets in amber with matching letter badges (A, B, C...)
    for (const [setIdx, order] of touchedOrder.entries()) {
      const set = det.table_sets[setIdx];
      if (!set) continue;
      const b = set.bbox;
      const isHovered = this.hoveredSetIdx === setIdx;
      const stroke = isHovered ? "#ffffff" : "#f59e0b";
      const fill = isHovered ? "rgba(251, 191, 36, 0.24)" : "rgba(245, 158, 11, 0.12)";

      this.svg.appendChild(
        el("rect", {
          x: String(b.x - 4),
          y: String(b.y - 4),
          width: String(b.w + 8),
          height: String(b.h + 8),
          rx: "7",
          fill,
          stroke,
          "stroke-width": isHovered ? "4" : "3",
        }),
      );

      // Corner badge letter
      const badgeSize = Math.max(20, Math.round(det.height * 0.032));
      const bx = Math.max(2, b.x - 6);
      const by = Math.max(2, b.y - badgeSize * 0.55);
      this.svg.appendChild(
        el("rect", {
          x: String(bx),
          y: String(by),
          width: String(badgeSize),
          height: String(badgeSize),
          rx: "5",
          fill: isHovered ? "#ffffff" : "#f59e0b",
        }),
      );
      const txt = el("text", {
        x: String(bx + badgeSize / 2),
        y: String(by + badgeSize * 0.72),
        "text-anchor": "middle",
        "font-family": "ui-sans-serif, system-ui, sans-serif",
        "font-size": String(Math.round(badgeSize * 0.65)),
        "font-weight": "800",
        fill: "#0f172a",
      });
      txt.textContent = setLetter(order);
      this.svg.appendChild(txt);
    }

    // 3. Highlight exact rack tiles to play (respecting duplicate counts!)
    const needed = new Map<string, number>();
    for (const t of sol.played_from_rack) {
      const code = tileCode(t);
      needed.set(code, (needed.get(code) ?? 0) + 1);
    }

    for (const rt of det.rack_tiles) {
      const code = tileCode(rt.tile);
      const rem = needed.get(code) ?? 0;
      if (rem <= 0) continue;
      needed.set(code, rem - 1);

      const b = rt.bbox;
      this.svg.appendChild(
        el("rect", {
          x: String(b.x - 3),
          y: String(b.y - 3),
          width: String(b.w + 6),
          height: String(b.h + 6),
          rx: "7",
          fill: "rgba(16, 185, 129, 0.16)",
          stroke: "#10b981",
          "stroke-width": "3.5",
        }),
      );

      const pillH = Math.max(16, Math.round(det.height * 0.025));
      const pillW = Math.max(36, Math.round(b.w * 0.92));
      const px = b.x + (b.w - pillW) / 2;
      const py = Math.max(2, b.y - pillH - 3);

      this.svg.appendChild(
        el("rect", {
          x: String(px),
          y: String(py),
          width: String(pillW),
          height: String(pillH),
          rx: String(pillH / 2),
          fill: "#10b981",
        }),
      );
      const txt = el("text", {
        x: String(px + pillW / 2),
        y: String(py + pillH * 0.72),
        "text-anchor": "middle",
        "font-family": "ui-sans-serif, system-ui, sans-serif",
        "font-size": String(Math.round(pillH * 0.62)),
        "font-weight": "800",
        fill: "#022c22",
      });
      txt.textContent = "PLAY";
      this.svg.appendChild(txt);
    }
  }

  private drawDebugTile(
    x: number,
    y: number,
    w: number,
    h: number,
    code: string,
    conf: number,
    stroke: string,
  ): void {
    this.svg.appendChild(
      el("rect", {
        x: String(x),
        y: String(y),
        width: String(w),
        height: String(h),
        fill: "none",
        stroke,
        "stroke-width": "1.75",
      }),
    );
    const label = `${code} ${Math.round(conf * 100)}`;
    const bg = el("rect", {
      x: String(x),
      y: String(Math.max(0, y - 14)),
      width: String(Math.max(w, 40)),
      height: "14",
      rx: "2",
      fill: "rgba(15, 23, 42, 0.86)",
    });
    this.svg.appendChild(bg);
    const txt = el("text", {
      x: String(x + 3),
      y: String(Math.max(10, y - 3)),
      "font-family": "ui-monospace, monospace",
      "font-size": "10",
      "font-weight": "700",
      fill: conf < 0.75 ? "#fbbf24" : "#f8fafc",
    });
    txt.textContent = label;
    this.svg.appendChild(txt);
  }
}

function el<K extends keyof SVGElementTagNameMap>(
  tag: K,
  attrs: Record<string, string>,
): SVGElementTagNameMap[K] {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    node.setAttribute(k, v);
  }
  return node;
}
