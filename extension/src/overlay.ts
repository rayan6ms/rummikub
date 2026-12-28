import { setLetter, tileCode } from "./types";
import type {
  BBox,
  BoardDetection,
  DetectedTile,
  MoveStep,
  StrategyPlan,
  Tile,
  TileSource,
} from "./types";

const SVG_NS = "http://www.w3.org/2000/svg";

export class CanvasOverlay {
  private readonly host: HTMLDivElement;
  private readonly svg: SVGSVGElement;
  private canvas: HTMLCanvasElement | null = null;
  private resizeObserver: ResizeObserver | null = null;
  private onReposition: () => void;

  private detection: BoardDetection | null = null;
  private plan: StrategyPlan | null = null;
  private debugMode = false;
  /** `null` = Overview ("All"), number = spotlight a specific step index with live arrows */
  private activeStepIdx: number | null = null;
  private hoveredStepIdx: number | null = null;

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

  setActiveStep(stepIdx: number | null): void {
    if (this.activeStepIdx === stepIdx) return;
    this.activeStepIdx = stepIdx;
    this.redraw();
  }

  setHoveredStep(stepIdx: number | null): void {
    if (this.hoveredStepIdx === stepIdx) return;
    this.hoveredStepIdx = stepIdx;
    this.redraw();
  }

  render(detection: BoardDetection, plan: StrategyPlan | null): void {
    this.detection = detection;
    this.plan = plan;
    this.activeStepIdx = null;
    this.hoveredStepIdx = null;
    this.syncRect();
    this.redraw();
  }

  clear(): void {
    this.detection = null;
    this.plan = null;
    this.activeStepIdx = null;
    this.hoveredStepIdx = null;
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
    const det = this.detection;
    if (!det) return;

    this.svg.setAttribute("viewBox", `0 0 ${det.width} ${det.height}`);
    this.appendDefs();

    if (this.debugMode) {
      this.drawDebugLayer(det);
      return;
    }

    const plan = this.plan;
    if (!plan || !plan.solution.playable) return;

    const touchedLabels = new Map<number, string>();
    plan.solution.touched_sets.forEach((setIdx, order) => {
      touchedLabels.set(setIdx, setLetter(order));
    });

    const spotlightIdx =
      this.hoveredStepIdx !== null ? this.hoveredStepIdx : this.activeStepIdx;

    if (
      spotlightIdx !== null &&
      spotlightIdx >= 0 &&
      spotlightIdx < plan.move_plan.steps.length
    ) {
      this.drawStepSpotlight(
        det,
        plan.move_plan.steps[spotlightIdx],
        spotlightIdx,
        touchedLabels,
      );
    } else {
      this.drawOverview(det, plan, touchedLabels);
    }
  }

  private appendDefs(): void {
    const defs = el("defs", {});
    for (const [id, color] of [
      ["arrow-rack", "#22c55e"],
      ["arrow-table", "#f59e0b"],
    ]) {
      const marker = el("marker", {
        id,
        viewBox: "0 0 10 10",
        refX: "8",
        refY: "5",
        markerWidth: "6",
        markerHeight: "6",
        orient: "auto-start-reverse",
      });
      marker.appendChild(
        el("path", {
          d: "M 0 1 L 10 5 L 0 9 z",
          fill: color,
        }),
      );
      defs.appendChild(marker);
    }
    this.svg.appendChild(defs);
  }

  private drawOverview(
    det: BoardDetection,
    plan: StrategyPlan,
    touchedLabels: Map<number, string>,
  ): void {
    const sol = plan.solution;

    // 1. Gently dim untouched table sets so only active sets stand out
    for (let i = 0; i < det.table_sets.length; i++) {
      if (touchedLabels.has(i)) continue;
      this.drawDimBox(det.table_sets[i].bbox, 0.36);
    }

    // 2. Highlight touched sets with crisp amber outlines and A/B/C badges
    for (const [setIdx, letter] of touchedLabels.entries()) {
      const set = det.table_sets[setIdx];
      if (!set) continue;
      const isDissolved = plan.move_plan.dissolved_sets.includes(setIdx);
      this.drawSetOutline(set.bbox, letter, "#f59e0b", isDissolved);
    }

    // 3. Highlight exact rack tiles to play (multiset-aware)
    const needed = new Map<string, number>();
    for (const t of sol.played_from_rack) {
      const c = tileCode(t);
      needed.set(c, (needed.get(c) ?? 0) + 1);
    }
    for (const rt of det.rack_tiles) {
      const c = tileCode(rt.tile);
      const rem = needed.get(c) ?? 0;
      if (rem <= 0) continue;
      needed.set(c, rem - 1);
      this.drawRackHighlight(rt.bbox, det.height);
    }

    // 4. For simple moves (<= 3 drags), draw live curved arrows directly on the overview!
    if (plan.move_plan.total_drags <= 3) {
      const usedRack = new Set<number>();
      const usedTableTiles = new Set<string>();
      for (const step of plan.move_plan.steps) {
        if (step.kind === "modify_set") {
          const dstSet = det.table_sets[step.anchor_set_idx];
          if (!dstSet) continue;
          for (const tr of step.added) {
            const srcTile = this.locateSourceTile(
              det,
              tr.from,
              tr.tile,
              usedRack,
              usedTableTiles,
            );
            if (!srcTile) continue;
            const targetPt = this.pickAttachPoint(dstSet.bbox, step.after, tr.tile);
            this.drawCurvedArrow(
              srcTile.bbox.x + srcTile.bbox.w / 2,
              srcTile.bbox.y + srcTile.bbox.h / 2,
              targetPt.x,
              targetPt.y,
              tr.from.kind === "rack" ? "#22c55e" : "#f59e0b",
              tr.from.kind === "rack" ? "url(#arrow-rack)" : "url(#arrow-table)",
            );
          }
        }
      }
    }
  }

  private drawStepSpotlight(
    det: BoardDetection,
    step: MoveStep,
    stepIdx: number,
    touchedLabels: Map<number, string>,
  ): void {
    const involvedSets = new Set<number>();
    if (step.kind === "modify_set") {
      involvedSets.add(step.anchor_set_idx);
      for (const tr of step.added) {
        if (tr.from.kind === "table_set") involvedSets.add(tr.from.set_idx);
      }
    } else {
      for (const tr of step.transfers) {
        if (tr.from.kind === "table_set") involvedSets.add(tr.from.set_idx);
      }
    }

    // Dim every non-involved set so the current step jumps off the board
    for (let i = 0; i < det.table_sets.length; i++) {
      if (involvedSets.has(i)) continue;
      this.drawDimBox(det.table_sets[i].bbox, 0.56);
    }

    const usedRack = new Set<number>();
    const usedTableTiles = new Set<string>();

    if (step.kind === "modify_set") {
      const dstSet = det.table_sets[step.anchor_set_idx];
      if (!dstSet) return;

      // Outline target set in bright white/gold
      const dstLetter = touchedLabels.get(step.anchor_set_idx) ?? String(stepIdx + 1);
      this.drawSetOutline(dstSet.bbox, dstLetter, "#ffffff", false);

      // Mark outgoing tiles that are being pulled out of this anchored set
      if (step.removed.length > 0) {
        const remNeeded = new Map<string, number>();
        for (const rt of step.removed) {
          const c = tileCode(rt);
          remNeeded.set(c, (remNeeded.get(c) ?? 0) + 1);
        }
        for (const dt of dstSet.tiles) {
          const c = tileCode(dt.tile);
          const rem = remNeeded.get(c) ?? 0;
          if (rem <= 0) continue;
          remNeeded.set(c, rem - 1);
          this.drawOutgoingTile(dt.bbox);
        }
      }

      // Highlight source tiles & draw curved arrows directly to the target set
      for (const tr of step.added) {
        const srcTile = this.locateSourceTile(
          det,
          tr.from,
          tr.tile,
          usedRack,
          usedTableTiles,
        );
        if (!srcTile) continue;

        const isRack = tr.from.kind === "rack";
        const color = isRack ? "#22c55e" : "#f59e0b";
        const marker = isRack ? "url(#arrow-rack)" : "url(#arrow-table)";

        if (tr.from.kind === "rack") {
          this.drawRackHighlight(srcTile.bbox, det.height);
        } else {
          const srcLetter = touchedLabels.get(tr.from.set_idx) ?? "";
          this.drawTilePulse(srcTile.bbox, color, srcLetter);
        }

        const dstPt = this.pickAttachPoint(dstSet.bbox, step.after, tr.tile);
        this.drawCurvedArrow(
          srcTile.bbox.x + srcTile.bbox.w / 2,
          srcTile.bbox.y + srcTile.bbox.h / 2,
          dstPt.x,
          dstPt.y,
          color,
          marker,
        );
      }
    } else {
      // CreateSet: highlight every tile being gathered to form the new set
      for (const tr of step.transfers) {
        const srcTile = this.locateSourceTile(
          det,
          tr.from,
          tr.tile,
          usedRack,
          usedTableTiles,
        );
        if (!srcTile) continue;

        if (tr.from.kind === "rack") {
          this.drawRackHighlight(srcTile.bbox, det.height);
        } else {
          const srcLetter = touchedLabels.get(tr.from.set_idx) ?? "";
          this.drawTilePulse(srcTile.bbox, "#22c55e", `${srcLetter}→NEW`);
        }
      }
    }
  }

  private locateSourceTile(
    det: BoardDetection,
    source: TileSource,
    tile: Tile,
    usedRack: Set<number>,
    usedTableTiles: Set<string>,
  ): DetectedTile | null {
    const wanted = tileCode(tile);
    if (source.kind === "rack") {
      for (let i = 0; i < det.rack_tiles.length; i++) {
        if (usedRack.has(i)) continue;
        const rt = det.rack_tiles[i];
        if (
          tileCode(rt.tile) === wanted ||
          (tile.kind === "joker" && rt.tile.kind === "joker")
        ) {
          usedRack.add(i);
          return rt;
        }
      }
      return null;
    }
    const set = det.table_sets[source.set_idx];
    if (!set) return null;
    for (let i = 0; i < set.tiles.length; i++) {
      const key = `${source.set_idx}:${i}`;
      if (usedTableTiles.has(key)) continue;
      const dt = set.tiles[i];
      if (
        tileCode(dt.tile) === wanted ||
        (tile.kind === "joker" && dt.tile.kind === "joker")
      ) {
        usedTableTiles.add(key);
        return dt;
      }
    }
    return null;
  }

  private pickAttachPoint(
    dstBBox: BBox,
    after: { kind: "run" | "group"; tiles: Tile[] },
    incoming: Tile,
  ): { x: number; y: number } {
    const cy = dstBBox.y + dstBBox.h / 2;
    const wanted = tileCode(incoming);
    const idx = after.tiles.findIndex((t) => tileCode(t) === wanted);
    if (idx === 0) {
      return { x: dstBBox.x - 4, y: cy };
    }
    if (idx === after.tiles.length - 1) {
      return { x: dstBBox.x + dstBBox.w + 4, y: cy };
    }
    return { x: dstBBox.x + dstBBox.w / 2, y: dstBBox.y - 4 };
  }

  private drawDimBox(b: BBox, opacity: number): void {
    this.svg.appendChild(
      el("rect", {
        x: String(b.x - 2),
        y: String(b.y - 2),
        width: String(b.w + 4),
        height: String(b.h + 4),
        rx: "5",
        fill: `rgba(8, 15, 29, ${opacity})`,
      }),
    );
  }

  private drawSetOutline(
    b: BBox,
    letter: string,
    stroke: string,
    dashed: boolean,
  ): void {
    this.svg.appendChild(
      el("rect", {
        x: String(b.x - 4),
        y: String(b.y - 4),
        width: String(b.w + 8),
        height: String(b.h + 8),
        rx: "7",
        fill: stroke === "#ffffff" ? "rgba(255,255,255,0.12)" : "rgba(245,158,11,0.10)",
        stroke,
        "stroke-width": stroke === "#ffffff" ? "3.5" : "2.75",
        ...(dashed ? { "stroke-dasharray": "6 4" } : {}),
      }),
    );

    const badgeSize = 20;
    const bx = Math.max(2, b.x - 7);
    const by = Math.max(2, b.y - 11);
    this.svg.appendChild(
      el("rect", {
        x: String(bx),
        y: String(by),
        width: String(badgeSize),
        height: String(badgeSize),
        rx: "5",
        fill: stroke,
      }),
    );
    const txt = el("text", {
      x: String(bx + badgeSize / 2),
      y: String(by + 14),
      "text-anchor": "middle",
      "font-family": "ui-sans-serif, system-ui, sans-serif",
      "font-size": "12",
      "font-weight": "800",
      fill: "#0d192b",
    });
    txt.textContent = letter;
    this.svg.appendChild(txt);
  }

  private drawOutgoingTile(b: BBox): void {
    this.svg.appendChild(
      el("rect", {
        x: String(b.x - 2),
        y: String(b.y - 2),
        width: String(b.w + 4),
        height: String(b.h + 4),
        rx: "6",
        fill: "rgba(239, 68, 68, 0.22)",
        stroke: "#f87171",
        "stroke-width": "3",
        "stroke-dasharray": "5 3",
      }),
    );
    const badgeW = 30;
    const bx = b.x + (b.w - badgeW) / 2;
    const by = b.y + b.h - 14;
    this.svg.appendChild(
      el("rect", {
        x: String(bx),
        y: String(by),
        width: String(badgeW),
        height: "15",
        rx: "4",
        fill: "#ef4444",
      }),
    );
    const txt = el("text", {
      x: String(bx + badgeW / 2),
      y: String(by + 11),
      "text-anchor": "middle",
      "font-family": "ui-sans-serif, system-ui, sans-serif",
      "font-size": "9",
      "font-weight": "800",
      fill: "#ffffff",
    });
    txt.textContent = "OUT";
    this.svg.appendChild(txt);
  }

  private drawTilePulse(b: BBox, color: string, label: string): void {
    this.svg.appendChild(
      el("rect", {
        x: String(b.x - 3),
        y: String(b.y - 3),
        width: String(b.w + 6),
        height: String(b.h + 6),
        rx: "6",
        fill: "rgba(245, 158, 11, 0.22)",
        stroke: color,
        "stroke-width": "3.5",
      }),
    );
    if (label) {
      const badgeW = Math.max(18, label.length * 7 + 8);
      const bx = Math.max(2, b.x - 5);
      const by = Math.max(2, b.y - 11);
      this.svg.appendChild(
        el("rect", {
          x: String(bx),
          y: String(by),
          width: String(badgeW),
          height: "18",
          rx: "4",
          fill: color,
        }),
      );
      const txt = el("text", {
        x: String(bx + badgeW / 2),
        y: String(by + 13),
        "text-anchor": "middle",
        "font-family": "ui-sans-serif, system-ui, sans-serif",
        "font-size": "10",
        "font-weight": "800",
        fill: "#0d192b",
      });
      txt.textContent = label;
      this.svg.appendChild(txt);
    }
  }

  private drawRackHighlight(b: BBox, canvasH: number): void {
    this.svg.appendChild(
      el("rect", {
        x: String(b.x - 3),
        y: String(b.y - 3),
        width: String(b.w + 6),
        height: String(b.h + 6),
        rx: "7",
        fill: "rgba(34, 197, 94, 0.16)",
        stroke: "#22c55e",
        "stroke-width": "3.5",
      }),
    );
    const pillH = Math.max(16, Math.round(canvasH * 0.025));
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
        fill: "#22c55e",
      }),
    );
    const txt = el("text", {
      x: String(px + pillW / 2),
      y: String(py + pillH * 0.72),
      "text-anchor": "middle",
      "font-family": "ui-sans-serif, system-ui, sans-serif",
      "font-size": String(Math.round(pillH * 0.62)),
      "font-weight": "800",
      fill: "#052e16",
    });
    txt.textContent = "PLAY";
    this.svg.appendChild(txt);
  }

  private drawCurvedArrow(
    x1: number,
    y1: number,
    x2: number,
    y2: number,
    color: string,
    markerEnd: string,
  ): void {
    const dx = x2 - x1;
    const dy = y2 - y1;
    const dist = Math.hypot(dx, dy);
    if (dist < 10) return;

    // Arch slightly perpendicular to the chord so the arrow reads cleanly over tiles
    const arch = Math.min(54, Math.max(22, dist * 0.18));
    const mx = (x1 + x2) / 2 - (dy / dist) * arch;
    const my = (y1 + y2) / 2 + (dx / dist) * arch;

    // Dark casing for crisp legibility over cream tiles and blue felt
    this.svg.appendChild(
      el("path", {
        d: `M ${x1.toFixed(1)} ${y1.toFixed(1)} Q ${mx.toFixed(1)} ${my.toFixed(1)} ${x2.toFixed(1)} ${y2.toFixed(1)}`,
        fill: "none",
        stroke: "rgba(8, 15, 29, 0.72)",
        "stroke-width": "7",
        "stroke-linecap": "round",
      }),
    );
    this.svg.appendChild(
      el("path", {
        d: `M ${x1.toFixed(1)} ${y1.toFixed(1)} Q ${mx.toFixed(1)} ${my.toFixed(1)} ${x2.toFixed(1)} ${y2.toFixed(1)}`,
        fill: "none",
        stroke: color,
        "stroke-width": "3.5",
        "stroke-linecap": "round",
        "marker-end": markerEnd,
      }),
    );
    this.svg.appendChild(
      el("circle", {
        cx: x1.toFixed(1),
        cy: y1.toFixed(1),
        r: "5",
        fill: color,
        stroke: "#0d192b",
        "stroke-width": "2",
      }),
    );
  }

  private drawDebugLayer(det: BoardDetection): void {
    this.svg.appendChild(
      el("line", {
        x1: "0",
        y1: String(det.rack_top_y),
        x2: String(det.width),
        y2: String(det.rack_top_y),
        stroke: "#38bdf8",
        "stroke-width": "2",
        "stroke-dasharray": "8 5",
      }),
    );
    for (const set of det.table_sets) {
      for (const t of set.tiles) {
        this.drawDebugTile(t, "#38bdf8");
      }
    }
    for (const t of det.rack_tiles) {
      this.drawDebugTile(t, "#f472b6");
    }
  }

  private drawDebugTile(t: DetectedTile, stroke: string): void {
    const { x, y, w, h } = t.bbox;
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
    const label = `${tileCode(t.tile)} ${Math.round(t.confidence * 100)}`;
    this.svg.appendChild(
      el("rect", {
        x: String(x),
        y: String(Math.max(0, y - 14)),
        width: String(Math.max(w, 40)),
        height: "14",
        rx: "2",
        fill: "rgba(13, 25, 43, 0.88)",
      }),
    );
    const txt = el("text", {
      x: String(x + 3),
      y: String(Math.max(10, y - 3)),
      "font-family": "ui-monospace, monospace",
      "font-size": "10",
      "font-weight": "700",
      fill: t.confidence < 0.75 ? "#fbbf24" : "#f8fafc",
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
