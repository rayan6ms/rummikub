import {
  buildPlanProvenance,
  getAlreadyRemovedTiles,
  getPendingRemovals,
  isTransferFromParked,
} from "./step-tracker";
import type { PlanProvenance } from "./step-tracker";
import { isUncertainTile, isValidTileSet, setLetter, tileCode } from "./types";
import type {
  BBox,
  BoardDetection,
  BoardTileRef,
  DetectedTile,
  MoveStep,
  StrategyPlan,
  Tile,
  TileSource,
} from "./types";

const SVG_NS = "http://www.w3.org/2000/svg";

const COLOR_RACK = "#22c55e";
const COLOR_TABLE = "#f59e0b";
const COLOR_NEW_ZONE = "#38bdf8";
const COLOR_OUT = "#b91c1c";

function tileSvgFillColor(tile: Tile): string {
  if (tile.kind === "joker") {
    return tile.color === "Red" ? "#c81e32" : "#141414";
  }
  switch (tile.color) {
    case "Black":
      return "#141414";
    case "Blue":
      return "#1250c4";
    case "Yellow":
      return "#b25000";
    case "Red":
      return "#c81e32";
  }
}

export class CanvasOverlay {
  private readonly host: HTMLDivElement;
  private readonly svg: SVGSVGElement;
  private canvas: HTMLCanvasElement | null = null;
  private resizeObserver: ResizeObserver | null = null;
  private onReposition: () => void;

  private detection: BoardDetection | null = null;
  private plan: StrategyPlan | null = null;
  private provenance: PlanProvenance | null = null;
  private createSetZones: Map<number, BBox> = new Map();
  private debugMode = false;
  private pickMode = false;
  private selectedTile: BoardTileRef | null = null;
  private onTilePick: ((ref: BoardTileRef) => void) | null = null;
  private visible = true;
  /** `null` = Overview ("All"), number = spotlight a specific step index with live arrows */
  private activeStepIdx: number | null = null;
  private completedSteps: Set<number> = new Set();
  private allDone = false;

  constructor() {
    this.host = document.createElement("div");
    this.host.id = "rummikub-v2-overlay";
    this.host.setAttribute("aria-hidden", "true");
    Object.assign(this.host.style, {
      position: "fixed",
      pointerEvents: "none",
      zIndex: "2147483640",
      overflow: "visible",
    });

    this.svg = document.createElementNS(SVG_NS, "svg");
    this.svg.setAttribute("aria-hidden", "true");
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

  setVisible(visible: boolean): void {
    this.visible = visible;
    this.host.style.display = visible ? "block" : "none";
    if (visible) {
      this.syncRect();
    }
  }

  setDebugMode(enabled: boolean): void {
    this.debugMode = enabled;
    this.redraw();
  }

  /**
   * Enables click-to-fix mode while the Fix Tiles drawer is open:
   * individual detected tile hitboxes on the canvas become clickable so
   * users can pick a misread tile directly on `#unity-canvas` in one click.
   */
  setPickMode(
    enabled: boolean,
    selected: BoardTileRef | null,
    onPick?: (ref: BoardTileRef) => void,
  ): void {
    this.pickMode = enabled;
    this.selectedTile = enabled ? selected : null;
    this.onTilePick = enabled ? (onPick ?? null) : null;
    this.redraw();
  }

  setStepState(
    stepIdx: number | null,
    completed: ReadonlySet<number>,
    allDone: boolean,
  ): void {
    this.activeStepIdx = stepIdx;
    this.completedSteps = new Set(completed);
    this.allDone = allDone;
    this.redraw();
  }

  render(detection: BoardDetection, plan: StrategyPlan | null): void {
    this.detection = detection;
    this.plan = plan;
    this.provenance = plan ? buildPlanProvenance(plan.move_plan) : null;
    this.createSetZones = plan
      ? this.computeCreateSetZones(detection, plan)
      : new Map();
    this.debugMode = false;
    this.pickMode = false;
    this.selectedTile = null;
    this.onTilePick = null;
    this.activeStepIdx = null;
    this.completedSteps.clear();
    this.allDone = false;
    this.syncRect();
    this.redraw();
  }

  clear(): void {
    this.detection = null;
    this.plan = null;
    this.provenance = null;
    this.createSetZones.clear();
    this.debugMode = false;
    this.pickMode = false;
    this.selectedTile = null;
    this.onTilePick = null;
    this.activeStepIdx = null;
    this.completedSteps.clear();
    this.allDone = false;
    this.svg.replaceChildren();
  }

  destroy(): void {
    this.resizeObserver?.disconnect();
    window.removeEventListener("resize", this.onReposition);
    window.removeEventListener("scroll", this.onReposition);
    this.host.remove();
  }

  private badgeScale(): number {
    if (!this.canvas || !this.detection) return 1;
    const cssW = this.canvas.getBoundingClientRect().width;
    if (cssW <= 0) return 1;
    const ratio = this.detection.width / cssW;
    // Gently boost viewBox font/badge dimensions if canvas is scaled down on 1280×720
    return Math.min(1.3, Math.max(1, ratio));
  }

  private redraw(): void {
    this.svg.replaceChildren();
    const det = this.detection;
    if (!det || !this.visible) return;

    this.svg.setAttribute("viewBox", `0 0 ${det.width} ${det.height}`);
    this.appendDefs();

    if (this.pickMode) {
      this.drawPickLayer(det);
      return;
    }

    if (this.debugMode) {
      this.drawDebugLayer(det);
      return;
    }

    const plan = this.plan;
    if (!plan || !plan.solution.playable) {
      if (det.in_match) {
        this.drawNoMoveDrawHint(det);
      }
      return;
    }

    // When all steps are completed, leave the board completely unobstructed so
    // the player can inspect their final board and hit End Turn cleanly.
    if (this.allDone) return;

    const touchedLabels = new Map<number, string>();
    plan.solution.touched_sets.forEach((setIdx, order) => {
      touchedLabels.set(setIdx, setLetter(order));
    });

    if (
      this.activeStepIdx !== null &&
      this.activeStepIdx >= 0 &&
      this.activeStepIdx < plan.move_plan.steps.length
    ) {
      this.drawStepSpotlight(
        det,
        plan.move_plan.steps[this.activeStepIdx],
        this.activeStepIdx,
        touchedLabels,
      );
    } else {
      this.drawOverview(det, plan, touchedLabels);
    }
  }

  private appendDefs(): void {
    const defs = el("defs", {});
    for (const [id, color] of [
      ["arrow-rack", COLOR_RACK],
      ["arrow-table", COLOR_TABLE],
      ["arrow-parked", "#fbbf24"],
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

    // 1. Gently dim untouched table sets so active sets stand out
    for (let i = 0; i < det.table_sets.length; i++) {
      if (touchedLabels.has(i)) continue;
      this.drawDimBox(det.table_sets[i].bbox, 0.38);
    }

    // 2. Highlight touched sets with crisp amber outlines and A/B/C badges
    for (const [setIdx, letter] of touchedLabels.entries()) {
      const set = det.table_sets[setIdx];
      if (!set) continue;
      const isDissolved = plan.move_plan.dissolved_sets.includes(setIdx);
      this.drawSetOutline(set.bbox, letter, COLOR_TABLE, isDissolved, "tl");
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

    // 4. For simple moves (<= 3 drags) or any single-step plan, draw live curved arrows directly
    if (plan.move_plan.total_drags <= 3 || plan.move_plan.steps.length === 1) {
      const usedRack = new Set<number>();
      const usedTableTiles = new Set<string>();
      plan.move_plan.steps.forEach((step, stepIdx) => {
        if (step.kind === "modify_set") {
          const dstSet = det.table_sets[step.anchor_set_idx];
          if (!dstSet) return;
          const usedSlots = new Set<number>();
          for (const tr of step.added) {
            const srcTile = this.locateSourceTile(
              det,
              tr.from,
              tr.tile,
              usedRack,
              usedTableTiles,
            );
            if (!srcTile) continue;
            const targetPt = this.pickAttachPoint(
              dstSet.bbox,
              step.after,
              tr.tile,
              usedSlots,
            );
            const startPt = pickEdgeStart(
              srcTile.bbox,
              targetPt.x,
              targetPt.y,
            );
            const isRack = tr.from.kind === "rack";
            this.drawCurvedArrow(
              startPt.x,
              startPt.y,
              targetPt.x,
              targetPt.y,
              isRack ? COLOR_RACK : COLOR_TABLE,
              isRack ? "url(#arrow-rack)" : "url(#arrow-table)",
              isRack ? "rack" : "table",
            );
          }
        } else {
          this.drawCreateSetVisual(
            det,
            step,
            stepIdx,
            touchedLabels,
            usedRack,
            usedTableTiles,
          );
        }
      });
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

    // Dim every non-involved set so the active step jumps off the board
    for (let i = 0; i < det.table_sets.length; i++) {
      if (involvedSets.has(i)) continue;
      this.drawDimBox(det.table_sets[i].bbox, 0.56);
    }

    const usedRack = new Set<number>();
    const usedTableTiles = new Set<string>();

    // Pre-consume tiles already dragged in earlier completed steps so duplicate
    // rack tiles (e.g. two 7_R) or dual jokers highlight the remaining physical tile.
    if (this.plan) {
      for (let sIdx = 0; sIdx < stepIdx; sIdx++) {
        if (!this.completedSteps.has(sIdx)) continue;
        const prevStep = this.plan.move_plan.steps[sIdx];
        if (!prevStep) continue;
        const prevTransfers =
          prevStep.kind === "modify_set" ? prevStep.added : prevStep.transfers;
        for (const tr of prevTransfers) {
          this.locateSourceTile(det, tr.from, tr.tile, usedRack, usedTableTiles);
        }
      }
    }

    if (step.kind === "modify_set") {
      const dstSet = det.table_sets[step.anchor_set_idx];
      if (!dstSet) return;

      // Dim any tiles in this anchored set that were ALREADY moved away by an earlier completed step
      const alreadyRemoved = getAlreadyRemovedTiles(
        stepIdx,
        step.removed,
        this.provenance,
        this.completedSteps,
      );
      const consumedIndices = new Set<number>();
      if (alreadyRemoved.length > 0) {
        const remQueue = alreadyRemoved.map((tile) => ({ tile, used: false }));
        dstSet.tiles.forEach((dt, tIdx) => {
          const item = remQueue.find(
            (q) =>
              !q.used &&
              (tileCode(q.tile) === tileCode(dt.tile) ||
                (q.tile.kind === "joker" && dt.tile.kind === "joker")),
          );
          if (!item) return;
          item.used = true;
          consumedIndices.add(tIdx);
        });
      }

      // Compute tight bbox around the remaining (still-present) tiles in this set
      const remainingTiles = dstSet.tiles.filter(
        (_, tIdx) => !consumedIndices.has(tIdx),
      );
      const activeDstBBox =
        remainingTiles.length > 0
          ? unionBBox(remainingTiles.map((dt) => dt.bbox))
          : dstSet.bbox;

      // Visually fade out already-moved slots so the board matches what is actually on felt now
      for (const tIdx of consumedIndices) {
        this.drawAlreadyMovedSlot(dstSet.tiles[tIdx].bbox);
      }

      // Determine where arrows attach so we place the set-letter badge away from arrowheads
      const usedSlots = new Set<number>();
      const attachPoints = step.added.map((tr) =>
        this.pickAttachPoint(activeDstBBox, step.after, tr.tile, usedSlots),
      );
      const leftOrTopIncoming = attachPoints.some(
        (pt) => pt.side === "left" || pt.side === "top",
      );

      const dstLetter =
        touchedLabels.get(step.anchor_set_idx) ?? String(stepIdx + 1);
      this.drawSetOutline(
        activeDstBBox,
        dstLetter,
        "#ffffff",
        false,
        leftOrTopIncoming ? "tr" : "tl",
      );

      // Only mark outgoing tiles that have NOT already been pulled away by a completed step
      const pendingOut = getPendingRemovals(
        stepIdx,
        step.removed,
        this.provenance,
        this.completedSteps,
      );
      if (pendingOut.length > 0) {
        const remQueue = pendingOut.map((item) => ({ ...item, used: false }));
        dstSet.tiles.forEach((dt, tIdx) => {
          if (consumedIndices.has(tIdx)) return;
          const item = remQueue.find(
            (q) =>
              !q.used &&
              (tileCode(q.tile) === tileCode(dt.tile) ||
                (q.tile.kind === "joker" && dt.tile.kind === "joker")),
          );
          if (!item) return;
          item.used = true;
          const badge =
            item.targetStepIdx !== null
              ? `OUT →${item.targetStepIdx + 1}`
              : "OUT";
          this.drawOutgoingTile(dt.bbox, badge);
        });
      }

      // Highlight source tiles & draw edge-anchored curved arrows to target set
      step.added.forEach((tr, i) => {
        const srcTile = this.locateSourceTile(
          det,
          tr.from,
          tr.tile,
          usedRack,
          usedTableTiles,
        );
        if (!srcTile) return;

        const isRack = tr.from.kind === "rack";
        const isAlreadyParked =
          !isRack &&
          isTransferFromParked(
            stepIdx,
            i,
            this.provenance,
            this.completedSteps,
          );

        const color = isRack ? COLOR_RACK : COLOR_TABLE;
        const marker = isRack
          ? "url(#arrow-rack)"
          : isAlreadyParked
            ? "url(#arrow-parked)"
            : "url(#arrow-table)";

        if (tr.from.kind === "rack") {
          this.drawRackHighlight(srcTile.bbox, det.height);
        } else if (isAlreadyParked) {
          this.drawParkedSourceGhost(srcTile.bbox);
        } else {
          const srcLetter = touchedLabels.get(tr.from.set_idx) ?? "";
          this.drawTilePulse(srcTile.bbox, COLOR_TABLE, srcLetter);
        }

        const dstPt = attachPoints[i];
        const startPt = pickEdgeStart(srcTile.bbox, dstPt.x, dstPt.y);
        this.drawCurvedArrow(
          startPt.x,
          startPt.y,
          dstPt.x,
          dstPt.y,
          color,
          marker,
          isRack ? "rack" : isAlreadyParked ? "parked" : "table",
        );
      });
    } else {
      this.drawCreateSetVisual(
        det,
        step,
        stepIdx,
        touchedLabels,
        usedRack,
        usedTableTiles,
      );
    }
  }

  private drawCreateSetVisual(
    det: BoardDetection,
    step: Extract<MoveStep, { kind: "create_set" }>,
    stepIdx: number,
    touchedLabels: Map<number, string>,
    usedRack: Set<number>,
    usedTableTiles: Set<string>,
  ): void {
    // 1. Resolve all source tile positions first
    const located: {
      tile: Tile;
      from: TileSource;
      srcTile: DetectedTile | null;
      isParked: boolean;
    }[] = step.transfers.map((tr, i) => {
      const srcTile = this.locateSourceTile(
        det,
        tr.from,
        tr.tile,
        usedRack,
        usedTableTiles,
      );
      const isParked =
        tr.from.kind === "table_set" &&
        isTransferFromParked(stepIdx, i, this.provenance, this.completedSteps);
      return { tile: tr.tile, from: tr.from, srcTile, isParked };
    });

    // Use the precomputed non-overlapping drop zone for this CreateSet step
    const dropZone =
      this.createSetZones.get(stepIdx) ??
      this.findOpenFeltZone(
        det,
        step.after.tiles.length,
        this.computeCentroid(located, det),
        [],
      );
    const slotCenters = this.drawNewSetDropZone(
      dropZone,
      step.after.tiles,
      stepIdx + 1,
    );

    // 2. Highlight every source tile with consistent semantics (Green=Rack, Amber=Table)
    //    and draw converging arrows into the ghost drop zone
    located.forEach((item, i) => {
      const srcTile = item.srcTile;
      if (!srcTile) return;

      const isRack = item.from.kind === "rack";
      const color = isRack ? COLOR_RACK : COLOR_TABLE;
      const marker = isRack
        ? "url(#arrow-rack)"
        : item.isParked
          ? "url(#arrow-parked)"
          : "url(#arrow-table)";

      if (item.from.kind === "rack") {
        this.drawRackHighlight(srcTile.bbox, det.height);
      } else if (item.isParked) {
        this.drawParkedSourceGhost(srcTile.bbox);
      } else {
        const srcLetter = touchedLabels.get(item.from.set_idx) ?? "";
        this.drawTilePulse(srcTile.bbox, COLOR_TABLE, srcLetter);
      }

      const slotPt = slotCenters[i] ?? {
        x: dropZone.x + dropZone.w / 2,
        y: dropZone.y + dropZone.h / 2,
      };
      // Land on the outer rim of the drop zone facing the source tile
      const edgePad = 6;
      const dstPt = pickEdgeStart(
        dropZone,
        srcTile.bbox.x + srcTile.bbox.w / 2,
        srcTile.bbox.y + srcTile.bbox.h / 2,
        edgePad,
      );
      // Only bias X toward the tile's slot when landing on the top or bottom horizontal rim;
      // biasing X on the left/right vertical rim would pull the arrowhead inside the ghost tiles.
      const onHorizontalEdge =
        Math.abs(dstPt.y - (dropZone.y - edgePad)) < 1 ||
        Math.abs(dstPt.y - (dropZone.y + dropZone.h + edgePad)) < 1;
      const targetX = onHorizontalEdge
        ? dstPt.x * 0.45 + slotPt.x * 0.55
        : dstPt.x;
      const startPt = pickEdgeStart(srcTile.bbox, targetX, dstPt.y);

      this.drawCurvedArrow(
        startPt.x,
        startPt.y,
        targetX,
        dstPt.y,
        color,
        marker,
        isRack ? "rack" : item.isParked ? "parked" : "table",
      );
    });
  }

  /**
   * Precomputes non-overlapping open felt drop zones for EVERY CreateSet step in the plan
   * so consecutive new sets (e.g. Turn 1 multi-set melds or multi-set rearrangements)
   * never recommend placing two new sets on top of each other.
   */
  private computeCreateSetZones(
    det: BoardDetection,
    plan: StrategyPlan,
  ): Map<number, BBox> {
    const zones = new Map<number, BBox>();
    const reserved: BBox[] = [];
    const usedRack = new Set<number>();
    const usedTableTiles = new Set<string>();

    plan.move_plan.steps.forEach((step, stepIdx) => {
      if (step.kind !== "create_set") return;
      const located = step.transfers.map((tr) => ({
        srcTile: this.locateSourceTile(
          det,
          tr.from,
          tr.tile,
          usedRack,
          usedTableTiles,
        ),
      }));
      const centroid = this.computeCentroid(located, det);
      const zone = this.findOpenFeltZone(
        det,
        step.after.tiles.length,
        centroid,
        reserved,
      );
      zones.set(stepIdx, zone);
      reserved.push({
        x: zone.x - 5,
        y: zone.y - 5,
        w: zone.w + 10,
        h: zone.h + 10,
      });
    });

    return zones;
  }

  private computeCentroid(
    located: { srcTile: DetectedTile | null }[],
    det: BoardDetection,
  ): { x: number; y: number } {
    let sumX = 0;
    let sumY = 0;
    let count = 0;
    for (const item of located) {
      if (!item.srcTile) continue;
      sumX += item.srcTile.bbox.x + item.srcTile.bbox.w / 2;
      sumY += item.srcTile.bbox.y + item.srcTile.bbox.h / 2;
      count++;
    }
    return count > 0
      ? { x: sumX / count, y: sumY / count }
      : { x: det.width * 0.5, y: det.rack_top_y * 0.5 };
  }

  /**
   * Finds the cleanest open felt rectangle on the table (avoiding existing sets,
   * previously reserved CreateSet drop zones, player avatars, sort/+ buttons, and rack).
   */
  private findOpenFeltZone(
    det: BoardDetection,
    tileCount: number,
    centroid: { x: number; y: number },
    extraObstacles: BBox[],
  ): BBox {
    let tileH = Math.round(Math.max(36, Math.min(58, det.height * 0.088)));
    let tileW = Math.round(tileH * 0.72);
    const sample = det.table_sets[0]?.tiles[0];
    if (sample) {
      tileW = Math.round(Math.max(28, Math.min(45, sample.bbox.w * 0.9)));
      tileH = Math.round(Math.max(38, Math.min(58, sample.bbox.h * 0.9)));
    } else if (det.rack_tiles[0]) {
      const rt = det.rack_tiles[0];
      tileW = Math.round(Math.max(28, Math.min(45, rt.bbox.w * 0.82)));
      tileH = Math.round(Math.max(38, Math.min(58, rt.bbox.h * 0.82)));
    }

    const padX = 6;
    const padY = 6;
    const gap = 2;
    const zoneW = Math.round(
      tileCount * tileW + Math.max(0, tileCount - 1) * gap + padX * 2,
    );
    const zoneH = Math.round(tileH + padY * 2);

    const minX = Math.round(det.width * 0.125);
    const maxX = Math.max(minX, Math.round(det.width * 0.87) - zoneW);
    const minY = Math.round(det.height * 0.03);
    const maxY = Math.max(minY, Math.round(det.rack_top_y) - zoneH - 12);

    // Avoid existing sets, previously reserved zones, top-center opponent avatar (3/4p),
    // and the top-right collapse button
    const obstacles: BBox[] = [
      ...det.table_sets.map((s) => ({
        x: s.bbox.x - 3,
        y: s.bbox.y - 3,
        w: s.bbox.w + 6,
        h: s.bbox.h + 6,
      })),
      ...extraObstacles,
      {
        x: Math.round(det.width * 0.43),
        y: 0,
        w: Math.round(det.width * 0.14),
        h: Math.round(det.height * 0.22),
      },
      {
        x: Math.round(det.width * 0.85),
        y: 0,
        w: Math.round(det.width * 0.15),
        h: Math.round(det.height * 0.14),
      },
    ];

    let best: BBox = {
      x: Math.round((minX + maxX) / 2),
      y: Math.round((minY + maxY) / 2),
      w: zoneW,
      h: zoneH,
    };
    let bestScore = Number.POSITIVE_INFINITY;

    const cols = 32;
    const rows = 24;
    for (let r = 0; r <= rows; r++) {
      const y = minY + ((maxY - minY) * r) / rows;
      for (let c = 0; c <= cols; c++) {
        const x = minX + ((maxX - minX) * c) / cols;
        const cand: BBox = { x, y, w: zoneW, h: zoneH };
        let overlapArea = 0;
        for (const obs of obstacles) {
          const ox = Math.max(
            0,
            Math.min(cand.x + cand.w, obs.x + obs.w) - Math.max(cand.x, obs.x),
          );
          const oy = Math.max(
            0,
            Math.min(cand.y + cand.h, obs.y + obs.h) - Math.max(cand.y, obs.y),
          );
          overlapArea += ox * oy;
        }
        const cx = x + zoneW / 2;
        const cy = y + zoneH / 2;
        const dist = Math.hypot(cx - centroid.x, cy - centroid.y);
        // Strictly prefer any true zero-overlap open felt slot over any overlapping position
        const score =
          overlapArea === 0 ? dist : 1_000_000 + overlapArea * 100 + dist;
        if (score < bestScore) {
          bestScore = score;
          best = {
            x: Math.round(x),
            y: Math.round(y),
            w: zoneW,
            h: zoneH,
          };
        }
      }
    }
    return best;
  }

  private drawNewSetDropZone(
    zone: BBox,
    tiles: Tile[],
    stepNum: number,
  ): { x: number; y: number }[] {
    const scale = this.badgeScale();

    // Backdrop + crisp dashed border
    this.svg.appendChild(
      el("rect", {
        x: String(zone.x),
        y: String(zone.y),
        width: String(zone.w),
        height: String(zone.h),
        rx: "9",
        fill: "rgba(9, 18, 32, 0.80)",
        stroke: COLOR_NEW_ZONE,
        "stroke-width": "3",
        "stroke-dasharray": "7 5",
      }),
    );

    // Header pill ("NEW SET", or compact "NEW" on narrow 3-tile zones so it never collides with step badge)
    const pillH = Math.round(18 * scale);
    const tagS = Math.round(18 * scale);
    const fullPillW = Math.round(68 * scale);
    const compact = zone.w < fullPillW + tagS + 20;
    const labelText = compact ? "NEW" : "NEW SET";
    const pillW = compact
      ? Math.max(Math.round(36 * scale), Math.min(fullPillW, zone.w - tagS - 18))
      : fullPillW;
    const px = zone.x + 6;
    const py = Math.max(2, zone.y - pillH + 5);
    this.svg.appendChild(
      el("rect", {
        x: String(px),
        y: String(py),
        width: String(pillW),
        height: String(pillH),
        rx: "5",
        fill: COLOR_NEW_ZONE,
      }),
    );
    const pillTxt = el("text", {
      x: String(px + pillW / 2),
      y: String(py + pillH * 0.72),
      "text-anchor": "middle",
      "font-family": "ui-sans-serif, system-ui, sans-serif",
      "font-size": String(Math.round(10.5 * scale)),
      "font-weight": "900",
      fill: "#082032",
    });
    pillTxt.textContent = labelText;
    this.svg.appendChild(pillTxt);

    // Render crisp miniature ghost tile slots inside the drop zone
    const padX = 6;
    const padY = 6;
    const gap = 2;
    const count = Math.max(1, tiles.length);
    const slotW = (zone.w - padX * 2 - gap * (count - 1)) / count;
    const slotH = zone.h - padY * 2;
    const centers: { x: number; y: number }[] = [];

    tiles.forEach((tile, i) => {
      const tx = zone.x + padX + i * (slotW + gap);
      const ty = zone.y + padY;
      centers.push({ x: tx + slotW / 2, y: ty + slotH / 2 });

      this.svg.appendChild(
        el("rect", {
          x: tx.toFixed(1),
          y: ty.toFixed(1),
          width: slotW.toFixed(1),
          height: slotH.toFixed(1),
          rx: "5",
          fill: "#fcfaf4",
          stroke: "#d1c8b8",
          "stroke-width": "1.2",
          opacity: "0.95",
        }),
      );

      const ink = tileSvgFillColor(tile);
      if (tile.kind === "joker") {
        // Authentic mini smiling Joker icon inside ghost tile
        const jcx = tx + slotW / 2;
        const jcy = ty + slotH * 0.48;
        const jr = Math.min(slotW, slotH) * 0.27;
        this.svg.appendChild(
          el("circle", {
            cx: jcx.toFixed(1),
            cy: jcy.toFixed(1),
            r: jr.toFixed(1),
            fill: "none",
            stroke: ink,
            "stroke-width": "2",
          }),
        );
        this.svg.appendChild(
          el("circle", {
            cx: (jcx - jr * 0.35).toFixed(1),
            cy: (jcy - jr * 0.22).toFixed(1),
            r: (jr * 0.14).toFixed(1),
            fill: ink,
          }),
        );
        this.svg.appendChild(
          el("circle", {
            cx: (jcx + jr * 0.35).toFixed(1),
            cy: (jcy - jr * 0.22).toFixed(1),
            r: (jr * 0.14).toFixed(1),
            fill: ink,
          }),
        );
        this.svg.appendChild(
          el("path", {
            d: `M ${(jcx - jr * 0.45).toFixed(1)} ${(jcy + jr * 0.18).toFixed(1)} Q ${jcx.toFixed(1)} ${(jcy + jr * 0.65).toFixed(1)} ${(jcx + jr * 0.45).toFixed(1)} ${(jcy + jr * 0.18).toFixed(1)}`,
            fill: "none",
            stroke: ink,
            "stroke-width": "1.8",
            "stroke-linecap": "round",
          }),
        );
      } else {
        const num = el("text", {
          x: (tx + slotW / 2).toFixed(1),
          y: (ty + slotH * 0.62).toFixed(1),
          "text-anchor": "middle",
          "font-family": "ui-sans-serif, system-ui, sans-serif",
          "font-size": String(Math.round(Math.min(slotW * 0.56, 20))),
          "font-weight": "900",
          fill: ink,
        });
        num.textContent = String(tile.value);
        this.svg.appendChild(num);
      }
    });

    // Subtle step number tag on top-right
    const sx = zone.x + zone.w - tagS - 6;
    this.svg.appendChild(
      el("circle", {
        cx: String(sx + tagS / 2),
        cy: String(py + pillH / 2),
        r: String(tagS / 2),
        fill: "#0d192b",
        stroke: COLOR_NEW_ZONE,
        "stroke-width": "1.75",
      }),
    );
    const stxt = el("text", {
      x: String(sx + tagS / 2),
      y: String(py + pillH * 0.72),
      "text-anchor": "middle",
      "font-family": "ui-sans-serif, system-ui, sans-serif",
      "font-size": String(Math.round(10 * scale)),
      "font-weight": "800",
      fill: "#7dd3fc",
    });
    stxt.textContent = String(stepNum);
    this.svg.appendChild(stxt);

    return centers;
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
      // Pass 1: exact tile code match (preserves 0_K vs 0_R identity)
      for (let i = 0; i < det.rack_tiles.length; i++) {
        if (usedRack.has(i)) continue;
        const rt = det.rack_tiles[i];
        if (tileCode(rt.tile) === wanted) {
          usedRack.add(i);
          return rt;
        }
      }
      // Pass 2: fallback to any remaining joker
      if (tile.kind === "joker") {
        for (let i = 0; i < det.rack_tiles.length; i++) {
          if (usedRack.has(i)) continue;
          const rt = det.rack_tiles[i];
          if (rt.tile.kind === "joker") {
            usedRack.add(i);
            return rt;
          }
        }
      }
      return null;
    }
    const set = det.table_sets[source.set_idx];
    if (!set) return null;
    // Pass 1: exact tile code match
    for (let i = 0; i < set.tiles.length; i++) {
      const key = `${source.set_idx}:${i}`;
      if (usedTableTiles.has(key)) continue;
      const dt = set.tiles[i];
      if (tileCode(dt.tile) === wanted) {
        usedTableTiles.add(key);
        return dt;
      }
    }
    // Pass 2: fallback to any remaining joker in this set
    if (tile.kind === "joker") {
      for (let i = 0; i < set.tiles.length; i++) {
        const key = `${source.set_idx}:${i}`;
        if (usedTableTiles.has(key)) continue;
        const dt = set.tiles[i];
        if (dt.tile.kind === "joker") {
          usedTableTiles.add(key);
          return dt;
        }
      }
    }
    return null;
  }

  private pickAttachPoint(
    dstBBox: BBox,
    after: { kind: "run" | "group"; tiles: Tile[] },
    incoming: Tile,
    usedSlots: Set<number>,
  ): { x: number; y: number; side: "left" | "right" | "top" } {
    const cy = dstBBox.y + dstBBox.h / 2;
    const wanted = tileCode(incoming);
    let idx = after.tiles.findIndex(
      (t, i) =>
        !usedSlots.has(i) &&
        (tileCode(t) === wanted ||
          (incoming.kind === "joker" && t.kind === "joker")),
    );
    if (idx < 0) {
      idx = after.tiles.findIndex(
        (t) =>
          tileCode(t) === wanted ||
          (incoming.kind === "joker" && t.kind === "joker"),
      );
    }
    if (idx >= 0) {
      usedSlots.add(idx);
    }
    if (idx === 0) {
      return { x: dstBBox.x - 8, y: cy, side: "left" };
    }
    if (idx === after.tiles.length - 1) {
      return { x: dstBBox.x + dstBBox.w + 8, y: cy, side: "right" };
    }
    const frac =
      idx > 0 && after.tiles.length > 0 ? (idx + 0.5) / after.tiles.length : 0.5;
    return {
      x: dstBBox.x + dstBBox.w * frac,
      y: dstBBox.y - 8,
      side: "top",
    };
  }

  /** Subtle, non-blocking outline & badge on the bottom-right `+` draw button when no move exists. */
  private drawNoMoveDrawHint(det: BoardDetection): void {
    const scale = this.badgeScale();
    const rx = Math.round(det.width * 0.888);
    const ry = Math.round(det.height * 0.602);
    const rw = Math.round(det.width * 0.088);
    const rh = Math.round(det.height * 0.375);

    this.svg.appendChild(
      el("rect", {
        x: String(rx),
        y: String(ry),
        width: String(rw),
        height: String(rh),
        rx: "16",
        fill: "rgba(245, 158, 11, 0.10)",
        stroke: COLOR_TABLE,
        "stroke-width": "3",
        "stroke-dasharray": "7 5",
      }),
    );

    const pillH = Math.round(22 * scale);
    const pillW = Math.round(64 * scale);
    const px = rx + Math.round((rw - pillW) / 2);
    const py = Math.max(4, ry - pillH - 4);
    this.svg.appendChild(
      el("rect", {
        x: String(px),
        y: String(py),
        width: String(pillW),
        height: String(pillH),
        rx: "6",
        fill: COLOR_TABLE,
        stroke: "#0d192b",
        "stroke-width": "1.2",
      }),
    );
    const txt = el("text", {
      x: String(px + pillW / 2),
      y: String(py + pillH * 0.72),
      "text-anchor": "middle",
      "font-family": "ui-sans-serif, system-ui, sans-serif",
      "font-size": String(Math.round(11.5 * scale)),
      "font-weight": "900",
      fill: "#0d192b",
    });
    txt.textContent = "DRAW";
    this.svg.appendChild(txt);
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

  private drawAlreadyMovedSlot(b: BBox): void {
    this.svg.appendChild(
      el("rect", {
        x: String(b.x - 1),
        y: String(b.y - 1),
        width: String(b.w + 2),
        height: String(b.h + 2),
        rx: "5",
        fill: "rgba(8, 15, 29, 0.72)",
        stroke: "rgba(148, 163, 184, 0.35)",
        "stroke-width": "1.5",
        "stroke-dasharray": "4 3",
      }),
    );
  }

  private drawSetOutline(
    b: BBox,
    letter: string,
    stroke: string,
    dashed: boolean,
    corner: "tl" | "tr",
  ): void {
    const scale = this.badgeScale();
    this.svg.appendChild(
      el("rect", {
        x: String(b.x - 4),
        y: String(b.y - 4),
        width: String(b.w + 8),
        height: String(b.h + 8),
        rx: "7",
        fill:
          stroke === "#ffffff"
            ? "rgba(255,255,255,0.10)"
            : "rgba(245,158,11,0.10)",
        stroke,
        "stroke-width": stroke === "#ffffff" ? "3.5" : "2.75",
        ...(dashed ? { "stroke-dasharray": "6 4" } : {}),
      }),
    );

    const badgeSize = Math.round(21 * scale);
    const bx =
      corner === "tr"
        ? b.x + b.w - badgeSize + 7
        : Math.max(2, b.x - 7);
    const by = Math.max(2, b.y - Math.round(badgeSize * 0.58));
    this.svg.appendChild(
      el("rect", {
        x: String(bx),
        y: String(by),
        width: String(badgeSize),
        height: String(badgeSize),
        rx: "5",
        fill: stroke,
        stroke: "#0d192b",
        "stroke-width": "1.2",
      }),
    );
    const txt = el("text", {
      x: String(bx + badgeSize / 2),
      y: String(by + badgeSize * 0.72),
      "text-anchor": "middle",
      "font-family": "ui-sans-serif, system-ui, sans-serif",
      "font-size": String(Math.round(12 * scale)),
      "font-weight": "800",
      fill: "#0d192b",
    });
    txt.textContent = letter;
    this.svg.appendChild(txt);
  }

  private drawOutgoingTile(b: BBox, label: string): void {
    const scale = this.badgeScale();
    this.svg.appendChild(
      el("rect", {
        x: String(b.x - 2),
        y: String(b.y - 2),
        width: String(b.w + 4),
        height: String(b.h + 4),
        rx: "6",
        fill: "rgba(185, 28, 28, 0.22)",
        stroke: "#f87171",
        "stroke-width": "3",
        "stroke-dasharray": "5 3",
      }),
    );
    const badgeH = Math.round(17 * scale);
    const badgeW = Math.max(
      Math.round(34 * scale),
      Math.round(label.length * 6.8 * scale + 8),
    );
    const bx = b.x + (b.w - badgeW) / 2;
    const by = b.y + b.h - Math.round(badgeH * 0.75);
    this.svg.appendChild(
      el("rect", {
        x: String(bx),
        y: String(by),
        width: String(badgeW),
        height: String(badgeH),
        rx: "4",
        fill: COLOR_OUT,
        stroke: "#0d192b",
        "stroke-width": "1",
      }),
    );
    const txt = el("text", {
      x: String(bx + badgeW / 2),
      y: String(by + badgeH * 0.73),
      "text-anchor": "middle",
      "font-family": "ui-sans-serif, system-ui, sans-serif",
      "font-size": String(Math.round(10.5 * scale)),
      "font-weight": "800",
      fill: "#ffffff",
    });
    txt.textContent = label;
    this.svg.appendChild(txt);
  }

  private drawParkedSourceGhost(b: BBox): void {
    const scale = this.badgeScale();
    this.svg.appendChild(
      el("rect", {
        x: String(b.x - 2),
        y: String(b.y - 2),
        width: String(b.w + 4),
        height: String(b.h + 4),
        rx: "6",
        fill: "rgba(245, 158, 11, 0.10)",
        stroke: "#fbbf24",
        "stroke-width": "2.5",
        "stroke-dasharray": "4 4",
      }),
    );
    const badgeH = Math.round(17 * scale);
    const badgeW = Math.round(48 * scale);
    const bx = b.x + (b.w - badgeW) / 2;
    const by = b.y + b.h - Math.round(badgeH * 0.65);
    this.svg.appendChild(
      el("rect", {
        x: String(bx),
        y: String(by),
        width: String(badgeW),
        height: String(badgeH),
        rx: "4",
        fill: "#0d192b",
        stroke: "#fbbf24",
        "stroke-width": "1.4",
      }),
    );
    const txt = el("text", {
      x: String(bx + badgeW / 2),
      y: String(by + badgeH * 0.73),
      "text-anchor": "middle",
      "font-family": "ui-sans-serif, system-ui, sans-serif",
      "font-size": String(Math.round(9.5 * scale)),
      "font-weight": "800",
      fill: "#fde68a",
    });
    txt.textContent = "PARKED";
    this.svg.appendChild(txt);
  }

  private drawTilePulse(b: BBox, color: string, label: string): void {
    const scale = this.badgeScale();
    const tint =
      color === COLOR_RACK
        ? "rgba(34, 197, 94, 0.18)"
        : "rgba(245, 158, 11, 0.20)";
    this.svg.appendChild(
      el("rect", {
        x: String(b.x - 3),
        y: String(b.y - 3),
        width: String(b.w + 6),
        height: String(b.h + 6),
        rx: "6",
        fill: tint,
        stroke: color,
        "stroke-width": "3.5",
      }),
    );
    if (label) {
      const badgeH = Math.round(19 * scale);
      const badgeW = Math.max(
        badgeH,
        Math.round(label.length * 7.5 * scale + 8),
      );
      const bx = Math.max(2, b.x - 5);
      const by = Math.max(2, b.y - Math.round(badgeH * 0.62));
      this.svg.appendChild(
        el("rect", {
          x: String(bx),
          y: String(by),
          width: String(badgeW),
          height: String(badgeH),
          rx: "4",
          fill: color,
          stroke: "#0d192b",
          "stroke-width": "1.1",
        }),
      );
      const txt = el("text", {
        x: String(bx + badgeW / 2),
        y: String(by + badgeH * 0.73),
        "text-anchor": "middle",
        "font-family": "ui-sans-serif, system-ui, sans-serif",
        "font-size": String(Math.round(11 * scale)),
        "font-weight": "800",
        fill: "#0d192b",
      });
      txt.textContent = label;
      this.svg.appendChild(txt);
    }
  }

  private drawRackHighlight(b: BBox, canvasH: number): void {
    const scale = this.badgeScale();
    this.svg.appendChild(
      el("rect", {
        x: String(b.x - 3),
        y: String(b.y - 3),
        width: String(b.w + 6),
        height: String(b.h + 6),
        rx: "7",
        fill: "rgba(34, 197, 94, 0.16)",
        stroke: COLOR_RACK,
        "stroke-width": "3.5",
      }),
    );
    const pillH = Math.max(Math.round(18 * scale), Math.round(canvasH * 0.028));
    const pillW = Math.max(Math.round(42 * scale), Math.round(b.w * 0.94));
    const px = b.x + (b.w - pillW) / 2;
    const py = b.y + b.h - Math.round(pillH * 0.6);
    this.svg.appendChild(
      el("rect", {
        x: String(px),
        y: String(py),
        width: String(pillW),
        height: String(pillH),
        rx: String(pillH / 2),
        fill: COLOR_RACK,
        stroke: "#052e16",
        "stroke-width": "1",
      }),
    );
    const txt = el("text", {
      x: String(px + pillW / 2),
      y: String(py + pillH * 0.72),
      "text-anchor": "middle",
      "font-family": "ui-sans-serif, system-ui, sans-serif",
      "font-size": String(Math.round(pillH * 0.62)),
      "font-weight": "900",
      fill: "#052e16",
    });
    txt.textContent = "RACK";
    this.svg.appendChild(txt);
  }

  private drawCurvedArrow(
    x1: number,
    y1: number,
    x2: number,
    y2: number,
    color: string,
    markerEnd: string,
    kind: "rack" | "table" | "parked",
  ): void {
    const dx = x2 - x1;
    const dy = y2 - y1;
    const dist = Math.hypot(dx, dy);
    if (dist < 10) return;

    // Arch slightly perpendicular to the chord so the arrow reads cleanly over tiles
    const arch = Math.min(52, Math.max(20, dist * 0.17));
    const mx = (x1 + x2) / 2 - (dy / dist) * arch;
    const my = (y1 + y2) / 2 + (dx / dist) * arch;
    const d = `M ${x1.toFixed(1)} ${y1.toFixed(1)} Q ${mx.toFixed(1)} ${my.toFixed(1)} ${x2.toFixed(1)} ${y2.toFixed(1)}`;

    // Dark casing for crisp legibility over ivory tiles and blue felt
    this.svg.appendChild(
      el("path", {
        d,
        fill: "none",
        stroke: "rgba(8, 15, 29, 0.78)",
        "stroke-width": "7.5",
        "stroke-linecap": "round",
        ...(kind === "parked" ? { opacity: "0.6" } : {}),
      }),
    );

    // Distinct stroke pattern for colorblind accessibility:
    // Rack = solid green, Table = crisp dashed amber, Parked = lighter dotted amber
    const dash =
      kind === "table" ? "10 5" : kind === "parked" ? "5 6" : undefined;
    this.svg.appendChild(
      el("path", {
        d,
        fill: "none",
        stroke: color,
        "stroke-width": kind === "parked" ? "3" : "3.75",
        "stroke-linecap": "round",
        "marker-end": markerEnd,
        ...(dash ? { "stroke-dasharray": dash } : {}),
        ...(kind === "parked" ? { opacity: "0.8" } : {}),
      }),
    );

    // Origin anchor shape: circle for Rack, diamond for Table/Parked (never covers digit!)
    if (kind === "rack") {
      this.svg.appendChild(
        el("circle", {
          cx: x1.toFixed(1),
          cy: y1.toFixed(1),
          r: "4.8",
          fill: color,
          stroke: "#0d192b",
          "stroke-width": "2",
        }),
      );
    } else {
      const r = 5.4;
      this.svg.appendChild(
        el("polygon", {
          points: `${x1.toFixed(1)},${(y1 - r).toFixed(1)} ${(x1 + r).toFixed(1)},${y1.toFixed(1)} ${x1.toFixed(1)},${(y1 + r).toFixed(1)} ${(x1 - r).toFixed(1)},${y1.toFixed(1)}`,
          fill: color,
          stroke: "#0d192b",
          "stroke-width": "1.8",
        }),
      );
    }
  }

  private drawPickLayer(det: BoardDetection): void {
    const style = el("style", {});
    style.textContent = `
      .pick-hit { pointer-events: auto; cursor: pointer; }
      .pick-hit:hover { fill: rgba(56, 189, 248, 0.28); stroke: #7dd3fc; stroke-width: 3; }
    `;
    this.svg.appendChild(style);

    const drawHit = (
      dt: DetectedTile,
      ref: BoardTileRef,
      flagged: boolean,
    ): void => {
      const { x, y, w, h } = dt.bbox;
      const isSelected =
        this.selectedTile !== null &&
        this.selectedTile.zone === ref.zone &&
        this.selectedTile.setIdx === ref.setIdx &&
        this.selectedTile.tileIdx === ref.tileIdx;

      const stroke = isSelected
        ? "#38bdf8"
        : flagged
          ? "#f59e0b"
          : ref.zone === "rack"
            ? "rgba(34, 197, 94, 0.72)"
            : "rgba(248, 250, 252, 0.50)";
      const fill = isSelected
        ? "rgba(56, 189, 248, 0.26)"
        : flagged
          ? "rgba(245, 158, 11, 0.20)"
          : "rgba(13, 25, 43, 0.08)";

      const hit = el("rect", {
        class: "pick-hit",
        x: String(x - 1),
        y: String(y - 1),
        width: String(w + 2),
        height: String(h + 2),
        rx: "5",
        fill,
        stroke,
        "stroke-width": isSelected ? "3.5" : flagged ? "2.5" : "1.5",
        ...(!isSelected && !flagged ? { "stroke-dasharray": "4 3" } : {}),
      });
      hit.addEventListener("pointerdown", (e) => {
        e.preventDefault();
        e.stopPropagation();
        this.onTilePick?.(ref);
      });
      this.svg.appendChild(hit);

      if (isSelected || flagged) {
        const label = tileCode(dt.tile);
        const bw = Math.max(w, 34);
        const by = Math.max(0, y - 16);
        this.svg.appendChild(
          el("rect", {
            x: String(x),
            y: String(by),
            width: String(bw),
            height: "15",
            rx: "3",
            fill: isSelected ? "#38bdf8" : "#f59e0b",
          }),
        );
        const txt = el("text", {
          x: String(x + bw / 2),
          y: String(by + 11.5),
          "text-anchor": "middle",
          "font-family": "ui-monospace, monospace",
          "font-size": "10.5",
          "font-weight": "800",
          fill: "#0d192b",
        });
        txt.textContent = label;
        this.svg.appendChild(txt);
      }
    };

    det.table_sets.forEach((set, setIdx) => {
      const setInvalid = !isValidTileSet(set.tiles.map((t) => t.tile));
      set.tiles.forEach((dt, tileIdx) => {
        drawHit(
          dt,
          { zone: "table", setIdx, tileIdx },
          setInvalid || isUncertainTile(dt),
        );
      });
    });

    det.rack_tiles.forEach((dt, tileIdx) => {
      drawHit(dt, { zone: "rack", setIdx: 0, tileIdx }, isUncertainTile(dt));
    });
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
        y: String(Math.max(0, y - 15)),
        width: String(Math.max(w, 44)),
        height: "15",
        rx: "2",
        fill: "rgba(13, 25, 43, 0.90)",
      }),
    );
    const txt = el("text", {
      x: String(x + 3),
      y: String(Math.max(11, y - 3)),
      "font-family": "ui-monospace, monospace",
      "font-size": "10.5",
      "font-weight": "700",
      fill: isUncertainTile(t) ? "#fbbf24" : "#f8fafc",
    });
    txt.textContent = label;
    this.svg.appendChild(txt);
  }
}

/**
 * Starts an arrow cleanly on the outer edge of `bbox` facing `(tx, ty)`
 * so the origin anchor never covers the tile's printed numeral.
 */
function pickEdgeStart(
  bbox: BBox,
  tx: number,
  ty: number,
  pad = 4,
): { x: number; y: number } {
  const cx = bbox.x + bbox.w / 2;
  const cy = bbox.y + bbox.h / 2;
  const dx = tx - cx;
  const dy = ty - cy;
  if (Math.abs(dx) < 1e-3 && Math.abs(dy) < 1e-3) {
    return { x: cx, y: bbox.y - pad };
  }
  const halfW = bbox.w / 2 + pad;
  const halfH = bbox.h / 2 + pad;
  const scaleX = Math.abs(dx) > 1e-3 ? halfW / Math.abs(dx) : Number.POSITIVE_INFINITY;
  const scaleY = Math.abs(dy) > 1e-3 ? halfH / Math.abs(dy) : Number.POSITIVE_INFINITY;
  const t = Math.min(scaleX, scaleY);
  return {
    x: cx + dx * t,
    y: cy + dy * t,
  };
}

function unionBBox(boxes: BBox[]): BBox {
  let minX = Number.POSITIVE_INFINITY;
  let minY = Number.POSITIVE_INFINITY;
  let maxX = Number.NEGATIVE_INFINITY;
  let maxY = Number.NEGATIVE_INFINITY;
  for (const b of boxes) {
    minX = Math.min(minX, b.x);
    minY = Math.min(minY, b.y);
    maxX = Math.max(maxX, b.x + b.w);
    maxY = Math.max(maxY, b.y + b.h);
  }
  return {
    x: minX,
    y: minY,
    w: Math.max(1, maxX - minX),
    h: Math.max(1, maxY - minY),
  };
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
