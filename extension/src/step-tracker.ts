import { tileCode } from "./types";
import type { MovePlan, Tile } from "./types";

export const DOCK_W = 328;
export const DOCK_GAP = 10;
export const EDGE_PAD = 10;
export const DOCK_NEEDED = DOCK_W + DOCK_GAP + EDGE_PAD;

export interface ParkedTileInfo {
  tile: Tile;
  fromSetIdx: number;
  fromStepIdx: number;
  toStepIdx: number | null;
}

export interface PlanProvenance {
  /** For each stepIdx -> array matching `step.removed` with the destination step index (or null). */
  removedTargets: Map<number, (number | null)[]>;
  /** For each stepIdx -> array matching `step.added` (or `step.transfers`) with the producer ModifySet step index (or null if pulled straight from table/rack). */
  transferProducers: Map<number, (number | null)[]>;
  /** All outgoing tile links in plan order. */
  outgoing: ParkedTileInfo[];
}

function tilesMatch(a: Tile, b: Tile): boolean {
  return (
    tileCode(a) === tileCode(b) || (a.kind === "joker" && b.kind === "joker")
  );
}

/**
 * Links every tile pulled `OUT` in a `ModifySet` step to the later step that consumes it,
 * enabling destination annotations ("Park -> Step 5") and a live "Parked on felt" tray.
 */
export function buildPlanProvenance(plan: MovePlan): PlanProvenance {
  const outgoing: ParkedTileInfo[] = [];
  const removedTargets = new Map<number, (number | null)[]>();
  const transferProducers = new Map<number, (number | null)[]>();

  // Record every tile pulled out by a ModifySet step, remembering its slot index.
  const outSlots: {
    info: ParkedTileInfo;
    removedIdx: number;
    consumed: boolean;
  }[] = [];

  plan.steps.forEach((step, stepIdx) => {
    if (step.kind === "modify_set" && step.removed.length > 0) {
      const targets = step.removed.map(() => null as number | null);
      removedTargets.set(stepIdx, targets);
      step.removed.forEach((tile, removedIdx) => {
        const info: ParkedTileInfo = {
          tile,
          fromSetIdx: step.anchor_set_idx,
          fromStepIdx: stepIdx,
          toStepIdx: null,
        };
        outgoing.push(info);
        outSlots.push({ info, removedIdx, consumed: false });
      });
    }
  });

  // Match incoming table_set transfers against outgoing tiles from that same set.
  plan.steps.forEach((step, stepIdx) => {
    const transfers = step.kind === "modify_set" ? step.added : step.transfers;
    const producers: (number | null)[] = transfers.map((tr) => {
      if (tr.from.kind !== "table_set") return null;
      const srcSetIdx = tr.from.set_idx;
      const match = outSlots.find(
        (slot) =>
          !slot.consumed &&
          slot.info.fromSetIdx === srcSetIdx &&
          slot.info.fromStepIdx !== stepIdx &&
          tilesMatch(slot.info.tile, tr.tile),
      );
      if (!match) return null;
      match.consumed = true;
      match.info.toStepIdx = stepIdx;
      const arr = removedTargets.get(match.info.fromStepIdx);
      if (arr) {
        arr[match.removedIdx] = stepIdx;
      }
      return match.info.fromStepIdx;
    });
    transferProducers.set(stepIdx, producers);
  });

  return { removedTargets, transferProducers, outgoing };
}

/**
 * Returns tiles pulled out in already-completed steps whose consuming step
 * has not yet been completed.
 */
export function getActiveParkedTiles(
  provenance: PlanProvenance,
  completedSteps: ReadonlySet<number>,
): ParkedTileInfo[] {
  return provenance.outgoing.filter(
    (item) =>
      completedSteps.has(item.fromStepIdx) &&
      (item.toStepIdx === null || !completedSteps.has(item.toStepIdx)),
  );
}
