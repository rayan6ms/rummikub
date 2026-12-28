import { tileCode } from "./types";
import type { MovePlan, StrategyPlan, Tile } from "./types";

export const DOCK_W = 304;
export const DOCK_W_COMPACT = 276;
export const COMPACT_BREAKPOINT = 1366;
export const DOCK_GAP = 10;
export const EDGE_PAD = 10;
export const DOCK_NEEDED = DOCK_W + DOCK_GAP + EDGE_PAD;

export function getDockWidth(
  viewportWidth = typeof window !== "undefined" ? window.innerWidth : 1440,
): number {
  return viewportWidth <= COMPACT_BREAKPOINT ? DOCK_W_COMPACT : DOCK_W;
}

export function getDockNeeded(
  viewportWidth = typeof window !== "undefined" ? window.innerWidth : 1440,
): number {
  return getDockWidth(viewportWidth) + DOCK_GAP + EDGE_PAD;
}

export interface ParkedTileInfo {
  tile: Tile;
  fromSetIdx: number;
  fromStepIdx: number;
  toStepIdx: number | null;
}

export interface PendingRemoval {
  tile: Tile;
  targetStepIdx: number | null;
  /** "park" = needs temporary parking for a later step (cycle); "earlier" = consumer step is earlier and wasn't completed yet. */
  reason: "park" | "earlier";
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

/** True only when a removed tile is consumed by a LATER step (requiring temporary felt parking). */
export function isForwardPark(item: ParkedTileInfo): boolean {
  return item.toStepIdx === null || item.toStepIdx > item.fromStepIdx;
}

/**
 * Links every tile pulled `OUT` in a `ModifySet` step to the step that consumes it.
 * When topological ordering runs consumers BEFORE producers (`toStepIdx < fromStepIdx`),
 * those tiles are pulled directly to their destination with zero temporary parking.
 */
export function buildPlanProvenance(plan: MovePlan): PlanProvenance {
  const outgoing: ParkedTileInfo[] = [];
  const removedTargets = new Map<number, (number | null)[]>();
  const transferProducers = new Map<number, (number | null)[]>();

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
 * Returns ONLY genuinely forward-parked tiles (from a cycle) that were pulled out
 * in already-completed steps and whose consuming step has not yet been completed.
 */
export function getActiveParkedTiles(
  provenance: PlanProvenance,
  completedSteps: ReadonlySet<number>,
): ParkedTileInfo[] {
  return provenance.outgoing.filter(
    (item) =>
      isForwardPark(item) &&
      completedSteps.has(item.fromStepIdx) &&
      (item.toStepIdx === null || !completedSteps.has(item.toStepIdx)),
  );
}

/**
 * Returns whether an incoming table transfer at `(stepIdx, transferIdx)` comes from
 * an already-completed earlier ModifySet that had to park the tile on felt.
 */
export function isTransferFromParked(
  stepIdx: number,
  transferIdx: number,
  provenance: PlanProvenance | null,
  completedSteps: ReadonlySet<number>,
): boolean {
  const producer = provenance?.transferProducers.get(stepIdx)?.[transferIdx] ?? null;
  return (
    producer !== null && producer < stepIdx && completedSteps.has(producer)
  );
}

/**
 * Returns the subset of a ModifySet step's `removed` tiles that have NOT already
 * been pulled away by a completed consumer step.
 */
export function getPendingRemovals(
  stepIdx: number,
  removed: readonly Tile[],
  provenance: PlanProvenance | null,
  completedSteps: ReadonlySet<number>,
): PendingRemoval[] {
  if (removed.length === 0) return [];
  const targets = provenance?.removedTargets.get(stepIdx) ?? [];
  const pending: PendingRemoval[] = [];

  removed.forEach((tile, i) => {
    const target = targets[i] ?? null;
    if (target !== null && completedSteps.has(target)) {
      return;
    }
    pending.push({
      tile,
      targetStepIdx: target,
      reason: target !== null && target < stepIdx ? "earlier" : "park",
    });
  });
  return pending;
}

/**
 * Returns the subset of a ModifySet step's `removed` tiles that WERE already pulled
 * away by an earlier completed consumer step, so the overlay can softly dim those
 * stale slots on the static board capture.
 */
export function getAlreadyRemovedTiles(
  stepIdx: number,
  removed: readonly Tile[],
  provenance: PlanProvenance | null,
  completedSteps: ReadonlySet<number>,
): Tile[] {
  if (removed.length === 0) return [];
  const targets = provenance?.removedTargets.get(stepIdx) ?? [];
  const done: Tile[] = [];
  removed.forEach((tile, i) => {
    const target = targets[i] ?? null;
    if (target !== null && completedSteps.has(target)) {
      done.push(tile);
    }
  });
  return done;
}

/**
 * Simple pure-rack plays with <= 3 total drags stay in Overview so all green arrows
 * appear simultaneously (drag-drag-done with zero Spacebar taps). Complex moves or
 * table rearrangements immediately spotlight Step 1.
 */
export function shouldStartInSpotlight(plan: StrategyPlan | null): boolean {
  if (!plan || plan.move_plan.steps.length <= 1) return false;
  if (plan.move_plan.total_drags > 3) return true;
  for (const step of plan.move_plan.steps) {
    if (step.kind === "modify_set") {
      if (step.removed.length > 0) return true;
      if (step.added.some((tr) => tr.from.kind !== "rack")) return true;
    } else {
      if (step.transfers.some((tr) => tr.from.kind !== "rack")) return true;
    }
  }
  return false;
}
