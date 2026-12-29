import { tileCode } from "./types";
import type {
  BBox,
  BoardDetection,
  MovePlan,
  StrategyPlan,
  Tile,
} from "./types";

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

function normalizedTileKey(t: Tile): string {
  return t.kind === "joker" ? "0_*" : tileCode(t);
}

function tileMultisetSignature(tiles: readonly Tile[]): string {
  return tiles.map(normalizedTileKey).sort().join("|");
}

function countTilesByKey(tiles: readonly Tile[]): Map<string, number> {
  const counts = new Map<string, number>();
  for (const t of tiles) {
    const k = normalizedTileKey(t);
    counts.set(k, (counts.get(k) ?? 0) + 1);
  }
  return counts;
}

function bboxesNear(a: BBox, b: BBox, pad = 64): boolean {
  const overlapsX = a.x - pad <= b.x + b.w && b.x - pad <= a.x + a.w;
  const overlapsY = a.y - pad <= b.y + b.h && b.y - pad <= a.y + a.h;
  if (overlapsX && overlapsY) return true;
  const acx = a.x + a.w / 2;
  const acy = a.y + a.h / 2;
  const bcx = b.x + b.w / 2;
  const bcy = b.y + b.h / 2;
  const maxDist = Math.max(a.w, b.w, a.h, b.h) * 1.65;
  return Math.hypot(acx - bcx, acy - bcy) <= maxDist;
}

/**
 * Checks whether `stepIdx` of `plan` is visibly completed on `liveDetection`
 * compared against the turn-start `baseDetection` and already-completed steps.
 *
 * Designed to avoid false positives during partial drags:
 * 1. Every rack tile required by `completedSteps ∪ {stepIdx}` must have left the rack.
 * 2. For `modify_set`, a live table set matching `step.after` must exist near the
 *    anchored set's position (or increase the global count of that set signature).
 * 3. For `create_set`, the live table must contain enough copies of `step.after` to
 *    account for any pre-existing copies plus all completed copies including this step.
 */
export function isStepCompletedOnLiveBoard(
  plan: StrategyPlan,
  stepIdx: number,
  baseDetection: BoardDetection,
  liveDetection: BoardDetection,
  completedSteps: ReadonlySet<number>,
): boolean {
  const step = plan.move_plan.steps[stepIdx];
  if (!step || !liveDetection.in_match) return false;

  // 1. Verify required rack tiles for completedSteps ∪ {stepIdx} have left the rack
  const stepsToAccount = new Set<number>(completedSteps);
  stepsToAccount.add(stepIdx);

  const baseRackCounts = countTilesByKey(
    baseDetection.rack_tiles.map((t) => t.tile),
  );
  const neededFromRack = new Map<string, number>();
  let totalRackNeeded = 0;
  for (const sIdx of stepsToAccount) {
    const s = plan.move_plan.steps[sIdx];
    if (!s) continue;
    const transfers = s.kind === "modify_set" ? s.added : s.transfers;
    for (const tr of transfers) {
      if (tr.from.kind === "rack") {
        const k = normalizedTileKey(tr.tile);
        neededFromRack.set(k, (neededFromRack.get(k) ?? 0) + 1);
        totalRackNeeded += 1;
      }
    }
  }

  const expectedRemainingTotal = Math.max(
    0,
    baseDetection.rack_tiles.length - totalRackNeeded,
  );
  // Guard against a blank/occluded rack scan accidentally satisfying "<= expected"
  if (liveDetection.rack_tiles.length === 0 && expectedRemainingTotal > 0) {
    return false;
  }

  const liveRackCounts = countTilesByKey(
    liveDetection.rack_tiles.map((t) => t.tile),
  );
  for (const [key, usedQty] of neededFromRack.entries()) {
    const baseQty = baseRackCounts.get(key) ?? 0;
    const maxAllowedLive = Math.max(0, baseQty - usedQty);
    if ((liveRackCounts.get(key) ?? 0) > maxAllowedLive) {
      return false;
    }
  }

  // 2. Verify target set now exists on the live table
  const targetSig = tileMultisetSignature(step.after.tiles);
  const liveMatchingSets = liveDetection.table_sets.filter(
    (s) => tileMultisetSignature(s.tiles.map((t) => t.tile)) === targetSig,
  );
  if (liveMatchingSets.length === 0) {
    return false;
  }

  const baseSigCount = baseDetection.table_sets.filter(
    (s) => tileMultisetSignature(s.tiles.map((t) => t.tile)) === targetSig,
  ).length;

  let priorProduced = 0;
  let priorConsumed = 0;
  for (const sIdx of completedSteps) {
    if (sIdx === stepIdx) continue;
    const s = plan.move_plan.steps[sIdx];
    if (!s) continue;
    if (tileMultisetSignature(s.after.tiles) === targetSig) {
      priorProduced += 1;
    }
    if (
      s.kind === "modify_set" &&
      tileMultisetSignature(s.before) === targetSig
    ) {
      priorConsumed += 1;
    }
  }

  if (step.kind === "modify_set") {
    const anchorSet = baseDetection.table_sets[step.anchor_set_idx];
    if (
      anchorSet &&
      liveMatchingSets.some((ls) => bboxesNear(ls.bbox, anchorSet.bbox))
    ) {
      return true;
    }
    const minRequired = Math.max(1, baseSigCount + priorProduced + 1 - priorConsumed);
    return liveMatchingSets.length >= minRequired;
  }

  // CreateSet: require live count to cover pre-existing + completed + this new set
  const minRequired = Math.max(1, baseSigCount + priorProduced + 1 - priorConsumed);
  return liveMatchingSets.length >= minRequired;
}
