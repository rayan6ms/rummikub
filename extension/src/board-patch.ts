import { tileCode } from "./types";
import type { BBox, BoardDetection, DetectedTile, GameMode, Tile } from "./types";

/**
 * Patches manual tile edits back onto detected bounding boxes using tile-code multiset
 * matching first (so deleting/inserting a tile doesn't shift unrelated tiles onto wrong boxes),
 * and resets confidence/margin for manually edited tiles.
 */
export function patchTileListWithOriginals(
  editedTiles: Tile[],
  origTiles: readonly DetectedTile[],
  fallbackBBox: BBox,
): DetectedTile[] {
  const usedOrig = new Set<number>();
  const matchedOrig: (DetectedTile | null)[] = editedTiles.map((tile) => {
    const code = tileCode(tile);
    for (let i = 0; i < origTiles.length; i++) {
      if (usedOrig.has(i)) continue;
      if (tileCode(origTiles[i].tile) === code) {
        usedOrig.add(i);
        return origTiles[i];
      }
    }
    return null;
  });

  return editedTiles.map((tile, idx) => {
    const exact = matchedOrig[idx];
    if (exact) {
      return {
        tile,
        bbox: exact.bbox,
        confidence: 1,
        margin: 1,
      };
    }
    // Fall back to the positional slot if unused, otherwise the nearest remaining slot
    let slot: DetectedTile | null = null;
    if (idx < origTiles.length && !usedOrig.has(idx)) {
      usedOrig.add(idx);
      slot = origTiles[idx];
    } else {
      for (let i = 0; i < origTiles.length; i++) {
        if (!usedOrig.has(i)) {
          usedOrig.add(i);
          slot = origTiles[i];
          break;
        }
      }
    }
    return {
      tile,
      bbox: slot ? slot.bbox : fallbackBBox,
      confidence: 1,
      margin: 1,
    };
  });
}

function unionBBoxes(boxes: readonly BBox[], fallback: BBox): BBox {
  if (boxes.length === 0) return fallback;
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

export function patchDetectionWithManualTiles(
  base: BoardDetection,
  tableSets: Tile[][],
  rack: Tile[],
): BoardDetection {
  const usedOrigSets = new Set<number>();
  const defaultTableBBox: BBox = {
    x: Math.round(base.width * 0.5),
    y: Math.round(base.rack_top_y * 0.45),
    w: 42,
    h: 56,
  };

  const patchedTable = tableSets.map((set, sIdx) => {
    // Match the best original table set by tile-code overlap (so deleting a set doesn't shift later sets)
    let bestOrigIdx: number | null = null;
    let bestOverlap = 0;
    const wantedCounts = new Map<string, number>();
    for (const t of set) {
      const c = tileCode(t);
      wantedCounts.set(c, (wantedCounts.get(c) ?? 0) + 1);
    }
    for (let oi = 0; oi < base.table_sets.length; oi++) {
      if (usedOrigSets.has(oi)) continue;
      const rem = new Map(wantedCounts);
      let overlap = 0;
      for (const dt of base.table_sets[oi].tiles) {
        const c = tileCode(dt.tile);
        const n = rem.get(c) ?? 0;
        if (n > 0) {
          rem.set(c, n - 1);
          overlap += 1;
        }
      }
      if (overlap > bestOverlap) {
        bestOverlap = overlap;
        bestOrigIdx = oi;
      }
    }
    if (
      bestOrigIdx === null &&
      sIdx < base.table_sets.length &&
      !usedOrigSets.has(sIdx)
    ) {
      bestOrigIdx = sIdx;
    }
    const origSet =
      bestOrigIdx !== null ? base.table_sets[bestOrigIdx] : undefined;
    if (bestOrigIdx !== null) {
      usedOrigSets.add(bestOrigIdx);
    }
    const fallbackTileBBox =
      origSet?.tiles[origSet.tiles.length - 1]?.bbox ?? defaultTableBBox;
    const tiles = patchTileListWithOriginals(
      set,
      origSet?.tiles ?? [],
      fallbackTileBBox,
    );
    const bbox = unionBBoxes(
      tiles.map((t) => t.bbox),
      origSet ? origSet.bbox : fallbackTileBBox,
    );
    return { tiles, bbox };
  });

  const fallbackRackBBox: BBox =
    base.rack_tiles[base.rack_tiles.length - 1]?.bbox ?? {
      x: Math.round(base.width * 0.5),
      y: Math.round(base.rack_top_y + 12),
      w: 42,
      h: 56,
    };
  const patchedRack = patchTileListWithOriginals(
    rack,
    base.rack_tiles,
    fallbackRackBBox,
  );

  return {
    ...base,
    table_sets: patchedTable,
    rack_tiles: patchedRack,
    warnings: [],
  };
}

export interface ModeResolutionInput {
  tableSetCount: number;
  rackCount: number;
  currentMode: GameMode;
  isNewTurn: boolean;
  userManuallyPickedMode: boolean;
  autoTurnEnabled: boolean;
  prevTurnRackCount: number | null;
  tableTileCount?: number;
  prevTurnTableTileCount?: number | null;
  rackDeadwood?: number;
  rackHasJoker?: boolean;
}

export interface ModeResolutionResult {
  mode: GameMode;
  notice: string | null | undefined;
  nextPrevRackCount: number;
  nextPrevTableTileCount: number;
  resetManualPick: boolean;
}

/**
 * Pure mode transition logic between `initial_meld` (30pt), `smart` (Normal), and `endgame`:
 * - Empty table automatically enters 30pt mode unless the user explicitly picked a mode.
 * - Switching 30pt -> Normal happens only at the start of a NEW turn after the rack
 *   shrunk by >= 3 tiles (so mid-opening-turn manual re-scans never drop 30pt early).
 * - In Normal mode, switches to Endgame automatically when late-game table density or
 *   opponent turn surges create acute deadwood/Joker risk (unless user manually picked).
 */
export function resolveEffectiveModeTransition(
  input: ModeResolutionInput,
): ModeResolutionResult {
  const {
    tableSetCount,
    rackCount,
    currentMode,
    isNewTurn,
    userManuallyPickedMode,
    autoTurnEnabled,
    prevTurnRackCount,
    tableTileCount = 0,
    prevTurnTableTileCount = null,
    rackDeadwood = 0,
    rackHasJoker = false,
  } = input;

  const nextPrevRackCount =
    isNewTurn || prevTurnRackCount === null ? rackCount : prevTurnRackCount;
  const nextPrevTableTileCount =
    isNewTurn || prevTurnTableTileCount === null
      ? tableTileCount
      : prevTurnTableTileCount;

  if (
    tableSetCount === 0 &&
    currentMode !== "initial_meld" &&
    !userManuallyPickedMode
  ) {
    return {
      mode: "initial_meld",
      notice: autoTurnEnabled
        ? "Empty table — switched to 30pt opening mode."
        : "Empty table — switched to 30pt opening mode (switch to Normal after melding).",
      nextPrevRackCount,
      nextPrevTableTileCount,
      resetManualPick: false,
    };
  }

  if (
    isNewTurn &&
    currentMode === "initial_meld" &&
    tableSetCount > 0 &&
    prevTurnRackCount !== null &&
    prevTurnRackCount - rackCount >= 3
  ) {
    return {
      mode: "smart",
      notice: "30pt opening done — switched back to Normal mode.",
      nextPrevRackCount,
      nextPrevTableTileCount,
      resetManualPick: true,
    };
  }

  // Late-game / opponent-surge Endgame detection in Normal mode
  if (
    isNewTurn &&
    currentMode === "smart" &&
    !userManuallyPickedMode &&
    (rackHasJoker || rackDeadwood >= 35)
  ) {
    const myPlayedApprox =
      prevTurnRackCount !== null ? Math.max(0, prevTurnRackCount - rackCount) : 0;
    const oppPlayed =
      prevTurnTableTileCount !== null
        ? Math.max(0, tableTileCount - (prevTurnTableTileCount + myPlayedApprox))
        : 0;
    const veryLate = tableTileCount >= 72;
    const lateSurge = tableTileCount >= 62 && oppPlayed >= 3;
    const bigSurge = tableTileCount >= 48 && oppPlayed >= 5;

    if (veryLate || lateSurge || bigSurge) {
      const surgeNote =
        oppPlayed >= 3 ? `, opponents played +${oppPlayed}` : "";
      return {
        mode: "endgame",
        notice: `Late-game danger (${tableTileCount} table tiles${surgeNote}) — switched to Endgame mode.`,
        nextPrevRackCount,
        nextPrevTableTileCount,
        resetManualPick: false,
      };
    }
  }

  return {
    mode: currentMode,
    notice: isNewTurn ? null : undefined,
    nextPrevRackCount,
    nextPrevTableTileCount,
    resetManualPick: false,
  };
}
