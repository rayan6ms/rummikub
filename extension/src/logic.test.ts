import { describe, expect, it } from "bun:test";
import {
  patchDetectionWithManualTiles,
  resolveEffectiveModeTransition,
} from "./board-patch";
import { isStepCompletedOnLiveBoard } from "./step-tracker";
import { isUncertainTile, parseTileCode, tileCode } from "./types";
import type { BoardDetection, DetectedTile, StrategyPlan } from "./types";

function dt(code: string, x: number, y: number, w = 36, h = 50): DetectedTile {
  return {
    tile: parseTileCode(code)!,
    bbox: { x, y, w, h },
    confidence: 0.95,
    margin: 0.2,
  };
}

function makeDetection(
  tableSets: DetectedTile[][],
  rackTiles: DetectedTile[],
): BoardDetection {
  return {
    width: 1125,
    height: 633,
    rack_top_y: 466,
    in_match: true,
    is_my_turn: true,
    table_sets: tableSets.map((tiles) => {
      const minX = Math.min(...tiles.map((t) => t.bbox.x));
      const minY = Math.min(...tiles.map((t) => t.bbox.y));
      const maxX = Math.max(...tiles.map((t) => t.bbox.x + t.bbox.w));
      const maxY = Math.max(...tiles.map((t) => t.bbox.y + t.bbox.h));
      return {
        tiles,
        bbox: { x: minX, y: minY, w: maxX - minX, h: maxY - minY },
      };
    }),
    rack_tiles: rackTiles,
    warnings: [],
  };
}

function makePlan(steps: StrategyPlan["move_plan"]["steps"]): StrategyPlan {
  return {
    kind: "best_play",
    label: "Best",
    reason: "Test",
    solution: {
      playable: true,
      tiles_played: 1,
      points_played: 9,
      jokers_played: 0,
      played_from_rack: [],
      remaining_rack: [],
      kept_sets: [],
      touched_sets: [0],
      new_sets: [],
      full_table: [],
    },
    move_plan: { steps, dissolved_sets: [], total_drags: 1 },
    rack_after: {
      deadwood_points: 10,
      jokers_held: 0,
      connected_tiles: 0,
      orphan_tiles: 1,
    },
  };
}

describe("live step auto-advance verification", () => {
  it("detects ModifySet completion only once rack tile leaves and anchored set updates", () => {
    const base = makeDetection(
      [[dt("6_Y", 200, 100), dt("7_Y", 238, 100), dt("8_Y", 276, 100)]],
      [dt("9_Y", 300, 500), dt("1_K", 344, 500)],
    );
    const plan = makePlan([
      {
        kind: "modify_set",
        anchor_set_idx: 0,
        before: ["6_Y", "7_Y", "8_Y"].map((s) => parseTileCode(s)!),
        after: {
          kind: "run",
          color: "Yellow",
          start: 6,
          tiles: ["6_Y", "7_Y", "8_Y", "9_Y"].map((s) => parseTileCode(s)!),
        },
        kept: ["6_Y", "7_Y", "8_Y"].map((s) => parseTileCode(s)!),
        removed: [],
        added: [{ tile: parseTileCode("9_Y")!, from: { kind: "rack" } }],
      },
    ]);

    // Still unchanged -> false
    expect(isStepCompletedOnLiveBoard(plan, 0, base, base, new Set())).toBe(false);

    // Rack tile left, but table set not formed yet (mid-drag) -> false
    const midDrag = makeDetection(base.table_sets.map((s) => s.tiles), [
      dt("1_K", 344, 500),
    ]);
    expect(isStepCompletedOnLiveBoard(plan, 0, base, midDrag, new Set())).toBe(false);

    // Table updated AND rack tile left -> true!
    const done = makeDetection(
      [
        [
          dt("6_Y", 196, 100),
          dt("7_Y", 234, 100),
          dt("8_Y", 272, 100),
          dt("9_Y", 310, 100),
        ],
      ],
      [dt("1_K", 344, 500)],
    );
    expect(isStepCompletedOnLiveBoard(plan, 0, base, done, new Set())).toBe(true);

    // Guard: blank/occluded rack scan (0 rack tiles when 1 should remain) -> false!
    const occludedRack = makeDetection(done.table_sets.map((s) => s.tiles), []);
    expect(isStepCompletedOnLiveBoard(plan, 0, base, occludedRack, new Set())).toBe(
      false,
    );
  });

  it("handles CreateSet even when an identical set already existed on the table", () => {
    const base = makeDetection(
      [[dt("10_R", 200, 100), dt("10_B", 238, 100), dt("10_K", 276, 100)]],
      [
        dt("10_R", 300, 500),
        dt("10_B", 344, 500),
        dt("10_K", 388, 500),
        dt("2_Y", 432, 500),
      ],
    );
    const plan = makePlan([
      {
        kind: "create_set",
        after: {
          kind: "group",
          value: 10,
          tiles: ["10_R", "10_B", "10_K"].map((s) => parseTileCode(s)!),
        },
        transfers: [
          { tile: parseTileCode("10_R")!, from: { kind: "rack" } },
          { tile: parseTileCode("10_B")!, from: { kind: "rack" } },
          { tile: parseTileCode("10_K")!, from: { kind: "rack" } },
        ],
      },
    ]);

    // Pre-existing copy on table must NOT false-trigger before all 3 rack tiles land
    const partial = makeDetection(
      [
        [dt("10_R", 200, 100), dt("10_B", 238, 100), dt("10_K", 276, 100)],
        [dt("10_R", 500, 220), dt("10_B", 538, 220)],
      ],
      [dt("10_K", 388, 500), dt("2_Y", 432, 500)],
    );
    expect(isStepCompletedOnLiveBoard(plan, 0, base, partial, new Set())).toBe(false);

    // Second complete copy lands -> true!
    const complete = makeDetection(
      [
        [dt("10_R", 200, 100), dt("10_B", 238, 100), dt("10_K", 276, 100)],
        [dt("10_R", 500, 220), dt("10_B", 538, 220), dt("10_K", 576, 220)],
      ],
      [dt("2_Y", 432, 500)],
    );
    expect(isStepCompletedOnLiveBoard(plan, 0, base, complete, new Set())).toBe(true);
  });
});

describe("board patching & mode transitions", () => {
  it("preserves surviving set and tile bboxes when deleting an earlier set", () => {
    const base = makeDetection(
      [
        [dt("1_R", 100, 100), dt("2_R", 138, 100), dt("3_R", 176, 100)],
        [dt("7_B", 500, 260), dt("8_B", 538, 260), dt("9_B", 576, 260)],
      ],
      [dt("4_Y", 300, 500), dt("5_K", 344, 500)],
    );

    const patched = patchDetectionWithManualTiles(
      base,
      [["7_B", "8_B", "9_B"].map((s) => parseTileCode(s)!)],
      ["5_K"].map((s) => parseTileCode(s)!),
    );
    expect(patched.table_sets.length).toBe(1);
    expect(patched.table_sets[0].bbox.x).toBe(500);
    expect(patched.table_sets[0].bbox.y).toBe(260);
    expect(patched.rack_tiles.length).toBe(1);
    expect(tileCode(patched.rack_tiles[0].tile)).toBe("5_K");
    expect(patched.rack_tiles[0].bbox.x).toBe(344);
  });

  it("switches 30pt <-> Normal accurately without dropping 30pt mid-turn", () => {
    // Empty table -> automatically enters initial_meld
    const emptyRes = resolveEffectiveModeTransition({
      tableSetCount: 0,
      rackCount: 14,
      currentMode: "smart",
      isNewTurn: true,
      userManuallyPickedMode: false,
      autoTurnEnabled: true,
      prevTurnRackCount: null,
    });
    expect(emptyRes.mode).toBe("initial_meld");
    expect(emptyRes.nextPrevRackCount).toBe(14);

    // Mid-opening-turn manual re-scan (isNewTurn=false) even after laying tiles must NOT drop 30pt prematurely
    const midTurnRes = resolveEffectiveModeTransition({
      tableSetCount: 1,
      rackCount: 11,
      currentMode: "initial_meld",
      isNewTurn: false,
      userManuallyPickedMode: false,
      autoTurnEnabled: true,
      prevTurnRackCount: 14,
    });
    expect(midTurnRes.mode).toBe("initial_meld");

    // Start of NEXT turn after rack shrunk by >= 3 -> switches back to Normal ("smart")
    const nextTurnRes = resolveEffectiveModeTransition({
      tableSetCount: 2,
      rackCount: 11,
      currentMode: "initial_meld",
      isNewTurn: true,
      userManuallyPickedMode: false,
      autoTurnEnabled: true,
      prevTurnRackCount: 14,
    });
    expect(nextTurnRes.mode).toBe("smart");
    expect(nextTurnRes.resetManualPick).toBe(true);
  });

  it("flags low-confidence or tight-margin tiles as uncertain without flagging healed high-conf tiles", () => {
    expect(isUncertainTile(dt("6_R", 0, 0))).toBe(false);
    expect(isUncertainTile({ ...dt("6_R", 0, 0), confidence: 0.71, margin: 0.15 })).toBe(true);
    expect(isUncertainTile({ ...dt("6_R", 0, 0), confidence: 0.91, margin: 0.03 })).toBe(true);
    // Grammar-healed table tile (margin === 0) with strong confidence stays calm
    expect(isUncertainTile({ ...dt("6_R", 0, 0), confidence: 0.85, margin: 0 })).toBe(false);
    // Manually patched tile (confidence === 1, margin === 1) stays calm
    expect(isUncertainTile({ ...dt("6_R", 0, 0), confidence: 1, margin: 1 })).toBe(false);
  });

  it("auto-switches Normal -> Endgame on late-game or opponent surge danger unless manually overridden", () => {
    // Late game (64 table tiles) + opponent dumped 4 tiles + holding Joker -> switches to Endgame
    const danger = resolveEffectiveModeTransition({
      tableSetCount: 18,
      tableTileCount: 64,
      prevTurnTableTileCount: 59,
      rackCount: 5,
      prevTurnRackCount: 6, // player played 1 tile -> opponent played 64 - (59 + 1) = 4
      rackDeadwood: 45,
      rackHasJoker: true,
      currentMode: "smart",
      isNewTurn: true,
      userManuallyPickedMode: false,
      autoTurnEnabled: true,
    });
    expect(danger.mode).toBe("endgame");
    expect(danger.notice).toContain("Endgame");

    // Same board, but user has low deadwood (<35) and no Joker -> stays calmly in Normal
    const lowRisk = resolveEffectiveModeTransition({
      tableSetCount: 18,
      tableTileCount: 64,
      prevTurnTableTileCount: 59,
      rackCount: 4,
      prevTurnRackCount: 5,
      rackDeadwood: 18,
      rackHasJoker: false,
      currentMode: "smart",
      isNewTurn: true,
      userManuallyPickedMode: false,
      autoTurnEnabled: true,
    });
    expect(lowRisk.mode).toBe("smart");

    // User manually chose Normal -> never overrides back to Endgame
    const manual = resolveEffectiveModeTransition({
      tableSetCount: 22,
      tableTileCount: 74,
      prevTurnTableTileCount: 70,
      rackCount: 4,
      prevTurnRackCount: 4,
      rackDeadwood: 52,
      rackHasJoker: true,
      currentMode: "smart",
      isNewTurn: true,
      userManuallyPickedMode: true,
      autoTurnEnabled: true,
    });
    expect(manual.mode).toBe("smart");
  });
});
