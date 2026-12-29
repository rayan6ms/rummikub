import { describe, expect, it } from "bun:test";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import initWasm, {
  analyze_and_recommend,
  check_turn_state,
  detect_only,
  recommend_only,
  solve_only,
} from "./wasm-pkg/rummikub_wasm.js";
import { computeBoardFrameDelta, isBlankRgbaFrame } from "./engine";
import {
  buildPlanProvenance,
  DOCK_W,
  DOCK_W_COMPACT,
  getActiveParkedTiles,
  getAlreadyRemovedTiles,
  getDockWidth,
  getPendingRemovals,
  isForwardPark,
  shouldStartInSpotlight,
} from "./step-tracker";
import { isValidTileSet, parseTileCode, tileCode } from "./types";
import type { BoardDetection, MovePlan, StrategicAdvice, TurnState } from "./types";

const wasmBytes = readFileSync(
  resolve(import.meta.dir, "../dist/wasm/rummikub_wasm_bg.wasm"),
);
await initWasm({ module_or_path: wasmBytes });

describe("rummikub WASM strategy + vision bindings", () => {
  it("parses and formats tile codes cleanly", () => {
    expect(tileCode(parseTileCode("13_R")!)).toBe("13_R");
    expect(tileCode(parseTileCode("0_K")!)).toBe("0_K");
    expect(tileCode(parseTileCode("0_R")!)).toBe("0_R");
    expect(parseTileCode("14_R")).toBeNull();
  });

  it("recommends holding joker in Smart mode when gain is <=1 tile, but dumps in Endgame", () => {
    const tableSets = [["5_R", "6_R", "7_R"].map((s) => parseTileCode(s)!)];
    const rack = ["8_R", "0_K", "1_K", "2_B"].map((s) => parseTileCode(s)!);

    const smart = recommend_only(tableSets, rack, "smart") as StrategicAdvice;
    expect(smart.playable).toBe(true);
    expect(smart.plans[0].kind).toBe("hold_joker");
    expect(smart.plans[0].solution.jokers_played).toBe(0);
    expect(smart.plans[0].move_plan.total_drags).toBe(1);
    expect(smart.plans.some((p) => p.kind === "use_joker")).toBe(true);

    const endgame = recommend_only(
      tableSets,
      rack,
      "endgame",
    ) as StrategicAdvice;
    expect(endgame.playable).toBe(true);
    expect(endgame.plans[0].kind).toBe("max_points");
    expect(endgame.plans[0].solution.jokers_played).toBe(1);

    // Smart mode also advises drawing instead of burning a Joker for 0 real tiles
    const drawRack = ["0_K", "1_B", "11_Y"].map((s) => parseTileCode(s)!);
    const smartDraw = recommend_only(
      tableSets,
      drawRack,
      "smart",
    ) as StrategicAdvice;
    expect(smartDraw.playable).toBe(true);
    expect(smartDraw.headline).toBe("Hold Joker — draw a tile");
    expect(smartDraw.plans[0].kind).toBe("hold_joker");
    expect(smartDraw.plans[0].solution.playable).toBe(false);
    expect(smartDraw.plans[0].move_plan.total_drags).toBe(0);
    expect(smartDraw.plans[1].kind).toBe("use_joker");
    expect(smartDraw.plans[1].solution.tiles_played).toBe(1);
  });

  it("enforces exact 30-point initial meld including joker face value and compiles CreateSet steps", () => {
    const rack30 = ["9_R", "10_R", "0_K"].map((s) => parseTileCode(s)!);
    const ok = recommend_only([], rack30, "initial_meld") as StrategicAdvice;
    expect(ok.playable).toBe(true);
    expect(ok.plans[0].kind).toBe("win");
    expect(ok.plans[0].solution.points_played).toBe(30);
    expect(ok.plans[0].move_plan.steps.length).toBe(1);
    expect(ok.plans[0].move_plan.total_drags).toBe(3);

    const rack27 = ["8_R", "9_R", "0_K"].map((s) => parseTileCode(s)!);
    const no = recommend_only([], rack27, "initial_meld") as StrategicAdvice;
    expect(no.playable).toBe(false);

    // Non-winning multi-set initial meld must also compile non-empty CreateSet steps
    const rackMulti = ["10_R", "10_B", "10_K", "1_R", "2_R", "3_R", "7_Y"].map(
      (s) => parseTileCode(s)!,
    );
    const multi = recommend_only([], rackMulti, "initial_meld") as StrategicAdvice;
    expect(multi.playable).toBe(true);
    expect(multi.plans[0].move_plan.steps.length).toBe(2);
    expect(multi.plans[0].move_plan.total_drags).toBe(6);

    // Pure-rack Smart play on non-empty table must compile CreateSet steps
    const pureSmart = recommend_only(
      [["1_B", "2_B", "3_B"].map((s) => parseTileCode(s)!)],
      ["10_R", "10_B", "10_K", "8_Y"].map((s) => parseTileCode(s)!),
      "smart",
    ) as StrategicAdvice;
    expect(pureSmart.playable).toBe(true);
    expect(pureSmart.plans[0].move_plan.steps.length).toBe(1);
    expect(pureSmart.plans[0].move_plan.total_drags).toBe(3);

    // Initial meld emptying rack with a joker must rank Win ahead of HoldJoker
    const rackWinJ = ["10_R", "10_B", "10_K", "0_K"].map(
      (s) => parseTileCode(s)!,
    );
    const winIm = recommend_only([], rackWinJ, "initial_meld") as StrategicAdvice;
    expect(winIm.plans[0].kind).toBe("win");
    expect(winIm.plans[0].solution.remaining_rack.length).toBe(0);
    expect(winIm.plans[0].move_plan.total_drags).toBe(4);
  });

  it("dumps 30-pt joker in Endgame over low number tile and preserves exact joker colors", () => {
    const table = [["5_R", "5_B", "5_K"].map((s) => parseTileCode(s)!)];
    const rack = ["5_Y", "0_K", "1_B", "2_K"].map((s) => parseTileCode(s)!);
    const endgame = recommend_only(table, rack, "endgame") as StrategicAdvice;
    expect(endgame.playable).toBe(true);
    expect(endgame.plans[0].solution.played_from_rack.map(tileCode)).toEqual([
      "0_K",
    ]);
    expect(endgame.plans[0].rack_after.deadwood_points).toBe(8);

    // Preserve 0_K vs 0_R identity in ModifySet.after & ModifySet.added
    const table2 = [["7_R", "7_B", "7_Y"].map((s) => parseTileCode(s)!)];
    const rack2 = ["0_K", "0_R"].map((s) => parseTileCode(s)!);
    const eg2 = recommend_only(table2, rack2, "endgame") as StrategicAdvice;
    expect(eg2.plans[0].solution.played_from_rack.map(tileCode)).toEqual(["0_K"]);
    expect(eg2.plans[0].solution.remaining_rack.map(tileCode)).toEqual(["0_R"]);
    const step0 = eg2.plans[0].move_plan.steps[0];
    expect(step0.kind).toBe("modify_set");
    if (step0.kind === "modify_set") {
      expect(step0.added.map((a) => tileCode(a.tile))).toEqual(["0_K"]);
      expect(step0.after.tiles.map(tileCode)).toContain("0_K");
      expect(step0.after.tiles.map(tileCode)).not.toContain("0_R");
    }

    // Out-of-range Tile values must not panic WASM
    const badRes = solve_only(
      [],
      [
        { kind: "number", color: "Red", value: 0 },
        parseTileCode("10_R")!,
        parseTileCode("11_R")!,
        parseTileCode("12_R")!,
      ],
      { objective: "max_tiles", initial_meld: false, minimize_disruption: true },
    ) as { playable: boolean; tiles_played: number };
    expect(badRes.playable).toBe(true);
    expect(badRes.tiles_played).toBe(3);
  });

  it("detects game.png and compiles a winning step-by-step plan via WASM", () => {
    const proc = Bun.spawnSync([
      "uv",
      "run",
      "--no-project",
      "--python",
      "/usr/bin/python3",
      "--with",
      "pillow",
      "python",
      "-c",
      "import sys; from PIL import Image; im=Image.open('../fixtures/game.png').convert('RGBA'); sys.stdout.buffer.write(im.width.to_bytes(4,'little')+im.height.to_bytes(4,'little')+im.tobytes())",
    ]);
    expect(proc.exitCode).toBe(0);
    const buf = proc.stdout;
    const view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
    const width = view.getUint32(0, true);
    const height = view.getUint32(4, true);
    const rgba = new Uint8Array(buf.buffer, buf.byteOffset + 8);

    const turn = check_turn_state(rgba, width, height) as TurnState;
    expect(turn.in_match).toBe(true);
    expect(turn.is_my_turn).toBe(true);
    expect(turn.is_low_time).toBe(false);
    expect(turn.opponent_turn).toBe(false);

    const t0 = performance.now();
    const det = detect_only(rgba, width, height) as BoardDetection;
    const visMs = performance.now() - t0;

    expect(det.in_match).toBe(true);
    expect(det.is_my_turn).toBe(true);
    expect(det.table_sets.length).toBe(21);
    expect(det.rack_tiles.map((t) => tileCode(t.tile))).toEqual([
      "4_B",
      "3_Y",
      "9_Y",
    ]);

    const t1 = performance.now();
    const full = analyze_and_recommend(rgba, width, height, "smart") as {
      detection: BoardDetection;
      advice: StrategicAdvice;
    };
    const totalMs = performance.now() - t1;

    expect(full.advice.playable).toBe(true);
    expect(full.advice.plans[0].kind).toBe("win");
    expect(full.advice.plans[0].solution.tiles_played).toBe(3);
    expect(full.advice.plans[0].move_plan.steps.length).toBe(7);
    expect(full.advice.plans[0].move_plan.total_drags).toBe(12);

    // Topological ordering eliminates ALL temporary felt parking on game.png!
    const winPlan = full.advice.plans[0];
    const prov = buildPlanProvenance(winPlan.move_plan);
    expect(prov.outgoing.length).toBeGreaterThan(0);
    expect(prov.outgoing.every((item) => !isForwardPark(item))).toBe(true);

    // Walking sequentially through all steps should never leave a parked tile on felt
    const completed = new Set<number>();
    winPlan.move_plan.steps.forEach((step, idx) => {
      if (step.kind === "modify_set") {
        expect(
          getPendingRemovals(idx, step.removed, prov, completed).length,
        ).toBe(0);
      }
      completed.add(idx);
      expect(getActiveParkedTiles(prov, completed).length).toBe(0);
    });
    expect(shouldStartInSpotlight(winPlan)).toBe(true);
    console.log(
      `WASM E2E on game.png (${width}x${height}): vision=${visMs.toFixed(1)}ms, full=${totalMs.toFixed(1)}ms, steps=${winPlan.move_plan.steps.length}, drags=${winPlan.move_plan.total_drags}`,
    );
  });

  it("keeps simple <=3-drag pure-rack turns in Overview and validates client-side sets", () => {
    const tableSets = [
      ["5_R", "6_R", "7_R"].map((s) => parseTileCode(s)!),
      ["10_K", "10_B", "10_Y"].map((s) => parseTileCode(s)!),
    ];
    const rack = ["8_R", "10_R", "1_K"].map((s) => parseTileCode(s)!);
    const advice = recommend_only(tableSets, rack, "smart") as StrategicAdvice;
    expect(advice.playable).toBe(true);
    expect(advice.plans[0].move_plan.steps.length).toBe(2);
    expect(advice.plans[0].move_plan.total_drags).toBe(2);
    expect(shouldStartInSpotlight(advice.plans[0])).toBe(false);

    expect(isValidTileSet(["5_R", "6_R", "7_R"].map((s) => parseTileCode(s)!))).toBe(true);
    expect(isValidTileSet(["5_R", "0_K", "7_R"].map((s) => parseTileCode(s)!))).toBe(true);
    expect(isValidTileSet(["5_R", "5_B", "5_K"].map((s) => parseTileCode(s)!))).toBe(true);
    expect(isValidTileSet(["5_R", "5_R", "5_K"].map((s) => parseTileCode(s)!))).toBe(false);
    expect(isValidTileSet(["5_R", "6_R"].map((s) => parseTileCode(s)!))).toBe(false);
    expect(isValidTileSet(["0_K", "0_R", "0_K"].map((s) => parseTileCode(s)!))).toBe(false);
  });

  it("tracks genuinely parked tiles when a cycle forces forward parking", () => {
    const t4R = parseTileCode("4_R")!;
    const t5R = parseTileCode("5_R")!;
    const t6R = parseTileCode("6_R")!;
    const t6B = parseTileCode("6_B")!;
    const t6Y = parseTileCode("6_Y")!;
    const tJ = parseTileCode("0_K")!;
    const cyclicPlan: MovePlan = {
      dissolved_sets: [],
      total_drags: 3,
      steps: [
        {
          kind: "modify_set",
          anchor_set_idx: 0,
          before: [t4R, t5R, t6R],
          after: { kind: "run", color: "Red", start: 4, tiles: [t4R, t5R, tJ] },
          kept: [t4R, t5R],
          removed: [t6R],
          added: [{ tile: tJ, from: { kind: "table_set", set_idx: 1 } }],
        },
        {
          kind: "modify_set",
          anchor_set_idx: 1,
          before: [t6B, t6Y, tJ],
          after: { kind: "group", value: 6, tiles: [t6B, t6Y, t6R] },
          kept: [t6B, t6Y],
          removed: [tJ],
          added: [{ tile: t6R, from: { kind: "table_set", set_idx: 0 } }],
        },
      ],
    };
    const prov = buildPlanProvenance(cyclicPlan);
    // Step 0 removes 6_R for Step 1 (forward park!)
    expect(getPendingRemovals(0, [t6R], prov, new Set()).length).toBe(1);
    const parked = getActiveParkedTiles(prov, new Set([0]));
    expect(parked.length).toBe(1);
    expect(tileCode(parked[0].tile)).toBe("6_R");
    // Step 1's removed Joker was already pulled in Step 0, so zero pending removals!
    expect(getPendingRemovals(1, [tJ], prov, new Set([0])).length).toBe(0);
    const alreadyGone = getAlreadyRemovedTiles(1, [tJ], prov, new Set([0]));
    expect(alreadyGone.length).toBe(1);
    expect(tileCode(alreadyGone[0])).toBe("0_K");

    expect(getDockWidth(1280)).toBe(DOCK_W_COMPACT);
    expect(getDockWidth(1440)).toBe(DOCK_W);

    const blank = new Uint8Array(64 * 64 * 4);
    expect(isBlankRgbaFrame(blank)).toBe(true);
    const lit = new Uint8Array(64 * 64 * 4).fill(180);
    expect(isBlankRgbaFrame(lit)).toBe(false);
    expect(computeBoardFrameDelta(lit, lit, 64, 64)).toBe(0);
    expect(computeBoardFrameDelta(blank, lit, 64, 64)).toBeGreaterThan(100);
  });
});
