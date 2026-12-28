import { describe, expect, it } from "bun:test";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import initWasm, {
  analyze_and_recommend,
  check_turn_state,
  detect_only,
  recommend_only,
} from "./wasm-pkg/rummikub_wasm.js";
import { buildPlanProvenance, getActiveParkedTiles } from "./step-tracker";
import { parseTileCode, tileCode } from "./types";
import type { BoardDetection, StrategicAdvice, TurnState } from "./types";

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
  });

  it("enforces exact 30-point initial meld including joker face value", () => {
    const rack30 = ["9_R", "10_R", "0_K"].map((s) => parseTileCode(s)!);
    const ok = recommend_only([], rack30, "initial_meld") as StrategicAdvice;
    expect(ok.playable).toBe(true);
    expect(ok.plans[0].solution.points_played).toBe(30);

    const rack27 = ["8_R", "9_R", "0_K"].map((s) => parseTileCode(s)!);
    const no = recommend_only([], rack27, "initial_meld") as StrategicAdvice;
    expect(no.playable).toBe(false);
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
    expect(full.advice.plans[0].move_plan.steps.length).toBeGreaterThanOrEqual(5);

    const prov = buildPlanProvenance(full.advice.plans[0].move_plan);
    expect(prov.outgoing.length).toBeGreaterThan(0);
    const firstOutStep = prov.outgoing[0].fromStepIdx;
    const parkedAfterFirstOut = getActiveParkedTiles(
      prov,
      new Set([firstOutStep]),
    );
    expect(parkedAfterFirstOut.length).toBeGreaterThan(0);
    expect(parkedAfterFirstOut[0].toStepIdx).not.toBeNull();
    console.log(
      `WASM E2E on game.png (${width}x${height}): vision=${visMs.toFixed(1)}ms, full=${totalMs.toFixed(1)}ms, steps=${full.advice.plans[0].move_plan.steps.length}, drags=${full.advice.plans[0].move_plan.total_drags}`,
    );
  });
});
