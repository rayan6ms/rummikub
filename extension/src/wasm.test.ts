import { describe, expect, it } from "bun:test";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import initWasm, {
  analyze_and_solve,
  detect_only,
  solve_only,
} from "./wasm-pkg/rummikub_wasm.js";
import { parseTileCode, tileCode } from "./types";
import type { BoardDetection, SolveResult } from "./types";

const wasmBytes = readFileSync(
  resolve(import.meta.dir, "../dist/wasm/rummikub_wasm_bg.wasm"),
);
await initWasm({ module_or_path: wasmBytes });

describe("rummikub WASM bindings", () => {
  it("parses and formats tile codes cleanly", () => {
    expect(tileCode(parseTileCode("13_R")!)).toBe("13_R");
    expect(tileCode(parseTileCode("0_K")!)).toBe("0_K");
    expect(tileCode(parseTileCode("0_R")!)).toBe("0_R");
    expect(parseTileCode("14_R")).toBeNull();
  });

  it("solves normal play with minimum disruption through WASM", () => {
    const tableSets = [
      ["1_R", "2_R", "3_R", "4_R", "5_R", "6_R"].map((s) => parseTileCode(s)!),
      ["10_K", "10_B", "10_Y"].map((s) => parseTileCode(s)!),
      ["7_B", "8_B", "9_B"].map((s) => parseTileCode(s)!),
    ];
    const rack = ["10_R", "1_K"].map((s) => parseTileCode(s)!);

    const res = solve_only(tableSets, rack, {
      objective: "max_tiles",
      initial_meld: false,
      minimize_disruption: true,
    }) as SolveResult;

    expect(res.playable).toBe(true);
    expect(res.tiles_played).toBe(1);
    expect(res.kept_sets).toEqual([0, 2]);
    expect(res.touched_sets).toEqual([1]);
    expect(res.played_from_rack.map(tileCode)).toEqual(["10_R"]);
  });

  it("enforces exact 30-point initial meld including joker substituted value", () => {
    const rack30 = ["9_R", "10_R", "0_K"].map((s) => parseTileCode(s)!);
    const ok = solve_only([], rack30, {
      objective: "max_tiles",
      initial_meld: true,
      minimize_disruption: true,
    }) as SolveResult;
    expect(ok.playable).toBe(true);
    expect(ok.points_played).toBe(30);

    const rack27 = ["8_R", "9_R", "0_K"].map((s) => parseTileCode(s)!);
    const no = solve_only([], rack27, {
      objective: "max_tiles",
      initial_meld: true,
      minimize_disruption: true,
    }) as SolveResult;
    expect(no.playable).toBe(false);
  });

  it("runs detect_only + analyze_and_solve on real game.png pixels via WASM", () => {
    // Decode fixtures/game.png to raw RGBA using Python/Pillow? Even faster: decode via bundled raw RGBA from CLI or skip if sharp unavailable.
    // Let's decode fixtures/game.png using a tiny one-line Bun.spawnSync with python3/PIL or check pure JS:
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

    const t0 = performance.now();
    const det = detect_only(rgba, width, height) as BoardDetection;
    const visMs = performance.now() - t0;

    const totalTableTiles = det.table_sets.reduce(
      (acc, s) => acc + s.tiles.length,
      0,
    );
    expect(det.table_sets.length).toBe(21);
    expect(totalTableTiles).toBe(68);
    expect(det.rack_tiles.map((t) => tileCode(t.tile))).toEqual([
      "4_B",
      "3_Y",
      "9_Y",
    ]);

    const t1 = performance.now();
    const full = analyze_and_solve(rgba, width, height, {
      objective: "max_tiles",
      initial_meld: false,
      minimize_disruption: true,
    }) as { detection: BoardDetection; solution: SolveResult };
    const totalMs = performance.now() - t1;

    expect(full.solution.playable).toBe(true);
    expect(full.solution.tiles_played).toBe(3);
    expect(full.solution.remaining_rack.length).toBe(0);
    expect(full.solution.kept_sets.length).toBeGreaterThanOrEqual(14);
    console.log(
      `WASM E2E on game.png (${width}x${height}): vision=${visMs.toFixed(1)}ms, full(vision+solve)=${totalMs.toFixed(1)}ms`,
    );
  });
});
