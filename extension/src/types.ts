export type TileColor = "Black" | "Blue" | "Yellow" | "Red";
export type JokerColor = "Black" | "Red";

export type Tile =
  | { kind: "number"; color: TileColor; value: number }
  | { kind: "joker"; color: JokerColor };

export type TileSet =
  | { kind: "run"; color: TileColor; start: number; tiles: Tile[] }
  | { kind: "group"; value: number; tiles: Tile[] };

export interface BBox {
  x: number;
  y: number;
  w: number;
  h: number;
}

export interface DetectedTile {
  tile: Tile;
  bbox: BBox;
  confidence: number;
  margin: number;
}

export interface DetectedSet {
  tiles: DetectedTile[];
  bbox: BBox;
}

export interface TurnState {
  in_match: boolean;
  is_my_turn: boolean;
}

export interface BoardDetection {
  width: number;
  height: number;
  rack_top_y: number;
  in_match: boolean;
  is_my_turn: boolean;
  table_sets: DetectedSet[];
  rack_tiles: DetectedTile[];
  warnings: string[];
}

export type GameMode = "smart" | "initial_meld" | "endgame";

export type PlanKind =
  | "win"
  | "hold_joker"
  | "best_play"
  | "max_points"
  | "quick_play"
  | "use_joker";

export type TileSource =
  | { kind: "rack" }
  | { kind: "table_set"; set_idx: number };

export interface TileTransfer {
  tile: Tile;
  from: TileSource;
}

export type MoveStep =
  | {
      kind: "modify_set";
      anchor_set_idx: number;
      before: Tile[];
      after: TileSet;
      kept: Tile[];
      removed: Tile[];
      added: TileTransfer[];
    }
  | {
      kind: "create_set";
      after: TileSet;
      transfers: TileTransfer[];
    };

export interface MovePlan {
  steps: MoveStep[];
  dissolved_sets: number[];
  total_drags: number;
}

export interface RackHealth {
  deadwood_points: number;
  jokers_held: number;
  connected_tiles: number;
  orphan_tiles: number;
}

export interface SolveResult {
  playable: boolean;
  tiles_played: number;
  points_played: number;
  jokers_played: number;
  played_from_rack: Tile[];
  remaining_rack: Tile[];
  kept_sets: number[];
  touched_sets: number[];
  new_sets: TileSet[];
  full_table: TileSet[];
}

export interface StrategyPlan {
  kind: PlanKind;
  label: string;
  reason: string;
  solution: SolveResult;
  move_plan: MovePlan;
  rack_after: RackHealth;
}

export interface StrategicAdvice {
  mode: GameMode;
  playable: boolean;
  headline: string;
  tip: string;
  rack_now: RackHealth;
  plans: StrategyPlan[];
}

export interface RunAnalysis {
  detection: BoardDetection;
  advice: StrategicAdvice;
  visionMs: number;
  solveMs: number;
}

const COLOR_TO_CODE: Record<TileColor, string> = {
  Black: "K",
  Blue: "B",
  Yellow: "Y",
  Red: "R",
};

const CODE_TO_COLOR: Record<string, TileColor> = {
  K: "Black",
  B: "Blue",
  Y: "Yellow",
  O: "Yellow",
  R: "Red",
};

export function tileCode(tile: Tile): string {
  if (tile.kind === "joker") {
    return `0_${tile.color === "Red" ? "R" : "K"}`;
  }
  return `${tile.value}_${COLOR_TO_CODE[tile.color]}`;
}

export function tileLabel(tile: Tile): string {
  return tile.kind === "joker" ? "J" : String(tile.value);
}

export function tileColorName(tile: Tile): string {
  if (tile.kind === "joker") {
    return tile.color === "Red" ? "Red" : "Black";
  }
  return tile.color === "Yellow" ? "Orange" : tile.color;
}

export function tileAccessibleName(tile: Tile): string {
  if (tile.kind === "joker") {
    return `${tile.color} Joker`;
  }
  return `${tile.value} ${tileColorName(tile)}`;
}

export function tileColorClass(tile: Tile): string {
  if (tile.kind === "joker") {
    return tile.color === "Red" ? "tile-r" : "tile-k";
  }
  switch (tile.color) {
    case "Black":
      return "tile-k";
    case "Blue":
      return "tile-b";
    case "Yellow":
      return "tile-y";
    case "Red":
      return "tile-r";
  }
}

export function parseTileCode(raw: string): Tile | null {
  const s = raw.trim().toUpperCase();
  if (s === "J" || s === "JK" || s === "0_K") {
    return { kind: "joker", color: "Black" };
  }
  if (s === "JR" || s === "0_R") {
    return { kind: "joker", color: "Red" };
  }
  const m = /^(\d{1,2})[_-]?([KBYRO])$/.exec(s);
  if (!m) return null;
  const value = Number(m[1]);
  const color = CODE_TO_COLOR[m[2]];
  if (!color || value < 1 || value > 13) return null;
  return { kind: "number", color, value };
}

export function setLetter(index: number): string {
  if (index < 26) {
    return String.fromCharCode(65 + index);
  }
  return `S${index + 1}`;
}
