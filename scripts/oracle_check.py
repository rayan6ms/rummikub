"""Cross-check the Rust exact DP solver against an independent HiGHS MILP oracle."""

import json
import random
import subprocess
import time
from itertools import combinations
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix

COLORS = ["K", "B", "Y", "R"]
# Tile indices: 0..52 are (n=1..13, c=0..3) where idx = (n-1)*4 + c; 52 is joker.
NUM_TILES = 53


def tile_idx(code: str) -> int:
    n_s, c_s = code.split("_")
    n = int(n_s)
    if n == 0:
        return 52
    return (n - 1) * 4 + COLORS.index(c_s)


def build_ilp_sets():
    """Generate all valid runs (len 3..5) and groups (len 3..4) with 0..2 jokers,
    plus each set's exact official point value (including joker substituted values)."""
    sets = []  # list of (counts_dict, points)
    seen = set()

    # Runs of length 3..5 (any run >= 6 decomposes into runs of length 3..5 with exact same points!)
    for c in range(4):
        for length in (3, 4, 5):
            for start in range(1, 14 - length + 1):
                vals = list(range(start, start + length))
                pts = sum(vals)
                for n_j in (0, 1, 2):
                    if n_j >= length:
                        continue
                    for j_positions in combinations(range(length), n_j):
                        j_set = set(j_positions)
                        counts = {}
                        for pos, v in enumerate(vals):
                            if pos in j_set:
                                counts[52] = counts.get(52, 0) + 1
                            else:
                                idx = (v - 1) * 4 + c
                                counts[idx] = counts.get(idx, 0) + 1
                        key = (tuple(sorted(counts.items())), pts)
                        if key not in seen:
                            seen.add(key)
                            sets.append((counts, pts))

    # Groups of length 3..4
    for v in range(1, 14):
        for length in (3, 4):
            pts = v * length
            for n_j in (0, 1, 2):
                n_real = length - n_j
                if n_real < 1:
                    continue
                for cols in combinations(range(4), n_real):
                    counts = {(v - 1) * 4 + c: 1 for c in cols}
                    if n_j > 0:
                        counts[52] = n_j
                    key = (tuple(sorted(counts.items())), pts)
                    if key not in seen:
                        seen.add(key)
                        sets.append((counts, pts))

    rows, cols, data = [], [], []
    set_pts = np.zeros(len(sets), dtype=float)
    for j, (counts, pts) in enumerate(sets):
        set_pts[j] = pts
        for i, cnt in counts.items():
            rows.append(i)
            cols.append(j)
            data.append(float(cnt))

    S = csc_matrix((data, (rows, cols)), shape=(NUM_TILES, len(sets)))
    return S, set_pts


S_MAT, SET_PTS = build_ilp_sets()
N_SETS = S_MAT.shape[1]
TILE_VALS = np.array([(i // 4) + 1 if i < 52 else 30 for i in range(NUM_TILES)], dtype=float)


def solve_milp(table_sets, rack, objective="max_tiles", initial_meld=False):
    t = np.zeros(NUM_TILES, dtype=float)
    if not initial_meld:
        for grp in table_sets:
            for code in grp:
                t[tile_idx(code)] += 1.0
    r = np.zeros(NUM_TILES, dtype=float)
    for code in rack:
        r[tile_idx(code)] += 1.0

    # Variables: [x (N_SETS), y (NUM_TILES)]
    n_vars = N_SETS + NUM_TILES
    # S x - y = t
    from scipy.sparse import hstack, eye, vstack

    A_eq = hstack([S_MAT, -eye(NUM_TILES, format="csc")], format="csc")

    constraints = [LinearConstraint(A_eq, t, t)]

    if initial_meld:
        # Total set points >= 30 (using SET_PTS @ x >= 30)
        A_pts = csc_matrix(
            (SET_PTS, (np.zeros(N_SETS, dtype=int), np.arange(N_SETS))),
            shape=(1, n_vars),
        )
        constraints.append(LinearConstraint(A_pts, [30.0], [np.inf]))

    # Objective (minimize c @ z):
    # Note: in initial_meld, points = SET_PTS @ x; in normal play, points = TILE_VALS @ y
    c = np.zeros(n_vars, dtype=float)
    if objective == "max_tiles":
        # Maximize: 1e6 * sum(y) - 1e4 * y_joker + points
        c[N_SETS:] = -1e6
        c[N_SETS + 52] += 1e4
        if initial_meld:
            c[:N_SETS] -= SET_PTS
        else:
            c[N_SETS:] -= TILE_VALS
    else:
        # MaxPoints: Maximize 1e6 * points + 1e3 * sum(y) - y_joker
        if initial_meld:
            c[:N_SETS] -= 1e6 * SET_PTS
        else:
            c[N_SETS:] -= 1e6 * TILE_VALS
        c[N_SETS:] -= 1e3
        c[N_SETS + 52] += 1.0

    ub = np.concatenate([np.full(N_SETS, 2.0), r])
    lb = np.zeros(n_vars, dtype=float)
    integrality = np.ones(n_vars, dtype=int)

    t0 = time.perf_counter()
    res = milp(c=c, integrality=integrality, bounds=Bounds(lb, ub), constraints=constraints)
    elapsed_us = int((time.perf_counter() - t0) * 1e6)

    if not res.success:
        return {"playable": False, "tiles_played": 0, "points_played": 0, "jokers_played": 0, "us": elapsed_us}

    x_val = np.rint(res.x[:N_SETS]).astype(int)
    y_val = np.rint(res.x[N_SETS:]).astype(int)
    tiles_played = int(y_val.sum())
    jokers_played = int(y_val[52])
    if initial_meld:
        points_played = int(np.dot(SET_PTS, x_val))
    else:
        points_played = int(np.dot(TILE_VALS, y_val))
    if tiles_played == 0:
        return {"playable": False, "tiles_played": 0, "points_played": 0, "jokers_played": 0, "us": elapsed_us}
    return {
        "playable": True,
        "tiles_played": tiles_played,
        "points_played": points_played,
        "jokers_played": jokers_played,
        "us": elapsed_us,
    }


def gen_random_valid_board(rng: random.Random, n_sets: int, rack_size: int):
    # Full 106-tile deck
    deck = [f"{v}_{c}" for _ in range(2) for c in COLORS for v in range(1, 14)] + ["0_K", "0_R"]
    avail = {}
    for code in deck:
        avail[code] = avail.get(code, 0) + 1

    table_sets = []
    for _ in range(n_sets * 4):
        if len(table_sets) >= n_sets:
            break
        if rng.random() < 0.55:
            # Try a run
            c = rng.choice(COLORS)
            length = rng.choice([3, 3, 4, 4, 5, 6])
            start = rng.randint(1, 14 - length)
            tiles = [f"{v}_{c}" for v in range(start, start + length)]
            # Optionally replace 1 tile with a joker
            if rng.random() < 0.12:
                jk = "0_K" if avail.get("0_K", 0) > 0 else ("0_R" if avail.get("0_R", 0) > 0 else None)
                if jk:
                    tiles[rng.randrange(length)] = jk
            if all(avail.get(t, 0) >= tiles.count(t) for t in set(tiles)):
                for t in tiles:
                    avail[t] -= 1
                table_sets.append(tiles)
        else:
            # Try a group
            v = rng.randint(1, 13)
            length = rng.choice([3, 3, 4])
            cols = rng.sample(COLORS, length)
            tiles = [f"{v}_{c}" for c in cols]
            if rng.random() < 0.12:
                jk = "0_K" if avail.get("0_K", 0) > 0 else ("0_R" if avail.get("0_R", 0) > 0 else None)
                if jk:
                    tiles[rng.randrange(length)] = jk
            if all(avail.get(t, 0) >= tiles.count(t) for t in set(tiles)):
                for t in tiles:
                    avail[t] -= 1
                table_sets.append(tiles)

    remaining = []
    for code, cnt in avail.items():
        remaining.extend([code] * cnt)
    rng.shuffle(remaining)
    rack = remaining[:rack_size]
    return table_sets, rack


def main():
    rng = random.Random(42)
    cases = []

    # 1. 80 random mid/late-game normal play cases (MaxTiles & MaxPoints)
    for i in range(80):
        n_sets = rng.randint(1, 18)
        rack_size = rng.randint(1, 14)
        table_sets, rack = gen_random_valid_board(rng, n_sets, rack_size)
        cases.append({
            "table_sets": table_sets,
            "rack": rack,
            "objective": "max_tiles" if i % 2 == 0 else "max_points",
            "initial_meld": False,
            "minimize_disruption": True,
        })

    # 2. 40 random initial meld cases (with high joker frequency)
    for i in range(40):
        _, rack = gen_random_valid_board(rng, 0, rng.randint(6, 16))
        if i % 3 == 0 and "0_K" not in rack:
            rack[0] = "0_K"
        if i % 7 == 0 and "0_R" not in rack:
            rack[1] = "0_R"
        cases.append({
            "table_sets": [],
            "rack": rack,
            "objective": "max_tiles" if i % 2 == 0 else "max_points",
            "initial_meld": True,
            "minimize_disruption": True,
        })

    # 3. 20 dense late-game stress cases (16-22 sets on table + 10-14 rack tiles, often with jokers!)
    for i in range(20):
        table_sets, rack = gen_random_valid_board(rng, rng.randint(15, 22), rng.randint(8, 14))
        cases.append({
            "table_sets": table_sets,
            "rack": rack,
            "objective": "max_tiles",
            "initial_meld": False,
            "minimize_disruption": True,
        })

    # Run Rust CLI in release mode
    proc = subprocess.run(
        ["target/release/rummikub-cli", "--batch-solve"],
        input=json.dumps(cases),
        text=True,
        capture_output=True,
        check=True,
    )
    rust_results = json.loads(proc.stdout)

    mismatches = 0
    rust_us = []
    milp_us = []
    kept_ratios = []

    for idx, (case, rres) in enumerate(zip(cases, rust_results)):
        mres = solve_milp(
            case["table_sets"],
            case["rack"],
            objective=case["objective"],
            initial_meld=case["initial_meld"],
        )
        rust_us.append(rres["solve_us"])
        milp_us.append(mres["us"])

        if not rres["verified"]:
            print(f"[CASE {idx}] RUST VERIFIER FAILED: {rres['error']}")
            mismatches += 1
            continue

        key_r = (rres["playable"], rres["tiles_played"], rres["points_played"], rres["jokers_played"])
        key_m = (mres["playable"], mres["tiles_played"], mres["points_played"], mres["jokers_played"])
        if key_r != key_m:
            print(f"[CASE {idx}] MISMATCH ({case['objective']}, init={case['initial_meld']}):")
            print(f"  Rust: {key_r}")
            print(f"  MILP: {key_m}")
            print(f"  Table ({len(case['table_sets'])} sets): {case['table_sets']}")
            print(f"  Rack: {case['rack']}")
            mismatches += 1

        if rres["playable"] and len(case["table_sets"]) > 0:
            kept_ratios.append(rres["kept_sets"] / len(case["table_sets"]))

    print(f"\nOracle cross-check complete: {len(cases) - mismatches}/{len(cases)} exact matches!")
    print(
        f"Rust DP+MinDiff latency: median={np.median(rust_us)/1000:.2f} ms, "
        f"p95={np.percentile(rust_us, 95)/1000:.2f} ms, max={np.max(rust_us)/1000:.2f} ms"
    )
    print(
        f"SciPy HiGHS MILP latency: median={np.median(milp_us)/1000:.2f} ms, "
        f"p95={np.percentile(milp_us, 95)/1000:.2f} ms, max={np.max(milp_us)/1000:.2f} ms"
    )
    if kept_ratios:
        print(f"Avg untouched table sets preserved: {np.mean(kept_ratios)*100:.1f}%")
    if mismatches > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
