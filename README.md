# Rummikub Solver v2 (Rust + WebAssembly Browser Extension)

A ground-up rewrite of the Rummikub assistant for `rummikub-apps.com` — replacing the legacy Python/OpenCV/KNN/GLPK/Tampermonkey prototype (archived on branch/tag `v0-legacy`) with a **zero-backend Manifest V3 browser extension** powered by a **Rust + WebAssembly** vision, strategy, and move-planning engine.

## What Changed from v0 → v2

| Layer | v0 (`v0-legacy`) | v2 (`main`) |
| :--- | :--- | :--- |
| **Runtime** | Tampermonkey + WebSocket + local Python server | **100% in-browser Manifest V3 extension** (zero backend) |
| **Capture** | `canvas.toDataURL('image/png')` + base64 round-trip | Early `preserveDrawingBuffer: true` hook + direct raw RGBA `getImageData` |
| **Vision** | 292 background snips + 3,456-image KNN retrained **twice per move** + hardcoded crop % | Dynamic rack detection + cream tile segmentation + **14 embedded 24×24 NCC glyph templates** + O(N) quickselect ink classification (**3.2 ms native / 8.5 ms WASM**) |
| **Solver & Strategy** | `cvxpy` + `GLPK_MI` (greedy max-tiles only, scrambled entire table, missed duplicates & 30-pt rule) | **Exact number-sweep DP** in pure Rust (**0.07 ms median**, 87× faster than SciPy HiGHS) + divide-and-conquer set locking + **Smart / 30pt / Endgame** strategy engine (Joker-hold rule, deadwood & rack-synergy evaluation, 1-set Quick Play under timer) |
| **Execution UX** | Static blurred PNG pasted over the board | **Surgical step-by-step move compiler** (anchors untouched tiles in place, eliminates pointless joker swaps) + **live curved SVG arrows** right over `#unity-canvas` (`←` / `→` stepper) + non-overlapping docked panel |

## Strategy Modes

- **Normal (`smart`, default):** Finds winning plays first; otherwise holds rack Jokers unless spending one unlocks ≥ 2 extra tiles, minimizes board edits, evaluates remaining deadwood & hand synergy, and offers a **Quick (≤1 set)** fallback when the optimal play is complex under the turn clock.
- **30pt:** Enforces the official 30-point initial meld rule (valuing Jokers at their exact substituted number) and prefers clearing 30 points without spending a Joker when possible.
- **Endgame:** Switches priority to shedding maximum penalty deadwood (including burning Jokers before an opponent goes out and sticks you with −30).

## Quick Start (Browser Extension)

1. **Build WASM + extension bundle:**
   ```bash
   cd extension
   bun install
   bun run build:all
   ```
2. **Load into Chrome / Edge / Brave:**
   - Open `chrome://extensions`
   - Enable **Developer mode**
   - Click **Load unpacked** and select `extension/dist/`
3. Open `https://rummikub-apps.com/` and start a match:
   - **Auto-turn (on by default):** Detects your green avatar turn ring and solves **once** automatically when your turn begins (never interrupts mid-drag, and clears stale overlays automatically when your turn ends). Also auto-switches from **`30pt`** → **`Normal`** once your opening meld is laid down.
   - **`Space` / `D` / `→`** — Check off current step and advance live arrows (left-hand ergonomic while dragging with mouse)
   - **`A` / `←`** — Previous step
   - **`S`** — Manual scan & solve anytime
   - **`Esc`** — Clear overlay

## Local CLI & Verification

```bash
# Rust lint + unit & multi-resolution vision tests (54 sprites + game.png at 900x506, 1125x633, 1600x900)
cargo clippy --workspace --all-targets -- -D warnings
cargo nextest run --cargo-quiet --status-level fail --final-status-level fail

# Analyze a screenshot with the native CLI and print the surgical step-by-step plan
cargo run --release -p rummikub-cli -- --analyze fixtures/game.png

# Cross-check the Rust exact DP solver against SciPy HiGHS MILP on 140 randomized boards
cargo build --release -p rummikub-cli
uv run --no-project --with scipy --with numpy python scripts/oracle_check.py

# Extension typecheck, lint, and WASM integration tests
cd extension && bun run typecheck && bun run lint && bun test
```

## Legacy Version

The original prototype is preserved on the `v0-legacy` branch and tag:

```bash
git checkout v0-legacy
```
