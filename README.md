# Rummikub Solver v2 (Rust + WebAssembly Browser Extension)

A ground-up rewrite of the Rummikub assistant for `rummikub-apps.com` — replacing the legacy Python/OpenCV/KNN/GLPK/Tampermonkey prototype (archived on branch/tag `v0-legacy`) with a **zero-backend Manifest V3 browser extension** powered by a **Rust + WebAssembly** vision, strategy, and move-planning engine.

## What Changed from v0 → v2

| Layer | v0 (`v0-legacy`) | v2 (`main`) |
| :--- | :--- | :--- |
| **Runtime** | Tampermonkey + WebSocket + local Python server | **100% in-browser Manifest V3 extension** (zero backend) |
| **Capture** | `canvas.toDataURL('image/png')` + base64 round-trip | Early `preserveDrawingBuffer: true` hook + direct raw RGBA `getImageData` |
| **Vision** | 292 background snips + 3,456-image KNN retrained **twice per move** + hardcoded crop % | Dynamic rack detection + cream tile segmentation + **14 embedded 24×24 NCC glyph templates** + O(N) quickselect ink classification (**3.2 ms native / 8.5 ms WASM**) |
| **Solver & Strategy** | `cvxpy` + `GLPK_MI` (greedy max-tiles only, scrambled entire table, missed duplicates & 30-pt rule) | **Exact deterministic number-sweep DP** in pure Rust (**0.07 ms median**, 128× faster than SciPy HiGHS) + drag-minimizing set locking & rack-synergy tie-breaking + **Smart / 30pt / Endgame** strategy engine (Joker-hold & draw protection, mid-turn table repair, 1-set Quick Play under timer) |
| **Execution UX** | Static blurred PNG pasted over the board | **Surgical topological step compiler** (anchors untouched tiles, eliminates felt parking) + **live curved SVG arrows** right over `#unity-canvas` + **Auto-step** live drag verification + **Click-to-Fix** directly on the canvas + non-overlapping docked panel |

## Strategy Modes

- **Normal (`smart`, default):** Finds winning plays first; holds rack Jokers unless spending them unlocks extra real tiles (advising **Draw & Hold Joker** rather than dumping a free Joker onto the table), minimizes physical tile drags, sheds isolated rack orphans on ties, offers **Repair Table** mid-turn recovery if the board has incomplete sets, and adds a **Quick (≤1 set)** backup under the turn clock.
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
   - **Auto-turn & Auto-step (on by default):** Detects your green avatar turn ring, waits for animations to settle, solves once automatically, and auto-checks each step as dragged tiles land on the board. Also auto-switches **`30pt`** → **`Normal`** once your opening meld is down.
   - **Click-to-Fix:** Open **Fix Tiles** inside `⚙` to click any tile directly on `#unity-canvas` and correct it in two clicks.
   - **`Space` / `D` / `→`** — Check off current step and advance live arrows manually
   - **`A` / `←`** — Previous step (pauses Auto-step on that step)
   - **`S`** — Manual scan & solve anytime (also repairs broken mid-turn tables)
   - **`Esc`** — Close picker/drawer or clear overlay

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
