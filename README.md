# Rummikub Solver v2 (Rust + WebAssembly Browser Extension)

A complete ground-up rewrite of the Rummikub assistant for `rummikub-apps.com` — replacing the old Python/OpenCV/KNN/GLPK/Tampermonkey stack (archived on branch/tag `v0-legacy`) with a **zero-backend Manifest V3 browser extension** powered by a **230 KB Rust + WebAssembly engine**.

## What Changed from v0 → v2

| Layer | v0 (`v0-legacy`) | v2 (`main`) |
| :--- | :--- | :--- |
| **Runtime** | Tampermonkey + WebSocket + local Python server | **100% in-browser Manifest V3 extension** (zero backend) |
| **Capture** | `canvas.toDataURL('image/png')` + base64 round-trip | Early `preserveDrawingBuffer: true` hook + direct raw RGBA `getImageData` |
| **Vision** | 292 background snips + 3,456-image KNN retrained **twice per move** + hardcoded crop % | Dynamic wooden-rack detection + cream tile segmentation + **14 embedded 24×24 NCC glyph templates** + perceptual ink color classification (**~6 ms native / ~12 ms WASM**) |
| **Solver** | `cvxpy` + `GLPK_MI` (bugs on duplicate tiles, 30-pt initial meld, scrambled entire table) | **Exact number-sweep Dynamic Programming** in pure Rust (**0.09 ms median**, 68× faster than SciPy HiGHS) + **maximal untouched set-locking** (preserves ~64% of table sets intact) + exact 30-pt initial meld (with joker face values) + joker conservation |
| **Overlay UI** | Static blurred PNG pasted over the screen | Live SVG AR overlay pinned over `#unity-canvas` (dims untouched sets, highlights `A/B/C` touched sets & `PLAY` rack tiles) + draggable Shadow DOM diff HUD + manual board editor |

## Repository Structure

```text
├── crates/
│   ├── solver/      # Exact number-sweep DP solver, set-locking minimizer, invariant verifier
│   ├── vision/      # Deterministic RGBA tile detector, strip splitter, NCC glyph + color classifier
│   ├── wasm/        # wasm-bindgen bridge (detect_only, solve_only, analyze_and_solve)
│   └── cli/         # Native CLI: analyze screenshots, render debug overlays, generate templates, batch bench
├── extension/       # Manifest V3 browser extension (TypeScript + Bun bundler -> extension/dist/)
├── fixtures/        # Reference screenshot (game.png) and 54 tile sprites for template generation & tests
└── scripts/         # Independent SciPy HiGHS MILP oracle cross-checker (140 randomized & stress boards)
```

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
3. Open `https://rummikub-apps.com/`, start a match, and press **`S`** (or click **Solve Board** in the floating HUD).

## Local CLI & Verification

```bash
# Run all Rust unit + vision regression tests (54 sprites + game.png at 900x506, 1125x633, 1600x900)
cargo nextest run --cargo-quiet --status-level fail --final-status-level fail

# Analyze a screenshot with the native CLI and export an annotated debug PNG
cargo run --release -p rummikub-cli -- --analyze fixtures/game.png --debug-out debug_game.png

# Cross-check the Rust exact DP solver against SciPy's HiGHS MILP solver on 140 randomized boards
cargo build --release -p rummikub-cli
uv run --no-project --with scipy --with numpy python scripts/oracle_check.py

# Run TypeScript typecheck, oxlint, and WASM end-to-end tests
cd extension && bun run typecheck && bun run lint && bun test
```

## Legacy Version

The original Python/OpenCV/KNN/Tampermonkey prototype is preserved untouched on the `v0-legacy` branch and tag:

```bash
git checkout v0-legacy
```
