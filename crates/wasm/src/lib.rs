use rummikub_solver::{solve_board, SolveOptions, SolveResult, Tile};
use rummikub_vision::{detect_board, BoardDetection};
use serde::Serialize;
use wasm_bindgen::prelude::*;

#[derive(Serialize)]
struct AnalyzeResponse {
    detection: BoardDetection,
    solution: SolveResult,
}

/// Detect all table sets and rack tiles from an RGBA canvas pixel buffer.
#[wasm_bindgen]
pub fn detect_only(rgba: &[u8], width: u32, height: u32) -> Result<JsValue, JsValue> {
    let det = detect_board(rgba, width, height);
    serde_wasm_bindgen::to_value(&det).map_err(|e| JsValue::from_str(&e.to_string()))
}

/// Solve an already-detected (or manually edited) board state.
#[wasm_bindgen]
pub fn solve_only(
    table_sets_js: JsValue,
    rack_js: JsValue,
    options_js: JsValue,
) -> Result<JsValue, JsValue> {
    let table_sets: Vec<Vec<Tile>> = serde_wasm_bindgen::from_value(table_sets_js)
        .map_err(|e| JsValue::from_str(&format!("invalid table_sets: {e}")))?;
    let rack: Vec<Tile> = serde_wasm_bindgen::from_value(rack_js)
        .map_err(|e| JsValue::from_str(&format!("invalid rack: {e}")))?;
    let options: SolveOptions = if options_js.is_undefined() || options_js.is_null() {
        SolveOptions::default()
    } else {
        serde_wasm_bindgen::from_value(options_js)
            .map_err(|e| JsValue::from_str(&format!("invalid options: {e}")))?
    };

    let res = solve_board(&table_sets, &rack, options);
    serde_wasm_bindgen::to_value(&res).map_err(|e| JsValue::from_str(&e.to_string()))
}

/// Run full computer vision + exact solver in one zero-copy WASM call.
#[wasm_bindgen]
pub fn analyze_and_solve(
    rgba: &[u8],
    width: u32,
    height: u32,
    options_js: JsValue,
) -> Result<JsValue, JsValue> {
    let options: SolveOptions = if options_js.is_undefined() || options_js.is_null() {
        SolveOptions::default()
    } else {
        serde_wasm_bindgen::from_value(options_js)
            .map_err(|e| JsValue::from_str(&format!("invalid options: {e}")))?
    };

    let detection = detect_board(rgba, width, height);
    let table_sets: Vec<Vec<Tile>> = detection
        .table_sets
        .iter()
        .map(|s| s.tiles.iter().map(|t| t.tile).collect())
        .collect();
    let rack: Vec<Tile> = detection.rack_tiles.iter().map(|t| t.tile).collect();
    let solution = solve_board(&table_sets, &rack, options);

    serde_wasm_bindgen::to_value(&AnalyzeResponse {
        detection,
        solution,
    })
    .map_err(|e| JsValue::from_str(&e.to_string()))
}
