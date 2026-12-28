use rummikub_solver::{
    recommend_strategies, solve_board, GameMode, SolveOptions, StrategicAdvice, Tile,
};
use rummikub_vision::{detect_board, detect_turn_state, BoardDetection};
use serde::Serialize;
use wasm_bindgen::prelude::*;

#[derive(Serialize)]
struct RecommendResponse {
    detection: BoardDetection,
    advice: StrategicAdvice,
}

/// Fast (<0.05 ms) check for active match & local player's green turn ring.
#[wasm_bindgen]
pub fn check_turn_state(rgba: &[u8], width: u32, height: u32) -> Result<JsValue, JsValue> {
    let state = detect_turn_state(rgba, width, height);
    serde_wasm_bindgen::to_value(&state).map_err(|e| JsValue::from_str(&e.to_string()))
}

/// Detect all table sets and rack tiles from an RGBA canvas pixel buffer.
#[wasm_bindgen]
pub fn detect_only(rgba: &[u8], width: u32, height: u32) -> Result<JsValue, JsValue> {
    let det = detect_board(rgba, width, height);
    serde_wasm_bindgen::to_value(&det).map_err(|e| JsValue::from_str(&e.to_string()))
}

/// Solve an already-detected board state using raw solver options.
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

/// Compute ranked strategic plans and surgical step-by-step tile drag instructions
/// for an already-detected (or manually edited) board.
#[wasm_bindgen]
pub fn recommend_only(
    table_sets_js: JsValue,
    rack_js: JsValue,
    mode_js: JsValue,
) -> Result<JsValue, JsValue> {
    let table_sets: Vec<Vec<Tile>> = serde_wasm_bindgen::from_value(table_sets_js)
        .map_err(|e| JsValue::from_str(&format!("invalid table_sets: {e}")))?;
    let rack: Vec<Tile> = serde_wasm_bindgen::from_value(rack_js)
        .map_err(|e| JsValue::from_str(&format!("invalid rack: {e}")))?;
    let mode: GameMode = if mode_js.is_undefined() || mode_js.is_null() {
        GameMode::Smart
    } else {
        serde_wasm_bindgen::from_value(mode_js)
            .map_err(|e| JsValue::from_str(&format!("invalid game mode: {e}")))?
    };

    let advice = recommend_strategies(&table_sets, &rack, mode);
    serde_wasm_bindgen::to_value(&advice).map_err(|e| JsValue::from_str(&e.to_string()))
}

/// Run full computer vision + strategic recommendation engine in one WASM call.
#[wasm_bindgen]
pub fn analyze_and_recommend(
    rgba: &[u8],
    width: u32,
    height: u32,
    mode_js: JsValue,
) -> Result<JsValue, JsValue> {
    let mode: GameMode = if mode_js.is_undefined() || mode_js.is_null() {
        GameMode::Smart
    } else {
        serde_wasm_bindgen::from_value(mode_js)
            .map_err(|e| JsValue::from_str(&format!("invalid game mode: {e}")))?
    };

    let detection = detect_board(rgba, width, height);
    let table_sets: Vec<Vec<Tile>> = detection
        .table_sets
        .iter()
        .map(|s| s.tiles.iter().map(|t| t.tile).collect())
        .collect();
    let rack: Vec<Tile> = detection.rack_tiles.iter().map(|t| t.tile).collect();
    let advice = recommend_strategies(&table_sets, &rack, mode);

    serde_wasm_bindgen::to_value(&RecommendResponse { detection, advice })
        .map_err(|e| JsValue::from_str(&e.to_string()))
}
