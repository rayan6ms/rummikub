use crate::classify::{classify_tile_with_scratch, ClassifyScratch};
use rummikub_solver::{Color, Tile, TileSet};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct BBox {
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
}

impl BBox {
    pub fn cx(&self) -> f32 {
        self.x as f32 + self.w as f32 * 0.5
    }

    pub fn cy(&self) -> f32 {
        self.y as f32 + self.h as f32 * 0.5
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DetectedTile {
    pub tile: Tile,
    pub bbox: BBox,
    pub confidence: f32,
    pub margin: f32,
    #[serde(skip, default = "default_alternatives")]
    pub alternatives: [(Tile, f32); 2],
}

fn default_alternatives() -> [(Tile, f32); 2] {
    [
        (Tile::Joker { color: rummikub_solver::JokerColor::Black }, 0.0),
        (Tile::Joker { color: rummikub_solver::JokerColor::Black }, 0.0),
    ]
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DetectedSet {
    pub tiles: Vec<DetectedTile>,
    pub bbox: BBox,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TurnState {
    pub in_match: bool,
    pub is_my_turn: bool,
    /// True when the local player's avatar timer ring shows vivid low-time red warning.
    /// Used only to keep an already-active turn alive during the final seconds.
    #[serde(default)]
    pub is_low_time: bool,
    /// True when any opponent avatar shows the bright green active-turn ring.
    #[serde(default)]
    pub opponent_turn: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BoardDetection {
    pub width: u32,
    pub height: u32,
    pub rack_top_y: u32,
    pub in_match: bool,
    pub is_my_turn: bool,
    pub table_sets: Vec<DetectedSet>,
    pub rack_tiles: Vec<DetectedTile>,
    #[serde(default)]
    pub warnings: Vec<String>,
}

/// Fast (<0.05 ms) check for whether an active match is visible (wooden rack present),
/// whether it is currently the local player's turn (green or low-time red timer ring around
/// bottom-left avatar), and whether an opponent's green turn ring is active.
pub fn detect_turn_state(rgba: &[u8], width: u32, height: u32) -> TurnState {
    let w = width as usize;
    let h = height as usize;
    if w < 64 || h < 64 || rgba.len() < w * h * 4 {
        return TurnState {
            in_match: false,
            is_my_turn: false,
            is_low_time: false,
            opponent_turn: false,
        };
    }

    // 1. Check wooden rack presence in the bottom 25% center band (stride 2 for speed)
    let rx0 = (w as f32 * 0.22) as usize;
    let rx1 = (w as f32 * 0.78) as usize;
    let ry0 = (h as f32 * 0.76) as usize;
    let ry1 = (h as f32 * 0.99) as usize;
    let mut wood_px = 0usize;
    let mut rack_samples = 0usize;
    for y in (ry0..ry1).step_by(2) {
        let row = y * w;
        for x in (rx0..rx1).step_by(2) {
            let off = (row + x) * 4;
            if is_wood_rgb(rgba[off], rgba[off + 1], rgba[off + 2]) {
                wood_px += 1;
            }
            rack_samples += 1;
        }
    }
    let in_match = rack_samples > 0 && (wood_px as f32) / (rack_samples as f32) >= 0.08;
    if !in_match {
        return TurnState {
            in_match: false,
            is_my_turn: false,
            is_low_time: false,
            opponent_turn: false,
        };
    }

    // 2. Check bottom-left local player avatar annular perimeter (excluding center face/shirt)
    //    so green or red avatar artwork never falsely triggers turn detection.
    let stride = if w > 480 { 2 } else { 1 };
    let (my_green, my_red) = sample_avatar_ring_fractions(
        rgba,
        w,
        h,
        (0.010, 0.125, 0.765, 0.965),
        stride,
    );
    let is_my_turn = my_green >= 0.011;
    let is_low_time = my_red >= 0.012;

    // 3. Check standard opponent avatar positions (top-left, top-center, top-right, mid-left)
    //    on their outer circular perimeter for an unmistakable bright green active-turn ring.
    let opp_boxes: [(f32, f32, f32, f32); 4] = [
        (0.010, 0.125, 0.025, 0.245),
        (0.435, 0.565, 0.005, 0.215),
        (0.875, 0.990, 0.025, 0.245),
        (0.010, 0.125, 0.365, 0.595),
    ];
    let opponent_turn = !is_my_turn
        && opp_boxes.iter().any(|&roi| {
            let (g, _) = sample_avatar_ring_fractions(rgba, w, h, roi, stride);
            g >= 0.012
        });

    TurnState {
        in_match,
        is_my_turn,
        is_low_time,
        opponent_turn,
    }
}

/// Samples ONLY the outer annular perimeter band around an avatar ROI (normalized radius
/// 0.58..=1.18), ignoring the inner 58% avatar face/clothes core to prevent false triggers.
fn sample_avatar_ring_fractions(
    rgba: &[u8],
    w: usize,
    h: usize,
    roi: (f32, f32, f32, f32),
    stride: usize,
) -> (f32, f32) {
    let (x0f, x1f, y0f, y1f) = roi;
    let ax0 = ((w as f32) * x0f) as usize;
    let ax1 = ((w as f32) * x1f).min(w as f32) as usize;
    let ay0 = ((h as f32) * y0f) as usize;
    let ay1 = ((h as f32) * y1f).min(h as f32) as usize;
    let cx = ((ax0 + ax1) as f32) * 0.5;
    let cy = ((ay0 + ay1) as f32) * 0.5;
    let inv_rx = 2.0 / ((ax1.saturating_sub(ax0)).max(1) as f32);
    let inv_ry = 2.0 / ((ay1.saturating_sub(ay0)).max(1) as f32);

    let mut green_px = 0usize;
    let mut red_px = 0usize;
    let mut samples = 0usize;

    for y in (ay0..ay1).step_by(stride) {
        let dy = ((y as f32) - cy) * inv_ry;
        let dy2 = dy * dy;
        let row = y * w;
        for x in (ax0..ax1).step_by(stride) {
            let dx = ((x as f32) - cx) * inv_rx;
            let r2 = dx * dx + dy2;
            // Skip inner avatar face/clothing core (<0.58 radius) and far corners (>1.18 radius)
            if !(0.336..=1.392).contains(&r2) {
                continue;
            }
            let off = (row + x) * 4;
            let r = rgba[off] as i32;
            let g = rgba[off + 1] as i32;
            let b = rgba[off + 2] as i32;
            if g >= 145 && (g - r) >= 42 && (g - b) >= 32 {
                green_px += 1;
            } else if r >= 205 && g <= 75 && b <= 75 && (r - g) >= 135 && (r - b) >= 135 {
                red_px += 1;
            }
            samples += 1;
        }
    }
    if samples == 0 {
        return (0.0, 0.0);
    }
    let denom = samples as f32;
    ((green_px as f32) / denom, (red_px as f32) / denom)
}

/// Detect all table sets and rack tiles directly from an RGBA frame buffer.
pub fn detect_board(rgba: &[u8], width: u32, height: u32) -> BoardDetection {
    let w = width as usize;
    let h = height as usize;
    if w < 64 || h < 64 || rgba.len() < w * h * 4 {
        return BoardDetection {
            width,
            height,
            rack_top_y: height,
            in_match: false,
            is_my_turn: false,
            table_sets: Vec::new(),
            rack_tiles: Vec::new(),
            warnings: Vec::new(),
        };
    }

    let turn = detect_turn_state(rgba, width, height);

    // 1. Dynamically detect the wooden rack band near the bottom of the canvas
    //    (robust even when row 1 of the rack is 100% packed with cream tiles)
    let rack_top_y = detect_rack_top_y(rgba, w, h);

    // 2 + 3. Single-pass row-major cream tile mask + vertical column-run opening.
    //        Uses widget-aware left/right bounds (masking out left avatars and right sort/draw
    //        buttons while keeping open edge felt playable) and maintains per-column run lengths
    //        in L1 cache so thin horizontal highlights (e.g. wood rack shelf groove) are erased
    //        without a cache-thrashing column-major pass.
    let y_min = (h as f32 * 0.02) as usize;
    let y_max = (h as f32 * 0.99) as usize;
    let min_vrun = ((h as f32) * 0.016).round().max(5.0) as usize;

    let mut mask = vec![0u8; w * h];
    let mut col_run = vec![0u16; w];
    let mut prev_rx0 = w;
    let mut prev_rx1 = 0usize;

    for y in y_min..y_max {
        let (rx0, rx1) = playable_row_x_bounds(y, w, h);
        // Flush any columns that just moved outside the playable x-span on widget transitions
        if prev_rx0 < rx0 {
            for x in prev_rx0..rx0.min(prev_rx1) {
                let run = col_run[x] as usize;
                if run > 0 {
                    if run < min_vrun {
                        for k in 1..=run {
                            mask[(y - k) * w + x] = 0;
                        }
                    }
                    col_run[x] = 0;
                }
            }
        }
        if prev_rx1 > rx1 {
            for x in rx1.max(prev_rx0)..prev_rx1 {
                let run = col_run[x] as usize;
                if run > 0 {
                    if run < min_vrun {
                        for k in 1..=run {
                            mask[(y - k) * w + x] = 0;
                        }
                    }
                    col_run[x] = 0;
                }
            }
        }
        prev_rx0 = rx0;
        prev_rx1 = rx1;

        let row = y * w;
        for x in rx0..rx1 {
            let off = (row + x) * 4;
            if is_cream_tile_rgb(rgba[off], rgba[off + 1], rgba[off + 2]) {
                mask[row + x] = 1;
                col_run[x] = col_run[x].saturating_add(1);
            } else {
                let run = col_run[x] as usize;
                if run > 0 {
                    if run < min_vrun {
                        for k in 1..=run {
                            mask[(y - k) * w + x] = 0;
                        }
                    }
                    col_run[x] = 0;
                }
            }
        }
    }
    // Flush trailing short vertical runs at y_max
    for (x, &run_u16) in col_run.iter().enumerate() {
        let run = run_u16 as usize;
        if run > 0 && run < min_vrun {
            for k in 1..=run {
                mask[(y_max - k) * w + x] = 0;
            }
        }
    }

    // 4. Connected components via scanline horizontal-run union-find (4-connected).
    //    Bit-for-bit identical bounding boxes and areas to pixel flood-fill, with ~40× fewer
    //    elements and sequential memory access.
    let min_tile_h = ((h as f32) * 0.042).max(18.0) as u32;
    let max_single_h = ((h as f32) * 0.165).max(58.0) as u32;
    let max_blob_h = ((h as f32) * 0.34).max(120.0) as u32;
    let min_tile_w = ((min_tile_h as f32) * 0.45) as u32;

    let raw_boxes = connected_components_runs(
        &mask,
        w,
        h,
        y_min,
        y_max,
        min_tile_w,
        min_tile_h,
        max_blob_h,
    );

    // 5a. Measure live single-tile height & aspect ratio separately for table vs rack
    //     so larger rack tiles never skew table strip counts or multi-row thresholds.
    let mut table_single_h: Vec<f32> = Vec::new();
    let mut table_strip_h: Vec<f32> = Vec::new();
    let mut table_single_r: Vec<f32> = Vec::new();
    let mut rack_single_h: Vec<f32> = Vec::new();
    let mut rack_single_r: Vec<f32> = Vec::new();

    for &(b, _) in &raw_boxes {
        let r = (b.w as f32) / (b.h as f32);
        let is_rack = (b.y + b.h / 2) >= rack_top_y;
        if b.h <= max_single_h && (0.52..=0.95).contains(&r) {
            if is_rack {
                rack_single_h.push(b.h as f32);
                rack_single_r.push(r);
            } else {
                table_single_h.push(b.h as f32);
                table_single_r.push(r);
            }
        } else if !is_rack && b.h <= max_single_h && r >= 1.3 {
            table_strip_h.push(b.h as f32);
        }
    }

    let table_row_h = if table_single_h.len() >= 3 {
        median_f32(table_single_h).max(20.0)
    } else if !table_single_h.is_empty() || !table_strip_h.is_empty() {
        table_single_h.extend(table_strip_h);
        median_f32(table_single_h).max(20.0)
    } else {
        ((h as f32) * 0.105).max(28.0)
    };
    let table_aspect = if table_single_r.len() >= 3 {
        median_f32(table_single_r).clamp(0.62, 0.76)
    } else {
        0.68
    };
    let rack_row_h = if rack_single_h.len() >= 2 {
        median_f32(rack_single_h).max(24.0)
    } else {
        ((h as f32) * 0.125).max(36.0)
    };
    let rack_aspect = if rack_single_r.len() >= 2 {
        median_f32(rack_single_r).clamp(0.62, 0.76)
    } else {
        0.68
    };
    let table_max_single_h = (table_row_h * 1.48).min(max_single_h as f32) as u32;
    let rack_max_single_h = (rack_row_h * 1.48).min(max_single_h as f32) as u32;

    // Split vertically stacked multi-row blobs (e.g. 2-6 rows touching on a dense zoomed-out table)
    // and re-trim each horizontal slice against the cream mask so staggered/unequal-width sets
    // (e.g. a 3-tile set touching a 6-tile set vertically) never inherit phantom felt width.
    let mut row_boxes: Vec<BBox> = Vec::with_capacity(raw_boxes.len() + 8);
    for (bbox, _) in raw_boxes {
        let is_rack = (bbox.y + bbox.h / 2) >= rack_top_y;
        let (eff_max_h, row_h) = if is_rack {
            (rack_max_single_h, rack_row_h)
        } else {
            (table_max_single_h, table_row_h)
        };
        if bbox.h > eff_max_h {
            let rows = ((bbox.h as f32) / row_h).round().clamp(2.0, 6.0) as u32;
            let vsplits = find_vertical_splits(rgba, width, bbox, rows);
            for i in 0..rows as usize {
                let sy0 = vsplits[i];
                let sy1 = vsplits[i + 1];
                if sy1 > sy0 + min_tile_h / 2 {
                    extract_row_slice_boxes(
                        &mask,
                        w,
                        bbox.x,
                        bbox.x + bbox.w,
                        sy0,
                        sy1,
                        min_tile_w,
                        min_tile_h,
                        &mut row_boxes,
                    );
                }
            }
        } else {
            row_boxes.push(bbox);
        }
    }

    // 5b. Split horizontally merged multi-tile strips into individual tile boxes
    let mut tile_boxes: Vec<BBox> = Vec::with_capacity(row_boxes.len() + 16);
    for bbox in row_boxes {
        let ratio = (bbox.w as f32) / (bbox.h as f32);
        if ratio < 0.45 {
            continue;
        }
        if ratio <= 0.98 {
            tile_boxes.push(bbox);
        } else {
            // Multiple tiles touching horizontally (e.g. 2..13 tiles in a run)
            let is_rack = (bbox.y + bbox.h / 2) >= rack_top_y;
            let aspect = if is_rack { rack_aspect } else { table_aspect };
            let splits = split_horizontal_strip(rgba, width, bbox, aspect);
            for pair in splits.windows(2) {
                let (sx0, sx1) = (pair[0], pair[1]);
                if sx1 > sx0 + 8 {
                    tile_boxes.push(BBox {
                        x: sx0,
                        y: bbox.y,
                        w: sx1 - sx0,
                        h: bbox.h,
                    });
                }
            }
        }
    }

    // 6. Classify each tile box using one reusable scratch buffer (zero per-tile allocations)
    let mut table_tiles: Vec<DetectedTile> = Vec::new();
    let mut rack_tiles: Vec<DetectedTile> = Vec::new();
    let mut scratch = ClassifyScratch::default();

    for bbox in tile_boxes {
        let Some(cls) =
            classify_tile_with_scratch(rgba, width, bbox.x, bbox.y, bbox.w, bbox.h, &mut scratch)
        else {
            continue;
        };
        // Reject low-confidence false positives (non-tile cream UI elements).
        // Thin-line Jokers drop in raw NCC at smaller scales while keeping huge margins (>0.30).
        let accepted = match cls.tile {
            Tile::Joker { .. } => cls.confidence >= 0.48 && cls.margin >= 0.16,
            Tile::Number { .. } => {
                cls.confidence >= 0.62 || (cls.confidence >= 0.52 && cls.margin >= 0.10)
            }
        };
        if !accepted {
            continue;
        }
        let det = DetectedTile {
            tile: cls.tile,
            bbox,
            confidence: cls.confidence,
            margin: cls.margin,
            alternatives: cls.alternatives,
        };
        if (bbox.y + bbox.h / 2) >= rack_top_y {
            rack_tiles.push(det);
        } else {
            table_tiles.push(det);
        }
    }

    // 7. Group table tiles into rows and horizontal sets; sort rack tiles by row & x
    let mut table_sets = group_table_sets(table_tiles);
    sort_tiles_reading_order(&mut rack_tiles);

    // 8. Grammar-based auto-healing on table sets:
    //    Every completed set on the table obeys Rummikub grammar, so if a single tile
    //    had a close runner-up glyph (e.g. 6 vs 8) that makes the set valid, heal it automatically.
    let warnings = heal_and_validate_table_sets(&mut table_sets, &rack_tiles);

    BoardDetection {
        width,
        height,
        rack_top_y,
        in_match: turn.in_match,
        is_my_turn: turn.is_my_turn,
        table_sets,
        rack_tiles,
        warnings,
    }
}

/// Widget-aware horizontal playable bounds for row `y`: excludes left opponent/local avatars
/// and right collapse/sort/draw buttons while keeping open left/right felt strips playable.
#[inline]
fn playable_row_x_bounds(y: usize, w: usize, h: usize) -> (usize, usize) {
    let yn = (y * 1000) / h.max(1);
    let left_widget = yn < 255 || (360..600).contains(&yn) || yn >= 735;
    let right_widget = yn < 90 || (220..545).contains(&yn) || yn >= 585;

    let x0 = if left_widget {
        (w * 115) / 1000
    } else {
        (w * 30) / 1000
    };
    let x1 = if right_widget {
        (w * 885) / 1000
    } else {
        (w * 965) / 1000
    };
    (x0.min(w), x1.min(w))
}

#[derive(Clone, Copy)]
struct ScanRun {
    x0: u32,
    x1: u32,
    node: u32,
}

struct CompNode {
    parent: u32,
    bx0: u32,
    bx1: u32,
    by0: u32,
    by1: u32,
    area: u32,
}

#[inline]
fn uf_find(nodes: &mut [CompNode], mut x: u32) -> u32 {
    while nodes[x as usize].parent != x {
        let p = nodes[x as usize].parent;
        let gp = nodes[p as usize].parent;
        nodes[x as usize].parent = gp;
        x = gp;
    }
    x
}

#[inline]
fn uf_union(nodes: &mut [CompNode], a: u32, b: u32) -> u32 {
    let ra = uf_find(nodes, a);
    let rb = uf_find(nodes, b);
    if ra == rb {
        return ra;
    }
    let (keep, drop) = if ra < rb { (ra, rb) } else { (rb, ra) };
    let d_bx0 = nodes[drop as usize].bx0;
    let d_bx1 = nodes[drop as usize].bx1;
    let d_by0 = nodes[drop as usize].by0;
    let d_by1 = nodes[drop as usize].by1;
    let d_area = nodes[drop as usize].area;

    let k = &mut nodes[keep as usize];
    k.bx0 = k.bx0.min(d_bx0);
    k.bx1 = k.bx1.max(d_bx1);
    k.by0 = k.by0.min(d_by0);
    k.by1 = k.by1.max(d_by1);
    k.area = k.area.saturating_add(d_area);
    nodes[drop as usize].parent = keep;
    keep
}

/// 4-connected component extraction via horizontal scanline runs + union-find.
#[allow(clippy::too_many_arguments)]
fn connected_components_runs(
    mask: &[u8],
    w: usize,
    h: usize,
    y_min: usize,
    y_max: usize,
    min_tile_w: u32,
    min_tile_h: u32,
    max_blob_h: u32,
) -> Vec<(BBox, usize)> {
    let mut nodes: Vec<CompNode> = Vec::with_capacity(2048);
    let mut prev_runs: Vec<ScanRun> = Vec::with_capacity(64);
    let mut cur_runs: Vec<ScanRun> = Vec::with_capacity(64);

    for y in y_min..y_max {
        cur_runs.clear();
        let (rx0, rx1) = playable_row_x_bounds(y, w, h);
        let row = y * w;
        let mut x = rx0;
        let mut p = 0usize;

        while x < rx1 {
            if mask[row + x] == 0 {
                x += 1;
                continue;
            }
            let start = x;
            x += 1;
            while x < rx1 && mask[row + x] != 0 {
                x += 1;
            }
            let x0 = start as u32;
            let x1 = x as u32;
            let y32 = y as u32;

            // Advance `p` past previous-row runs strictly to the left of `x0`
            while p < prev_runs.len() && prev_runs[p].x1 <= x0 {
                p += 1;
            }

            // Merge with all overlapping runs on row `y - 1` (4-connected: px0 < x1 && px1 > x0)
            let mut root: Option<u32> = None;
            let mut q = p;
            while q < prev_runs.len() && prev_runs[q].x0 < x1 {
                let pr_root = uf_find(&mut nodes, prev_runs[q].node);
                root = Some(match root {
                    None => pr_root,
                    Some(r) => uf_union(&mut nodes, r, pr_root),
                });
                if prev_runs[q].x1 <= x1 {
                    p = q + 1;
                }
                q += 1;
            }

            let node_id = if let Some(r) = root {
                let n = &mut nodes[r as usize];
                n.bx0 = n.bx0.min(x0);
                n.bx1 = n.bx1.max(x1 - 1);
                n.by1 = n.by1.max(y32);
                n.area = n.area.saturating_add(x1 - x0);
                r
            } else {
                let id = nodes.len() as u32;
                nodes.push(CompNode {
                    parent: id,
                    bx0: x0,
                    bx1: x1 - 1,
                    by0: y32,
                    by1: y32,
                    area: x1 - x0,
                });
                id
            };

            cur_runs.push(ScanRun {
                x0,
                x1,
                node: node_id,
            });
        }

        std::mem::swap(&mut prev_runs, &mut cur_runs);
    }

    let mut raw_boxes: Vec<(BBox, usize)> = Vec::with_capacity(96);
    for (idx, n) in nodes.iter().enumerate() {
        if n.parent as usize != idx {
            continue;
        }
        let bw = n.bx1 - n.bx0 + 1;
        let bh = n.by1 - n.by0 + 1;
        if bh < min_tile_h || bh > max_blob_h || bw < min_tile_w {
            continue;
        }
        let area = n.area as usize;
        let fill = (area as f32) / ((bw as f32) * (bh as f32));
        if fill < 0.35 {
            continue;
        }
        raw_boxes.push((
            BBox {
                x: n.bx0,
                y: n.by0,
                w: bw,
                h: bh,
            },
            area,
        ));
    }
    raw_boxes
}

#[inline]
fn is_wood_rgb(r: u8, g: u8, b: u8) -> bool {
    let (ri, gi, bi) = (r as i32, g as i32, b as i32);
    (135..=245).contains(&ri)
        && (95..=210).contains(&gi)
        && (60..=165).contains(&bi)
        && (ri - bi) >= 42
        && (ri - gi) >= 12
}

#[inline]
fn is_cream_tile_rgb(r: u8, g: u8, b: u8) -> bool {
    let mx = r.max(g).max(b);
    let mn = r.min(g).min(b);
    mx >= 160 && mn >= 132 && (mx - mn) <= 55 && !is_wood_rgb(r, g, b)
}

#[inline]
fn is_blue_felt_rgb(r: u8, g: u8, b: u8) -> bool {
    let (ri, gi, bi) = (r as i32, g as i32, b as i32);
    bi >= 55 && (bi - ri) >= 32 && (bi - gi) >= 10
}

/// Detect the Y coordinate where the wooden tile rack starts (bottom ~28% of canvas).
///
/// Works reliably even when row 1 of the rack is 100% packed wall-to-wall with 14+ tiles
/// by anchoring on the bottom wooden shelf and scanning upward across wood+tile rows
/// until hitting the blue table felt gap above the rack.
fn detect_rack_top_y(rgba: &[u8], w: usize, h: usize) -> u32 {
    let x0 = (w as f32 * 0.23) as usize;
    let x1 = (w as f32 * 0.77) as usize;
    let y_min_scan = (h as f32 * 0.60) as usize;
    let span = (x1 - x0).max(1) as f32;

    // Step 1: find the lowest row containing warm wood (bottom rack shelf lip)
    let mut bottom_wood_y: Option<usize> = None;
    for y in (y_min_scan..h).rev() {
        let row = y * w;
        let mut wood_px = 0usize;
        for x in x0..x1 {
            let off = (row + x) * 4;
            if is_wood_rgb(rgba[off], rgba[off + 1], rgba[off + 2]) {
                wood_px += 1;
            }
        }
        if (wood_px as f32) / span >= 0.20 {
            bottom_wood_y = Some(y);
            break;
        }
    }

    let Some(mut cur_y) = bottom_wood_y else {
        return ((h as f32) * 0.74).round() as u32;
    };

    // Step 2: scan upward from bottom_wood_y while each row belongs to the rack
    // (predominantly wood + rack tiles, with almost no blue table felt)
    let mut top_rack_y = cur_y;
    let mut consecutive_blue = 0usize;

    while cur_y > y_min_scan {
        let row = cur_y * w;
        let mut rack_or_tile = 0usize;
        let mut blue_px = 0usize;
        for x in x0..x1 {
            let off = (row + x) * 4;
            let (r, g, b) = (rgba[off], rgba[off + 1], rgba[off + 2]);
            if is_blue_felt_rgb(r, g, b) {
                blue_px += 1;
            } else if is_wood_rgb(r, g, b) || is_cream_tile_rgb(r, g, b) {
                rack_or_tile += 1;
            }
        }
        let blue_frac = (blue_px as f32) / span;
        let rack_frac = (rack_or_tile as f32) / span;

        if blue_frac >= 0.22 {
            consecutive_blue += 1;
            if consecutive_blue >= 3 {
                break;
            }
        } else if rack_frac >= 0.55 {
            consecutive_blue = 0;
            top_rack_y = cur_y;
        }
        cur_y -= 1;
    }

    // Clamp inside plausible rack top band [0.66H .. 0.80H] and give a small margin
    // for tiles sitting slightly proud of the top wood lip
    let margin = ((h as f32) * 0.025).round() as usize;
    let lo = (h as f32 * 0.66) as usize;
    let hi = (h as f32 * 0.80) as usize;
    top_rack_y.saturating_sub(margin).clamp(lo, hi) as u32
}

/// Mean luminance along a candidate vertical seam column using ONLY the ink-free bottom
/// tile body (~68%–95% of height) and thin top rim, so dark vertical digit strokes never
/// pull seam cuts into the middle of digits.
fn column_seam_luma(rgba: &[u8], img_w: u32, bbox: BBox, cx: u32) -> f32 {
    let w = img_w as usize;
    let x = cx as usize;
    let top_y0 = bbox.y + 1;
    let top_y1 = (bbox.y + ((bbox.h as f32) * 0.06).round().max(2.0) as u32)
        .min(bbox.y + bbox.h.saturating_sub(1));
    let bot_y0 = (bbox.y + ((bbox.h as f32) * 0.68).floor() as u32).max(top_y1);
    let bot_y1 = (bbox.y + bbox.h).saturating_sub(2).max(bot_y0 + 1);

    let mut sum = 0.0f32;
    let mut count = 0usize;
    for cy in (top_y0..top_y1).chain(bot_y0..bot_y1) {
        let off = ((cy as usize) * w + x) * 4;
        if off + 2 < rgba.len() {
            sum += 0.299 * (rgba[off] as f32)
                + 0.587 * (rgba[off + 1] as f32)
                + 0.114 * (rgba[off + 2] as f32);
            count += 1;
        }
    }
    if count == 0 {
        255.0
    } else {
        sum / (count as f32)
    }
}

/// Find exact seam x-coordinates dividing a merged horizontal strip of `count` tiles,
/// returning `(splits, mean_seam_luma)`.
fn find_strip_splits(rgba: &[u8], img_w: u32, bbox: BBox, count: u32) -> (Vec<u32>, f32) {
    let mut splits = Vec::with_capacity(count as usize + 1);
    splits.push(bbox.x);
    let step = (bbox.w as f32) / (count as f32);
    let search_rad = (step * 0.14).round().max(2.0) as i32;
    let mut seam_luma_sum = 0.0f32;

    for i in 1..count {
        let nominal = (bbox.x as f32 + step * (i as f32)).round() as i32;
        let mut best_x = nominal;
        let mut lowest_luma = f32::INFINITY;

        let lo = (nominal - search_rad).max(bbox.x as i32 + 2);
        let hi = (nominal + search_rad).min((bbox.x + bbox.w) as i32 - 2);
        for cx in lo..=hi {
            let luma = column_seam_luma(rgba, img_w, bbox, cx as u32);
            if luma < lowest_luma {
                lowest_luma = luma;
                best_x = cx;
            }
        }
        seam_luma_sum += lowest_luma;
        splits.push(best_x as u32);
    }
    splits.push(bbox.x + bbox.w);
    let mean_luma = if count > 1 {
        seam_luma_sum / ((count - 1) as f32)
    } else {
        255.0
    };
    (splits, mean_luma)
}

/// Estimate tile count and find split seams for a horizontally merged strip.
/// On long strips (>=5 tiles) or borderline aspect ratios, verifies `count ± 1` against
/// seam darkness so slight aspect-ratio drift never causes an off-by-one phase shift.
fn split_horizontal_strip(rgba: &[u8], img_w: u32, bbox: BBox, tile_aspect: f32) -> Vec<u32> {
    let approx_tile_w = (bbox.h as f32) * tile_aspect;
    let approx_count = (bbox.w as f32) / approx_tile_w;
    let base_count = approx_count.round().max(2.0) as u32;

    if approx_count < 4.5 && (approx_count - approx_count.round()).abs() < 0.28 {
        return find_strip_splits(rgba, img_w, bbox, base_count).0;
    }

    let lo_c = base_count.saturating_sub(1).max(2);
    let hi_c = base_count + 1;
    let mut best_splits: Option<Vec<u32>> = None;
    let mut best_cost = f32::INFINITY;

    for c in lo_c..=hi_c {
        let implied_aspect = (bbox.w as f32) / ((c as f32) * (bbox.h as f32));
        if !(0.56..=0.82).contains(&implied_aspect) {
            continue;
        }
        let (splits, mean_seam_luma) = find_strip_splits(rgba, img_w, bbox, c);
        // Gentle aspect prior (6 luma pts per tile away from nominal) vs ~25-60 luma contrast on real seams
        let cost = mean_seam_luma + (c as f32 - approx_count).abs() * 6.0;
        if cost < best_cost {
            best_cost = cost;
            best_splits = Some(splits);
        }
    }

    best_splits.unwrap_or_else(|| find_strip_splits(rgba, img_w, bbox, base_count).0)
}

fn median_f32(mut vals: Vec<f32>) -> f32 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(f32::total_cmp);
    vals[vals.len() / 2]
}

fn assign_rows_and_sort(tiles: &mut [DetectedTile]) -> (Vec<usize>, f32, f32) {
    if tiles.is_empty() {
        return (Vec::new(), 16.0, 20.0);
    }
    let med_w = median_f32(tiles.iter().map(|t| t.bbox.w as f32).collect()).max(16.0);
    let med_h = median_f32(tiles.iter().map(|t| t.bbox.h as f32).collect()).max(20.0);
    if tiles.len() == 1 {
        return (vec![0], med_w, med_h);
    }
    let row_tol = med_h * 0.46;

    // Sort by y first, assign row indices, then sort by (row, x)
    tiles.sort_by(|a, b| a.bbox.cy().total_cmp(&b.bbox.cy()));
    let mut row_ids = vec![0usize; tiles.len()];
    let mut row_anchor_y = tiles[0].bbox.cy();
    let mut cur_row = 0usize;
    for i in 1..tiles.len() {
        if (tiles[i].bbox.cy() - row_anchor_y).abs() > row_tol {
            cur_row += 1;
            row_anchor_y = tiles[i].bbox.cy();
        }
        row_ids[i] = cur_row;
    }
    let mut indexed: Vec<(usize, DetectedTile)> = row_ids
        .into_iter()
        .zip(tiles.iter().cloned())
        .collect();
    indexed.sort_by(|(ra, a), (rb, b)| ra.cmp(rb).then_with(|| a.bbox.x.cmp(&b.bbox.x)));
    let mut sorted_rows = Vec::with_capacity(indexed.len());
    for (dst, (r, src)) in tiles.iter_mut().zip(indexed) {
        sorted_rows.push(r);
        *dst = src;
    }
    (sorted_rows, med_w, med_h)
}

fn sort_tiles_reading_order(tiles: &mut [DetectedTile]) {
    let _ = assign_rows_and_sort(tiles);
}

fn group_table_sets(mut tiles: Vec<DetectedTile>) -> Vec<DetectedSet> {
    if tiles.is_empty() {
        return Vec::new();
    }
    let (row_ids, med_w, med_h) = assign_rows_and_sort(&mut tiles);
    let row_tol = med_h * 0.46;
    let gap_thresh = med_w * 0.42;

    let mut sets: Vec<DetectedSet> = Vec::new();
    let mut cur: Vec<DetectedTile> = Vec::new();
    let mut cur_row: Option<usize> = None;

    for (tile, row_id) in tiles.into_iter().zip(row_ids) {
        let start_new = if let (Some(prev), Some(prev_row)) = (cur.last(), cur_row) {
            let dy = (tile.bbox.cy() - prev.bbox.cy()).abs();
            let gap = (tile.bbox.x as f32) - ((prev.bbox.x + prev.bbox.w) as f32);
            row_id != prev_row || dy > row_tol || gap > gap_thresh || gap < -(med_w * 0.5)
        } else {
            false
        };

        if start_new && !cur.is_empty() {
            let bbox = union_bbox(&cur);
            sets.push(DetectedSet {
                tiles: std::mem::take(&mut cur),
                bbox,
            });
        }
        cur_row = Some(row_id);
        cur.push(tile);
    }

    if !cur.is_empty() {
        let bbox = union_bbox(&cur);
        sets.push(DetectedSet { tiles: cur, bbox });
    }

    sets
}

fn union_bbox(tiles: &[DetectedTile]) -> BBox {
    let mut x0 = u32::MAX;
    let mut y0 = u32::MAX;
    let mut x1 = 0u32;
    let mut y1 = 0u32;
    for t in tiles {
        x0 = x0.min(t.bbox.x);
        y0 = y0.min(t.bbox.y);
        x1 = x1.max(t.bbox.x + t.bbox.w);
        y1 = y1.max(t.bbox.y + t.bbox.h);
    }
    BBox {
        x: x0,
        y: y0,
        w: x1.saturating_sub(x0),
        h: y1.saturating_sub(y0),
    }
}

/// Extract tight horizontal tile-strip bounding boxes from a single vertically-sliced row
/// band `[sy0..sy1)` using the already-computed cream `mask`. Handles staggered or unequal-width
/// sets that touched vertically (including multiple separate sets on the same row slice).
#[allow(clippy::too_many_arguments)]
fn extract_row_slice_boxes(
    mask: &[u8],
    img_w: usize,
    x0: u32,
    x1: u32,
    sy0: u32,
    sy1: u32,
    min_tile_w: u32,
    min_tile_h: u32,
    out: &mut Vec<BBox>,
) {
    let slice_h = sy1.saturating_sub(sy0) as usize;
    let span_w = x1.saturating_sub(x0) as usize;
    if slice_h == 0 || span_w == 0 {
        return;
    }

    // Inside any real tile (even through the thickest vertical stroke of a double-digit
    // glyph like 10/12/13), the lower tile body + top rim stay >=14% cream, while blue
    // felt gaps between distinct sets drop to ~0% cream.
    let col_thresh = ((slice_h as f32) * 0.14).ceil().max(3.0) as usize;
    let mut active = vec![false; span_w];
    for (dx, slot) in active.iter_mut().enumerate() {
        let x = x0 as usize + dx;
        let mut cream = 0usize;
        for y in (sy0 as usize)..(sy1 as usize) {
            if mask[y * img_w + x] != 0 {
                cream += 1;
            }
        }
        *slot = cream >= col_thresh;
    }

    // Bridge tiny 1-2px vertical dips (e.g. a narrow dark seam between adjacent tiles)
    // while keeping genuine felt gaps between separate sets cleanly split.
    let mut i = 0usize;
    while i < span_w {
        if !active[i] {
            i += 1;
            continue;
        }
        let mut j = i;
        while j < span_w && active[j] {
            j += 1;
        }
        if j + 1 < span_w && active[j + 1] {
            active[j] = true;
        } else if j + 2 < span_w && active[j + 2] {
            active[j] = true;
            active[j + 1] = true;
        }
        i = j;
    }

    let mut cur = 0usize;
    while cur < span_w {
        if !active[cur] {
            cur += 1;
            continue;
        }
        let start = cur;
        while cur < span_w && active[cur] {
            cur += 1;
        }
        let bw = (cur - start) as u32;
        if bw < min_tile_w {
            continue;
        }
        let bx = x0 + start as u32;
        let bx1 = bx + bw;

        // Tighten vertical bounds within [sy0..sy1) to rows with cream inside [bx..bx1)
        let row_thresh = ((bw as f32) * 0.25).ceil().max(2.0) as usize;
        let mut ty0 = sy0;
        while ty0 < sy1 {
            let row = (ty0 as usize) * img_w;
            let cnt = ((bx as usize)..(bx1 as usize))
                .filter(|&x| mask[row + x] != 0)
                .count();
            if cnt >= row_thresh {
                break;
            }
            ty0 += 1;
        }
        let mut ty1 = sy1;
        while ty1 > ty0 {
            let row = ((ty1 - 1) as usize) * img_w;
            let cnt = ((bx as usize)..(bx1 as usize))
                .filter(|&x| mask[row + x] != 0)
                .count();
            if cnt >= row_thresh {
                break;
            }
            ty1 -= 1;
        }

        let bh = ty1.saturating_sub(ty0);
        if bh >= min_tile_h {
            out.push(BBox {
                x: bx,
                y: ty0,
                w: bw,
                h: bh,
            });
        }
    }
}

/// Find horizontal seam y-coordinates dividing vertically stacked tile rows.
fn find_vertical_splits(rgba: &[u8], img_w: u32, bbox: BBox, rows: u32) -> Vec<u32> {
    let mut splits = Vec::with_capacity(rows as usize + 1);
    splits.push(bbox.y);
    let step = (bbox.h as f32) / (rows as f32);
    let search_rad = (step * 0.16).round().max(2.0) as i32;

    for i in 1..rows {
        let nominal = (bbox.y as f32 + step * (i as f32)).round() as i32;
        let mut best_y = nominal;
        let mut lowest_luma = f32::INFINITY;

        let lo = (nominal - search_rad).max(bbox.y as i32 + 2);
        let hi = (nominal + search_rad).min((bbox.y + bbox.h) as i32 - 2);
        for cy in lo..=hi {
            let mut sum = 0.0f32;
            let row_off = (cy as usize) * (img_w as usize);
            for cx in (bbox.x + 2)..(bbox.x + bbox.w - 2) {
                let off = (row_off + (cx as usize)) * 4;
                let luma = 0.299 * (rgba[off] as f32)
                    + 0.587 * (rgba[off + 1] as f32)
                    + 0.114 * (rgba[off + 2] as f32);
                sum += luma;
            }
            if sum < lowest_luma {
                lowest_luma = sum;
                best_y = cy;
            }
        }
        splits.push(best_y as u32);
    }
    splits.push(bbox.y + bbox.h);
    splits
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SpatialOrder {
    Group,
    AscendingRun,
    DescendingRun,
}

impl SpatialOrder {
    fn bonus(self) -> f32 {
        match self {
            SpatialOrder::AscendingRun => 0.10,
            SpatialOrder::Group => 0.08,
            SpatialOrder::DescendingRun => 0.0,
        }
    }
}

/// Validates a set AND verifies that runs respect physical left-to-right monotonic order
/// (e.g. `[6, 7, 8]` or `[6, *, 8]` ascending; rejects scrambled runs like `[7, 6, 8]`).
fn spatial_set_order(tiles: &[Tile]) -> Option<SpatialOrder> {
    let set = TileSet::try_from_tiles(tiles)?;
    match set {
        TileSet::Group { .. } => Some(SpatialOrder::Group),
        TileSet::Run { .. } => {
            let mut asc_ok = true;
            let mut desc_ok = true;
            let mut prev: Option<(usize, i32)> = None;
            for (idx, &t) in tiles.iter().enumerate() {
                if let Tile::Number { value, .. } = t {
                    let v = value as i32;
                    if let Some((pi, pv)) = prev {
                        let di = (idx - pi) as i32;
                        if v - pv != di {
                            asc_ok = false;
                        }
                        if pv - v != di {
                            desc_ok = false;
                        }
                    }
                    prev = Some((idx, v));
                }
            }
            if asc_ok {
                Some(SpatialOrder::AscendingRun)
            } else if desc_ok {
                Some(SpatialOrder::DescendingRun)
            } else {
                None
            }
        }
    }
}

#[inline]
fn same_deck_bucket(a: Tile, b: Tile) -> bool {
    match (a, b) {
        (Tile::Joker { .. }, Tile::Joker { .. }) => true,
        _ => a == b,
    }
}

/// Auto-heal glyph and close-hue ambiguities on table sets using Rummikub set grammar,
/// spatial run ordering, and global 2-copy deck constraints, and return user-facing
/// warnings for any remaining invalid sets or deck overflows (>2 copies).
fn heal_and_validate_table_sets(
    table_sets: &mut [DetectedSet],
    rack_tiles: &[DetectedTile],
) -> Vec<String> {
    let mut warnings = Vec::new();
    let mut invalid_count = 0usize;

    // Precompute global deck counts across table + rack so healing never creates >2 copies
    let mut counts = [[0u8; 4]; 13];
    let mut jokers = 0u8;
    let add_count = |tile: Tile, counts: &mut [[u8; 4]; 13], jokers: &mut u8| match tile {
        Tile::Number { color, value } if (1..=13).contains(&value) => {
            counts[(value - 1) as usize][color as usize] =
                counts[(value - 1) as usize][color as usize].saturating_add(1);
        }
        Tile::Joker { .. } => {
            *jokers = jokers.saturating_add(1);
        }
        _ => {}
    };
    let sub_count = |tile: Tile, counts: &mut [[u8; 4]; 13], jokers: &mut u8| match tile {
        Tile::Number { color, value } if (1..=13).contains(&value) => {
            counts[(value - 1) as usize][color as usize] =
                counts[(value - 1) as usize][color as usize].saturating_sub(1);
        }
        Tile::Joker { .. } => {
            *jokers = jokers.saturating_sub(1);
        }
        _ => {}
    };
    let current_count = |tile: Tile, counts: &[[u8; 4]; 13], jokers: u8| -> u8 {
        match tile {
            Tile::Number { color, value } if (1..=13).contains(&value) => {
                counts[(value - 1) as usize][color as usize]
            }
            Tile::Joker { .. } => jokers,
            _ => 0,
        }
    };

    for dt in table_sets
        .iter()
        .flat_map(|s| s.tiles.iter())
        .chain(rack_tiles.iter())
    {
        add_count(dt.tile, &mut counts, &mut jokers);
    }

    for set in table_sets.iter_mut() {
        let raw: Vec<Tile> = set.tiles.iter().map(|t| t.tile).collect();
        if spatial_set_order(&raw).is_some() {
            continue;
        }

        // 1. Try substituting any single tile with its 2nd or 3rd NCC template candidate.
        //    Score by confidence DROP (smallest override cost) + spatial run order preference
        //    so healing fixes genuinely ambiguous tiles instead of corrupting confident ones.
        let mut best_single: Option<(usize, Tile, f32, f32)> = None;
        for (pos, dt) in set.tiles.iter().enumerate() {
            for &(alt_tile, alt_conf) in &dt.alternatives {
                if alt_conf < 0.62 {
                    continue;
                }
                if !same_deck_bucket(dt.tile, alt_tile)
                    && current_count(alt_tile, &counts, jokers) >= 2
                {
                    continue;
                }
                let mut trial = raw.clone();
                trial[pos] = alt_tile;
                if let Some(order) = spatial_set_order(&trial) {
                    let drop = (dt.confidence - alt_conf).max(0.0);
                    let overflow_bonus = if current_count(dt.tile, &counts, jokers) > 2 {
                        0.08
                    } else {
                        0.0
                    };
                    let score = -drop + 0.15 * alt_conf + order.bonus() + overflow_bonus;
                    let take = match best_single {
                        None => true,
                        Some((_, _, _, best_sc)) => score > best_sc,
                    };
                    if take {
                        best_single = Some((pos, alt_tile, alt_conf, score));
                    }
                }
            }
        }

        if let Some((pos, healed_tile, healed_conf, _)) = best_single {
            let prev_tile = set.tiles[pos].tile;
            sub_count(prev_tile, &mut counts, &mut jokers);
            add_count(healed_tile, &mut counts, &mut jokers);
            set.tiles[pos].tile = healed_tile;
            set.tiles[pos].confidence = healed_conf;
            set.tiles[pos].margin = 0.0;
            continue;
        }

        // 2. Try a single close-hue color misread (Red <-> Yellow, Black <-> Blue)
        //    for BOTH Runs and Groups, preferring the lowest-confidence or overflowing tile.
        let mut best_color_fix: Option<(usize, Tile, f32, f32)> = None;
        if raw.len() >= 3 {
            for (pos, dt) in set.tiles.iter().enumerate() {
                let Tile::Number { color, value } = dt.tile else {
                    continue;
                };
                let alt_color = match color {
                    Color::Red => Color::Yellow,
                    Color::Yellow => Color::Red,
                    Color::Black => Color::Blue,
                    Color::Blue => Color::Black,
                };
                let alt_tile = Tile::Number {
                    color: alt_color,
                    value,
                };
                if current_count(alt_tile, &counts, jokers) >= 2 {
                    continue;
                }
                let mut trial = raw.clone();
                trial[pos] = alt_tile;
                if let Some(order) = spatial_set_order(&trial) {
                    let overflow_bonus = if current_count(dt.tile, &counts, jokers) > 2 {
                        0.20
                    } else {
                        0.0
                    };
                    let score = -dt.confidence + order.bonus() + overflow_bonus;
                    let take = match best_color_fix {
                        None => true,
                        Some((_, _, _, best_sc)) => score > best_sc,
                    };
                    if take {
                        best_color_fix = Some((
                            pos,
                            alt_tile,
                            (dt.confidence * 0.92).max(0.70),
                            score,
                        ));
                    }
                }
            }
        }

        if let Some((pos, healed_tile, healed_conf, _)) = best_color_fix {
            let prev_tile = set.tiles[pos].tile;
            sub_count(prev_tile, &mut counts, &mut jokers);
            add_count(healed_tile, &mut counts, &mut jokers);
            set.tiles[pos].tile = healed_tile;
            set.tiles[pos].confidence = healed_conf;
            set.tiles[pos].margin = 0.0;
            continue;
        }

        // 3. Fallback: try a 2-tile glyph substitution for small sets (len 3..=6) when
        //    two tiles in the same set flipped simultaneously (e.g. [6_R, 8_B, 8_Y] -> [6_R, 6_B, 6_Y]).
        let mut best_pair: Option<(usize, Tile, f32, usize, Tile, f32, f32)> = None;
        if (3..=6).contains(&raw.len()) {
            for i in 0..raw.len() {
                for j in (i + 1)..raw.len() {
                    let di = &set.tiles[i];
                    let dj = &set.tiles[j];
                    for &(ai, ci) in &di.alternatives {
                        if ci < 0.60 {
                            continue;
                        }
                        for &(aj, cj) in &dj.alternatives {
                            if cj < 0.60 {
                                continue;
                            }
                            let mut trial = raw.clone();
                            trial[i] = ai;
                            trial[j] = aj;
                            let Some(order) = spatial_set_order(&trial) else {
                                continue;
                            };
                            // Verify net deck counts stay <= 2 after swapping both tiles
                            let mut ok_cap = true;
                            for &cand in &[ai, aj] {
                                let cur = current_count(cand, &counts, jokers) as i32;
                                let removed = (same_deck_bucket(di.tile, cand) as i32)
                                    + (same_deck_bucket(dj.tile, cand) as i32);
                                let added = (same_deck_bucket(ai, cand) as i32)
                                    + (same_deck_bucket(aj, cand) as i32);
                                if cur - removed + added > 2 {
                                    ok_cap = false;
                                    break;
                                }
                            }
                            if !ok_cap {
                                continue;
                            }
                            let drop_i = (di.confidence - ci).max(0.0);
                            let drop_j = (dj.confidence - cj).max(0.0);
                            let score =
                                -(drop_i + drop_j) + 0.10 * (ci + cj) + order.bonus();
                            let take = match best_pair {
                                None => true,
                                Some((_, _, _, _, _, _, best_sc)) => score > best_sc,
                            };
                            if take {
                                best_pair = Some((i, ai, ci, j, aj, cj, score));
                            }
                        }
                    }
                }
            }
        }

        if let Some((i, ai, ci, j, aj, cj, _)) = best_pair {
            let prev_i = set.tiles[i].tile;
            let prev_j = set.tiles[j].tile;
            sub_count(prev_i, &mut counts, &mut jokers);
            sub_count(prev_j, &mut counts, &mut jokers);
            add_count(ai, &mut counts, &mut jokers);
            add_count(aj, &mut counts, &mut jokers);
            set.tiles[i].tile = ai;
            set.tiles[i].confidence = ci;
            set.tiles[i].margin = 0.0;
            set.tiles[j].tile = aj;
            set.tiles[j].confidence = cj;
            set.tiles[j].margin = 0.0;
        } else {
            invalid_count += 1;
        }
    }

    // 4. Deck-overflow healing: if any tile appears >2 times globally (e.g. a whole group
    //    silently shifted [13_R, 13_Y, 13_K] -> [12_R, 12_Y, 12_K]), check whether shifting
    //    an overflowing group to a shared runner-up value eliminates overflows cleanly.
    let total_overflow = |counts: &[[u8; 4]; 13], jokers: u8| -> u32 {
        let mut ov = jokers.saturating_sub(2) as u32;
        for row in counts {
            for &c in row {
                ov += c.saturating_sub(2) as u32;
            }
        }
        ov
    };

    if total_overflow(&counts, jokers) > 0 {
        for set in table_sets.iter_mut() {
            let raw: Vec<Tile> = set.tiles.iter().map(|t| t.tile).collect();
            let Some(TileSet::Group { value: cur_val, .. }) = TileSet::try_from_tiles(&raw) else {
                continue;
            };
            let has_overflow = set
                .tiles
                .iter()
                .any(|dt| current_count(dt.tile, &counts, jokers) > 2);
            if !has_overflow {
                continue;
            }
            // Check if every non-joker tile in this group shares a runner-up value `cand_val`
            let mut best_group_shift: Option<(u8, Vec<f32>, f32)> = None;
            for cand_val in 1u8..=13 {
                if cand_val == cur_val {
                    continue;
                }
                let mut alt_confs = Vec::with_capacity(set.tiles.len());
                let mut total_drop = 0.0f32;
                let mut all_ok = true;
                for dt in &set.tiles {
                    match dt.tile {
                        Tile::Joker { .. } => alt_confs.push(dt.confidence),
                        Tile::Number { color, .. } => {
                            let target = Tile::Number {
                                color,
                                value: cand_val,
                            };
                            if current_count(target, &counts, jokers) >= 2 {
                                all_ok = false;
                                break;
                            }
                            if let Some(&(_, ac)) =
                                dt.alternatives.iter().find(|&&(t, ac)| t == target && ac >= 0.62)
                            {
                                total_drop += (dt.confidence - ac).max(0.0);
                                alt_confs.push(ac);
                            } else {
                                all_ok = false;
                                break;
                            }
                        }
                    }
                }
                if all_ok {
                    let score = -total_drop;
                    let take = match &best_group_shift {
                        None => true,
                        Some((_, _, best_sc)) => score > *best_sc,
                    };
                    if take {
                        best_group_shift = Some((cand_val, alt_confs, score));
                    }
                }
            }
            if let Some((new_val, new_confs, _)) = best_group_shift {
                for (dt, nc) in set.tiles.iter_mut().zip(new_confs) {
                    if let Tile::Number { color, .. } = dt.tile {
                        let next_tile = Tile::Number {
                            color,
                            value: new_val,
                        };
                        sub_count(dt.tile, &mut counts, &mut jokers);
                        add_count(next_tile, &mut counts, &mut jokers);
                        dt.tile = next_tile;
                        dt.confidence = nc;
                        dt.margin = 0.0;
                    }
                }
                if total_overflow(&counts, jokers) == 0 {
                    break;
                }
            }
        }
    }

    if invalid_count > 0 {
        warnings.push(format!(
            "{invalid_count} table set{} looked incomplete — re-scan once settled or fix in ⚙",
            if invalid_count == 1 { "" } else { "s" }
        ));
    }

    if jokers > 2 {
        warnings.push(format!(
            "Scan saw {jokers} jokers (max 2) — press S or fix in ⚙"
        ));
    }
    for (n, row) in counts.iter().enumerate() {
        for (c, &cnt) in row.iter().enumerate() {
            if cnt > 2 {
                let code = Tile::Number {
                    color: rummikub_solver::Color::ALL[c],
                    value: (n + 1) as u8,
                }
                .code();
                warnings.push(format!(
                    "Scan saw {cnt}× {code} (max 2) — press S or fix in ⚙"
                ));
            }
        }
    }

    warnings
}

#[cfg(test)]
mod tests {
    use super::*;
    use rummikub_solver::{Color, Tile};

    fn make_tile(code: &str, x: u32, y: u32, w: u32, h: u32) -> DetectedTile {
        DetectedTile {
            tile: Tile::parse(code).unwrap(),
            bbox: BBox { x, y, w, h },
            confidence: 0.9,
            margin: 0.2,
            alternatives: default_alternatives(),
        }
    }

    #[test]
    fn group_table_sets_never_merges_across_wrapped_rows() {
        // Row 0 drifts down slightly from y=100 to y=115; Row 1 starts at y=126 on the far left.
        // Row 0's rightmost tile and Row 1's leftmost tile have |dy| = 11 <= 0.46*50,
        // so without row_id / negative-gap checks they would erroneously merge!
        let tiles = vec![
            make_tile("1_R", 200, 100, 36, 50),
            make_tile("2_R", 238, 100, 36, 50),
            make_tile("3_R", 276, 100, 36, 50),
            make_tile("7_B", 760, 115, 36, 50),
            make_tile("8_B", 798, 115, 36, 50),
            make_tile("9_B", 836, 115, 36, 50),
            make_tile("4_K", 200, 126, 36, 50),
            make_tile("5_K", 238, 126, 36, 50),
            make_tile("6_K", 276, 126, 36, 50),
        ];
        let sets = group_table_sets(tiles);
        assert_eq!(sets.len(), 3);
        let codes: Vec<Vec<String>> = sets
            .iter()
            .map(|s| s.tiles.iter().map(|t| t.tile.code()).collect())
            .collect();
        assert_eq!(
            codes,
            vec![
                vec!["1_R", "2_R", "3_R"],
                vec!["7_B", "8_B", "9_B"],
                vec!["4_K", "5_K", "6_K"],
            ]
        );
    }

    #[test]
    fn healing_avoids_deck_overflow_and_updates_confidence() {
        // Two copies of 8_R already exist on the table.
        // Set 2 has [6_R, 7_R, 9_R] where 9_R has runner-up 8_R (would overflow to 3x 8_R!).
        // Healing MUST reject 8_R instead of creating a 3rd copy.
        let mut sets = vec![
            DetectedSet {
                tiles: vec![
                    make_tile("8_R", 100, 100, 36, 50),
                    make_tile("8_B", 138, 100, 36, 50),
                    make_tile("8_K", 176, 100, 36, 50),
                ],
                bbox: BBox { x: 100, y: 100, w: 112, h: 50 },
            },
            DetectedSet {
                tiles: vec![
                    make_tile("8_R", 300, 100, 36, 50),
                    make_tile("8_Y", 338, 100, 36, 50),
                    make_tile("8_K", 376, 100, 36, 50),
                ],
                bbox: BBox { x: 300, y: 100, w: 112, h: 50 },
            },
            DetectedSet {
                tiles: vec![
                    make_tile("6_R", 100, 200, 36, 50),
                    make_tile("7_R", 138, 200, 36, 50),
                    DetectedTile {
                        tile: Tile::Number { color: Color::Red, value: 9 },
                        bbox: BBox { x: 176, y: 200, w: 36, h: 50 },
                        confidence: 0.72,
                        margin: 0.02,
                        alternatives: [
                            (Tile::Number { color: Color::Red, value: 8 }, 0.71),
                            (Tile::Number { color: Color::Red, value: 3 }, 0.50),
                        ],
                    },
                ],
                bbox: BBox { x: 100, y: 200, w: 112, h: 50 },
            },
        ];
        let warnings = heal_and_validate_table_sets(&mut sets, &[]);
        assert_eq!(sets[2].tiles[2].tile, Tile::Number { color: Color::Red, value: 9 });
        assert!(warnings.iter().any(|w| w.contains("looked incomplete")));
        assert!(!warnings.iter().any(|w| w.contains("3× 8_R")));

        // When 8_R is NOT at deck cap, healing succeeds and updates confidence to alt_conf
        let mut healable = vec![DetectedSet {
            tiles: vec![
                make_tile("6_R", 100, 200, 36, 50),
                make_tile("7_R", 138, 200, 36, 50),
                DetectedTile {
                    tile: Tile::Number { color: Color::Red, value: 9 },
                    bbox: BBox { x: 176, y: 200, w: 36, h: 50 },
                    confidence: 0.90,
                    margin: 0.08,
                    alternatives: [
                        (Tile::Number { color: Color::Red, value: 8 }, 0.82),
                        (Tile::Number { color: Color::Red, value: 3 }, 0.50),
                    ],
                },
            ],
            bbox: BBox { x: 100, y: 200, w: 112, h: 50 },
        }];
        let warnings2 = heal_and_validate_table_sets(&mut healable, &[]);
        assert!(warnings2.is_empty());
        assert_eq!(healable[0].tiles[2].tile, Tile::Number { color: Color::Red, value: 8 });
        assert!((healable[0].tiles[2].confidence - 0.82).abs() < 1e-6);

        // Close-hue run healing: 6_Y misread in a Red run [6_Y, 7_R, 8_R] heals to 6_R
        let mut color_run = vec![DetectedSet {
            tiles: vec![
                make_tile("6_Y", 100, 200, 36, 50),
                make_tile("7_R", 138, 200, 36, 50),
                make_tile("8_R", 176, 200, 36, 50),
            ],
            bbox: BBox { x: 100, y: 200, w: 112, h: 50 },
        }];
        let warnings3 = heal_and_validate_table_sets(&mut color_run, &[]);
        assert!(warnings3.is_empty());
        assert_eq!(color_run[0].tiles[0].tile, Tile::Number { color: Color::Red, value: 6 });

        // Spatial run order + delta-drop healing: [8_R(0.84, alt 6_R=0.80), 7_R(0.96), 8_R(0.97, alt 6_R=0.89)]
        // MUST heal the weak left tile to 6_R ([6_R, 7_R, 8_R]), never corrupt the confident right 8_R!
        let mut spatial_run = vec![DetectedSet {
            tiles: vec![
                DetectedTile {
                    tile: Tile::Number { color: Color::Red, value: 8 },
                    bbox: BBox { x: 100, y: 200, w: 36, h: 50 },
                    confidence: 0.837,
                    margin: 0.039,
                    alternatives: [
                        (Tile::Number { color: Color::Red, value: 6 }, 0.798),
                        (Tile::Number { color: Color::Red, value: 3 }, 0.692),
                    ],
                },
                make_tile("7_R", 138, 200, 36, 50),
                DetectedTile {
                    tile: Tile::Number { color: Color::Red, value: 8 },
                    bbox: BBox { x: 176, y: 200, w: 36, h: 50 },
                    confidence: 0.969,
                    margin: 0.084,
                    alternatives: [
                        (Tile::Number { color: Color::Red, value: 6 }, 0.885),
                        (Tile::Number { color: Color::Red, value: 3 }, 0.820),
                    ],
                },
            ],
            bbox: BBox { x: 100, y: 200, w: 112, h: 50 },
        }];
        let w_spatial = heal_and_validate_table_sets(&mut spatial_run, &[]);
        assert!(w_spatial.is_empty());
        let spatial_codes: Vec<String> = spatial_run[0].tiles.iter().map(|t| t.tile.code()).collect();
        assert_eq!(spatial_codes, vec!["6_R", "7_R", "8_R"]);

        // Close-hue group healing: [6_R(0.95), 6_R(0.78), 6_B(0.95)] heals the weaker 6_R -> 6_Y
        let mut color_grp = vec![DetectedSet {
            tiles: vec![
                DetectedTile { confidence: 0.95, ..make_tile("6_R", 100, 200, 36, 50) },
                DetectedTile { confidence: 0.78, ..make_tile("6_R", 138, 200, 36, 50) },
                make_tile("6_B", 176, 200, 36, 50),
            ],
            bbox: BBox { x: 100, y: 200, w: 112, h: 50 },
        }];
        let w_grp = heal_and_validate_table_sets(&mut color_grp, &[]);
        assert!(w_grp.is_empty());
        assert_eq!(color_grp[0].tiles[1].tile, Tile::Number { color: Color::Yellow, value: 6 });

        // 2-tile glyph healing: [6_R, 8_B(alt 6_B), 8_Y(alt 6_Y)] -> [6_R, 6_B, 6_Y]
        let mut pair_grp = vec![DetectedSet {
            tiles: vec![
                make_tile("6_R", 100, 200, 36, 50),
                DetectedTile {
                    tile: Tile::Number { color: Color::Blue, value: 8 },
                    bbox: BBox { x: 138, y: 200, w: 36, h: 50 },
                    confidence: 0.80,
                    margin: 0.02,
                    alternatives: [
                        (Tile::Number { color: Color::Blue, value: 6 }, 0.78),
                        (Tile::Number { color: Color::Blue, value: 5 }, 0.65),
                    ],
                },
                DetectedTile {
                    tile: Tile::Number { color: Color::Yellow, value: 8 },
                    bbox: BBox { x: 176, y: 200, w: 36, h: 50 },
                    confidence: 0.81,
                    margin: 0.03,
                    alternatives: [
                        (Tile::Number { color: Color::Yellow, value: 6 }, 0.78),
                        (Tile::Number { color: Color::Yellow, value: 5 }, 0.64),
                    ],
                },
            ],
            bbox: BBox { x: 100, y: 200, w: 112, h: 50 },
        }];
        let w_pair = heal_and_validate_table_sets(&mut pair_grp, &[]);
        assert!(w_pair.is_empty());
        let pair_codes: Vec<String> = pair_grp[0].tiles.iter().map(|t| t.tile.code()).collect();
        assert_eq!(pair_codes, vec!["6_R", "6_B", "6_Y"]);

        // Deck-overflow group shift: 3x 12_R caused by [13_R, 13_Y, 13_K] misread as 12s -> heals to 13s
        let mut overflow_sets = vec![
            DetectedSet {
                tiles: vec![
                    make_tile("12_R", 100, 100, 36, 50),
                    make_tile("12_K", 138, 100, 36, 50),
                    make_tile("12_B", 176, 100, 36, 50),
                ],
                bbox: BBox { x: 100, y: 100, w: 112, h: 50 },
            },
            DetectedSet {
                tiles: vec![
                    make_tile("10_R", 300, 100, 36, 50),
                    make_tile("11_R", 338, 100, 36, 50),
                    make_tile("12_R", 376, 100, 36, 50),
                ],
                bbox: BBox { x: 300, y: 100, w: 112, h: 50 },
            },
            DetectedSet {
                tiles: vec![
                    DetectedTile {
                        tile: Tile::Number { color: Color::Red, value: 12 },
                        bbox: BBox { x: 100, y: 200, w: 36, h: 50 },
                        confidence: 0.78,
                        margin: 0.04,
                        alternatives: [
                            (Tile::Number { color: Color::Red, value: 13 }, 0.74),
                            (Tile::Number { color: Color::Red, value: 10 }, 0.60),
                        ],
                    },
                    DetectedTile {
                        tile: Tile::Number { color: Color::Yellow, value: 12 },
                        bbox: BBox { x: 138, y: 200, w: 36, h: 50 },
                        confidence: 0.77,
                        margin: 0.03,
                        alternatives: [
                            (Tile::Number { color: Color::Yellow, value: 13 }, 0.74),
                            (Tile::Number { color: Color::Yellow, value: 10 }, 0.60),
                        ],
                    },
                    DetectedTile {
                        tile: Tile::Number { color: Color::Black, value: 12 },
                        bbox: BBox { x: 176, y: 200, w: 36, h: 50 },
                        confidence: 0.79,
                        margin: 0.05,
                        alternatives: [
                            (Tile::Number { color: Color::Black, value: 13 }, 0.74),
                            (Tile::Number { color: Color::Black, value: 10 }, 0.60),
                        ],
                    },
                ],
                bbox: BBox { x: 100, y: 200, w: 112, h: 50 },
            },
        ];
        let w_ov = heal_and_validate_table_sets(&mut overflow_sets, &[]);
        assert!(w_ov.is_empty(), "expected overflow healed, got {w_ov:?}");
        let ov_codes: Vec<String> = overflow_sets[2].tiles.iter().map(|t| t.tile.code()).collect();
        assert_eq!(ov_codes, vec!["13_R", "13_Y", "13_K"]);
    }
}
