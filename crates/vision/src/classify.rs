use crate::templates::{GLYPH_TEMPLATES, TEMPLATE_LEN, TEMPLATE_SIZE};
use rummikub_solver::{Color, JokerColor, Tile};
use std::sync::OnceLock;

#[derive(Debug, Clone, Copy)]
pub struct Classification {
    pub tile: Tile,
    pub confidence: f32,
    pub margin: f32,
    /// Runner-up candidates `(tile, confidence)` used by grammar-based auto-healing on table sets.
    pub alternatives: [(Tile, f32); 2],
}

/// Reusable scratch buffers to eliminate ~12 heap allocations per tile during full-board scans.
#[derive(Default)]
pub struct ClassifyScratch {
    rs: Vec<f32>,
    gs: Vec<f32>,
    bs: Vec<f32>,
    rgb_buf: Vec<(f32, f32, f32)>,
    diffs: Vec<f32>,
    diffs_sorted: Vec<f32>,
    ink_mask: Vec<u8>,
    visited: Vec<u8>,
    stack: Vec<(usize, usize)>,
    comp: Vec<usize>,
    ink_pixels: Vec<(f32, f32, f32, f32)>,
    square: Vec<f32>,
    ink_rs: Vec<f32>,
    ink_gs: Vec<f32>,
    ink_bs: Vec<f32>,
}

/// Extract a zero-mean, L2-normalized 24x24 glyph vector from an RGBA tile patch.
///
/// The exact same function is used both to generate the embedded templates from
/// `fixtures/tiles/` and at runtime during live detection, guaranteeing identical
/// preprocessing.
pub fn extract_glyph_vector(
    rgba: &[u8],
    img_w: u32,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
) -> Option<([f32; TEMPLATE_LEN], Color)> {
    let mut scratch = ClassifyScratch::default();
    extract_glyph_vector_with_scratch(rgba, img_w, x, y, w, h, &mut scratch)
}

pub fn extract_glyph_vector_with_scratch(
    rgba: &[u8],
    img_w: u32,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    scratch: &mut ClassifyScratch,
) -> Option<([f32; TEMPLATE_LEN], Color)> {
    if w < 8 || h < 12 || img_w == 0 {
        return None;
    }
    let img_h = (rgba.len() / 4) / (img_w as usize);
    if img_h == 0 || (x as usize) >= (img_w as usize) || (y as usize) >= img_h {
        return None;
    }

    // Upper glyph crop (excludes outer bevel and bottom "Rummikub" embossed text),
    // safely clamped to the RGBA buffer bounds.
    let max_x = img_w;
    let max_y = img_h as u32;
    let cx0 = (x + ((w as f32) * 0.05).floor() as u32).min(max_x.saturating_sub(1));
    let cx1 = (x + ((w as f32) * 0.95).ceil() as u32)
        .max(cx0 + 1)
        .min(max_x);
    let cy0 = (y + ((h as f32) * 0.04).floor() as u32).min(max_y.saturating_sub(1));
    let cy1 = (y + ((h as f32) * 0.65).ceil() as u32)
        .max(cy0 + 1)
        .min(max_y);
    if cx1 <= cx0 || cy1 <= cy0 {
        return None;
    }
    let cw = (cx1 - cx0) as usize;
    let ch = (cy1 - cy0) as usize;
    let n_px = cw * ch;
    if n_px == 0 {
        return None;
    }

    scratch.rs.clear();
    scratch.gs.clear();
    scratch.bs.clear();
    scratch.rgb_buf.clear();
    scratch.rs.reserve(n_px);
    scratch.gs.reserve(n_px);
    scratch.bs.reserve(n_px);
    scratch.rgb_buf.reserve(n_px);

    for py in cy0..cy1 {
        let row_off = (py as usize) * (img_w as usize) * 4;
        for px in cx0..cx1 {
            let off = row_off + (px as usize) * 4;
            let r = rgba[off] as f32;
            let g = rgba[off + 1] as f32;
            let b = rgba[off + 2] as f32;
            scratch.rs.push(r);
            scratch.gs.push(g);
            scratch.bs.push(b);
            scratch.rgb_buf.push((r, g, b));
        }
    }

    // Estimate cream tile background from the 85th percentile of each channel
    let bg_r = percentile_f32(&mut scratch.rs, 0.85);
    let bg_g = percentile_f32(&mut scratch.gs, 0.85);
    let bg_b = percentile_f32(&mut scratch.bs, 0.85);

    scratch.diffs.clear();
    scratch.diffs.reserve(n_px);
    for &(r, g, b) in &scratch.rgb_buf {
        let dr = r - bg_r;
        let dg = g - bg_g;
        let db = b - bg_b;
        scratch.diffs.push((dr * dr + dg * dg + db * db).sqrt());
    }

    scratch.diffs_sorted.clear();
    scratch.diffs_sorted.extend_from_slice(&scratch.diffs);
    let peak = percentile_f32(&mut scratch.diffs_sorted, 0.99);
    if peak < 35.0 {
        // Blank tile / non-tile patch
        return None;
    }
    // High-contrast ink threshold (0.56 * peak) avoids anti-aliased bridging across narrow
    // glyph gaps (especially 6 vs 8 and 9 vs 8) while keeping full strokes crisp.
    let thresh = (peak * 0.56).max(52.0);

    // Build binary ink mask and clear any thin border-touching seam strips
    scratch.ink_mask.clear();
    scratch.ink_mask.resize(n_px, 0);
    for i in 0..n_px {
        if scratch.diffs[i] > thresh {
            scratch.ink_mask[i] = 1;
        }
    }
    clear_border_seams(
        &mut scratch.ink_mask,
        &scratch.rgb_buf,
        cw,
        ch,
        &mut scratch.visited,
        &mut scratch.stack,
        &mut scratch.comp,
    );

    let mut min_x = cw;
    let mut max_x = 0usize;
    let mut min_y = ch;
    let mut max_y = 0usize;
    scratch.ink_pixels.clear();

    for iy in 0..ch {
        for ix in 0..cw {
            let idx = iy * cw + ix;
            if scratch.ink_mask[idx] != 0 {
                if ix < min_x {
                    min_x = ix;
                }
                if ix > max_x {
                    max_x = ix;
                }
                if iy < min_y {
                    min_y = iy;
                }
                if iy > max_y {
                    max_y = iy;
                }
                let (r, g, b) = scratch.rgb_buf[idx];
                scratch.ink_pixels.push((scratch.diffs[idx], r, g, b));
            }
        }
    }

    if scratch.ink_pixels.len() < 4 || min_x > max_x || min_y > max_y {
        return None;
    }

    let color = classify_ink_color(
        &mut scratch.ink_pixels,
        &mut scratch.ink_rs,
        &mut scratch.ink_gs,
        &mut scratch.ink_bs,
    );

    let sub_w = max_x - min_x + 1;
    let sub_h = max_y - min_y + 1;
    let side = sub_w.max(sub_h);
    let pad_x = (side - sub_w) / 2;
    let pad_y = (side - sub_h) / 2;

    // Clean binary-like foreground ramp keeps gaps crisp 0.0 and strokes 1.0
    let low = thresh * 0.90;
    let inv_span = 1.0 / (peak - low).max(1.0);

    scratch.square.clear();
    scratch.square.resize(side * side, 0.0);
    for sy in 0..sub_h {
        for sx in 0..sub_w {
            let idx = (min_y + sy) * cw + (min_x + sx);
            let v = if scratch.ink_mask[idx] != 0 {
                ((scratch.diffs[idx] - low) * inv_span).clamp(0.45, 1.0)
            } else {
                0.0
            };
            scratch.square[(pad_y + sy) * side + (pad_x + sx)] = v;
        }
    }

    // Bilinear resize `square (side x side)` -> `TEMPLATE_SIZE x TEMPLATE_SIZE`
    let mut vec = [0.0f32; TEMPLATE_LEN];
    let scale = (side as f32) / (TEMPLATE_SIZE as f32);
    let mut sum = 0.0f32;
    for ty in 0..TEMPLATE_SIZE {
        let fy = ((ty as f32 + 0.5) * scale - 0.5).clamp(0.0, (side - 1) as f32);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(side - 1);
        let wy = fy - (y0 as f32);

        for tx in 0..TEMPLATE_SIZE {
            let fx = ((tx as f32 + 0.5) * scale - 0.5).clamp(0.0, (side - 1) as f32);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(side - 1);
            let wx = fx - (x0 as f32);

            let v00 = scratch.square[y0 * side + x0];
            let v10 = scratch.square[y0 * side + x1];
            let v01 = scratch.square[y1 * side + x0];
            let v11 = scratch.square[y1 * side + x1];
            let top = v00 + (v10 - v00) * wx;
            let bot = v01 + (v11 - v01) * wx;
            let val = top + (bot - top) * wy;
            vec[ty * TEMPLATE_SIZE + tx] = val;
            sum += val;
        }
    }

    let mean = sum / (TEMPLATE_LEN as f32);
    let mut norm_sq = 0.0f32;
    for v in &mut vec {
        *v -= mean;
        norm_sq += *v * *v;
    }
    let inv_norm = 1.0 / (norm_sq.sqrt() + 1e-6);
    for v in &mut vec {
        *v *= inv_norm;
    }

    Some((vec, color))
}

/// Classify a tile patch using normalized cross-correlation against the 14 embedded glyph templates.
pub fn classify_tile(
    rgba: &[u8],
    img_w: u32,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
) -> Option<Classification> {
    let mut scratch = ClassifyScratch::default();
    classify_tile_with_scratch(rgba, img_w, x, y, w, h, &mut scratch)
}

pub fn classify_tile_with_scratch(
    rgba: &[u8],
    img_w: u32,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    scratch: &mut ClassifyScratch,
) -> Option<Classification> {
    let (vec, color) = extract_glyph_vector_with_scratch(rgba, img_w, x, y, w, h, scratch)?;

    // Fast pass: (0, 0) aligned dot products across all 14 templates
    let mut base_scores = [0.0f32; 14];
    let mut base_best = f32::NEG_INFINITY;
    for (num, tmpl) in GLYPH_TEMPLATES.iter().enumerate() {
        let mut dot = 0.0f32;
        for i in 0..TEMPLATE_LEN {
            dot += vec[i] * tmpl[i];
        }
        base_scores[num] = dot;
        if dot > base_best {
            base_best = dot;
        }
    }

    // Shift-invariant refinement (±1px in 24×24 space) absorbs integer bbox quantization
    // at small/zoomed-out tile sizes (e.g., 8 vs 6, 12 vs 13, thin-line Joker rings).
    // Only refine plausible candidates (within 0.35 of base_best, plus always check Joker
    // when its base score > 0.10 or base_best < 0.78).
    let mut scores: [(usize, f32); 14] = [(0, f32::NEG_INFINITY); 14];
    let mut blurred_vec: Option<[f32; TEMPLATE_LEN]> = None;

    for num in 0..14 {
        let mut best = base_scores[num];
        let refine_shift =
            best >= base_best - 0.35 || (num == 0 && (best > 0.10 || base_best < 0.78));
        if refine_shift {
            best = best.max(best_shifted_ncc(&vec, &GLYPH_TEMPLATES[num], best));
        }
        // Thin-line Joker faces lose raw pixel overlap when downscaled; also evaluate
        // against a 3×3 smoothed Joker template (slightly discounted so digits stay crisp).
        if num == 0 && (best > 0.25 || base_best < 0.75) {
            let bvec = blurred_vec.get_or_insert_with(|| blur_3x3_norm(&vec));
            let btmpl = blurred_joker_template();
            let b0 = dot_product(bvec, btmpl);
            let bscore = best_shifted_ncc(bvec, btmpl, b0);
            best = best.max(bscore * 0.96);
        }
        scores[num] = (num, best);
    }
    scores.sort_by(|a, b| b.1.total_cmp(&a.1));

    // Discriminative pairwise refinement for tight top-2 digit races (e.g. 6 vs 8,
    // 5 vs 6, 3 vs 8, 12 vs 13): evaluate localized contrast strictly on the pixels
    // where the two templates strongly disagree so shared-contour anti-aliasing cannot
    // drown out the distinguishing gap.
    let mut effective_margin = scores[0].1 - scores[1].1;
    if effective_margin < 0.12 && scores[0].0 != 0 && scores[1].0 != 0 {
        let pc = pairwise_contrast(&vec, scores[0].0, scores[1].0);
        let blended = effective_margin + 0.18 * pc;
        if blended < 0.0 {
            scores.swap(0, 1);
            effective_margin = (-blended).max(0.0);
        } else {
            effective_margin = blended.max(effective_margin);
        }
    }

    let make_tile = |num: usize| -> Tile {
        if num == 0 {
            let jc = match color {
                Color::Red | Color::Yellow => JokerColor::Red,
                Color::Black | Color::Blue => JokerColor::Black,
            };
            Tile::Joker { color: jc }
        } else {
            Tile::Number {
                color,
                value: num as u8,
            }
        }
    };

    let (best_num, best_score) = scores[0];
    let (second_num, second_score) = scores[1];
    let (third_num, third_score) = scores[2];

    Some(Classification {
        tile: make_tile(best_num),
        confidence: best_score,
        margin: effective_margin,
        alternatives: [
            (make_tile(second_num), second_score),
            (make_tile(third_num), third_score),
        ],
    })
}

/// Signed discriminative contrast on pixels where templates `a` and `b` strongly disagree
/// (`|T_a - T_b| >= 0.045`), aligned on their shared contour over `(-1..=1)^2`.
/// Positive favors `a`, negative favors `b`, roughly in `[-1, +1]`.
fn pairwise_contrast(vec: &[f32; TEMPLATE_LEN], a: usize, b: usize) -> f32 {
    let ta = &GLYPH_TEMPLATES[a];
    let tb = &GLYPH_TEMPLATES[b];
    let mut best_dx = 0i32;
    let mut best_dy = 0i32;
    let mut best_shared = f32::NEG_INFINITY;

    for dy in -1..=1 {
        for dx in -1..=1 {
            let s = shifted_dot(vec, ta, dx, dy) + shifted_dot(vec, tb, dx, dy);
            if s > best_shared {
                best_shared = s;
                best_dx = dx;
                best_dy = dy;
            }
        }
    }

    let y_start = (-best_dy).max(0) as usize;
    let y_end = (TEMPLATE_SIZE as i32 - best_dy).min(TEMPLATE_SIZE as i32) as usize;
    let x_start = (-best_dx).max(0) as usize;
    let x_end = (TEMPLATE_SIZE as i32 - best_dx).min(TEMPLATE_SIZE as i32) as usize;

    let mut num = 0.0f32;
    let mut den = 0.0f32;
    for y in y_start..y_end {
        let vrow = ((y as i32 + best_dy) as usize) * TEMPLATE_SIZE;
        let trow = y * TEMPLATE_SIZE;
        for x in x_start..x_end {
            let ti = trow + x;
            let diff = ta[ti] - tb[ti];
            if diff.abs() < 0.045 {
                continue;
            }
            let vi = vec[vrow + (x as i32 + best_dx) as usize];
            num += diff * vi;
            den += diff.abs() * ta[ti].abs().max(tb[ti].abs());
        }
    }
    if den < 1e-4 {
        0.0
    } else {
        (num / den).clamp(-1.0, 1.0)
    }
}

#[inline]
fn shifted_dot(vec: &[f32; TEMPLATE_LEN], tmpl: &[f32; TEMPLATE_LEN], dx: i32, dy: i32) -> f32 {
    let y_start = (-dy).max(0) as usize;
    let y_end = (TEMPLATE_SIZE as i32 - dy).min(TEMPLATE_SIZE as i32) as usize;
    let x_start = (-dx).max(0) as usize;
    let x_end = (TEMPLATE_SIZE as i32 - dx).min(TEMPLATE_SIZE as i32) as usize;

    let mut sum = 0.0f32;
    for y in y_start..y_end {
        let vrow = ((y as i32 + dy) as usize) * TEMPLATE_SIZE;
        let trow = y * TEMPLATE_SIZE;
        for x in x_start..x_end {
            sum += vec[vrow + (x as i32 + dx) as usize] * tmpl[trow + x];
        }
    }
    sum
}

#[inline]
fn dot_product(a: &[f32; TEMPLATE_LEN], b: &[f32; TEMPLATE_LEN]) -> f32 {
    let mut sum = 0.0f32;
    for i in 0..TEMPLATE_LEN {
        sum += a[i] * b[i];
    }
    sum
}

/// Evaluate the 8 neighboring (±1, ±1) pixel shifts in 24×24 space and return the
/// maximum NCC score (starting from `base_zero_score` at `(0, 0)`).
fn best_shifted_ncc(
    vec: &[f32; TEMPLATE_LEN],
    tmpl: &[f32; TEMPLATE_LEN],
    base_zero_score: f32,
) -> f32 {
    let mut best = base_zero_score;
    const SHIFTS: [(i32, i32); 8] = [
        (-1, -1),
        (0, -1),
        (1, -1),
        (-1, 0),
        (1, 0),
        (-1, 1),
        (0, 1),
        (1, 1),
    ];
    for (dx, dy) in SHIFTS {
        let sum = shifted_dot(vec, tmpl, dx, dy);
        if sum > best {
            best = sum;
        }
    }
    best
}

fn blurred_joker_template() -> &'static [f32; TEMPLATE_LEN] {
    static JOKER_BLUR: OnceLock<[f32; TEMPLATE_LEN]> = OnceLock::new();
    JOKER_BLUR.get_or_init(|| blur_3x3_norm(&GLYPH_TEMPLATES[0]))
}

/// Apply a light 3×3 binomial `[1, 2, 1]` smoothing kernel and re-normalize to zero-mean unit L2.
fn blur_3x3_norm(v: &[f32; TEMPLATE_LEN]) -> [f32; TEMPLATE_LEN] {
    let mut out = [0.0f32; TEMPLATE_LEN];
    let sz = TEMPLATE_SIZE as i32;
    for y in 0..sz {
        for x in 0..sz {
            let mut acc = 0.0f32;
            let mut wsum = 0.0f32;
            for dy in -1..=1 {
                let ny = y + dy;
                if ny < 0 || ny >= sz {
                    continue;
                }
                let wy = if dy == 0 { 2.0 } else { 1.0 };
                let row = (ny as usize) * TEMPLATE_SIZE;
                for dx in -1..=1 {
                    let nx = x + dx;
                    if nx < 0 || nx >= sz {
                        continue;
                    }
                    let w = wy * if dx == 0 { 2.0 } else { 1.0 };
                    acc += v[row + nx as usize] * w;
                    wsum += w;
                }
            }
            out[(y as usize) * TEMPLATE_SIZE + (x as usize)] = acc / wsum;
        }
    }
    let mean = out.iter().sum::<f32>() / (TEMPLATE_LEN as f32);
    let mut norm_sq = 0.0f32;
    for x in &mut out {
        *x -= mean;
        norm_sq += *x * *x;
    }
    let inv_norm = 1.0 / (norm_sq.sqrt() + 1e-6);
    for x in &mut out {
        *x *= inv_norm;
    }
    out
}

/// Remove any thin border-hugging seam component (e.g. a 1-4px strip of blue felt
/// or tile-bevel shadow along an outer edge) while preserving wide centered glyphs
/// like the Joker's circular outline AND vertically interior digit strokes (such as
/// the `1` in `10`/`11`/`12`/`13`) if a tight crop happens to touch the left/right edge.
#[allow(clippy::too_many_arguments)]
fn clear_border_seams(
    mask: &mut [u8],
    rgb_buf: &[(f32, f32, f32)],
    cw: usize,
    ch: usize,
    visited: &mut Vec<u8>,
    stack: &mut Vec<(usize, usize)>,
    comp: &mut Vec<usize>,
) {
    visited.clear();
    visited.resize(cw * ch, 0);

    // Precompute mean RGB of strictly interior ink pixels (x in 2..cw-2, y in 2..ch-2)
    // so we can distinguish genuine digit ink touching a tight crop edge from bevel shadows/felt.
    let mut int_r = 0.0f32;
    let mut int_g = 0.0f32;
    let mut int_b = 0.0f32;
    let mut int_n = 0usize;
    if cw > 4 && ch > 4 {
        for y in 2..(ch - 2) {
            let row = y * cw;
            for x in 2..(cw - 2) {
                let idx = row + x;
                if mask[idx] != 0 {
                    let (r, g, b) = rgb_buf[idx];
                    int_r += r;
                    int_g += g;
                    int_b += b;
                    int_n += 1;
                }
            }
        }
    }
    let interior_rgb = if int_n >= 4 {
        Some((int_r / int_n as f32, int_g / int_n as f32, int_b / int_n as f32))
    } else {
        None
    };

    for y in 0..ch {
        for x in 0..cw {
            let on_border = x == 0 || x + 1 == cw || y == 0 || y + 1 == ch;
            let idx = y * cw + x;
            if !on_border || mask[idx] == 0 || visited[idx] != 0 {
                continue;
            }
            visited[idx] = 1;
            stack.clear();
            comp.clear();
            stack.push((x, y));

            let mut bx0 = x;
            let mut bx1 = x;
            let mut by0 = y;
            let mut by1 = y;

            while let Some((cx, cy)) = stack.pop() {
                comp.push(cy * cw + cx);
                bx0 = bx0.min(cx);
                bx1 = bx1.max(cx);
                by0 = by0.min(cy);
                by1 = by1.max(cy);

                for (dx, dy) in [(-1isize, 0), (1, 0), (0, -1), (0, 1)] {
                    let nx = cx as isize + dx;
                    let ny = cy as isize + dy;
                    if nx >= 0 && nx < cw as isize && ny >= 0 && ny < ch as isize {
                        let ni = (ny as usize) * cw + (nx as usize);
                        if mask[ni] != 0 && visited[ni] == 0 {
                            visited[ni] = 1;
                            stack.push((nx as usize, ny as usize));
                        }
                    }
                }
            }

            let bw = bx1 - bx0 + 1;
            let bh = by1 - by0 + 1;
            // Thin vertical edge strip along left/right edge, or thin horizontal strip along top/bottom
            let is_thin_lr = (bx0 == 0 || bx1 + 1 == cw) && bw <= (cw / 5).max(3);
            let is_thin_tb = (by0 == 0 || by1 + 1 == ch) && bh <= (ch / 5).max(3);

            // Protect a clipped left/right digit stroke (e.g. `1` in `10`..`13`) that sits
            // vertically inside the tile body and shares the interior digit's ink color.
            let is_clipped_digit_stroke = is_thin_lr
                && !is_thin_tb
                && bw >= 3
                && by0 >= 1
                && by1 + 1 < ch
                && bh >= (ch / 3).max(4)
                && interior_rgb.is_some_and(|(ir, ig, ib)| {
                    let mut sr = 0.0f32;
                    let mut sg = 0.0f32;
                    let mut sb = 0.0f32;
                    for &ci in comp.iter() {
                        let (r, g, b) = rgb_buf[ci];
                        sr += r;
                        sg += g;
                        sb += b;
                    }
                    let n = comp.len().max(1) as f32;
                    let dr = sr / n - ir;
                    let dg = sg / n - ig;
                    let db = sb / n - ib;
                    (dr * dr + dg * dg + db * db) < 70.0 * 70.0
                });

            if (is_thin_lr || is_thin_tb) && !is_clipped_digit_stroke {
                for &ci in comp.iter() {
                    mask[ci] = 0;
                }
            }
        }
    }
}

fn classify_ink_color(
    ink_pixels: &mut [(f32, f32, f32, f32)],
    rs: &mut Vec<f32>,
    gs: &mut Vec<f32>,
    bs: &mut Vec<f32>,
) -> Color {
    // Keep top 60% strongest ink pixels to avoid anti-aliased edge blending
    ink_pixels.sort_by(|a, b| b.0.total_cmp(&a.0));
    let keep = ((ink_pixels.len() * 6) / 10).max(1);
    let slice = &ink_pixels[..keep];

    rs.clear();
    gs.clear();
    bs.clear();
    rs.reserve(keep);
    gs.reserve(keep);
    bs.reserve(keep);
    for p in slice {
        rs.push(p.1);
        gs.push(p.2);
        bs.push(p.3);
    }

    let mr = percentile_f32(rs, 0.5);
    let mg = percentile_f32(gs, 0.5);
    let mb = percentile_f32(bs, 0.5);

    let mx = mr.max(mg).max(mb);
    let mn = mr.min(mg).min(mb);
    let chroma = mx - mn;

    if chroma < 45.0 && mx < 115.0 {
        return Color::Black;
    }
    if mb > mr + 25.0 {
        return Color::Blue;
    }
    if mr > mb + 35.0 {
        if mg > 85.0 || (mg / mr.max(1.0)) > 0.38 {
            return Color::Yellow;
        }
        return Color::Red;
    }

    // Nearest canonical Rummikub ink color fallback
    let centroids = [
        (Color::Black, (20.0f32, 20.0f32, 20.0f32)),
        (Color::Blue, (10.0f32, 70.0f32, 230.0f32)),
        (Color::Red, (205.0f32, 20.0f32, 20.0f32)),
        (Color::Yellow, (235.0f32, 145.0f32, 25.0f32)),
    ];
    centroids
        .into_iter()
        .min_by(|(_, (r1, g1, b1)), (_, (r2, g2, b2))| {
            let d1 = (mr - r1).powi(2) + (mg - g1).powi(2) + (mb - b1).powi(2);
            let d2 = (mr - r2).powi(2) + (mg - g2).powi(2) + (mb - b2).powi(2);
            d1.total_cmp(&d2)
        })
        .map(|(c, _)| c)
        .unwrap_or(Color::Black)
}

fn percentile_f32(vals: &mut [f32], p: f32) -> f32 {
    if vals.is_empty() {
        return 0.0;
    }
    let idx = (((vals.len() - 1) as f32) * p).round() as usize;
    let clamped = idx.min(vals.len() - 1);
    let (_, nth, _) = vals.select_nth_unstable_by(clamped, f32::total_cmp);
    *nth
}
