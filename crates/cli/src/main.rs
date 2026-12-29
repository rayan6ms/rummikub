use image::{Rgba, RgbaImage};
use rummikub_solver::{
    recommend_strategies, solve_board, verify_solution, GameMode, MoveStep, Objective,
    SolveOptions, Tile, TileSource,
};
use rummikub_vision::{detect_board, extract_glyph_vector, BBox, TEMPLATE_LEN};
use serde::{Deserialize, Serialize};
use std::fs;
use std::io::{self, Read};
use std::path::Path;
use std::time::Instant;

#[derive(Deserialize)]
struct BatchCase {
    table_sets: Vec<Vec<String>>,
    rack: Vec<String>,
    objective: Objective,
    initial_meld: bool,
    minimize_disruption: bool,
}

#[derive(Serialize)]
struct BatchOut {
    playable: bool,
    tiles_played: u32,
    points_played: u32,
    jokers_played: u32,
    kept_sets: usize,
    touched_sets: usize,
    solve_us: u64,
    verified: bool,
    error: Option<String>,
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(|s| s.as_str()) {
        Some("--batch-solve") => cmd_batch_solve(),
        Some("--gen-templates") => {
            let tiles_dir = args.get(2).expect("usage: --gen-templates <tiles_dir> <out_rs>");
            let out_rs = args.get(3).expect("usage: --gen-templates <tiles_dir> <out_rs>");
            cmd_gen_templates(tiles_dir, out_rs);
        }
        Some("--analyze") => {
            let img_path = args.get(2).expect("usage: --analyze <image.png> [--debug-out <out.png>] [--initial-meld] [--max-points]");
            let mut debug_out: Option<&str> = None;
            let mut initial_meld = false;
            let mut objective = Objective::MaxTiles;
            let mut i = 3;
            while i < args.len() {
                match args[i].as_str() {
                    "--debug-out" => {
                        debug_out = args.get(i + 1).map(|s| s.as_str());
                        i += 2;
                    }
                    "--initial-meld" => {
                        initial_meld = true;
                        i += 1;
                    }
                    "--max-points" => {
                        objective = Objective::MaxPoints;
                        i += 1;
                    }
                    _ => i += 1,
                }
            }
            cmd_analyze(img_path, debug_out, initial_meld, objective);
        }
        _ => {
            eprintln!("Usage:");
            eprintln!("  rummikub-cli --analyze <image.png> [--debug-out <out.png>] [--initial-meld] [--max-points]");
            eprintln!("  rummikub-cli --gen-templates <tiles_dir> <out_rs>");
            eprintln!("  rummikub-cli --batch-solve < cases.json");
            std::process::exit(1);
        }
    }
}

fn cmd_batch_solve() {
    let mut buf = String::new();
    io::stdin().read_to_string(&mut buf).unwrap();
    let cases: Vec<BatchCase> = serde_json::from_str(&buf).unwrap();
    let mut results = Vec::with_capacity(cases.len());
    for c in cases {
        let table_sets: Vec<Vec<Tile>> = c
            .table_sets
            .iter()
            .map(|g| g.iter().map(|s| Tile::parse(s).unwrap()).collect())
            .collect();
        let rack: Vec<Tile> = c.rack.iter().map(|s| Tile::parse(s).unwrap()).collect();
        let opts = SolveOptions {
            objective: c.objective,
            initial_meld: c.initial_meld,
            minimize_disruption: c.minimize_disruption,
            allow_table_repair: false,
        };
        let t0 = Instant::now();
        let res = solve_board(&table_sets, &rack, opts);
        let elapsed_us = t0.elapsed().as_micros() as u64;
        let ver = verify_solution(&table_sets, &rack, &res, opts);
        results.push(BatchOut {
            playable: res.playable,
            tiles_played: res.tiles_played,
            points_played: res.points_played,
            jokers_played: res.jokers_played,
            kept_sets: res.kept_sets.len(),
            touched_sets: res.touched_sets.len(),
            solve_us: elapsed_us,
            verified: ver.is_ok(),
            error: ver.err(),
        });
    }
    println!("{}", serde_json::to_string(&results).unwrap());
}

fn cmd_gen_templates(tiles_dir: &str, out_rs: &str) {
    let mut templates = [[0.0f32; TEMPLATE_LEN]; 14];

    for (num, slot) in templates.iter_mut().enumerate() {
        let cols: &[&str] = if num == 0 {
            &["K", "R"]
        } else {
            &["K", "B", "R", "Y"]
        };
        let mut acc = [0.0f32; TEMPLATE_LEN];
        let mut count = 0usize;

        for col in cols {
            let path = Path::new(tiles_dir).join(format!("{num}_{col}.png"));
            if !path.exists() {
                continue;
            }
            let img = image::open(&path)
                .unwrap_or_else(|e| panic!("failed to open {}: {e}", path.display()))
                .to_rgba8();
            let (w, h) = img.dimensions();
            let (vec, _) = extract_glyph_vector(img.as_raw(), w, 0, 0, w, h)
                .unwrap_or_else(|| panic!("failed to extract glyph from {}", path.display()));
            for i in 0..TEMPLATE_LEN {
                acc[i] += vec[i];
            }
            count += 1;
        }
        assert!(count > 0, "no sprites found for number {num}");

        let mut mean = 0.0f32;
        for v in &mut acc {
            *v /= count as f32;
            mean += *v;
        }
        mean /= TEMPLATE_LEN as f32;
        let mut norm_sq = 0.0f32;
        for v in &mut acc {
            *v -= mean;
            norm_sq += *v * *v;
        }
        let inv_norm = 1.0 / (norm_sq.sqrt() + 1e-6);
        for v in &mut acc {
            *v *= inv_norm;
        }
        *slot = acc;
    }

    let mut out = String::new();
    out.push_str("/// Normalized 24x24 glyph templates for 0 (Joker) and 1..=13.\n");
    out.push_str("/// Generated from `fixtures/tiles/` using `rummikub-cli --gen-templates`.\n");
    out.push_str("pub const TEMPLATE_SIZE: usize = 24;\n");
    out.push_str("pub const TEMPLATE_LEN: usize = TEMPLATE_SIZE * TEMPLATE_SIZE;\n\n");
    out.push_str("#[allow(clippy::excessive_precision)]\n");
    out.push_str("pub static GLYPH_TEMPLATES: [[f32; TEMPLATE_LEN]; 14] = [\n");
    for (num, tmpl) in templates.iter().enumerate() {
        out.push_str(&format!("    // {num}\n    [\n"));
        for chunk in tmpl.chunks(12) {
            out.push_str("        ");
            for v in chunk {
                out.push_str(&format!("{v:.6}, "));
            }
            out.push('\n');
        }
        out.push_str("    ],\n");
    }
    out.push_str("];\n");

    fs::write(out_rs, out).expect("failed to write templates.rs");
    println!("Generated {out_rs} with 14 normalized 24x24 glyph templates.");
}

fn cmd_analyze(img_path: &str, debug_out: Option<&str>, initial_meld: bool, objective: Objective) {
    let img = image::open(img_path)
        .unwrap_or_else(|e| panic!("failed to open {img_path}: {e}"))
        .to_rgba8();
    let (w, h) = img.dimensions();

    let t_vis = Instant::now();
    let det = detect_board(img.as_raw(), w, h);
    let vis_ms = t_vis.elapsed().as_secs_f64() * 1000.0;

    let total_table_tiles: usize = det.table_sets.iter().map(|s| s.tiles.len()).sum();
    println!(
        "Image: {}x{} | rack_top_y={} | vision: {:.2} ms",
        w, h, det.rack_top_y, vis_ms
    );
    println!(
        "Detected {} table sets ({} tiles) and {} rack tiles:",
        det.table_sets.len(),
        total_table_tiles,
        det.rack_tiles.len()
    );
    for (i, set) in det.table_sets.iter().enumerate() {
        let codes: Vec<String> = set
            .tiles
            .iter()
            .map(|t| format!("{}({:.2})", t.tile.code(), t.confidence))
            .collect();
        println!("  Set {:2}: [{}]", i, codes.join(", "));
    }
    let rack_codes: Vec<String> = det
        .rack_tiles
        .iter()
        .map(|t| format!("{}({:.2})", t.tile.code(), t.confidence))
        .collect();
    println!("  Rack  : [{}]", rack_codes.join(", "));

    let table_sets: Vec<Vec<Tile>> = det
        .table_sets
        .iter()
        .map(|s| s.tiles.iter().map(|t| t.tile).collect())
        .collect();
    let rack: Vec<Tile> = det.rack_tiles.iter().map(|t| t.tile).collect();

    let mode = if initial_meld {
        GameMode::InitialMeld
    } else if objective == Objective::MaxPoints {
        GameMode::Endgame
    } else {
        GameMode::Smart
    };
    let t_sol = Instant::now();
    let advice = recommend_strategies(&table_sets, &rack, mode);
    let sol_ms = t_sol.elapsed().as_secs_f64() * 1000.0;

    println!(
        "\nStrategy ({:?}): {:.2} ms | {} | {}",
        mode, sol_ms, advice.headline, advice.tip
    );
    for (pi, plan) in advice.plans.iter().enumerate() {
        let sol = &plan.solution;
        println!(
            "\n  Plan #{}: [{}] {} ({} drags, {}/{} sets kept)",
            pi + 1,
            plan.label,
            plan.reason,
            plan.move_plan.total_drags,
            sol.kept_sets.len(),
            table_sets.len()
        );
        for (si, step) in plan.move_plan.steps.iter().enumerate() {
            match step {
                MoveStep::ModifySet {
                    anchor_set_idx,
                    after,
                    removed,
                    added,
                    ..
                } => {
                    let add_str: Vec<String> = added
                        .iter()
                        .map(|t| match t.from {
                            TileSource::Rack => format!("{}(rack)", t.tile.code()),
                            TileSource::TableSet { set_idx } => {
                                format!("{}(set {})", t.tile.code(), set_idx)
                            }
                        })
                        .collect();
                    let rem_str: Vec<String> = removed.iter().map(|t| t.code()).collect();
                    let after_str: Vec<String> =
                        after.tiles().iter().map(|t| t.code()).collect();
                    println!(
                        "    Step {}: Edit set {:2} -> [{}]  (add: [{}], pull out: [{}])",
                        si + 1,
                        anchor_set_idx,
                        after_str.join(" "),
                        add_str.join(", "),
                        rem_str.join(", ")
                    );
                }
                MoveStep::CreateSet { after, transfers } => {
                    let src_str: Vec<String> = transfers
                        .iter()
                        .map(|t| match t.from {
                            TileSource::Rack => format!("{}(rack)", t.tile.code()),
                            TileSource::TableSet { set_idx } => {
                                format!("{}(set {})", t.tile.code(), set_idx)
                            }
                        })
                        .collect();
                    let after_str: Vec<String> =
                        after.tiles().iter().map(|t| t.code()).collect();
                    println!(
                        "    Step {}: New set  -> [{}]  (from: {})",
                        si + 1,
                        after_str.join(" "),
                        src_str.join(", ")
                    );
                }
            }
        }
    }

    let touched_sets: Vec<usize> = advice
        .plans
        .first()
        .map(|p| p.solution.touched_sets.clone())
        .unwrap_or_default();

    if let Some(out_path) = debug_out {
        let mut vis_img = img.clone();
        draw_hline(&mut vis_img, det.rack_top_y, Rgba([0, 220, 255, 255]));
        for (i, set) in det.table_sets.iter().enumerate() {
            let is_touched = touched_sets.contains(&i);
            let col = if is_touched {
                Rgba([255, 180, 0, 255])
            } else {
                Rgba([80, 220, 120, 255])
            };
            for t in &set.tiles {
                draw_rect(&mut vis_img, t.bbox, col, 2);
            }
        }
        for t in &det.rack_tiles {
            draw_rect(&mut vis_img, t.bbox, Rgba([255, 70, 220, 255]), 3);
        }
        vis_img.save(out_path).expect("failed to save debug overlay");
        println!("Saved debug overlay to {out_path}");
    }
}

fn draw_hline(img: &mut RgbaImage, y: u32, color: Rgba<u8>) {
    if y >= img.height() {
        return;
    }
    for x in 0..img.width() {
        img.put_pixel(x, y, color);
    }
}

fn draw_rect(img: &mut RgbaImage, b: BBox, color: Rgba<u8>, thickness: u32) {
    let (w, h) = img.dimensions();
    let x1 = (b.x + b.w).min(w.saturating_sub(1));
    let y1 = (b.y + b.h).min(h.saturating_sub(1));
    for t in 0..thickness {
        for x in b.x..=x1 {
            if b.y + t < h {
                img.put_pixel(x, b.y + t, color);
            }
            if y1 >= t && y1 - t < h {
                img.put_pixel(x, y1 - t, color);
            }
        }
        for y in b.y..=y1 {
            if b.x + t < w {
                img.put_pixel(b.x + t, y, color);
            }
            if x1 >= t && x1 - t < w {
                img.put_pixel(x1 - t, y, color);
            }
        }
    }
}
