pub mod classify;
pub mod detect;
pub mod templates;

pub use classify::{classify_tile, extract_glyph_vector, Classification};
pub use detect::{
    detect_board, detect_turn_state, BBox, BoardDetection, DetectedSet, DetectedTile, TurnState,
};
pub use templates::{GLYPH_TEMPLATES, TEMPLATE_LEN, TEMPLATE_SIZE};

#[cfg(test)]
mod tests {
    use super::*;
    use rummikub_solver::{solve_board, verify_solution, SolveOptions, Tile};
    use std::path::PathBuf;

    fn workspace_root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .to_path_buf()
    }

    #[test]
    fn classifies_all_54_reference_tile_sprites() {
        let tiles_dir = workspace_root().join("fixtures/tiles");
        let mut checked = 0usize;

        for entry in std::fs::read_dir(&tiles_dir).expect("read fixtures/tiles") {
            let path = entry.unwrap().path();
            if path.extension().and_then(|s| s.to_str()) != Some("png") {
                continue;
            }
            let stem = path.file_stem().unwrap().to_str().unwrap();
            let expected = Tile::parse(stem).unwrap();
            let img = image::open(&path).unwrap().to_rgba8();
            let (w, h) = img.dimensions();
            let cls = classify_tile(img.as_raw(), w, 0, 0, w, h)
                .unwrap_or_else(|| panic!("no classification for {stem}"));
            assert_eq!(
                cls.tile, expected,
                "mismatch on {stem}: got {:?} (conf={:.3}, margin={:.3})",
                cls.tile, cls.confidence, cls.margin
            );
            checked += 1;
        }
        assert_eq!(checked, 54);
    }

    #[test]
    fn detects_and_solves_full_game_png_100_percent() {
        let path = workspace_root().join("fixtures/game.png");
        let img = image::open(&path).unwrap().to_rgba8();
        let (w, h) = img.dimensions();

        let det = detect_board(img.as_raw(), w, h);
        assert!(
            det.warnings.is_empty(),
            "expected zero warnings on game.png, got {:?}",
            det.warnings
        );

        let expected_table: Vec<Vec<&str>> = vec![
            vec!["1_B", "1_Y", "1_R"],
            vec!["2_K", "2_B", "2_Y"],
            vec!["7_K", "8_K", "9_K"],
            vec!["1_K", "1_B", "1_R"],
            vec!["6_R", "7_R", "8_R"],
            vec!["6_Y", "7_Y", "8_Y"],
            vec!["5_R", "5_B", "5_K"],
            vec!["6_R", "6_B", "6_Y"],
            vec!["11_B", "11_Y", "11_R"],
            vec!["7_B", "8_B", "9_B", "10_B", "11_B"],
            vec!["3_R", "4_R", "5_R"],
            vec!["8_R", "9_R", "10_R"],
            vec!["4_Y", "4_K", "4_B"],
            vec!["5_K", "6_K", "7_K"],
            vec!["2_K", "0_R", "4_K"],
            vec!["12_R", "12_K", "12_B"],
            vec!["13_B", "13_R", "13_Y"],
            vec!["3_B", "3_Y", "3_R", "3_K"],
            vec!["7_Y", "8_Y", "9_Y", "0_K", "11_Y"],
            vec!["10_R", "10_Y", "10_K"],
            vec!["13_R", "13_Y", "13_K"],
        ];
        let expected_rack = ["4_B", "3_Y", "9_Y"];

        let got_table: Vec<Vec<String>> = det
            .table_sets
            .iter()
            .map(|s| s.tiles.iter().map(|t| t.tile.code()).collect())
            .collect();
        let got_rack: Vec<String> = det.rack_tiles.iter().map(|t| t.tile.code()).collect();

        assert_eq!(got_table.len(), expected_table.len());
        for (i, (g, e)) in got_table.iter().zip(expected_table.iter()).enumerate() {
            let e_str: Vec<String> = e.iter().map(|s| s.to_string()).collect();
            assert_eq!(g, &e_str, "table set {i} mismatch");
        }
        assert_eq!(
            got_rack,
            expected_rack.iter().map(|s| s.to_string()).collect::<Vec<_>>()
        );

        let table_sets: Vec<Vec<Tile>> = det
            .table_sets
            .iter()
            .map(|s| s.tiles.iter().map(|t| t.tile).collect())
            .collect();
        let rack: Vec<Tile> = det.rack_tiles.iter().map(|t| t.tile).collect();
        let sol = solve_board(&table_sets, &rack, SolveOptions::default());
        let plan = rummikub_solver::compile_move_plan(&table_sets, &sol);
        assert!(sol.playable);
        assert_eq!(sol.tiles_played, 3);
        assert!(sol.remaining_rack.is_empty());
        assert!(sol.kept_sets.len() >= 13);
        assert!(
            plan.total_drags <= 12,
            "expected <= 12 drags on game.png, got {}",
            plan.total_drags
        );
        assert!(verify_solution(&table_sets, &rack, &sol, SolveOptions::default()).is_ok());
    }

    #[test]
    fn detects_scaled_resolutions_and_two_row_rack() {
        // Resize fixtures/game.png to 900x506 (the default WebGL embed size!) and 1600x900
        let path = workspace_root().join("fixtures/game.png");
        let orig = image::open(&path).unwrap().to_rgba8();

        let baseline = detect_board(orig.as_raw(), orig.width(), orig.height());
        let base_table: Vec<Vec<String>> = baseline
            .table_sets
            .iter()
            .map(|s| s.tiles.iter().map(|t| t.tile.code()).collect())
            .collect();
        let base_rack: Vec<String> = baseline.rack_tiles.iter().map(|t| t.tile.code()).collect();

        for (rw, rh) in [
            (480u32, 270u32),
            (640, 360),
            (768, 432),
            (854, 480),
            (900, 506),
            (1600, 900),
        ] {
            let resized = image::imageops::resize(
                &orig,
                rw,
                rh,
                image::imageops::FilterType::Triangle,
            );
            let det = detect_board(resized.as_raw(), rw, rh);
            assert!(
                det.warnings.is_empty(),
                "expected zero warnings at {rw}x{rh}, got {:?}",
                det.warnings
            );
            let got_table: Vec<Vec<String>> = det
                .table_sets
                .iter()
                .map(|s| s.tiles.iter().map(|t| t.tile.code()).collect())
                .collect();
            let got_rack: Vec<String> = det.rack_tiles.iter().map(|t| t.tile.code()).collect();
            assert_eq!(got_table, base_table, "table mismatch at {rw}x{rh}");
            assert_eq!(got_rack, base_rack, "rack mismatch at {rw}x{rh}");
        }
    }

    #[test]
    fn classifies_downscaled_reference_sprites_down_to_15x22() {
        let tiles_dir = workspace_root().join("fixtures/tiles");
        let mut sprites = Vec::new();
        for entry in std::fs::read_dir(&tiles_dir).expect("read fixtures/tiles") {
            let path = entry.unwrap().path();
            if path.extension().and_then(|s| s.to_str()) != Some("png") {
                continue;
            }
            let stem = path.file_stem().unwrap().to_str().unwrap().to_string();
            let expected = Tile::parse(&stem).unwrap();
            let img = image::open(&path).unwrap().to_rgba8();
            sprites.push((stem, expected, img));
        }
        assert_eq!(sprites.len(), 54);

        for (tw, th) in [(22u32, 33u32), (18, 27), (15, 22)] {
            for (stem, expected, img) in &sprites {
                let resized = image::imageops::resize(
                    img,
                    tw,
                    th,
                    image::imageops::FilterType::Triangle,
                );
                let cls = classify_tile(resized.as_raw(), tw, 0, 0, tw, th)
                    .unwrap_or_else(|| panic!("no classification for {stem} at {tw}x{th}"));
                assert_eq!(
                    cls.tile, *expected,
                    "mismatch on {stem} at {tw}x{th}: got {:?} (conf={:.3}, margin={:.3})",
                    cls.tile, cls.confidence, cls.margin
                );
            }
        }
    }

    #[test]
    fn splits_long_13_tile_run_and_zoomed_out_touching_rows() {
        let root = workspace_root();
        let orig = image::open(root.join("fixtures/game.png"))
            .unwrap()
            .to_rgba8();
        let (w, h) = orig.dimensions();
        let base_det = detect_board(orig.as_raw(), w, h);

        // 1. 13-tile horizontally touching run (43x62, ratio=0.694) with 84px rack tiles present
        let mut run_canvas = orig.clone();
        for y in 0..465u32 {
            for x in 100..1015u32 {
                run_canvas.put_pixel(x, y, image::Rgba([15, 55, 118, 255]));
            }
        }
        let expected_run: Vec<String> = (1..=13).map(|v| format!("{v}_R")).collect();
        for (i, code) in expected_run.iter().enumerate() {
            let spr = image::open(root.join(format!("fixtures/tiles/{code}.png")))
                .unwrap()
                .to_rgba8();
            let res = image::imageops::resize(&spr, 43, 62, image::imageops::FilterType::Triangle);
            image::imageops::overlay(&mut run_canvas, &res, 140 + (i as i64) * 43, 180);
        }
        let det_run = detect_board(run_canvas.as_raw(), w, h);
        let got_run: Vec<String> = det_run
            .table_sets
            .iter()
            .flat_map(|s| s.tiles.iter().map(|t| t.tile.code()))
            .collect();
        assert_eq!(got_run, expected_run, "13-tile strip split mismatch");

        // 2. Zoomed-out 2-row touching sets (~40px tiles, 2 rows = 80px <= 84px rack height!)
        //    must still split vertically using table-only row height calibration.
        let crop_scaled = |idx: usize| -> image::RgbaImage {
            let b = base_det.table_sets[idx].bbox;
            let crop = image::imageops::crop_imm(&orig, b.x, b.y, b.w, b.h).to_image();
            image::imageops::resize(
                &crop,
                ((b.w as f32) * 0.65).round() as u32,
                ((b.h as f32) * 0.65).round() as u32,
                image::imageops::FilterType::Triangle,
            )
        };
        let s0 = crop_scaled(0);
        let s9 = crop_scaled(9);
        let s2 = crop_scaled(2);
        let mut zoom_canvas = orig.clone();
        for y in 0..465u32 {
            for x in 100..1015u32 {
                zoom_canvas.put_pixel(x, y, image::Rgba([15, 55, 118, 255]));
            }
        }
        image::imageops::overlay(&mut zoom_canvas, &s0, 200, 120);
        image::imageops::overlay(&mut zoom_canvas, &s9, 200, 120 + (s0.height() as i64) - 2);
        image::imageops::overlay(&mut zoom_canvas, &s2, 550, 260);
        let det_zoom = detect_board(zoom_canvas.as_raw(), w, h);
        let got_zoom: Vec<Vec<String>> = det_zoom
            .table_sets
            .iter()
            .map(|s| s.tiles.iter().map(|t| t.tile.code()).collect())
            .collect();
        assert_eq!(
            got_zoom,
            vec![
                vec!["1_B", "1_Y", "1_R"],
                vec!["7_B", "8_B", "9_B", "10_B", "11_B"],
                vec!["7_K", "8_K", "9_K"],
            ]
        );
    }

    #[test]
    fn preserves_clipped_double_digit_ones_and_detects_edge_felt_tiles() {
        let root = workspace_root();

        // Tight left crop touching the `1` in 10/11/12/13 must not be erased by seam cleanup
        for code in ["10_R", "11_B", "12_K", "13_Y", "13_R", "12_B"] {
            let spr = image::open(root.join(format!("fixtures/tiles/{code}.png")))
                .unwrap()
                .to_rgba8();
            let (sw, sh) = spr.dimensions();
            let expected = Tile::parse(code).unwrap();
            let cls = classify_tile(spr.as_raw(), sw, 3, 0, sw - 3, sh)
                .unwrap_or_else(|| panic!("no classification for clipped {code}"));
            assert_eq!(
                cls.tile, expected,
                "clipped {code} misread as {:?} (conf={:.3}, margin={:.3})",
                cls.tile, cls.confidence, cls.margin
            );
        }

        // Tiles placed in open left edge felt (x=42..84, left of legacy 0.095*w=106 cutoff)
        // must be detected cleanly without triggering false positives on avatars/buttons.
        let orig = image::open(root.join("fixtures/game.png"))
            .unwrap()
            .to_rgba8();
        let (w, h) = orig.dimensions();
        let base_det = detect_board(orig.as_raw(), w, h);
        let b0 = base_det.table_sets[0].bbox;
        let s0 = image::imageops::crop_imm(&orig, b0.x, b0.y, b0.w, b0.h).to_image();

        let mut edge_canvas = orig.clone();
        for y in 0..465u32 {
            for x in 140..990u32 {
                edge_canvas.put_pixel(x, y, image::Rgba([15, 55, 118, 255]));
            }
        }
        image::imageops::overlay(&mut edge_canvas, &s0, 42, 170);
        let det = detect_board(edge_canvas.as_raw(), w, h);
        let got: Vec<Vec<String>> = det
            .table_sets
            .iter()
            .map(|s| s.tiles.iter().map(|t| t.tile.code()).collect())
            .collect();
        assert_eq!(got, vec![vec!["1_B", "1_Y", "1_R"]]);
        assert!(det.warnings.is_empty(), "unexpected warnings: {:?}", det.warnings);
    }

    #[test]
    fn detects_turn_ring_and_match_presence() {
        let path = workspace_root().join("fixtures/game.png");
        let orig = image::open(&path).unwrap().to_rgba8();
        let (w, h) = orig.dimensions();

        // Real screenshot: Rayan's green turn ring is active + wooden rack present
        let active = detect_turn_state(orig.as_raw(), w, h);
        assert!(active.in_match);
        assert!(active.is_my_turn);
        assert!(!active.is_low_time);
        assert!(!active.opponent_turn);

        // Simulate low-time red ring: repaint bottom-left green ring pixels vivid red
        let mut low_time = orig.clone();
        for y in (h * 72 / 100)..(h * 97 / 100) {
            for x in 0..(w * 14 / 100) {
                let p = low_time.get_pixel_mut(x, y);
                if p[1] >= 140 && p[1] as i32 - p[0] as i32 >= 35 {
                    *p = image::Rgba([235, 35, 35, 255]);
                }
            }
        }
        let low_state = detect_turn_state(low_time.as_raw(), w, h);
        assert!(low_state.in_match);
        assert!(!low_state.is_my_turn);
        assert!(low_state.is_low_time);
        assert!(!low_state.opponent_turn);

        // Paint out bottom-left green turn ring -> still in_match, no longer my turn
        let mut opponent_turn = orig.clone();
        for y in (h * 72 / 100)..(h * 97 / 100) {
            for x in 0..(w * 14 / 100) {
                let p = opponent_turn.get_pixel_mut(x, y);
                if p[1] >= 140 && p[1] as i32 - p[0] as i32 >= 35 {
                    *p = image::Rgba([14, 48, 102, 255]);
                }
            }
        }
        let inactive = detect_turn_state(opponent_turn.as_raw(), w, h);
        assert!(inactive.in_match);
        assert!(!inactive.is_my_turn);
        assert!(!inactive.is_low_time);
        assert!(!inactive.opponent_turn);

        // Bright green & red artwork inside the avatar CENTER core must NOT false-trigger turn ring
        let mut green_shirt = opponent_turn.clone();
        for y in (h * 84 / 100)..(h * 90 / 100) {
            for x in (w * 5 / 100)..(w * 9 / 100) {
                green_shirt.put_pixel(x, y, image::Rgba([30, 225, 55, 255]));
            }
        }
        let shirt_state = detect_turn_state(green_shirt.as_raw(), w, h);
        assert!(shirt_state.in_match);
        assert!(!shirt_state.is_my_turn);
        assert!(!shirt_state.is_low_time);

        // Light up green ring around top-left opponent avatar -> opponent_turn == true
        for y in (h * 6 / 100)..(h * 20 / 100) {
            for x in (w * 2 / 100)..(w * 4 / 100) {
                opponent_turn.put_pixel(x, y, image::Rgba([34, 210, 60, 255]));
            }
        }
        let opp_state = detect_turn_state(opponent_turn.as_raw(), w, h);
        assert!(opp_state.in_match);
        assert!(!opp_state.is_my_turn);
        assert!(opp_state.opponent_turn);

        // Solid dark blue menu screen -> not in match
        let lobby = vec![15u8; (w * h * 4) as usize];
        let menu = detect_turn_state(&lobby, w, h);
        assert!(!menu.in_match);
        assert!(!menu.is_my_turn);
        assert!(!menu.is_low_time);
        assert!(!menu.opponent_turn);
    }

    #[test]
    fn detects_empty_table_with_packed_two_row_20_tile_rack() {
        let root = workspace_root();
        let mut canvas = image::open(root.join("fixtures/game.png"))
            .unwrap()
            .to_rgba8();
        let (w, h) = canvas.dimensions();

        // Clear the blue table area completely (simulate Turn 1 empty table)
        for y in 0..465u32 {
            for x in 140..990u32 {
                canvas.put_pixel(x, y, image::Rgba([15, 55, 118, 255]));
            }
        }

        // Pack 11 tiles wall-to-wall across row 1 AND 9 tiles across row 2 of the wooden rack!
        let row1 = [
            "1_K", "2_B", "3_Y", "4_R", "5_K", "6_B", "7_Y", "8_R", "9_K", "10_B", "11_Y",
        ];
        let row2 = [
            "12_R", "13_K", "1_R", "2_Y", "3_B", "7_R", "8_B", "0_K", "0_R",
        ];

        let tile_w = 46u32;
        let tile_h = 68u32;

        // Clear existing 3 rack tiles with wood color before compositing fresh packed rows
        for y in 472..626u32 {
            for x in 252..804u32 {
                let c = if y == 550 || y == 551 {
                    image::Rgba([235, 222, 200, 255]) // bright shelf highlight groove
                } else {
                    image::Rgba([206, 165, 126, 255])
                };
                canvas.put_pixel(x, y, c);
            }
        }

        for (i, code) in row1.iter().enumerate() {
            let spr = image::open(root.join(format!("fixtures/tiles/{code}.png")))
                .unwrap()
                .to_rgba8();
            let resized =
                image::imageops::resize(&spr, tile_w, tile_h, image::imageops::FilterType::Triangle);
            let ox = 258 + (i as u32) * (tile_w + 3);
            let oy = 474;
            image::imageops::overlay(&mut canvas, &resized, ox as i64, oy as i64);
        }
        for (i, code) in row2.iter().enumerate() {
            let spr = image::open(root.join(format!("fixtures/tiles/{code}.png")))
                .unwrap()
                .to_rgba8();
            let resized =
                image::imageops::resize(&spr, tile_w, tile_h, image::imageops::FilterType::Triangle);
            let ox = 258 + (i as u32) * (tile_w + 3);
            let oy = 556;
            image::imageops::overlay(&mut canvas, &resized, ox as i64, oy as i64);
        }

        let det = detect_board(canvas.as_raw(), w, h);
        assert!(det.in_match);
        assert!(det.is_my_turn);
        assert!(det.warnings.is_empty(), "warnings: {:?}", det.warnings);
        assert!(
            det.table_sets.is_empty(),
            "empty table should have 0 table sets, got {:?}",
            det.table_sets
                .iter()
                .map(|s| s.tiles.iter().map(|t| t.tile.code()).collect::<Vec<_>>())
                .collect::<Vec<_>>()
        );
        let got_rack: Vec<String> = det.rack_tiles.iter().map(|t| t.tile.code()).collect();
        let expected: Vec<String> = row1
            .iter()
            .chain(row2.iter())
            .map(|s| s.to_string())
            .collect();
        assert_eq!(got_rack, expected);
    }

    #[test]
    fn detects_staggered_vertically_touching_sets_without_phantom_tiles() {
        let root = workspace_root();
        let orig = image::open(root.join("fixtures/game.png"))
            .unwrap()
            .to_rgba8();
        let (w, h) = orig.dimensions();
        let base_det = detect_board(orig.as_raw(), w, h);

        // Grab real Unity-rendered sets directly from game.png so tile bevels & shadows are authentic:
        // Set 0: [1_B, 1_Y, 1_R] (3 tiles)
        // Set 2: [7_K, 8_K, 9_K] (3 tiles)
        // Set 9: [7_B, 8_B, 9_B, 10_B, 11_B] (5 tiles)
        // Set 18: [7_Y, 8_Y, 9_Y, 0_K, 11_Y] (5 tiles)
        let crop_set = |idx: usize| -> image::RgbaImage {
            let b = base_det.table_sets[idx].bbox;
            image::imageops::crop_imm(&orig, b.x, b.y, b.w, b.h).to_image()
        };
        let s0 = crop_set(0);
        let s2 = crop_set(2);
        let s9 = crop_set(9);
        let s18 = crop_set(18);

        let mut canvas = orig.clone();
        // Clear the blue table area completely
        for y in 0..465u32 {
            for x in 100..1015u32 {
                canvas.put_pixel(x, y, image::Rgba([15, 55, 118, 255]));
            }
        }

        // Composite Row 1 (two separate 3-tile sets with a wide felt gap between them)
        // directly touching Row 2 (an 8-tile-wide staggered block made of Set 9 + Set 18 touching
        // with 1px vertical overlap so Row 1 and Row 2 merge into ONE 4-connected cream blob!).
        let base_x = 180i64;
        let row1_y = 140i64;
        let row2_y = row1_y + (s0.height() as i64) - 2; // Guaranteed vertical contact!

        image::imageops::overlay(&mut canvas, &s0, base_x, row1_y);
        image::imageops::overlay(&mut canvas, &s2, base_x + (s9.width() as i64) + 28, row1_y);
        image::imageops::overlay(&mut canvas, &s9, base_x, row2_y);
        image::imageops::overlay(&mut canvas, &s18, base_x + (s9.width() as i64) - 1, row2_y);

        // Also place one isolated reference set far away so live tile height is realistic
        let s4 = crop_set(4);
        image::imageops::overlay(&mut canvas, &s4, 180, 340);

        let det = detect_board(canvas.as_raw(), w, h);
        let got_table: Vec<Vec<String>> = det
            .table_sets
            .iter()
            .map(|s| s.tiles.iter().map(|t| t.tile.code()).collect())
            .collect();
        // Row 2 has s9 + s18 touching horizontally, so they form one 10-tile strip or two sets;
        // critically, Row 1's two staggered 3-tile sets MUST stay cleanly separated with zero phantom tiles!
        assert_eq!(got_table[0], vec!["1_B", "1_Y", "1_R"], "got_table={got_table:?}");
        assert_eq!(got_table[1], vec!["7_K", "8_K", "9_K"], "got_table={got_table:?}");
        assert_eq!(
            got_table.last().unwrap(),
            &vec!["6_R", "7_R", "8_R"],
            "got_table={got_table:?}"
        );
        let row2_flat: Vec<String> = got_table[2..got_table.len() - 1]
            .iter()
            .flatten()
            .cloned()
            .collect();
        assert_eq!(
            row2_flat,
            vec!["7_B", "8_B", "9_B", "10_B", "11_B", "7_Y", "8_Y", "9_Y", "0_K", "11_Y"],
            "got_table={got_table:?}"
        );
    }

    #[test]
    fn classify_tile_handles_out_of_bounds_without_panicking() {
        let small = vec![200u8; 32 * 32 * 4];
        assert!(extract_glyph_vector(&small, 0, 0, 0, 20, 20).is_none());
        assert!(extract_glyph_vector(&small, 32, 40, 0, 20, 20).is_none());
        assert!(extract_glyph_vector(&small, 32, 0, 40, 20, 20).is_none());
        assert!(classify_tile(&small, 32, 20, 20, 40, 40).is_none());
        assert!(classify_tile(&[], 32, 0, 0, 20, 20).is_none());
    }
}
