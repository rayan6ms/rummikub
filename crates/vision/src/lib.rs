pub mod classify;
pub mod detect;
pub mod templates;

pub use classify::{classify_tile, extract_glyph_vector, Classification};
pub use detect::{detect_board, BBox, BoardDetection, DetectedSet, DetectedTile};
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
        assert!(sol.playable);
        assert_eq!(sol.tiles_played, 3);
        assert!(sol.remaining_rack.is_empty());
        assert!(sol.kept_sets.len() >= 14);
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

        for (rw, rh) in [(900u32, 506u32), (1600u32, 900u32)] {
            let resized = image::imageops::resize(
                &orig,
                rw,
                rh,
                image::imageops::FilterType::Triangle,
            );
            let det = detect_board(resized.as_raw(), rw, rh);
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
}
