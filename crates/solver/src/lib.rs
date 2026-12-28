pub mod dp;
pub mod plan;
pub mod strategy;
pub mod types;

use crate::dp::{solve_dp, solve_dp_score_only, Score, TileCounts};
pub use crate::plan::{compile_move_plan, MovePlan, MoveStep, TileSource, TileTransfer};
pub use crate::strategy::{
    evaluate_rack, recommend_strategies, GameMode, PlanKind, RackHealth, StrategicAdvice,
    StrategyPlan,
};
pub use crate::types::{Color, JokerColor, Objective, SolveOptions, SolveResult, Tile, TileSet};

/// Solve a Rummikub board state given the existing grouped table sets and the player's rack.
///
/// Guarantees:
/// - Globally optimal play for `options.objective` (`MaxTiles` or `MaxPoints`).
/// - Exact 30-point initial meld validation (including exact substituted joker value).
/// - When `options.minimize_disruption` is enabled, preserves a maximal subset of untouched
///   existing table sets without sacrificing any optimality.
/// - Runs a strict post-solve invariant verifier before returning.
pub fn solve_board(
    table_sets: &[Vec<Tile>],
    rack: &[Tile],
    options: SolveOptions,
) -> SolveResult {
    let rack_counts = TileCounts::from_tiles(rack);
    let all_table_tiles: Vec<Tile> = table_sets.iter().flatten().copied().collect();
    let total_table_counts = TileCounts::from_tiles(&all_table_tiles);

    // Guard against impossible >2 copies of any tile (e.g. scan glitch or manual typo)
    // in both initial meld and normal play.
    if has_deck_overflow(&total_table_counts, &rack_counts) {
        return unplayable_result(table_sets, rack);
    }

    if options.initial_meld {
        let rack_jokers: Vec<JokerColor> = rack
            .iter()
            .filter_map(|t| match t {
                Tile::Joker { color } => Some(*color),
                _ => None,
            })
            .collect();

        let empty_table = TileCounts::default();
        let Some(dp_sol) = solve_dp(
            &empty_table,
            &rack_counts,
            options.objective,
            true,
            &rack_jokers,
        ) else {
            return unplayable_result(table_sets, rack);
        };

        if dp_sol.score.tiles_played == 0 {
            return unplayable_result(table_sets, rack);
        }

        let (played_from_rack, remaining_rack) =
            split_rack(rack, &dp_sol.played_real, dp_sol.jokers_played);

        // Keep all existing table sets untouched during initial meld
        let kept_sets: Vec<usize> = (0..table_sets.len()).collect();
        let mut full_table: Vec<TileSet> = table_sets
            .iter()
            .filter_map(|raw| TileSet::try_from_tiles(raw))
            .collect();
        full_table.extend(dp_sol.sets.iter().cloned());

        let result = SolveResult {
            playable: true,
            tiles_played: dp_sol.score.tiles_played as u32,
            points_played: dp_sol.score.points_played as u32,
            jokers_played: dp_sol.score.jokers_played as u32,
            played_from_rack,
            remaining_rack,
            kept_sets,
            touched_sets: Vec::new(),
            new_sets: dp_sol.sets,
            full_table,
        };
        debug_assert!(verify_solution(table_sets, rack, &result, options).is_ok());
        return result;
    }

    // Normal play: pass 1 ultra-fast score-only solve to find global optimum
    let Some(target_score) = solve_dp_score_only(
        &total_table_counts,
        &rack_counts,
        options.objective,
        false,
    ) else {
        return unplayable_result(table_sets, rack);
    };

    if target_score.tiles_played == 0 {
        return unplayable_result(table_sets, rack);
    }

    // Parse existing table sets so we know which ones are individually valid & lockable
    let parsed_table: Vec<Option<TileSet>> = table_sets
        .iter()
        .map(|raw| TileSet::try_from_tiles(raw))
        .collect();

    let mut locked = vec![false; table_sets.len()];
    let mut free_table = total_table_counts;

    if options.minimize_disruption && !table_sets.is_empty() {
        let set_counts: Vec<TileCounts> = table_sets
            .iter()
            .map(|s| TileCounts::from_tiles(s))
            .collect();

        // Order longer valid sets first so big runs stay intact whenever possible
        let mut order: Vec<usize> = (0..table_sets.len())
            .filter(|&i| parsed_table[i].is_some())
            .collect();
        order.sort_by(|&a, &b| table_sets[b].len().cmp(&table_sets[a].len()));

        lock_sets_batch(
            &order,
            &set_counts,
            &mut free_table,
            &mut locked,
            &rack_counts,
            options.objective,
            target_score,
        );
    }

    // Final single reconstruction pass on ONLY the minimal unlocked sub-board!
    let unlocked_jokers = collect_unlocked_jokers(table_sets, &locked, None, rack);
    let Some(best_sub_sol) = solve_dp(
        &free_table,
        &rack_counts,
        options.objective,
        false,
        &unlocked_jokers,
    ) else {
        return unplayable_result(table_sets, rack);
    };

    let mut kept_sets = Vec::new();
    let mut touched_sets = Vec::new();
    let mut full_table = Vec::new();

    for (i, is_locked) in locked.iter().enumerate() {
        if *is_locked {
            kept_sets.push(i);
            full_table.push(parsed_table[i].clone().unwrap());
        } else {
            touched_sets.push(i);
        }
    }
    full_table.extend(best_sub_sol.sets.iter().cloned());

    let (played_from_rack, remaining_rack) =
        split_rack(rack, &best_sub_sol.played_real, best_sub_sol.jokers_played);

    let result = SolveResult {
        playable: true,
        tiles_played: best_sub_sol.score.tiles_played as u32,
        points_played: best_sub_sol.score.points_played as u32,
        jokers_played: best_sub_sol.score.jokers_played as u32,
        played_from_rack,
        remaining_rack,
        kept_sets,
        touched_sets,
        new_sets: best_sub_sol.sets,
        full_table,
    };

    debug_assert!(verify_solution(table_sets, rack, &result, options).is_ok());
    result
}

/// Strictly verify every Rummikub invariant on a `SolveResult`.
pub fn verify_solution(
    table_sets: &[Vec<Tile>],
    rack: &[Tile],
    result: &SolveResult,
    options: SolveOptions,
) -> Result<(), String> {
    if !result.playable {
        return Ok(());
    }

    // 1. Every newly formed set must be valid
    for (i, set) in result.new_sets.iter().enumerate() {
        if !set.is_valid() {
            return Err(format!("new_sets[{i}] is invalid: {set:?}"));
        }
    }

    // 2. Partition of rack: played + remaining == rack
    let rack_c = TileCounts::from_tiles(rack);
    let mut recon_rack = TileCounts::from_tiles(&result.played_from_rack);
    recon_rack.add_counts(&TileCounts::from_tiles(&result.remaining_rack));
    if rack_c != recon_rack {
        return Err("played_from_rack + remaining_rack != rack".to_string());
    }

    // 3. Tile conservation (including exact joker color identity)
    if options.initial_meld {
        let played_c = TileCounts::from_tiles(&result.played_from_rack);
        let new_tiles: Vec<Tile> = result
            .new_sets
            .iter()
            .flat_map(|s| s.tiles().iter().copied())
            .collect();
        let new_c = TileCounts::from_tiles(&new_tiles);
        if played_c != new_c {
            return Err("initial meld new_sets tiles != played_from_rack".to_string());
        }
        if count_joker_colors(&result.played_from_rack) != count_joker_colors(&new_tiles) {
            return Err("initial meld joker color mismatch".to_string());
        }
        let pts: u32 = result.new_sets.iter().map(TileSet::points).sum();
        if pts < 30 {
            return Err(format!("initial meld points {pts} < 30"));
        }
    } else {
        // Touched table tiles + played rack tiles == new_sets tiles
        let mut expected = TileCounts::from_tiles(&result.played_from_rack);
        let mut expected_tiles = result.played_from_rack.clone();
        for &idx in &result.touched_sets {
            expected.add_counts(&TileCounts::from_tiles(&table_sets[idx]));
            expected_tiles.extend_from_slice(&table_sets[idx]);
        }
        let actual_tiles: Vec<Tile> = result
            .new_sets
            .iter()
            .flat_map(|s| s.tiles().iter().copied())
            .collect();
        let actual = TileCounts::from_tiles(&actual_tiles);
        if expected != actual {
            return Err(format!(
                "tile conservation failed: expected {expected:?}, got {actual:?}"
            ));
        }
        if count_joker_colors(&expected_tiles) != count_joker_colors(&actual_tiles) {
            return Err("joker color conservation failed".to_string());
        }

        // Kept + touched must partition 0..table_sets.len()
        if result.kept_sets.len() + result.touched_sets.len() != table_sets.len() {
            return Err("kept_sets + touched_sets do not partition table_sets".to_string());
        }
    }

    Ok(())
}

fn count_joker_colors(tiles: &[Tile]) -> (usize, usize) {
    let mut black = 0usize;
    let mut red = 0usize;
    for &t in tiles {
        match t {
            Tile::Joker {
                color: JokerColor::Black,
            } => black += 1,
            Tile::Joker {
                color: JokerColor::Red,
            } => red += 1,
            _ => {}
        }
    }
    (black, red)
}

fn has_deck_overflow(table: &TileCounts, rack: &TileCounts) -> bool {
    if table.jokers.saturating_add(rack.jokers) > 2 {
        return true;
    }
    for n in 0..13 {
        for c in 0..4 {
            if table.counts[n][c].saturating_add(rack.counts[n][c]) > 2 {
                return true;
            }
        }
    }
    false
}

/// Divide-and-conquer set locking: locks maximal untouched table sets in O(k log(N/k)) DP calls
/// instead of O(N) sequential calls, keeping large blocks untouched in a single probe.
fn lock_sets_batch(
    candidates: &[usize],
    set_counts: &[TileCounts],
    free_table: &mut TileCounts,
    locked: &mut [bool],
    rack_counts: &TileCounts,
    objective: Objective,
    target_score: Score,
) {
    if candidates.is_empty() {
        return;
    }
    let mut trial = *free_table;
    let mut ok = true;
    for &idx in candidates {
        if !trial.sub_counts(&set_counts[idx]) {
            ok = false;
            break;
        }
    }
    if ok && solve_dp_score_only(&trial, rack_counts, objective, false) == Some(target_score) {
        *free_table = trial;
        for &idx in candidates {
            locked[idx] = true;
        }
        return;
    }
    if candidates.len() == 1 {
        return;
    }
    let mid = candidates.len() / 2;
    lock_sets_batch(
        &candidates[..mid],
        set_counts,
        free_table,
        locked,
        rack_counts,
        objective,
        target_score,
    );
    lock_sets_batch(
        &candidates[mid..],
        set_counts,
        free_table,
        locked,
        rack_counts,
        objective,
        target_score,
    );
}

fn unplayable_result(table_sets: &[Vec<Tile>], rack: &[Tile]) -> SolveResult {
    let kept_sets: Vec<usize> = (0..table_sets.len()).collect();
    let full_table: Vec<TileSet> = table_sets
        .iter()
        .filter_map(|raw| TileSet::try_from_tiles(raw))
        .collect();
    SolveResult {
        playable: false,
        tiles_played: 0,
        points_played: 0,
        jokers_played: 0,
        played_from_rack: Vec::new(),
        remaining_rack: rack.to_vec(),
        kept_sets,
        touched_sets: Vec::new(),
        new_sets: Vec::new(),
        full_table,
    }
}

fn collect_unlocked_jokers(
    table_sets: &[Vec<Tile>],
    locked: &[bool],
    extra_lock: Option<usize>,
    rack: &[Tile],
) -> Vec<JokerColor> {
    let mut out = Vec::new();
    for (i, set) in table_sets.iter().enumerate() {
        if locked[i] || extra_lock == Some(i) {
            continue;
        }
        for &t in set {
            if let Tile::Joker { color } = t {
                out.push(color);
            }
        }
    }
    for &t in rack {
        if let Tile::Joker { color } = t {
            out.push(color);
        }
    }
    out
}

pub(crate) fn split_rack(rack: &[Tile], played_real: &[[u8; 4]; 13], jokers_played: u8) -> (Vec<Tile>, Vec<Tile>) {
    let mut need_real = *played_real;
    let mut need_jokers = jokers_played;
    let mut played = Vec::new();
    let mut remaining = Vec::new();

    for &tile in rack {
        match tile {
            Tile::Number { color, value } if (1..=13).contains(&value) => {
                let slot = &mut need_real[(value - 1) as usize][color as usize];
                if *slot > 0 {
                    *slot -= 1;
                    played.push(tile);
                } else {
                    remaining.push(tile);
                }
            }
            Tile::Number { .. } => {
                remaining.push(tile);
            }
            Tile::Joker { .. } => {
                if need_jokers > 0 {
                    need_jokers -= 1;
                    played.push(tile);
                } else {
                    remaining.push(tile);
                }
            }
        }
    }
    (played, remaining)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_set(codes: &[&str]) -> Vec<Tile> {
        codes.iter().map(|s| Tile::parse(s).unwrap()).collect()
    }

    #[test]
    fn simple_run_and_group_preserves_untouched_sets() {
        let table = vec![
            parse_set(&["1_R", "2_R", "3_R", "4_R", "5_R", "6_R"]),
            parse_set(&["10_K", "10_B", "10_Y"]),
            parse_set(&["7_B", "8_B", "9_B"]),
        ];
        let rack = parse_set(&["10_R", "1_K"]);
        let res = solve_board(&table, &rack, SolveOptions::default());

        assert!(res.playable);
        assert_eq!(res.tiles_played, 1);
        assert_eq!(res.played_from_rack, parse_set(&["10_R"]));
        // Only the 10s group should be touched; the 6-tile run and 7-8-9B stay untouched!
        assert_eq!(res.kept_sets, vec![0, 2]);
        assert_eq!(res.touched_sets, vec![1]);
        assert!(verify_solution(&table, &rack, &res, SolveOptions::default()).is_ok());
    }

    #[test]
    fn complex_rearrangement_from_game_png() {
        // Exact ground-truth board from fixtures/game.png!
        let table = vec![
            parse_set(&["6_Y", "6_K", "6_R"]),
            parse_set(&["5_B", "6_B", "7_B"]),
            parse_set(&["9_Y", "10_Y", "11_Y"]),
            parse_set(&["0_K", "9_K", "9_Y"]),
            parse_set(&["1_R", "2_R", "3_R", "4_R", "5_R", "6_R"]),
            parse_set(&["4_B", "4_K", "4_Y"]),
            parse_set(&["11_R", "12_R", "13_R"]),
            parse_set(&["4_Y", "5_Y", "6_Y", "7_Y"]),
            parse_set(&["12_K", "12_B", "12_R"]),
            parse_set(&["13_K", "13_B", "13_Y"]),
            parse_set(&["12_B", "12_K", "12_Y"]),
            parse_set(&["5_K", "5_B", "5_R"]),
            parse_set(&["11_R", "11_B", "11_Y"]),
            parse_set(&["7_Y", "7_B", "7_R"]),
            parse_set(&["10_R", "10_B", "10_Y"]),
            parse_set(&["10_K", "10_B", "10_R"]),
            parse_set(&["8_B", "8_R", "8_Y"]),
            parse_set(&["2_B", "3_B", "4_B"]),
            parse_set(&["8_K", "8_B", "8_R"]),
        ];
        let rack = parse_set(&["1_K"]);
        let res = solve_board(&table, &rack, SolveOptions::default());

        // Can 1_K be played? Wait: 1_K needs either (1_B, 1_Y) or (2_K, 3_K) or Joker!
        // There IS a joker 0_K on the table in [0_K, 9_K, 9_Y]!
        // Can 0_K be freed? Wait: [9_Y, 10_Y, 11_Y] + [9_K, 9_Y, 0_K] -> if 0_K is freed,
        // where do 9_K and 9_Y go? Let's see what the exact solver finds!
        assert!(verify_solution(&table, &rack, &res, SolveOptions::default()).is_ok());
        // Check with an extra rack tile (e.g. 2_K, 3_K or 1_B) that IS definitely playable:
        let rack2 = parse_set(&["1_K", "1_B", "1_Y"]);
        let res2 = solve_board(&table, &rack2, SolveOptions::default());
        assert!(res2.playable);
        assert_eq!(res2.tiles_played, 3);
        assert_eq!(res2.touched_sets.len(), 0); // Pure rack group needs 0 table edits!
        assert!(verify_solution(&table, &rack2, &res2, SolveOptions::default()).is_ok());
    }

    #[test]
    fn initial_meld_30_point_boundary_with_joker() {
        let opts = SolveOptions {
            objective: Objective::MaxTiles,
            initial_meld: true,
            minimize_disruption: true,
        };

        // 9_R + 10_R + Joker(=11_R) = 30 points -> valid initial meld!
        let rack_ok = parse_set(&["9_R", "10_R", "0_K"]);
        let res_ok = solve_board(&[], &rack_ok, opts);
        assert!(res_ok.playable);
        assert_eq!(res_ok.tiles_played, 3);
        assert_eq!(res_ok.points_played, 30);
        assert!(verify_solution(&[], &rack_ok, &res_ok, opts).is_ok());

        // 8_R + 9_R + Joker(max=10_R) = 27 points < 30 -> NOT valid initial meld!
        let rack_short = parse_set(&["8_R", "9_R", "0_K"]);
        let res_short = solve_board(&[], &rack_short, opts);
        assert!(!res_short.playable);

        // 9_R + 9_B + 9_K = 27 < 30, plus 1_Y + 2_Y + 3_Y = 6 -> total 33 >= 30!
        let rack_two_sets = parse_set(&["9_R", "9_B", "9_K", "1_Y", "2_Y", "3_Y"]);
        let res_two = solve_board(&[], &rack_two_sets, opts);
        assert!(res_two.playable);
        assert_eq!(res_two.tiles_played, 6);
        assert_eq!(res_two.points_played, 33);
        assert!(verify_solution(&[], &rack_two_sets, &res_two, opts).is_ok());
    }

    #[test]
    fn conserves_joker_on_tie_and_handles_duplicates() {
        // Table empty; rack has two identical runs plus a joker that can't extend count beyond 6
        let rack = parse_set(&["1_R", "2_R", "3_R", "1_R", "2_R", "3_R", "0_K"]);
        // Actually joker CAN extend one run to 4_R so 7 tiles played!
        let res = solve_board(&[], &rack, SolveOptions::default());
        assert!(res.playable);
        assert_eq!(res.tiles_played, 7);
        assert!(verify_solution(&[], &rack, &res, SolveOptions::default()).is_ok());

        // Now rack has [7_K, 7_B, 7_Y, 7_R, 0_K]: max 4 tiles playable (cannot make 5-tile group),
        // so it MUST play 7_K, 7_B, 7_Y, 7_R and keep 0_K on the rack!
        let rack_tie = parse_set(&["7_K", "7_B", "7_Y", "7_R", "0_K"]);
        let res_tie = solve_board(&[], &rack_tie, SolveOptions::default());
        assert!(res_tie.playable);
        assert_eq!(res_tie.tiles_played, 4);
        assert_eq!(res_tie.jokers_played, 0);
        assert_eq!(res_tie.remaining_rack, parse_set(&["0_K"]));
        assert!(verify_solution(&[], &rack_tie, &res_tie, SolveOptions::default()).is_ok());
    }

    #[test]
    fn double_joker_in_single_run_and_group() {
        // Two jokers + one 13_K -> valid run [11, 12, 13] or group [13, 13, 13]
        let rack = parse_set(&["13_K", "0_K", "0_R"]);
        let res = solve_board(&[], &rack, SolveOptions::default());
        assert!(res.playable);
        assert_eq!(res.tiles_played, 3);
        assert!(verify_solution(&[], &rack, &res, SolveOptions::default()).is_ok());

        // Initial meld with 13_K + 0_K + 0_R:
        // Group [13_K, J(13), J(13)] = 39 points >= 30!
        let opts = SolveOptions {
            objective: Objective::MaxPoints,
            initial_meld: true,
            minimize_disruption: true,
        };
        let res_im = solve_board(&[], &rack, opts);
        assert!(res_im.playable);
        assert_eq!(res_im.points_played, 39);
        assert!(verify_solution(&[], &rack, &res_im, opts).is_ok());
    }

    #[test]
    fn move_plan_anchors_extended_set_with_single_drag() {
        let table = vec![
            parse_set(&["6_R", "7_R", "8_R"]),
            parse_set(&["10_K", "10_B", "10_Y"]),
        ];
        let rack = parse_set(&["5_R", "1_K"]);
        let res = solve_board(&table, &rack, SolveOptions::default());
        let plan = compile_move_plan(&table, &res);

        assert_eq!(plan.total_drags, 1);
        assert!(plan.dissolved_sets.is_empty());
        assert_eq!(plan.steps.len(), 1);
        match &plan.steps[0] {
            MoveStep::ModifySet {
                anchor_set_idx,
                removed,
                added,
                ..
            } => {
                assert_eq!(*anchor_set_idx, 0);
                assert!(removed.is_empty());
                assert_eq!(added.len(), 1);
                assert_eq!(added[0].from, TileSource::Rack);
                assert_eq!(added[0].tile, Tile::parse("5_R").unwrap());
            }
            other => panic!("expected ModifySet, got {other:?}"),
        }
    }

    #[test]
    fn smart_strategy_holds_joker_when_gain_is_only_one_tile_but_endgame_dumps_it() {
        let table = vec![parse_set(&["5_R", "6_R", "7_R"])];
        // Rack: 8_R can extend table cleanly; 0_K would only add +1 extra tile (not a win since 1_K remains)
        let rack = parse_set(&["8_R", "0_K", "1_K", "2_B"]);

        let smart = recommend_strategies(&table, &rack, GameMode::Smart);
        assert!(smart.playable);
        assert_eq!(smart.plans[0].kind, PlanKind::HoldJoker);
        assert_eq!(smart.plans[0].solution.jokers_played, 0);
        assert_eq!(smart.plans[0].solution.tiles_played, 1);
        // Alternate plan offers spending the joker
        assert!(smart.plans.iter().any(|p| p.kind == PlanKind::UseJoker));

        // In Endgame mode, dumping the -30pt joker is prioritized!
        let endgame = recommend_strategies(&table, &rack, GameMode::Endgame);
        assert!(endgame.playable);
        assert_eq!(endgame.plans[0].kind, PlanKind::MaxPoints);
        assert_eq!(endgame.plans[0].solution.jokers_played, 1);
    }

    #[test]
    fn winning_move_always_ranks_first_even_with_joker() {
        let table = vec![parse_set(&["5_R", "6_R", "7_R"])];
        let rack = parse_set(&["8_R", "0_K"]);
        let advice = recommend_strategies(&table, &rack, GameMode::Smart);
        assert!(advice.playable);
        assert_eq!(advice.plans.len(), 1);
        assert_eq!(advice.plans[0].kind, PlanKind::Win);
        assert!(advice.plans[0].solution.remaining_rack.is_empty());
    }

    #[test]
    fn deck_overflow_never_panics_and_returns_unplayable() {
        // 3 copies of 8_R (impossible in a 106-tile deck, e.g. from a scan glitch or typo)
        let table = vec![
            parse_set(&["6_R", "7_R", "8_R"]),
            parse_set(&["8_R", "8_B", "8_K"]),
            parse_set(&["8_R", "9_R", "10_R"]),
        ];
        let rack = parse_set(&["1_K"]);
        let res = solve_board(&table, &rack, SolveOptions::default());
        assert!(!res.playable);
    }

    #[test]
    fn move_plan_orders_consumers_before_modify_sets_to_eliminate_parking() {
        // Set 0: [3_R, 4_R, 5_R] -> edited to [4_R, 5_R, 6_R] (removes 3_R, adds 6_R from rack)
        // New set: [3_R(from set 0), 3_B(rack), 3_K(rack)]
        // Consumer CreateSet MUST run before ModifySet(0) so 3_R is dragged directly without parking!
        let table = vec![parse_set(&["3_R", "4_R", "5_R"])];
        let rack = parse_set(&["6_R", "3_B", "3_K"]);
        let res = solve_board(&table, &rack, SolveOptions::default());
        assert!(res.playable);
        let plan = compile_move_plan(&table, &res);

        assert_eq!(plan.steps.len(), 2);
        assert!(
            matches!(plan.steps[0], MoveStep::CreateSet { .. }),
            "expected CreateSet first so 3_R is pulled directly without parking, got {:?}",
            plan.steps
        );
        assert!(matches!(
            plan.steps[1],
            MoveStep::ModifySet { anchor_set_idx: 0, .. }
        ));
        assert_eq!(plan.total_drags, 4);
    }

    #[test]
    fn move_plan_handles_two_set_swap_cycle_cleanly() {
        // Set 0: [5_R, 5_B, 5_K, 6_R? no valid]: construct a synthetic 2-set swap via SolveResult
        // Set 0 before: [4_R, 5_R, 6_R], after: [4_R, 5_R, 0_K] (removes 6_R, adds 0_K from set 1)
        // Set 1 before: [6_B, 6_Y, 0_K], after: [6_B, 6_Y, 6_R] (removes 0_K, adds 6_R from set 0)
        let table = vec![
            parse_set(&["4_R", "5_R", "6_R"]),
            parse_set(&["6_B", "6_Y", "0_K"]),
        ];
        let set0_after = TileSet::try_from_tiles(&parse_set(&["4_R", "5_R", "0_K"])).unwrap();
        let set1_after = TileSet::try_from_tiles(&parse_set(&["6_B", "6_Y", "6_R"])).unwrap();
        let res = SolveResult {
            playable: true,
            tiles_played: 0,
            points_played: 0,
            jokers_played: 0,
            played_from_rack: Vec::new(),
            remaining_rack: Vec::new(),
            kept_sets: Vec::new(),
            touched_sets: vec![0, 1],
            new_sets: vec![set0_after.clone(), set1_after.clone()],
            full_table: vec![set0_after, set1_after],
        };
        let plan = compile_move_plan(&table, &res);
        assert_eq!(plan.steps.len(), 2);
        // 2 placement drags + 1 genuine cycle parking drag = 3 total physical drags
        assert_eq!(plan.total_drags, 3);
    }

    #[test]
    fn initial_meld_and_pure_rack_compile_create_set_steps() {
        let rack_im = parse_set(&["10_R", "10_B", "10_K", "1_R", "2_R", "3_R"]);
        let im = recommend_strategies(&[], &rack_im, GameMode::InitialMeld);
        assert!(im.playable);
        assert_eq!(im.plans[0].kind, PlanKind::Win);
        assert_eq!(im.plans[0].move_plan.steps.len(), 2);
        assert_eq!(im.plans[0].move_plan.total_drags, 6);

        let table = vec![parse_set(&["1_B", "2_B", "3_B"])];
        let rack_pr = parse_set(&["10_R", "10_B", "10_K", "9_Y"]);
        let pr = recommend_strategies(&table, &rack_pr, GameMode::Smart);
        assert!(pr.playable);
        assert!(pr.plans[0].solution.touched_sets.is_empty());
        assert_eq!(pr.plans[0].move_plan.steps.len(), 1);
        assert_eq!(pr.plans[0].move_plan.total_drags, 3);
    }

    #[test]
    fn endgame_dumps_30pt_joker_over_low_number_tile() {
        let table = vec![parse_set(&["5_R", "5_B", "5_K"])];
        let rack = parse_set(&["5_Y", "0_K", "1_B", "2_K"]);
        let endgame = recommend_strategies(&table, &rack, GameMode::Endgame);
        assert!(endgame.playable);
        assert_eq!(endgame.plans[0].solution.jokers_played, 1);
        assert_eq!(endgame.plans[0].solution.played_from_rack, parse_set(&["0_K"]));
        assert_eq!(endgame.plans[0].rack_after.deadwood_points, 8);
    }

    #[test]
    fn joker_color_identity_preserved_in_solution_and_modify_set() {
        let table = vec![parse_set(&["7_R", "7_B", "7_Y"])];
        let rack = parse_set(&["0_K", "0_R"]);
        let endgame = recommend_strategies(&table, &rack, GameMode::Endgame);
        assert!(endgame.playable);
        let plan = &endgame.plans[0];
        assert_eq!(plan.solution.played_from_rack, parse_set(&["0_K"]));
        assert_eq!(plan.solution.remaining_rack, parse_set(&["0_R"]));
        assert!(verify_solution(
            &table,
            &rack,
            &plan.solution,
            SolveOptions {
                objective: Objective::MaxPoints,
                ..SolveOptions::default()
            }
        )
        .is_ok());
        match &plan.move_plan.steps[0] {
            MoveStep::ModifySet { after, added, .. } => {
                assert_eq!(added.len(), 1);
                assert_eq!(added[0].tile, Tile::joker(JokerColor::Black));
                assert!(after.tiles().contains(&Tile::joker(JokerColor::Black)));
                assert!(!after.tiles().contains(&Tile::joker(JokerColor::Red)));
            }
            other => panic!("expected ModifySet, got {other:?}"),
        }
    }

    #[test]
    fn initial_meld_ranks_win_above_hold_joker() {
        let rack = parse_set(&["10_R", "10_B", "10_K", "0_K"]);
        let advice = recommend_strategies(&[], &rack, GameMode::InitialMeld);
        assert!(advice.playable);
        assert_eq!(advice.plans[0].kind, PlanKind::Win);
        assert!(advice.plans[0].solution.remaining_rack.is_empty());
        assert_eq!(advice.plans[0].move_plan.steps.len(), 1);
        assert_eq!(advice.plans[0].move_plan.total_drags, 4);
    }

    #[test]
    fn initial_meld_rejects_deck_overflow_and_invalid_values_never_panic() {
        let opts = SolveOptions {
            objective: Objective::MaxTiles,
            initial_meld: true,
            minimize_disruption: true,
        };
        let table = vec![
            parse_set(&["10_R", "11_R", "12_R"]),
            parse_set(&["10_R", "10_B", "10_K"]),
        ];
        let rack_overflow = parse_set(&["10_R", "10_Y", "10_B"]);
        assert!(!solve_board(&table, &rack_overflow, opts).playable);

        let rack_triple = parse_set(&["10_R", "10_R", "10_R", "11_R", "12_R"]);
        assert!(!solve_board(&[], &rack_triple, opts).playable);

        // Out-of-range tile values (e.g. from external JSON) must never panic split_rack
        let mut bad_rack = parse_set(&["10_R", "11_R", "12_R"]);
        bad_rack.push(Tile::Number {
            color: Color::Red,
            value: 0,
        });
        bad_rack.push(Tile::Number {
            color: Color::Blue,
            value: 99,
        });
        let res = solve_board(&[], &bad_rack, SolveOptions::default());
        assert!(res.playable);
        assert_eq!(res.tiles_played, 3);
        assert_eq!(res.remaining_rack.len(), 2);
    }

    #[test]
    fn try_from_tiles_rejects_joker_before_one_and_scrambled_runs() {
        assert!(TileSet::try_from_tiles(&parse_set(&["0_K", "1_R", "2_R"])).is_none());
        assert!(TileSet::try_from_tiles(&parse_set(&["12_R", "13_R", "0_K"])).is_none());
        assert!(TileSet::try_from_tiles(&parse_set(&["7_R", "6_R", "8_R"])).is_none());
        assert!(TileSet::try_from_tiles(&parse_set(&["0_K", "0_R", "0_K"])).is_none());
        assert!(TileSet::try_from_tiles(&parse_set(&["2_K", "0_R", "4_K"])).is_some());
        assert!(TileSet::try_from_tiles(&parse_set(&["6_R", "5_R", "4_R"])).is_some());
    }
}
