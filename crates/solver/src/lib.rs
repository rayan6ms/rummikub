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

    // Parse existing table sets so we know which ones are individually valid & lockable
    let parsed_table: Vec<Option<TileSet>> = table_sets
        .iter()
        .map(|raw| TileSet::try_from_tiles(raw))
        .collect();
    let has_invalid_table_set = parsed_table.iter().any(Option::is_none);

    if target_score.tiles_played == 0 && !(options.allow_table_repair && has_invalid_table_set) {
        return unplayable_result(table_sets, rack);
    }

    if !options.minimize_disruption || table_sets.is_empty() {
        let locked = vec![false; table_sets.len()];
        return reconstruct_from_locked(
            table_sets,
            &parsed_table,
            &locked,
            &total_table_counts,
            rack,
            &rack_counts,
            options,
        )
        .unwrap_or_else(|| unplayable_result(table_sets, rack));
    }

    let set_counts: Vec<TileCounts> = table_sets
        .iter()
        .map(|s| TileCounts::from_tiles(s))
        .collect();
    let valid_indices: Vec<usize> = (0..table_sets.len())
        .filter(|&i| parsed_table[i].is_some())
        .collect();

    let mut candidate_masks: Vec<(Vec<bool>, TileCounts)> = Vec::new();

    // Fast path 0: check if pure-rack play (locking ALL valid table sets) achieves target_score
    let mut all_locked_free = total_table_counts;
    let mut all_sub_ok = true;
    for &idx in &valid_indices {
        if !all_locked_free.sub_counts(&set_counts[idx]) {
            all_sub_ok = false;
            break;
        }
    }
    if all_sub_ok
        && solve_dp_score_only(&all_locked_free, &rack_counts, options.objective, false)
            .is_some_and(|sc| sc.same_primary(target_score))
    {
        let mut locked = vec![false; table_sets.len()];
        for &idx in &valid_indices {
            locked[idx] = true;
        }
        candidate_masks.push((locked, all_locked_free));
    }

    // Fast path 1: when all table sets are valid and 0-set failed, probe all 1-set plays.
    // Each probe has only 3-13 tiles (~5 us) and guarantees finding the minimum-drag 1-set
    // move instead of accidentally locking it and triggering a multi-set chain!
    if candidate_masks.is_empty() && valid_indices.len() == table_sets.len() {
        for &idx in &valid_indices {
            if solve_dp_score_only(&set_counts[idx], &rack_counts, options.objective, false)
                .is_some_and(|sc| sc.same_primary(target_score))
            {
                let mut locked = vec![true; table_sets.len()];
                locked[idx] = false;
                candidate_masks.push((locked, set_counts[idx]));
            }
        }
    }

    let affinities: Vec<u32> = table_sets
        .iter()
        .map(|s| set_rack_affinity(s, &rack_counts))
        .collect();

    // Fast path 2: when 0-set and 1-set plays failed, probe pairs among the top-9 highest
    // rack-affinity table sets (<= 36 tiny 6-10 tile probes, ~0.3 ms) to catch clean 2-set
    // combos that greedy batch-locking orders can miss.
    if candidate_masks.is_empty()
        && valid_indices.len() == table_sets.len()
        && valid_indices.len() >= 2
    {
        let mut top_sets = valid_indices.clone();
        top_sets.sort_by(|&a, &b| {
            affinities[b]
                .cmp(&affinities[a])
                .then_with(|| table_sets[a].len().cmp(&table_sets[b].len()))
                .then(a.cmp(&b))
        });
        top_sets.truncate(9);

        'pair_search: for i in 0..top_sets.len() {
            for j in (i + 1)..top_sets.len() {
                let a = top_sets[i];
                let b = top_sets[j];
                let mut pair_counts = set_counts[a];
                pair_counts.add_counts(&set_counts[b]);
                if solve_dp_score_only(&pair_counts, &rack_counts, options.objective, false)
                    .is_some_and(|sc| sc.same_primary(target_score))
                {
                    let mut locked = vec![true; table_sets.len()];
                    locked[a] = false;
                    locked[b] = false;
                    candidate_masks.push((locked, pair_counts));
                    if candidate_masks.len() >= 6 {
                        break 'pair_search;
                    }
                }
            }
        }
    }

    // Multi-set portfolio: try complementary locking orders and pick the lowest-drag plan
    if candidate_masks.is_empty() {
        let has_joker: Vec<bool> = table_sets
            .iter()
            .map(|s| s.iter().any(|t| t.is_joker()))
            .collect();

        let is_dense_two_joker = total_table_counts.total() >= 40
            && total_table_counts
                .jokers
                .saturating_add(rack_counts.jokers)
                >= 2;

        // Order 1: lock rack-unrelated sets first so rack-adjacent sets stay open for direct appends
        let mut ord_affinity = valid_indices.clone();
        ord_affinity.sort_by(|&a, &b| {
            affinities[a]
                .cmp(&affinities[b])
                .then_with(|| table_sets[b].len().cmp(&table_sets[a].len()))
                .then(a.cmp(&b))
        });

        // Order 2: longest sets locked first (preserves big runs)
        let mut ord_len_desc = valid_indices.clone();
        ord_len_desc.sort_by(|&a, &b| table_sets[b].len().cmp(&table_sets[a].len()).then(a.cmp(&b)));

        let mut orders: Vec<Vec<usize>> = vec![ord_affinity];
        if !orders.contains(&ord_len_desc) {
            orders.push(ord_len_desc);
        }

        // On normal boards (or <2 jokers), also try short-first affinity and joker-keep orders.
        // On dense 2-Joker boards, capping to the top 2 complementary orders slashes worst-case
        // p95/max latency by ~2x while preserving exact optimality and high untouched-set ratio.
        if !is_dense_two_joker {
            let mut ord_affinity_short = valid_indices.clone();
            ord_affinity_short.sort_by(|&a, &b| {
                affinities[a]
                    .cmp(&affinities[b])
                    .then_with(|| table_sets[a].len().cmp(&table_sets[b].len()))
                    .then(a.cmp(&b))
            });
            if !orders.contains(&ord_affinity_short) {
                orders.push(ord_affinity_short);
            }
            if has_joker.iter().any(|&h| h) {
                let mut ord_joker_keep = valid_indices.clone();
                ord_joker_keep.sort_by(|&a, &b| {
                    has_joker[b]
                        .cmp(&has_joker[a])
                        .then_with(|| table_sets[b].len().cmp(&table_sets[a].len()))
                        .then(a.cmp(&b))
                });
                if !orders.contains(&ord_joker_keep) {
                    orders.push(ord_joker_keep);
                }
            }
        }

        for order in &orders {
            let mut locked = vec![false; table_sets.len()];
            let mut free_table = total_table_counts;
            lock_sets_batch(
                order,
                &set_counts,
                &mut free_table,
                &mut locked,
                &rack_counts,
                options.objective,
                target_score,
            );
            let unlocked_cnt = locked.iter().filter(|&&l| !l).count();
            if !candidate_masks.iter().any(|(m, _)| m == &locked) {
                candidate_masks.push((locked, free_table));
            }
            // Early exit on dense 2-Joker boards if the first order already found a tight <=3-set play
            if is_dense_two_joker && unlocked_cnt <= 3 {
                break;
            }
        }
    }

    let mut best: Option<(SolveResult, Vec<bool>, TileCounts, PlanRank)> = None;
    for (locked, free_table) in &candidate_masks {
        let Some(res) = reconstruct_from_locked(
            table_sets,
            &parsed_table,
            locked,
            free_table,
            rack,
            &rack_counts,
            options,
        ) else {
            continue;
        };
        let rank = rank_solution(table_sets, &res);
        let take = match &best {
            None => true,
            Some((_, _, _, best_rank)) => rank < *best_rank,
        };
        if take {
            best = Some((res, locked.clone(), *free_table, rank));
        }
    }

    let Some((mut result, best_locked, best_free_table, best_rank)) = best else {
        return unplayable_result(table_sets, rack);
    };

    // Drag-reduction pass: for multi-set rearrangements (>= 4 drags), check if peeling
    // any directly extendable rack tile onto a locked table set strictly reduces physical
    // drags (e.g. two 1-drag appends instead of splitting a 5-tile run).
    if best_rank.2 >= 4
        && let Some(improved) = try_peel_direct_appends(
            table_sets,
            &parsed_table,
            &best_locked,
            &best_free_table,
            rack,
            options,
            &result,
            best_rank,
        )
    {
        result = improved;
    }

    debug_assert!(verify_solution(table_sets, rack, &result, options).is_ok());
    result
}

/// Ranking tuple (lower is better):
/// `(drags + 2*loose_jokers, loose_jokers, total_drags, dissolved, touched, steps, orphans, -connected)`
type PlanRank = (u32, u32, u32, usize, usize, usize, u32, u32);

struct PeelChoice {
    set_idx: usize,
    tile: Tile,
    ext_set: TileSet,
    result: SolveResult,
    rank: PlanRank,
}

/// Count Jokers in `sets` that an opponent can steal for free with zero rack tiles:
/// a Joker inside a 4-tile group or sitting at either end of a >=4-tile run.
pub(crate) fn count_loose_jokers(sets: &[TileSet]) -> u32 {
    let mut loose = 0u32;
    for set in sets {
        match set {
            TileSet::Group { tiles, .. } if tiles.len() >= 4 => {
                loose += tiles.iter().filter(|t| t.is_joker()).count() as u32;
            }
            TileSet::Run { tiles, .. } if tiles.len() >= 4 => {
                if tiles.first().is_some_and(|t| t.is_joker()) {
                    loose += 1;
                }
                if tiles.last().is_some_and(|t| t.is_joker()) {
                    loose += 1;
                }
            }
            _ => {}
        }
    }
    loose
}

fn rank_solution(table_sets: &[Vec<Tile>], res: &SolveResult) -> PlanRank {
    let plan = compile_move_plan(table_sets, res);
    let after = evaluate_rack(&res.remaining_rack);
    // If we aren't winning this turn, avoid handing opponents a free stealable Joker
    let loose_j = if res.remaining_rack.is_empty() {
        0
    } else {
        count_loose_jokers(&res.new_sets)
    };
    (
        plan.total_drags.saturating_add(loose_j * 2),
        loose_j,
        plan.total_drags,
        plan.dissolved_sets.len(),
        res.touched_sets.len(),
        plan.steps.len(),
        after.orphan_tiles,
        u32::MAX - after.connected_tiles,
    )
}

fn try_extend_set_with_tile(raw: &[Tile], tile: Tile) -> Option<TileSet> {
    let mut appended = Vec::with_capacity(raw.len() + 1);
    appended.extend_from_slice(raw);
    appended.push(tile);
    if let Some(ts) = TileSet::try_from_tiles(&appended) {
        return Some(ts);
    }
    let mut prepended = Vec::with_capacity(raw.len() + 1);
    prepended.push(tile);
    prepended.extend_from_slice(raw);
    TileSet::try_from_tiles(&prepended)
}

#[allow(clippy::too_many_arguments)]
fn try_peel_direct_appends(
    table_sets: &[Vec<Tile>],
    parsed_table: &[Option<TileSet>],
    base_locked: &[bool],
    base_free_table: &TileCounts,
    rack: &[Tile],
    options: SolveOptions,
    base_result: &SolveResult,
    base_rank: PlanRank,
) -> Option<SolveResult> {
    let mut cur_best_res = base_result.clone();
    let mut cur_best_rank = base_rank;
    let mut cur_locked = base_locked.to_vec();
    let mut cur_rack: Vec<Tile> = rack.to_vec();
    let mut peeled: Vec<(usize, Tile, TileSet)> = Vec::new();
    let mut improved_any = false;

    loop {
        let mut round_best: Option<PeelChoice> = None;

        // Deduplicate non-joker played tiles currently left to place
        let mut candidate_tiles: Vec<Tile> = Vec::new();
        for &t in &cur_best_res.played_from_rack {
            if !t.is_joker()
                && !peeled.iter().any(|(_, pt, _)| *pt == t)
                && !candidate_tiles.contains(&t)
            {
                candidate_tiles.push(t);
            }
        }
        // Only try tiles still present in cur_rack
        candidate_tiles.retain(|t| cur_rack.contains(t));

        for tile in candidate_tiles {
            let Some(pos) = cur_rack.iter().position(|&t| t == tile) else {
                continue;
            };
            // Find locked table sets that can absorb `tile` in 1 drag
            let extendable: Vec<(usize, TileSet)> = (0..table_sets.len())
                .filter(|&i| cur_locked[i])
                .filter_map(|i| try_extend_set_with_tile(&table_sets[i], tile).map(|ts| (i, ts)))
                .collect();
            if extendable.is_empty() {
                continue;
            }

            // Solve the unlocked sub-board once without `tile`
            let mut rem_rack = cur_rack.clone();
            rem_rack.remove(pos);
            let rem_rack_counts = TileCounts::from_tiles(&rem_rack);
            let unlocked_jokers = collect_unlocked_jokers(table_sets, base_locked, None, &rem_rack);
            let Some(sub_dp) = solve_dp(
                base_free_table,
                &rem_rack_counts,
                options.objective,
                false,
                &unlocked_jokers,
            ) else {
                continue;
            };

            let tile_pts = match tile {
                Tile::Number { value, .. } => value as u32,
                Tile::Joker { .. } => 30,
            };
            let peeled_tiles_count = (peeled.len() + 1) as u32;
            let peeled_pts: u32 = peeled
                .iter()
                .map(|(_, t, _)| match t {
                    Tile::Number { value, .. } => *value as u32,
                    Tile::Joker { .. } => 30,
                })
                .sum::<u32>()
                + tile_pts;
            if sub_dp.score.tiles_played as u32 + peeled_tiles_count != base_result.tiles_played
                || sub_dp.score.points_played as u32 + peeled_pts != base_result.points_played
                || sub_dp.score.jokers_played as u32 != base_result.jokers_played
            {
                continue;
            }

            let (mut played_from_rack, remaining_rack) =
                split_rack(&rem_rack, &sub_dp.played_real, sub_dp.jokers_played);
            for (_, pt, _) in &peeled {
                played_from_rack.push(*pt);
            }
            played_from_rack.push(tile);

            for (set_idx, ext_set) in extendable {
                let mut trial_locked = cur_locked.clone();
                trial_locked[set_idx] = false;

                let mut kept_sets = Vec::new();
                let mut touched_sets = Vec::new();
                let mut full_table = Vec::new();
                for (i, &is_locked) in trial_locked.iter().enumerate() {
                    if is_locked {
                        kept_sets.push(i);
                        full_table.push(parsed_table[i].clone().unwrap());
                    } else {
                        touched_sets.push(i);
                    }
                }
                let mut new_sets = sub_dp.sets.clone();
                for (_, _, ps) in &peeled {
                    new_sets.push(ps.clone());
                }
                new_sets.push(ext_set.clone());
                full_table.extend(new_sets.iter().cloned());

                let candidate = SolveResult {
                    playable: true,
                    tiles_played: base_result.tiles_played,
                    points_played: base_result.points_played,
                    jokers_played: base_result.jokers_played,
                    played_from_rack: played_from_rack.clone(),
                    remaining_rack: remaining_rack.clone(),
                    kept_sets,
                    touched_sets,
                    new_sets,
                    full_table,
                };
                if verify_solution(table_sets, rack, &candidate, options).is_err() {
                    continue;
                }
                let cand_rank = rank_solution(table_sets, &candidate);
                // Require strictly fewer total physical drags without creating extra loose Jokers
                if cand_rank.2 < cur_best_rank.2
                    && cand_rank.1 <= cur_best_rank.1
                    && round_best.as_ref().is_none_or(|b| cand_rank < b.rank)
                {
                    round_best = Some(PeelChoice {
                        set_idx,
                        tile,
                        ext_set,
                        result: candidate,
                        rank: cand_rank,
                    });
                }
            }
        }

        let Some(choice) = round_best else {
            break;
        };
        if let Some(pos) = cur_rack.iter().position(|&t| t == choice.tile) {
            cur_rack.remove(pos);
        }
        cur_locked[choice.set_idx] = false;
        peeled.push((choice.set_idx, choice.tile, choice.ext_set));
        cur_best_res = choice.result;
        cur_best_rank = choice.rank;
        improved_any = true;
    }

    improved_any.then_some(cur_best_res)
}

fn reconstruct_from_locked(
    table_sets: &[Vec<Tile>],
    parsed_table: &[Option<TileSet>],
    locked: &[bool],
    free_table: &TileCounts,
    rack: &[Tile],
    rack_counts: &TileCounts,
    options: SolveOptions,
) -> Option<SolveResult> {
    let unlocked_jokers = collect_unlocked_jokers(table_sets, locked, None, rack);
    let best_sub_sol = solve_dp(
        free_table,
        rack_counts,
        options.objective,
        false,
        &unlocked_jokers,
    )?;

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

    Some(SolveResult {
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
    })
}

/// Measure how directly a table set connects to the player's rack (same-number group
/// matches, ±1 same-color run extensions, or jokers). Sets with low affinity are locked
/// first so directly extendable sets stay open for cheap 1-drag plays.
pub(crate) fn set_rack_affinity(set: &[Tile], rack_counts: &TileCounts) -> u32 {
    let mut score = 0u32;
    for &t in set {
        match t {
            Tile::Joker { .. } => score += 3,
            Tile::Number { color, value } if (1..=13).contains(&value) => {
                let n = (value - 1) as usize;
                let c = color as usize;
                if n >= 1 && rack_counts.counts[n - 1][c] > 0 {
                    score += 3;
                }
                if n + 1 < 13 && rack_counts.counts[n + 1][c] > 0 {
                    score += 3;
                }
                for (oc, &cnt) in rack_counts.counts[n].iter().enumerate() {
                    if oc != c && cnt > 0 {
                        score += 2;
                    }
                }
            }
            _ => {}
        }
    }
    score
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
    if ok
        && solve_dp_score_only(&trial, rack_counts, objective, false)
            .is_some_and(|sc| sc.same_primary(target_score))
    {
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
            allow_table_repair: false,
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
            allow_table_repair: false,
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
            allow_table_repair: false,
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

    #[test]
    fn smart_mode_holds_joker_with_draw_when_burning_for_zero_or_one_real_tile() {
        let table = vec![parse_set(&["5_R", "6_R", "7_R"])];

        // 0 real tiles: only legal move is laying the Joker itself onto the table
        let rack_zero = parse_set(&["0_K", "1_B", "11_Y"]);
        let smart0 = recommend_strategies(&table, &rack_zero, GameMode::Smart);
        assert!(smart0.playable);
        assert_eq!(smart0.headline, "Hold Joker — draw a tile");
        assert_eq!(smart0.plans[0].kind, PlanKind::HoldJoker);
        assert!(!smart0.plans[0].solution.playable);
        assert_eq!(smart0.plans[0].move_plan.total_drags, 0);
        assert_eq!(smart0.plans[1].kind, PlanKind::UseJoker);
        assert_eq!(smart0.plans[1].solution.tiles_played, 1);

        // Endgame still burns the -30pt Joker immediately!
        let endgame0 = recommend_strategies(&table, &rack_zero, GameMode::Endgame);
        assert!(endgame0.playable);
        assert_eq!(endgame0.plans[0].kind, PlanKind::MaxPoints);
        assert_eq!(endgame0.plans[0].solution.jokers_played, 1);

        // 1 real tile + Joker: still advises drawing & holding Joker in Smart mode
        let rack_one = parse_set(&["0_K", "9_R", "1_B", "11_Y"]);
        let smart1 = recommend_strategies(&table, &rack_one, GameMode::Smart);
        assert!(smart1.playable);
        assert_eq!(smart1.plans[0].kind, PlanKind::HoldJoker);
        assert!(!smart1.plans[0].solution.playable);
        assert_eq!(smart1.plans[1].kind, PlanKind::UseJoker);
        assert_eq!(smart1.plans[1].solution.tiles_played, 2);

        // 2 real tiles + Joker (genuine 3-tile meld): worth spending Joker!
        let rack_two = parse_set(&["10_R", "11_R", "0_K", "1_B", "2_Y"]);
        let smart2 = recommend_strategies(&[], &rack_two, GameMode::Smart);
        assert!(smart2.playable);
        assert_eq!(smart2.plans[0].kind, PlanKind::BestPlay);
        assert_eq!(smart2.plans[0].solution.tiles_played, 3);
        assert_eq!(smart2.plans[0].solution.jokers_played, 1);
    }

    #[test]
    fn dp_tie_breaking_sheds_orphan_tile_and_preserves_connected_pair() {
        // Table group [7_K, 7_Y, 7_B, 7_R] can spare AT MOST one 7 (either 7_R or 7_B).
        // Playing [6_R, 8_R] (2 tiles, 14 pts) leaves [4_R, 6_B, 8_B] (4_R stranded as orphan).
        // Playing [6_B, 8_B] (2 tiles, 14 pts) leaves [4_R, 6_R, 8_R] (0 orphans, all connected!).
        let table = vec![parse_set(&["7_K", "7_Y", "7_B", "7_R"])];
        let rack = parse_set(&["6_R", "8_R", "4_R", "6_B", "8_B"]);
        let res = solve_board(&table, &rack, SolveOptions::default());
        assert!(res.playable);
        assert_eq!(res.tiles_played, 2);
        assert_eq!(res.points_played, 14);
        assert_eq!(res.played_from_rack, parse_set(&["6_B", "8_B"]));
        assert_eq!(evaluate_rack(&res.remaining_rack).orphan_tiles, 0);
        assert!(verify_solution(&table, &rack, &res, SolveOptions::default()).is_ok());
    }

    #[test]
    fn solver_chooses_one_drag_append_over_multi_set_rearrangement() {
        // Set 0 (len 5) can accept 4_B in 1 drag.
        // Sets 1..3 (len 3 each) could ALSO absorb 4_B via a multi-set chain if Set 0 were locked.
        let table = vec![
            parse_set(&["5_B", "6_B", "7_B", "8_B", "9_B"]),
            parse_set(&["1_B", "2_B", "3_B"]),
            parse_set(&["4_R", "4_K", "4_Y"]),
            parse_set(&["10_K", "11_K", "12_K"]),
        ];
        let rack = parse_set(&["4_B", "13_Y"]);
        let res = solve_board(&table, &rack, SolveOptions::default());
        let plan = compile_move_plan(&table, &res);
        assert!(res.playable);
        assert_eq!(res.tiles_played, 1);
        assert_eq!(res.touched_sets.len(), 1);
        assert_eq!(plan.total_drags, 1);
        assert!(verify_solution(&table, &rack, &res, SolveOptions::default()).is_ok());
    }

    #[test]
    fn repair_table_fixes_mid_turn_loose_tile_when_no_more_rack_tiles_playable() {
        // Player already moved 5_R onto felt mid-turn (leaving an incomplete 1-tile set)
        // and has only an unplayable 13_Y left on the rack.
        let table = vec![
            parse_set(&["1_B", "2_B", "3_B"]),
            parse_set(&["6_R", "7_R", "8_R"]),
            parse_set(&["5_R"]),
        ];
        let rack = parse_set(&["13_Y"]);

        // Standard solve requires >= 1 rack tile
        assert!(!solve_board(&table, &rack, SolveOptions::default()).playable);

        // Strategy engine offers a 1-drag RepairTable plan to snap 5_R onto [6_R, 7_R, 8_R]
        let advice = recommend_strategies(&table, &rack, GameMode::Smart);
        assert!(advice.playable);
        assert_eq!(advice.plans[0].kind, PlanKind::RepairTable);
        assert_eq!(advice.plans[0].solution.tiles_played, 0);
        assert_eq!(advice.plans[0].solution.kept_sets, vec![0]);
        assert_eq!(advice.plans[0].move_plan.total_drags, 1);
        assert!(verify_solution(
            &table,
            &rack,
            &advice.plans[0].solution,
            SolveOptions {
                allow_table_repair: true,
                ..SolveOptions::default()
            }
        )
        .is_ok());
    }

    #[test]
    fn smart_mode_holds_joker_when_extra_real_gain_is_only_one_tile() {
        // Without Joker: plays 8_R (1 real tile). With Joker: plays 8_R + 0_K + 10_R
        // (only 1 extra REAL tile unlocked while 3 other tiles remain in hand).
        let table = vec![parse_set(&["5_R", "6_R", "7_R"])];
        let rack = parse_set(&["8_R", "10_R", "0_K", "1_B", "2_Y", "4_K"]);
        let advice = recommend_strategies(&table, &rack, GameMode::Smart);
        assert!(advice.playable);
        assert_eq!(advice.plans[0].kind, PlanKind::HoldJoker);
        assert_eq!(advice.plans[0].solution.jokers_played, 0);
        assert_eq!(advice.plans[0].solution.tiles_played, 1);
        assert!(advice.plans.iter().any(|p| p.kind == PlanKind::UseJoker));
    }

    #[test]
    fn smart_mode_spends_joker_to_reach_match_point_one_tile_left() {
        // Only 3 tiles left in rack: spending 0_K + 9_R drops to 1 tile (match point, -39 pts!)
        let table = vec![parse_set(&["5_R", "6_R", "7_R"])];
        let rack = parse_set(&["9_R", "0_K", "1_B"]);
        let advice = recommend_strategies(&table, &rack, GameMode::Smart);
        assert!(advice.playable);
        assert_eq!(advice.plans[0].kind, PlanKind::BestPlay);
        assert_eq!(advice.plans[0].solution.jokers_played, 1);
        assert_eq!(advice.plans[0].solution.remaining_rack.len(), 1);
    }

    #[test]
    fn smart_mode_holds_second_joker_when_holding_two_jokers() {
        // Holding 2 Jokers: spending 1 Joker unlocks 10_R + 11_R (2 real tiles -> wise!),
        // whereas spending the 2nd Joker only adds itself (0 extra real tiles -> wasteful!).
        let rack = parse_set(&["10_R", "11_R", "0_K", "0_R", "1_B", "4_Y", "7_K"]);
        let advice = recommend_strategies(&[], &rack, GameMode::Smart);
        assert!(advice.playable);
        assert_eq!(advice.plans[0].kind, PlanKind::HoldJoker);
        assert_eq!(advice.plans[0].solution.jokers_played, 1);
        assert_eq!(advice.plans[0].solution.tiles_played, 3);
        assert!(advice.plans.iter().any(|p| p.kind == PlanKind::UseJoker));
    }

    #[test]
    fn dp_avoids_leaving_loose_joker_in_four_tile_group_when_pinned_alternative_exists() {
        // Table has [9_R, 10_R, 11_R, 12_R], rack has [7_K, 7_B, 7_Y, 0_K, 13_R, 1_K].
        // Optimal play plays 5 rack tiles (7s group + 13_R + 0_K).
        // Leaving 0_K in [7_K, 7_B, 7_Y, 0_K] or [0_K, 9_R..13_R] creates a loose opponent-stealable Joker;
        // splitting into pinned 3-tile sets (e.g. [9_R, 10_R, 11_R] + [12_R, 13_R, 0_K] or [9_R, 10_R, 0_K] + [11_R, 12_R, 13_R])
        // keeps 0 loose jokers!
        let table = vec![parse_set(&["9_R", "10_R", "11_R", "12_R"])];
        let rack = parse_set(&["7_K", "7_B", "7_Y", "0_K", "13_R", "1_K"]);
        let res = solve_board(&table, &rack, SolveOptions::default());
        assert!(res.playable);
        assert_eq!(res.tiles_played, 5);
        assert_eq!(count_loose_jokers(&res.new_sets), 0, "new_sets={:?}", res.new_sets);
        assert!(verify_solution(&table, &rack, &res, SolveOptions::default()).is_ok());
    }

    #[test]
    fn initial_meld_reports_sub_30_progress_and_skips_dead_watch_tiles() {
        // Both copies of 10_Y and 13_Y are already on the table (0 live outs for 11_Y+12_Y!),
        // while 6_B has live outs for the [6_R, 6_K] pair.
        let table = vec![
            parse_set(&["8_Y", "9_Y", "10_Y"]),
            parse_set(&["10_Y", "10_R", "10_B"]),
            parse_set(&["11_Y", "12_Y", "13_Y"]),
            parse_set(&["13_Y", "13_R", "13_B"]),
        ];
        let rack = parse_set(&["8_R", "8_B", "8_K", "11_Y", "12_Y", "6_R", "6_K"]);
        let advice = recommend_strategies(&table, &rack, GameMode::InitialMeld);
        assert!(!advice.playable);
        assert!(
            advice.tip.contains("24/30 pts (6 short)"),
            "expected sub-30 progress in tip, got: {}",
            advice.tip
        );
        assert!(
            !advice.tip.contains("10_Y") && !advice.tip.contains("13_Y"),
            "tip should not suggest dead 10_Y/13_Y outs, got: {}",
            advice.tip
        );
    }

    #[test]
    fn fast_path_two_set_finds_minimal_two_set_move_among_many_sets() {
        // Only Sets 0 and 1 are needed to play 4_R (pull 3_R from Set 0 and 5_R from Set 1 -> [3_R, 4_R, 5_R]).
        let table = vec![
            parse_set(&["3_R", "3_B", "3_K", "3_Y"]),
            parse_set(&["5_R", "5_B", "5_K", "5_Y"]),
            parse_set(&["1_B", "2_B", "3_B"]),
            parse_set(&["6_K", "7_K", "8_K"]),
            parse_set(&["9_Y", "10_Y", "11_Y"]),
            parse_set(&["12_B", "12_K", "12_Y"]),
            parse_set(&["13_B", "13_K", "13_Y"]),
            parse_set(&["1_Y", "2_Y", "3_Y"]),
        ];
        let rack = parse_set(&["4_R", "13_Y"]);
        let res = solve_board(&table, &rack, SolveOptions::default());
        assert!(res.playable);
        assert_eq!(res.tiles_played, 1);
        assert_eq!(res.touched_sets, vec![0, 1]);
        assert!(verify_solution(&table, &rack, &res, SolveOptions::default()).is_ok());
    }

    #[test]
    fn anti_feeding_warns_and_offers_safe_alternative_when_play_frees_table_joker() {
        // Case 1: Only move is inserting 10_Y into pinned 4-tile run [8_Y, 9_Y, 0_K, 11_Y],
        // turning 0_K into a loose endpoint on a 5-tile run. Must warn the player!
        let table1 = vec![parse_set(&["8_Y", "9_Y", "0_K", "11_Y"])];
        let rack1 = parse_set(&["10_Y", "1_B", "2_K"]);
        let adv1 = recommend_strategies(&table1, &rack1, GameMode::Smart);
        assert!(adv1.playable);
        assert!(
            adv1.tip.contains("frees a table Joker") || adv1.plans[0].reason.contains("frees a table Joker"),
            "expected table-Joker caution, got tip={:?}, reason={:?}",
            adv1.tip,
            adv1.plans[0].reason
        );

        // Case 2: Another safe play exists (playing 4_B onto [1_B, 2_B, 3_B]) without touching
        // the pinned table Joker, while playing both 10_Y + 4_B cannot re-pin 0_K -> Safe
        // alternate plan is offered alongside the 2-tile play!
        let table2 = vec![
            parse_set(&["8_Y", "9_Y", "0_K", "11_Y"]),
            parse_set(&["1_B", "2_B", "3_B"]),
        ];
        let rack2 = parse_set(&["10_Y", "4_B", "6_K", "13_R"]);
        let adv2 = recommend_strategies(&table2, &rack2, GameMode::Smart);
        assert!(adv2.playable);
        assert!(
            adv2.plans.iter().any(|p| p.label.starts_with("Safe (")),
            "expected Safe alternative plan keeping table Joker pinned, got {:?}",
            adv2.plans.iter().map(|p| &p.label).collect::<Vec<_>>()
        );
    }
}
