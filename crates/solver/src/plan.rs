use crate::types::{SolveResult, Tile, TileSet};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TileSource {
    Rack,
    TableSet { set_idx: usize },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TileTransfer {
    pub tile: Tile,
    pub from: TileSource,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum MoveStep {
    /// Edit an existing table set in place: keep its anchored tiles, remove surplus tiles,
    /// and add incoming tiles from the rack or other touched table sets.
    ModifySet {
        anchor_set_idx: usize,
        before: Vec<Tile>,
        after: TileSet,
        kept: Vec<Tile>,
        removed: Vec<Tile>,
        added: Vec<TileTransfer>,
    },
    /// Create a brand-new set on open table space from rack and/or pulled table tiles.
    CreateSet {
        after: TileSet,
        transfers: Vec<TileTransfer>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MovePlan {
    pub steps: Vec<MoveStep>,
    /// Touched table sets that are completely dissolved (not anchored by any resulting set).
    pub dissolved_sets: Vec<usize>,
    /// Exact count of physical tile drags a player needs to perform.
    pub total_drags: u32,
}

/// Compile a raw `SolveResult` into a minimal, human-executable sequence of surgical steps
/// by optimally anchoring `new_sets` onto `touched_sets` to maximize tiles that stay in place.
pub fn compile_move_plan(table_sets: &[Vec<Tile>], result: &SolveResult) -> MovePlan {
    if !result.playable || result.new_sets.is_empty() {
        return MovePlan {
            steps: Vec::new(),
            dissolved_sets: Vec::new(),
            total_drags: 0,
        };
    }

    let touched = &result.touched_sets;
    let new_sets = &result.new_sets;

    // 1. Compute pairwise multiset overlap between touched_sets and new_sets
    let nt = touched.len();
    let nn = new_sets.len();
    let mut overlap = vec![vec![0usize; nn]; nt];
    for (ti, &set_idx) in touched.iter().enumerate() {
        for (ni, nset) in new_sets.iter().enumerate() {
            overlap[ti][ni] = multiset_overlap(&table_sets[set_idx], nset.tiles());
        }
    }

    // 2. Find optimal 1-to-1 anchoring (only anchor pairs sharing >= 2 tiles so
    //    we never call a 1-tile coincidence an "in-place edit")
    let anchor_for_new = max_weight_anchor_matching(&overlap, nn, 2);

    let mut anchored_touched = vec![false; nt];
    for &opt_ti in &anchor_for_new {
        if let Some(ti) = opt_ti {
            anchored_touched[ti] = true;
        }
    }

    // 3. Build the exact pool of moved tiles with their source provenance
    let mut pool: Vec<TileTransfer> = Vec::new();

    // First, rack tiles played this turn
    for &tile in &result.played_from_rack {
        pool.push(TileTransfer {
            tile,
            from: TileSource::Rack,
        });
    }

    // Second, dissolved touched sets contribute all their tiles
    let mut dissolved_sets = Vec::new();
    for (ti, &set_idx) in touched.iter().enumerate() {
        if !anchored_touched[ti] {
            dissolved_sets.push(set_idx);
            for &tile in &table_sets[set_idx] {
                pool.push(TileTransfer {
                    tile,
                    from: TileSource::TableSet { set_idx },
                });
            }
        }
    }

    // Third, anchored sets compute (kept, removed, deficit)
    struct AnchoredDiff {
        set_idx: usize,
        before: Vec<Tile>,
        after: TileSet,
        kept: Vec<Tile>,
        removed: Vec<Tile>,
        needed: Vec<Tile>,
        needed_joker_slots: Vec<usize>,
    }

    let mut anchored_diffs: Vec<Option<AnchoredDiff>> = (0..nn).map(|_| None).collect();
    for (ni, opt_ti) in anchor_for_new.iter().enumerate() {
        if let Some(ti) = *opt_ti {
            let set_idx = touched[ti];
            let before = &table_sets[set_idx];
            let mut after_set = new_sets[ni].clone();
            let (kept, removed, needed, needed_joker_slots) =
                multiset_diff_joker_aware(before, &mut after_set);
            for &tile in &removed {
                pool.push(TileTransfer {
                    tile,
                    from: TileSource::TableSet { set_idx },
                });
            }
            anchored_diffs[ni] = Some(AnchoredDiff {
                set_idx,
                before: before.clone(),
                after: after_set,
                kept,
                removed,
                needed,
                needed_joker_slots,
            });
        }
    }

    // 4. Match every needed tile to its exact source in `pool`.
    //    For clean visual arrows: satisfy anchored edits first, then new sets.
    let mut pool_used = vec![false; pool.len()];
    let mut steps: Vec<MoveStep> = Vec::new();
    let mut total_drags: u32 = 0;

    // Anchored set edits first (most natural to execute in place!)
    for diff_opt in anchored_diffs {
        let Some(mut diff) = diff_opt else {
            continue;
        };
        let mut added = Vec::with_capacity(diff.needed.len());
        let mut joker_slot_cursor = 0usize;
        for tile in diff.needed {
            let transfer = take_from_pool(&pool, &mut pool_used, tile, Some(diff.set_idx), &[]);
            if tile.is_joker()
                && let Some(&slot) = diff.needed_joker_slots.get(joker_slot_cursor)
            {
                joker_slot_cursor += 1;
                set_tile_at(&mut diff.after, slot, transfer.tile);
            }
            added.push(transfer);
        }
        // Skip no-op or pure pull-only steps (the pulled tile is already moved by its destination step)
        if added.is_empty() {
            continue;
        }
        total_drags += added.len() as u32;
        steps.push(MoveStep::ModifySet {
            anchor_set_idx: diff.set_idx,
            before: diff.before,
            after: diff.after,
            kept: diff.kept,
            removed: diff.removed,
            added,
        });
    }

    // Newly created sets second (resolve non-joker tiles first so jokers prefer co-located sources)
    for (ni, opt_ti) in anchor_for_new.iter().enumerate() {
        if opt_ti.is_some() {
            continue;
        }
        let mut after_set = new_sets[ni].clone();
        let tiles = after_set.tiles().to_vec();
        let mut transfers: Vec<Option<TileTransfer>> = vec![None; tiles.len()];
        let mut preferred_sources: Vec<usize> = Vec::new();
        for (ti, &tile) in tiles.iter().enumerate() {
            if !tile.is_joker() {
                let tr = take_from_pool(&pool, &mut pool_used, tile, None, &[]);
                if let TileSource::TableSet { set_idx } = tr.from {
                    preferred_sources.push(set_idx);
                }
                transfers[ti] = Some(tr);
            }
        }
        for (ti, &tile) in tiles.iter().enumerate() {
            if tile.is_joker() {
                let tr = take_from_pool(&pool, &mut pool_used, tile, None, &preferred_sources);
                // Keep displayed joker color consistent with the actual moved joker tile
                set_tile_at(&mut after_set, ti, tr.tile);
                transfers[ti] = Some(tr);
            }
        }
        let transfers: Vec<TileTransfer> = transfers.into_iter().flatten().collect();
        total_drags += transfers.len() as u32;
        steps.push(MoveStep::CreateSet {
            after: after_set,
            transfers,
        });
    }

    // Topologically order steps so consumers of a ModifySet's `removed` tiles execute BEFORE
    // that ModifySet — allowing direct tile-to-destination drags with zero temporary parking
    // whenever the dependency graph is acyclic.
    let (steps, cycle_parking_drags) = order_steps_topologically(steps);
    total_drags += cycle_parking_drags;

    MovePlan {
        steps,
        dissolved_sets,
        total_drags,
    }
}

/// Orders `steps` so that whenever step `B` pulls a tile from an anchored set `S` that
/// `ModifySet(S)` removes, `B` runs *before* `ModifySet(S)`.
///
/// This eliminates unnecessary "pull out & park on felt" drags on all acyclic plans while
/// keeping every tile at its live on-screen coordinates when its arrow is shown.
/// Returns `(ordered_steps, extra_cycle_parking_drags)`.
fn order_steps_topologically(steps: Vec<MoveStep>) -> (Vec<MoveStep>, u32) {
    let n = steps.len();
    if n <= 1 {
        return (steps, 0);
    }

    let mut anchor_to_step: HashMap<usize, usize> = HashMap::new();
    for (idx, step) in steps.iter().enumerate() {
        if let MoveStep::ModifySet { anchor_set_idx, .. } = step {
            anchor_to_step.insert(*anchor_set_idx, idx);
        }
    }

    // Directed edge `consumer -> producer` means `consumer` must run before `producer`.
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut in_deg: Vec<usize> = vec![0; n];

    for (consumer_idx, step) in steps.iter().enumerate() {
        let transfers = match step {
            MoveStep::ModifySet { added, .. } => added.as_slice(),
            MoveStep::CreateSet { transfers, .. } => transfers.as_slice(),
        };
        for tr in transfers {
            if let TileSource::TableSet { set_idx } = tr.from
                && let Some(&producer_idx) = anchor_to_step.get(&set_idx)
                && producer_idx != consumer_idx
                && !adj[consumer_idx].contains(&producer_idx)
            {
                adj[consumer_idx].push(producer_idx);
                in_deg[producer_idx] += 1;
            }
        }
    }

    let step_sort_key = |idx: usize| -> (usize, usize, usize) {
        let out_deg = adj[idx].len();
        if out_deg > 0 {
            // Consumers that unlock blocked ModifySets run first (most-unlocking first).
            let primary_src = match &steps[idx] {
                MoveStep::ModifySet { anchor_set_idx, .. } => *anchor_set_idx,
                MoveStep::CreateSet { transfers, .. } => transfers
                    .iter()
                    .filter_map(|tr| match tr.from {
                        TileSource::TableSet { set_idx } => Some(set_idx),
                        TileSource::Rack => None,
                    })
                    .min()
                    .unwrap_or(usize::MAX),
            };
            (0, usize::MAX - out_deg, primary_src)
        } else {
            // Independent steps: ModifySets top-to-bottom on table, then CreateSets.
            match &steps[idx] {
                MoveStep::ModifySet { anchor_set_idx, .. } => (1, *anchor_set_idx, idx),
                MoveStep::CreateSet { .. } => (2, idx, 0),
            }
        }
    };

    let mut scheduled = vec![false; n];
    let mut order: Vec<usize> = Vec::with_capacity(n);

    while order.len() < n {
        let next = (0..n)
            .filter(|&i| !scheduled[i] && in_deg[i] == 0)
            .min_by_key(|&i| step_sort_key(i))
            .or_else(|| {
                // True cycle: break by choosing the unscheduled step with the fewest removed
                // tiles to park on felt.
                (0..n).filter(|&i| !scheduled[i]).min_by_key(|&i| match &steps[i] {
                    MoveStep::ModifySet {
                        removed,
                        anchor_set_idx,
                        ..
                    } => (removed.len(), *anchor_set_idx),
                    MoveStep::CreateSet { .. } => (usize::MAX, i),
                })
            })
            .unwrap();

        scheduled[next] = true;
        order.push(next);
        for &blocked in &adj[next] {
            in_deg[blocked] = in_deg[blocked].saturating_sub(1);
        }
    }

    let mut slots: Vec<Option<MoveStep>> = steps.into_iter().map(Some).collect();
    let ordered: Vec<MoveStep> = order
        .into_iter()
        .map(|i| slots[i].take().unwrap())
        .collect();

    // Count genuine forward-parking drags (only occurs when a cycle forced a ModifySet
    // to run before a later step that consumes one of its removed tiles).
    let mut extra_parking_drags: u32 = 0;
    for (i, step) in ordered.iter().enumerate() {
        let MoveStep::ModifySet {
            anchor_set_idx,
            removed,
            ..
        } = step
        else {
            continue;
        };
        if removed.is_empty() {
            continue;
        }
        // Check how many removed tiles are still needed by steps strictly after `i`
        let mut remaining_needed: Vec<Tile> = Vec::new();
        for later in &ordered[(i + 1)..] {
            let transfers = match later {
                MoveStep::ModifySet { added, .. } => added.as_slice(),
                MoveStep::CreateSet { transfers, .. } => transfers.as_slice(),
            };
            for tr in transfers {
                if tr.from == (TileSource::TableSet { set_idx: *anchor_set_idx }) {
                    remaining_needed.push(tr.tile);
                }
            }
        }
        for &rem in removed {
            if let Some(pos) = remaining_needed
                .iter()
                .position(|&t| t == rem || (t.is_joker() && rem.is_joker()))
            {
                remaining_needed.swap_remove(pos);
                extra_parking_drags += 1;
            }
        }
    }

    (ordered, extra_parking_drags)
}

fn take_from_pool(
    pool: &[TileTransfer],
    used: &mut [bool],
    tile: Tile,
    prefer_not_from: Option<usize>,
    prefer_sources: &[usize],
) -> TileTransfer {
    // 0. If this is a joker and we have co-located preferred sources, keep the joker from the same set
    if tile.is_joker()
        && !prefer_sources.is_empty()
        && let Some(i) = pool.iter().enumerate().position(|(i, p)| {
            !used[i]
                && p.tile.is_joker()
                && matches!(p.from, TileSource::TableSet { set_idx } if prefer_sources.contains(&set_idx))
        })
    {
        used[i] = true;
        return TileTransfer {
            tile: pool[i].tile,
            from: pool[i].from,
        };
    }
    // 1. Exact tile match (preferring Rack or another TableSet over self)
    if let Some(i) = pool.iter().enumerate().position(|(i, p)| {
        !used[i]
            && p.tile == tile
            && match (p.from, prefer_not_from) {
                (TileSource::TableSet { set_idx }, Some(avoid)) => set_idx != avoid,
                _ => true,
            }
    }) {
        used[i] = true;
        return pool[i].clone();
    }
    // 2. Exact tile match anywhere in pool
    if let Some(i) = pool
        .iter()
        .enumerate()
        .position(|(i, p)| !used[i] && p.tile == tile)
    {
        used[i] = true;
        return pool[i].clone();
    }
    // 3. Any joker match (if 0_K vs 0_R swapped between table and rack)
    if tile.is_joker()
        && let Some(i) = pool
            .iter()
            .enumerate()
            .position(|(i, p)| !used[i] && p.tile.is_joker())
    {
        used[i] = true;
        return TileTransfer {
            tile: pool[i].tile,
            from: pool[i].from,
        };
    }
    TileTransfer {
        tile,
        from: TileSource::Rack,
    }
}

fn set_tile_at(set: &mut TileSet, idx: usize, tile: Tile) {
    match set {
        TileSet::Run { tiles, .. } | TileSet::Group { tiles, .. } => {
            if idx < tiles.len() {
                tiles[idx] = tile;
            }
        }
    }
}

/// Multiset overlap treating any two Jokers (0_K / 0_R) as interchangeable so a Joker
/// sitting in an anchored set stays in place instead of swapping with another Joker.
fn multiset_overlap(a: &[Tile], b: &[Tile]) -> usize {
    let mut counts: BTreeMap<Tile, usize> = BTreeMap::new();
    let mut a_jokers = 0usize;
    for &t in a {
        if t.is_joker() {
            a_jokers += 1;
        } else {
            *counts.entry(t).or_default() += 1;
        }
    }
    let mut shared = 0usize;
    let mut b_jokers = 0usize;
    for &t in b {
        if t.is_joker() {
            b_jokers += 1;
        } else if let Some(c) = counts.get_mut(&t)
            && *c > 0
        {
            *c -= 1;
            shared += 1;
        }
    }
    shared + a_jokers.min(b_jokers)
}

/// Compute `(kept, removed, needed, needed_joker_slots)` while keeping any already-present
/// Joker in `before` anchored in place and normalizing `after`'s displayed Joker color.
fn multiset_diff_joker_aware(
    before: &[Tile],
    after_set: &mut TileSet,
) -> (Vec<Tile>, Vec<Tile>, Vec<Tile>, Vec<usize>) {
    let mut after_real: BTreeMap<Tile, usize> = BTreeMap::new();
    let mut after_joker_slots: Vec<usize> = Vec::new();
    for (idx, &t) in after_set.tiles().iter().enumerate() {
        if t.is_joker() {
            after_joker_slots.push(idx);
        } else {
            *after_real.entry(t).or_default() += 1;
        }
    }

    let mut kept = Vec::new();
    let mut removed = Vec::new();
    let mut joker_slot_cursor = 0usize;

    for &t in before {
        if t.is_joker() {
            if joker_slot_cursor < after_joker_slots.len() {
                let slot = after_joker_slots[joker_slot_cursor];
                joker_slot_cursor += 1;
                set_tile_at(after_set, slot, t);
                kept.push(t);
            } else {
                removed.push(t);
            }
        } else if let Some(c) = after_real.get_mut(&t)
            && *c > 0
        {
            *c -= 1;
            kept.push(t);
        } else {
            removed.push(t);
        }
    }

    let mut kept_real: BTreeMap<Tile, usize> = BTreeMap::new();
    let mut kept_jokers = 0usize;
    for &t in &kept {
        if t.is_joker() {
            kept_jokers += 1;
        } else {
            *kept_real.entry(t).or_default() += 1;
        }
    }

    let mut needed = Vec::new();
    let mut needed_joker_slots = Vec::new();
    for (idx, &t) in after_set.tiles().iter().enumerate() {
        if t.is_joker() {
            if kept_jokers > 0 {
                kept_jokers -= 1;
            } else {
                needed.push(t);
                needed_joker_slots.push(idx);
            }
        } else if let Some(c) = kept_real.get_mut(&t)
            && *c > 0
        {
            *c -= 1;
        } else {
            needed.push(t);
        }
    }
    (kept, removed, needed, needed_joker_slots)
}

/// Maximum-weight bipartite matching mapping each `new_set` (0..nn) to at most one `touched_set` (0..nt).
/// Uses exact branch-and-bound for small touched counts (<= 10) and greedy fallback for larger.
fn max_weight_anchor_matching(
    overlap: &[Vec<usize>],
    nn: usize,
    min_weight: usize,
) -> Vec<Option<usize>> {
    let nt = overlap.len();
    if nt == 0 || nn == 0 {
        return vec![None; nn];
    }

    if nn <= 10 && nt <= 12 {
        // Precompute optimistic upper bound per new_set for instant branch-and-bound pruning
        let max_per_new: Vec<usize> = (0..nn)
            .map(|ni| (0..nt).map(|ti| overlap[ti][ni]).max().unwrap_or(0))
            .collect();
        let mut suffix_bound = vec![0usize; nn + 1];
        for ni in (0..nn).rev() {
            suffix_bound[ni] =
                suffix_bound[ni + 1] + if max_per_new[ni] >= min_weight { max_per_new[ni] } else { 0 };
        }

        let mut best_weight = 0usize;
        let mut best_assign = vec![None; nn];
        let mut cur_assign = vec![None; nn];

        #[allow(clippy::too_many_arguments)]
        fn dfs(
            ni: usize,
            used_mask: u32,
            cur_w: usize,
            overlap: &[Vec<usize>],
            min_weight: usize,
            suffix_bound: &[usize],
            cur_assign: &mut [Option<usize>],
            best_w: &mut usize,
            best_assign: &mut [Option<usize>],
        ) {
            if cur_w + suffix_bound[ni] <= *best_w {
                return;
            }
            if ni == cur_assign.len() {
                if cur_w > *best_w {
                    *best_w = cur_w;
                    best_assign.copy_from_slice(cur_assign);
                }
                return;
            }
            // Try matching ni with each eligible touched set (highest overlap first)
            let mut candidates: Vec<(usize, usize)> = overlap
                .iter()
                .enumerate()
                .filter_map(|(ti, row)| {
                    if (used_mask & (1u32 << ti)) == 0 && row[ni] >= min_weight {
                        Some((row[ni], ti))
                    } else {
                        None
                    }
                })
                .collect();
            candidates.sort_by_key(|a| std::cmp::Reverse(a.0));

            for (w, ti) in candidates {
                cur_assign[ni] = Some(ti);
                dfs(
                    ni + 1,
                    used_mask | (1u32 << ti),
                    cur_w + w,
                    overlap,
                    min_weight,
                    suffix_bound,
                    cur_assign,
                    best_w,
                    best_assign,
                );
            }
            // Also consider leaving ni unmatched
            cur_assign[ni] = None;
            dfs(
                ni + 1,
                used_mask,
                cur_w,
                overlap,
                min_weight,
                suffix_bound,
                cur_assign,
                best_w,
                best_assign,
            );
        }

        dfs(
            0,
            0,
            0,
            overlap,
            min_weight,
            &suffix_bound,
            &mut cur_assign,
            &mut best_weight,
            &mut best_assign,
        );
        return best_assign;
    }

    // Greedy fallback for very large touched counts
    let mut edges: Vec<(usize, usize, usize)> = Vec::new();
    for (ti, row) in overlap.iter().enumerate() {
        for (ni, &w) in row.iter().enumerate() {
            if w >= min_weight {
                edges.push((w, ti, ni));
            }
        }
    }
    edges.sort_by_key(|a| std::cmp::Reverse(a.0));
    let mut used_t = vec![false; nt];
    let mut assign = vec![None; nn];
    for (_, ti, ni) in edges {
        if !used_t[ti] && assign[ni].is_none() {
            used_t[ti] = true;
            assign[ni] = Some(ti);
        }
    }
    assign
}
