use crate::types::{Color, JokerColor, Objective, Tile, TileSet};
use rustc_hash::FxHashMap;

/// Compact multiset counts of tiles (`counts[number_idx][color_idx]`, `jokers`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TileCounts {
    pub counts: [[u8; 4]; 13],
    pub jokers: u8,
}

impl TileCounts {
    pub fn from_tiles(tiles: &[Tile]) -> Self {
        let mut out = Self::default();
        for &t in tiles {
            out.add_tile(t);
        }
        out
    }

    pub fn add_tile(&mut self, tile: Tile) {
        match tile {
            Tile::Number { color, value } if (1..=13).contains(&value) => {
                self.counts[(value - 1) as usize][color as usize] =
                    self.counts[(value - 1) as usize][color as usize].saturating_add(1);
            }
            Tile::Joker { .. } => {
                self.jokers = self.jokers.saturating_add(1);
            }
            _ => {}
        }
    }

    pub fn sub_counts(&mut self, other: &Self) -> bool {
        if self.jokers < other.jokers {
            return false;
        }
        for n in 0..13 {
            for c in 0..4 {
                if self.counts[n][c] < other.counts[n][c] {
                    return false;
                }
            }
        }
        self.jokers -= other.jokers;
        for n in 0..13 {
            for c in 0..4 {
                self.counts[n][c] -= other.counts[n][c];
            }
        }
        true
    }

    pub fn add_counts(&mut self, other: &Self) {
        self.jokers = self.jokers.saturating_add(other.jokers);
        for n in 0..13 {
            for c in 0..4 {
                self.counts[n][c] = self.counts[n][c].saturating_add(other.counts[n][c]);
            }
        }
    }

    pub fn total(&self) -> u32 {
        let mut s = self.jokers as u32;
        for row in &self.counts {
            for &cnt in row {
                s += cnt as u32;
            }
        }
        s
    }
}

/// Score tracked by the DP. Lexicographically compared according to `Objective`,
/// with `loose_jokers` (fewer unpinned table jokers) and `orphan_bonus` (card-counted
/// rack-synergy preservation) as strictly lower-priority tie-breakers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Score {
    pub tiles_played: u16,
    pub points_played: u16,
    pub jokers_played: u8,
    pub loose_jokers: u8,
    pub orphan_bonus: u16,
}

impl Score {
    /// Compare only the primary game-rule optimality fields (ignoring table/rack tie-breakers).
    #[inline]
    pub fn same_primary(self, other: Self) -> bool {
        self.tiles_played == other.tiles_played
            && self.points_played == other.points_played
            && self.jokers_played == other.jokers_played
    }

    #[inline]
    pub fn better_than(self, other: Self, objective: Objective) -> bool {
        match objective {
            Objective::MaxTiles => {
                if self.tiles_played != other.tiles_played {
                    return self.tiles_played > other.tiles_played;
                }
                if self.jokers_played != other.jokers_played {
                    return self.jokers_played < other.jokers_played;
                }
                if self.points_played != other.points_played {
                    return self.points_played > other.points_played;
                }
                if self.loose_jokers != other.loose_jokers {
                    return self.loose_jokers < other.loose_jokers;
                }
                self.orphan_bonus > other.orphan_bonus
            }
            Objective::MaxPoints => {
                if self.points_played != other.points_played {
                    return self.points_played > other.points_played;
                }
                if self.tiles_played != other.tiles_played {
                    return self.tiles_played > other.tiles_played;
                }
                if self.jokers_played != other.jokers_played {
                    return self.jokers_played < other.jokers_played;
                }
                if self.loose_jokers != other.loose_jokers {
                    return self.loose_jokers < other.loose_jokers;
                }
                self.orphan_bonus > other.orphan_bonus
            }
        }
    }
}

/// Precompute card-counted per-(number, color) rack-shedding tie-break weights:
/// - Higher weight => prefer playing/shedding this tile on ties:
///   - Completely isolated orphans get maximum weight (`6`)
///   - Pairs whose completing outs are still live in the unseen deck keep lower weight (preserved!)
///   - Edge numbers `1` and `13` (half as many run extensions) get `+1` shed preference
///   - Playing 1 copy of an exact duplicate (`r_cnt == 2`) gets `+4` bonus during transition
fn compute_rack_shed_weights(table: &TileCounts, rack: &TileCounts) -> [[u8; 4]; 13] {
    let unseen = |n: usize, c: usize| -> u8 {
        2u8.saturating_sub(table.counts[n][c].saturating_add(rack.counts[n][c]))
    };

    let mut weights = [[0u8; 4]; 13];
    for n in 0..13 {
        for c in 0..4 {
            if rack.counts[n][c] == 0 {
                continue;
            }
            let mut synergy = 0u8;

            // Adjacent ±1 same-color rack neighbors (weighted by live completing outs)
            if n >= 1 && rack.counts[n - 1][c] > 0 {
                let live_ends = (if n >= 2 { unseen(n - 2, c) } else { 0 })
                    + (if n + 1 < 13 { unseen(n + 1, c) } else { 0 });
                synergy += if live_ends > 0 { 2 } else { 1 };
            }
            if n + 1 < 13 && rack.counts[n + 1][c] > 0 {
                let live_ends = (if n >= 1 { unseen(n - 1, c) } else { 0 })
                    + (if n + 2 < 13 { unseen(n + 2, c) } else { 0 });
                synergy += if live_ends > 0 { 2 } else { 1 };
            }
            // Gap-2 same-color rack neighbors (weighted by live middle bridge tile)
            if n >= 2 && rack.counts[n - 2][c] > 0 {
                synergy += if unseen(n - 1, c) > 0 { 2 } else { 1 };
            }
            if n + 2 < 13 && rack.counts[n + 2][c] > 0 {
                synergy += if unseen(n + 1, c) > 0 { 2 } else { 1 };
            }
            // Same-number color partner in rack (weighted by live remaining colors)
            let mut group_partners = 0u8;
            let mut live_group_outs = 0u8;
            for (oc, &cnt) in rack.counts[n].iter().enumerate() {
                if oc == c {
                    continue;
                }
                if cnt > 0 {
                    group_partners += 1;
                } else {
                    live_group_outs += unseen(n, oc);
                }
            }
            if group_partners > 0 {
                synergy += group_partners * if live_group_outs > 0 { 2 } else { 1 };
            }

            let base = 6u8.saturating_sub(synergy.min(6));
            let edge_bonus = u8::from(n == 0 || n == 12);
            weights[n][c] = base + edge_bonus;
        }
    }
    weights
}

#[derive(Debug, Clone)]
pub struct DpSolution {
    pub score: Score,
    pub sets: Vec<TileSet>,
    pub played_real: [[u8; 4]; 13],
    pub jokers_played: u8,
}

// Bit layout for outer DP state (between numbers) in `u32`:
// - bits 0..24: 4 colors × 6 bits `(r1: 2b, r2: 2b, r3: 2b)`
// - bits 24..26: `j_used` (0..=2)
// - bits 26..31: `pts_cap` (0..=30, used only when `initial_meld == true`)
//
// Inner micro-step state (during `c = 0..4` inside a single number `n`) in `u64`:
// - low 32 bits: same layout as outer state
// - bits 32..35: `g1` (0..=4)
// - bits 35..38: `g2` (0..=4)

#[inline]
fn get_color_runs(state: u32, c: usize) -> (u8, u8, u8) {
    let bits = (state >> (c * 6)) & 0x3F;
    ((bits & 3) as u8, ((bits >> 2) & 3) as u8, ((bits >> 4) & 3) as u8)
}

#[inline]
fn set_color_runs(state: u32, c: usize, r1: u8, r2: u8, r3: u8) -> u32 {
    let shift = c * 6;
    let cleared = state & !(0x3Fu32 << shift);
    let packed = ((r1 & 3) as u32) | (((r2 & 3) as u32) << 2) | (((r3 & 3) as u32) << 4);
    cleared | (packed << shift)
}

#[inline]
fn get_j_used(state: u32) -> u8 {
    ((state >> 24) & 3) as u8
}

#[inline]
fn set_j_used(state: u32, j: u8) -> u32 {
    (state & !(3u32 << 24)) | (((j & 3) as u32) << 24)
}

#[inline]
fn get_pts_cap(state: u32) -> u8 {
    ((state >> 26) & 31) as u8
}

#[inline]
fn set_pts_cap(state: u32, pts: u8) -> u32 {
    (state & !(31u32 << 26)) | (((pts.min(30) & 31) as u32) << 26)
}

#[inline]
fn pack_inner(outer: u32, g1: u8, g2: u8) -> u64 {
    (outer as u64) | ((g1 as u64) << 32) | ((g2 as u64) << 35)
}

#[inline]
fn unpack_inner(inner: u64) -> (u32, u8, u8) {
    (
        inner as u32,
        ((inner >> 32) & 7) as u8,
        ((inner >> 35) & 7) as u8,
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ColorDecision {
    prev_state: u64,
    played_real: u8,
    in_g1: bool,
    in_g2: bool,
    j_run: u8,
    ext3: u8,
    start: u8,
}

impl ColorDecision {
    /// Strict total-order tie-breaker (independent of HashMap iteration order across
    /// 32-bit WASM and 64-bit native): prefers extending existing runs (fewer set splits)
    /// and starting fewer new runs, then falls back to canonical transition identity.
    #[inline]
    fn tie_key(self) -> (u8, u8, u64, u8, u8, u8, u8) {
        (
            u8::MAX - self.ext3,
            self.start,
            self.prev_state,
            self.played_real,
            u8::from(self.in_g1),
            u8::from(self.in_g2),
            self.j_run,
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct GroupCloseDecision {
    prev_inner: u64,
    jg1: u8,
    jg2: u8,
}

impl GroupCloseDecision {
    #[inline]
    fn tie_key(self) -> (u64, u8, u8) {
        (self.prev_inner, self.jg1, self.jg2)
    }
}

/// Exact number-sweep DP solver.
///
/// Guarantees global optimality for `objective` (and exact `>= 30` points when `initial_meld` is true).
/// Returns `None` if no valid board configuration exists.
pub fn solve_dp(
    table: &TileCounts,
    rack: &TileCounts,
    objective: Objective,
    initial_meld: bool,
    available_jokers: &[JokerColor],
) -> Option<DpSolution> {
    solve_dp_inner(table, rack, objective, initial_meld, Some(available_jokers))
}

/// Fast score-only DP pass (zero backpointer allocations) used during set-locking
/// to test whether a subset of table sets can be locked untouched without losing optimality.
pub fn solve_dp_score_only(
    table: &TileCounts,
    rack: &TileCounts,
    objective: Objective,
    initial_meld: bool,
) -> Option<Score> {
    solve_dp_inner(table, rack, objective, initial_meld, None).map(|s| s.score)
}

fn solve_dp_inner(
    table: &TileCounts,
    rack: &TileCounts,
    objective: Objective,
    initial_meld: bool,
    reconstruct_jokers: Option<&[JokerColor]>,
) -> Option<DpSolution> {
    let want_bp = reconstruct_jokers.is_some();
    let eff_table = if initial_meld {
        TileCounts::default()
    } else {
        *table
    };
    let table_jokers = eff_table.jokers.min(2);
    let total_jokers = (eff_table.jokers + rack.jokers).min(2);

    // Precompute max available real tiles per (n, c) for lossless lookahead pruning
    let mut max_real = [[0u8; 4]; 13];
    for n in 0..13 {
        for c in 0..4 {
            max_real[n][c] = (eff_table.counts[n][c] + rack.counts[n][c]).min(2);
        }
    }
    let orphan_weights = if want_bp {
        compute_rack_shed_weights(table, rack)
    } else {
        [[0u8; 4]; 13]
    };

    // Backpointer tables for reconstruction (allocated only when want_bp == true)
    let mut color_bp: Vec<[FxHashMap<u64, (Score, ColorDecision)>; 4]> =
        if want_bp { Vec::with_capacity(13) } else { Vec::new() };
    let mut close_bp: Vec<FxHashMap<u32, (Score, GroupCloseDecision)>> =
        if want_bp { Vec::with_capacity(13) } else { Vec::new() };

    let mut outer: FxHashMap<u32, Score> = FxHashMap::default();
    let mut next_outer: FxHashMap<u32, Score> = FxHashMap::default();
    let mut inner: FxHashMap<u64, Score> = FxHashMap::default();
    let mut next_inner: FxHashMap<u64, Score> = FxHashMap::default();
    outer.insert(0u32, Score::default());

    for n in 0..13 {
        let val = (n + 1) as u16;

        inner.clear();
        inner.reserve(outer.len());
        for (&ost, &sc) in &outer {
            inner.insert(pack_inner(ost, 0, 0), sc);
        }

        let mut step_color_bp: [FxHashMap<u64, (Score, ColorDecision)>; 4] = [
            FxHashMap::default(),
            FxHashMap::default(),
            FxHashMap::default(),
            FxHashMap::default(),
        ];

        for c in 0..4 {
            let t_cnt = eff_table.counts[n][c].min(2);
            let r_cnt = rack.counts[n][c].min(2 - t_cnt);
            let next_real_1 = if n + 1 < 13 { max_real[n + 1][c] } else { 0 };
            let next_real_2 = if n + 2 < 13 { max_real[n + 2][c] } else { 0 };

            next_inner.clear();
            next_inner.reserve(inner.len());
            let bp = &mut step_color_bp[c];

            for (&ist, &sc) in &inner {
                let (ost, g1, g2) = unpack_inner(ist);
                let (r1, r2, r3) = get_color_runs(ost, c);
                let j_used = get_j_used(ost);
                let pts_cap = get_pts_cap(ost);
                let j_rem = total_jokers - j_used;

                for played_real in 0..=r_cnt {
                    let avail_real = t_cnt + played_real;

                    let group_choices: [(u8, bool, bool); 4] = [
                        (0, false, false),
                        (1, true, false),
                        (1, false, true),
                        (2, true, true),
                    ];

                    for &(to_groups, in_g1, in_g2) in &group_choices {
                        if to_groups > avail_real {
                            continue;
                        }
                        if in_g1 && !in_g2 && g1 >= 4 {
                            continue;
                        }
                        if !in_g1 && in_g2 && (g2 >= g1 || g2 >= 4) {
                            continue;
                        }
                        if in_g1 && in_g2 && (g1 >= 4 || g2 >= 4) {
                            continue;
                        }

                        let ng1 = g1 + u8::from(in_g1);
                        let ng2 = g2 + u8::from(in_g2);
                        let rem_colors = (3 - c) as u8;
                        let need_g1 = if ng1 == 0 { 0 } else { 3u8.saturating_sub(ng1 + rem_colors) };
                        let need_g2 = if ng2 == 0 { 0 } else { 3u8.saturating_sub(ng2 + rem_colors) };
                        if need_g1 + need_g2 > j_rem {
                            continue;
                        }

                        let real_for_run = avail_real - to_groups;

                        for j_run in 0..=j_rem {
                            let rem_j_after = j_rem - j_run;
                            if need_g1 + need_g2 > rem_j_after {
                                break;
                            }

                            let u = real_for_run + j_run;
                            if u < r1 + r2 {
                                continue;
                            }
                            let extra = u - (r1 + r2);
                            let max_ext3 = extra.min(r3);

                            for ext3 in (0..=max_ext3).rev() {
                                let start = extra - ext3;
                                if start > 2 {
                                    continue;
                                }

                                let nr1 = start;
                                let nr2 = r1;
                                let raw_nr3 = r2 + ext3;

                                if n == 12 {
                                    if nr1 > 0 || nr2 > 0 {
                                        continue;
                                    }
                                } else if n == 11 {
                                    if nr1 > 0 {
                                        continue;
                                    }
                                    if nr2 > next_real_1 + rem_j_after {
                                        continue;
                                    }
                                } else {
                                    let max_at_n1 = next_real_1 + rem_j_after;
                                    if nr1 + nr2 > max_at_n1 {
                                        continue;
                                    }
                                    let j_forced_n1 = (nr1 + nr2).saturating_sub(next_real_1);
                                    if nr1 > next_real_2 + (rem_j_after - j_forced_n1) {
                                        continue;
                                    }
                                }

                                let nr3 = if n == 12 {
                                    0
                                } else {
                                    let max_at_n1 = next_real_1 + rem_j_after;
                                    let room = max_at_n1.saturating_sub(nr1 + nr2);
                                    raw_nr3.min(room).min(3)
                                };

                                let new_j_used = j_used + j_run;
                                let prev_rack_j = j_used.saturating_sub(table_jokers);
                                let new_rack_j = new_j_used.saturating_sub(table_jokers);
                                let delta_rack_j = new_rack_j - prev_rack_j;

                                let delta_pts = (played_real as u16) * val
                                    + if initial_meld {
                                        (j_run as u16) * val
                                    } else {
                                        (delta_rack_j as u16) * 30
                                    };
                                let new_pts_cap = if initial_meld {
                                    pts_cap.saturating_add(delta_pts.min(30) as u8).min(30)
                                } else {
                                    0
                                };

                                let delta_orphan = if want_bp && played_real > 0 {
                                    let base = orphan_weights[n][c] as u16;
                                    if r_cnt == 2 && played_real == 1 {
                                        // Playing a redundant duplicate from rack preserves the pair
                                        base + 4
                                    } else {
                                        base * (played_real as u16)
                                    }
                                } else {
                                    0
                                };
                                // Penalize a Joker provably stranded on the closing tail of a >=4-tile run
                                // (i.e. when no further real tile can follow at n+1, so it cannot be sandwiched).
                                let delta_loose_j = if want_bp
                                    && j_run > 0
                                    && ext3 > 0
                                    && (n == 12 || next_real_1 == 0)
                                {
                                    ext3.saturating_sub(real_for_run).min(j_run).saturating_mul(2)
                                } else {
                                    0
                                };

                                let new_sc = Score {
                                    tiles_played: sc.tiles_played
                                        + (played_real as u16)
                                        + (delta_rack_j as u16),
                                    points_played: sc.points_played + delta_pts,
                                    jokers_played: sc.jokers_played + delta_rack_j,
                                    loose_jokers: sc.loose_jokers.saturating_add(delta_loose_j),
                                    orphan_bonus: sc.orphan_bonus + delta_orphan,
                                };

                                let mut nost = set_color_runs(ost, c, nr1, nr2, nr3);
                                nost = set_j_used(nost, new_j_used);
                                if initial_meld {
                                    nost = set_pts_cap(nost, new_pts_cap);
                                }
                                let nist = pack_inner(nost, ng1, ng2);

                                let new_dec = ColorDecision {
                                    prev_state: ist,
                                    played_real,
                                    in_g1,
                                    in_g2,
                                    j_run,
                                    ext3,
                                    start,
                                };
                                let replace = match next_inner.get(&nist) {
                                    None => true,
                                    Some(&cur) => {
                                        if new_sc.better_than(cur, objective) {
                                            true
                                        } else if want_bp && new_sc == cur {
                                            bp.get(&nist).is_none_or(|(_, old_dec)| {
                                                new_dec.tie_key() < old_dec.tie_key()
                                            })
                                        } else {
                                            false
                                        }
                                    }
                                };
                                if replace {
                                    next_inner.insert(nist, new_sc);
                                    if want_bp {
                                        bp.insert(nist, (new_sc, new_dec));
                                    }
                                }
                            }
                        }
                    }
                }
            }

            std::mem::swap(&mut inner, &mut next_inner);
        }

        if want_bp {
            color_bp.push(step_color_bp);
        }

        next_outer.clear();
        next_outer.reserve(inner.len());
        let mut step_close_bp: FxHashMap<u32, (Score, GroupCloseDecision)> = FxHashMap::default();

        for (&ist, &sc) in &inner {
            let (ost, g1, g2) = unpack_inner(ist);
            let j_used = get_j_used(ost);
            let pts_cap = get_pts_cap(ost);
            let j_rem = total_jokers - j_used;

            for jg1 in 0..=j_rem {
                let s1 = g1 + jg1;
                if g1 == 0 {
                    if jg1 > 0 {
                        continue;
                    }
                } else if s1 != 3 && s1 != 4 {
                    continue;
                }

                for jg2 in 0..=(j_rem - jg1) {
                    let s2 = g2 + jg2;
                    if g2 == 0 {
                        if jg2 > 0 {
                            continue;
                        }
                    } else if s2 != 3 && s2 != 4 {
                        continue;
                    }

                    let jg = jg1 + jg2;
                    let new_j_used = j_used + jg;
                    let prev_rack_j = j_used.saturating_sub(table_jokers);
                    let new_rack_j = new_j_used.saturating_sub(table_jokers);
                    let delta_rack_j = new_rack_j - prev_rack_j;

                    let delta_pts = if initial_meld {
                        (jg as u16) * val
                    } else {
                        (delta_rack_j as u16) * 30
                    };
                    let new_pts_cap = if initial_meld {
                        pts_cap.saturating_add(delta_pts.min(30) as u8).min(30)
                    } else {
                        0
                    };

                    let delta_loose_j = if want_bp {
                        (u8::from(jg1 > 0 && s1 == 4) + u8::from(jg2 > 0 && s2 == 4)) * 2
                    } else {
                        0
                    };

                    let new_sc = Score {
                        tiles_played: sc.tiles_played + (delta_rack_j as u16),
                        points_played: sc.points_played + delta_pts,
                        jokers_played: sc.jokers_played + delta_rack_j,
                        loose_jokers: sc.loose_jokers.saturating_add(delta_loose_j),
                        orphan_bonus: sc.orphan_bonus,
                    };

                    let mut nost = set_j_used(ost, new_j_used);
                    if initial_meld {
                        nost = set_pts_cap(nost, new_pts_cap);
                    }

                    let new_dec = GroupCloseDecision {
                        prev_inner: ist,
                        jg1,
                        jg2,
                    };
                    let replace = match next_outer.get(&nost) {
                        None => true,
                        Some(&cur) => {
                            if new_sc.better_than(cur, objective) {
                                true
                            } else if want_bp && new_sc == cur {
                                step_close_bp.get(&nost).is_none_or(|(_, old_dec)| {
                                    new_dec.tie_key() < old_dec.tie_key()
                                })
                            } else {
                                false
                            }
                        }
                    };
                    if replace {
                        next_outer.insert(nost, new_sc);
                        if want_bp {
                            step_close_bp.insert(nost, (new_sc, new_dec));
                        }
                    }
                }
            }
        }

        if want_bp {
            close_bp.push(step_close_bp);
        }
        std::mem::swap(&mut outer, &mut next_outer);
        if outer.is_empty() {
            return None;
        }
    }

    let mut best_final: Option<(u32, Score)> = None;
    for (&ost, &sc) in &outer {
        if (ost & 0x00FF_FFFF) != 0 {
            continue;
        }
        if get_j_used(ost) < table_jokers {
            continue;
        }
        if initial_meld && get_pts_cap(ost) < 30 {
            continue;
        }
        let take = match best_final {
            None => true,
            Some((best_ost, best_sc)) => {
                sc.better_than(best_sc, objective) || (sc == best_sc && ost < best_ost)
            }
        };
        if take {
            best_final = Some((ost, sc));
        }
    }

    let (final_state, best_score) = best_final?;

    let Some(available_jokers) = reconstruct_jokers else {
        return Some(DpSolution {
            score: best_score,
            sets: Vec::new(),
            played_real: [[0; 4]; 13],
            jokers_played: best_score.jokers_played,
        });
    };

    // Reconstruct decisions backwards from n = 12 down to n = 0
    let mut decisions_c: [[Option<ColorDecision>; 4]; 13] = [[None; 4]; 13];
    let mut decisions_g: [Option<GroupCloseDecision>; 13] = [None; 13];

    let mut cur_outer = final_state;
    for n in (0..13).rev() {
        let (_, gdec) = close_bp[n][&cur_outer];
        decisions_g[n] = Some(gdec);
        let mut cur_inner = gdec.prev_inner;
        for c in (0..4).rev() {
            let (_, cdec) = color_bp[n][c][&cur_inner];
            decisions_c[n][c] = Some(cdec);
            cur_inner = cdec.prev_state;
        }
        let (prev_outer, _, _) = unpack_inner(cur_inner);
        cur_outer = prev_outer;
    }

    // Build concrete TileSets forward from n = 0..13, consuming jokers FIFO so
    // unlocked table jokers are always placed before rack jokers (matching split_rack order).
    let mut joker_iter = available_jokers.iter().copied();
    let mut next_joker = || Tile::Joker {
        color: joker_iter.next().unwrap_or(JokerColor::Black),
    };

    let mut sets: Vec<TileSet> = Vec::new();
    let mut played_real = [[0u8; 4]; 13];

    // Active runs per color: each run is (start_value, tiles)
    let mut open1: [Vec<(u8, Vec<Tile>)>; 4] = Default::default();
    let mut open2: [Vec<(u8, Vec<Tile>)>; 4] = Default::default();
    let mut open3: [Vec<(u8, Vec<Tile>)>; 4] = Default::default();

    for n in 0..13 {
        let val = (n + 1) as u8;
        let gdec = decisions_g[n].unwrap();

        let mut g1_tiles: Vec<Tile> = Vec::new();
        let mut g2_tiles: Vec<Tile> = Vec::new();

        for c in 0..4 {
            let color = Color::ALL[c];
            let cdec = decisions_c[n][c].unwrap();
            played_real[n][c] = cdec.played_real;

            let mut to_groups = 0u8;
            if cdec.in_g1 {
                g1_tiles.push(Tile::Number { color, value: val });
                to_groups += 1;
            }
            if cdec.in_g2 {
                g2_tiles.push(Tile::Number { color, value: val });
                to_groups += 1;
            }

            let real_for_run = eff_table.counts[n][c].min(2) + cdec.played_real - to_groups;
            let mut real_supply = real_for_run;
            let mut joker_supply: Vec<Tile> = Vec::with_capacity(cdec.j_run as usize);
            for _ in 0..cdec.j_run {
                joker_supply.push(next_joker());
            }
            let take_joker_first = |reals: &mut u8, jks: &mut Vec<Tile>| -> Tile {
                if let Some(j) = jks.pop() {
                    j
                } else {
                    *reals = reals.checked_sub(1).expect("supply must cover run slot");
                    Tile::Number { color, value: val }
                }
            };
            let take_real_first = |reals: &mut u8, jks: &mut Vec<Tile>| -> Tile {
                if *reals > 0 {
                    *reals -= 1;
                    Tile::Number { color, value: val }
                } else {
                    jks.pop().expect("supply must cover run slot")
                }
            };

            let mut next_open2: Vec<(u8, Vec<Tile>)> = Vec::new();
            let mut next_open3: Vec<(u8, Vec<Tile>)> = Vec::new();
            let mut next_open1: Vec<(u8, Vec<Tile>)> = Vec::new();

            // 1. Extend all length-1 runs -> length-2: prefer placing Jokers in this
            //    interior slot so opponents must supply the exact missing middle tile to free it.
            for (st, mut tiles) in open1[c].drain(..) {
                tiles.push(take_joker_first(&mut real_supply, &mut joker_supply));
                next_open2.push((st, tiles));
            }
            // 2. Extend all length-2 runs -> length-3 (prefer real tile on endpoint)
            for (st, mut tiles) in open2[c].drain(..) {
                tiles.push(take_real_first(&mut real_supply, &mut joker_supply));
                next_open3.push((st, tiles));
            }
            // 3. Extend `ext3` length>=3 runs (prefer real tile so >=4-tile ends don't leak Jokers)
            let mut old3: Vec<(u8, Vec<Tile>)> = std::mem::take(&mut open3[c]);
            for _ in 0..cdec.ext3 {
                let (st, mut tiles) = old3.pop().expect("open3 must cover ext3");
                tiles.push(take_real_first(&mut real_supply, &mut joker_supply));
                next_open3.push((st, tiles));
            }
            for (st, tiles) in old3 {
                sets.push(TileSet::Run {
                    color,
                    start: st,
                    tiles,
                });
            }
            // 4. Start `start` new runs of length 1 (prefer real tile on start endpoint)
            for _ in 0..cdec.start {
                let tile = take_real_first(&mut real_supply, &mut joker_supply);
                next_open1.push((val, vec![tile]));
            }
            debug_assert!(
                real_supply == 0 && joker_supply.is_empty(),
                "all run supply tiles must be consumed"
            );

            open1[c] = next_open1;
            open2[c] = next_open2;
            open3[c] = next_open3;
        }

        // Finish groups at number n
        for _ in 0..gdec.jg1 {
            g1_tiles.push(next_joker());
        }
        if !g1_tiles.is_empty() {
            sets.push(TileSet::Group {
                value: val,
                tiles: g1_tiles,
            });
        }
        for _ in 0..gdec.jg2 {
            g2_tiles.push(next_joker());
        }
        if !g2_tiles.is_empty() {
            sets.push(TileSet::Group {
                value: val,
                tiles: g2_tiles,
            });
        }
    }

    // Close all remaining length>=3 runs after number 13
    for c in 0..4 {
        let color = Color::ALL[c];
        debug_assert!(open1[c].is_empty() && open2[c].is_empty());
        for (st, tiles) in open3[c].drain(..) {
            sets.push(TileSet::Run {
                color,
                start: st,
                tiles,
            });
        }
    }

    // If the player is NOT winning this turn, split any >=6-tile run that exposes a loose
    // head or tail Joker into a pinned 3-tile run + the remaining valid run so opponents
    // cannot steal the Joker for free (preserving exact tiles and point total).
    if (best_score.tiles_played as u32) < rack.total() {
        pin_loose_run_jokers(&mut sets);
    }

    Some(DpSolution {
        score: best_score,
        sets,
        played_real,
        jokers_played: best_score.jokers_played,
    })
}

fn pin_loose_run_jokers(sets: &mut Vec<TileSet>) {
    let mut i = 0;
    while i < sets.len() {
        let split = match &sets[i] {
            TileSet::Run {
                color,
                start,
                tiles,
            } if tiles.len() >= 6 && tiles.first().is_some_and(|t| t.is_joker()) => {
                let left = TileSet::Run {
                    color: *color,
                    start: *start,
                    tiles: tiles[..3].to_vec(),
                };
                let right = TileSet::Run {
                    color: *color,
                    start: *start + 3,
                    tiles: tiles[3..].to_vec(),
                };
                if left.is_valid() && right.is_valid() {
                    Some((left, right))
                } else {
                    None
                }
            }
            TileSet::Run {
                color,
                start,
                tiles,
            } if tiles.len() >= 6 && tiles.last().is_some_and(|t| t.is_joker()) => {
                let split_at = tiles.len() - 3;
                let left = TileSet::Run {
                    color: *color,
                    start: *start,
                    tiles: tiles[..split_at].to_vec(),
                };
                let right = TileSet::Run {
                    color: *color,
                    start: *start + split_at as u8,
                    tiles: tiles[split_at..].to_vec(),
                };
                if left.is_valid() && right.is_valid() {
                    Some((left, right))
                } else {
                    None
                }
            }
            _ => None,
        };

        if let Some((left, right)) = split {
            sets[i] = left;
            sets.insert(i + 1, right);
        } else {
            i += 1;
        }
    }
}
