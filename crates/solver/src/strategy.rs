use crate::dp::{solve_dp, solve_dp_score_only, TileCounts};
use crate::plan::{compile_move_plan, MovePlan};
use crate::types::{Color, Objective, SolveOptions, SolveResult, Tile, TileSet};
use crate::{solve_board, verify_solution};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GameMode {
    /// Balanced winning play: conserve jokers unless they unlock >=2 extra tiles or win,
    /// shed high deadwood & isolated orphans, and minimize table edits.
    #[default]
    Smart,
    /// Player has not completed their 30-point initial meld yet.
    InitialMeld,
    /// An opponent is close to winning: shed maximum points & burn jokers now to avoid -30 penalty.
    Endgame,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlanKind {
    Win,
    HoldJoker,
    BestPlay,
    MaxPoints,
    QuickPlay,
    UseJoker,
    RepairTable,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RackHealth {
    /// Penalty points remaining in hand if an opponent goes out (jokers count as 30).
    pub deadwood_points: u32,
    pub jokers_held: u32,
    /// Number of tiles in hand participating in at least one near-set pair (adjacent run or color pair).
    pub connected_tiles: u32,
    /// Completely isolated tiles with no nearby partner in hand.
    pub orphan_tiles: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StrategyPlan {
    pub kind: PlanKind,
    pub label: String,
    pub reason: String,
    pub solution: SolveResult,
    pub move_plan: MovePlan,
    pub rack_after: RackHealth,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StrategicAdvice {
    pub mode: GameMode,
    pub playable: bool,
    pub headline: String,
    pub tip: String,
    pub rack_now: RackHealth,
    /// Ranked list of genuinely distinct tactical plans (index 0 is recommended).
    pub plans: Vec<StrategyPlan>,
}

/// Evaluate the strategic quality of a rack (deadwood risk, jokers, and near-set synergy).
pub fn evaluate_rack(rack: &[Tile]) -> RackHealth {
    let mut counts = [[0u8; 4]; 13];
    let mut jokers = 0u32;
    let mut deadwood = 0u32;

    for &t in rack {
        match t {
            Tile::Number { color, value } if (1..=13).contains(&value) => {
                counts[(value - 1) as usize][color as usize] += 1;
                deadwood += value as u32;
            }
            Tile::Joker { .. } => {
                jokers += 1;
                deadwood += 30;
            }
            _ => {}
        }
    }

    let mut connected = 0u32;
    let mut orphans = 0u32;
    for &t in rack {
        match t {
            Tile::Joker { .. } => {
                connected += 1;
            }
            Tile::Number { color, value } if (1..=13).contains(&value) => {
                let n = (value - 1) as usize;
                let c = color as usize;
                let has_run_neighbor = (n >= 1 && counts[n - 1][c] > 0)
                    || (n + 1 < 13 && counts[n + 1][c] > 0)
                    || (n >= 2 && counts[n - 2][c] > 0)
                    || (n + 2 < 13 && counts[n + 2][c] > 0);
                let has_group_partner = (0..4).any(|oc| oc != c && counts[n][oc] > 0);
                if has_run_neighbor || has_group_partner {
                    connected += 1;
                } else {
                    orphans += 1;
                }
            }
            _ => {}
        }
    }

    RackHealth {
        deadwood_points: deadwood,
        jokers_held: jokers,
        connected_tiles: connected,
        orphan_tiles: orphans,
    }
}

/// Compute ranked, genuinely distinct strategic plans for the current board and game mode.
pub fn recommend_strategies(
    table_sets: &[Vec<Tile>],
    rack: &[Tile],
    mode: GameMode,
) -> StrategicAdvice {
    let rack_now = evaluate_rack(rack);

    if mode == GameMode::InitialMeld {
        return recommend_initial_meld(table_sets, rack, rack_now);
    }

    let full_tiles = solve_board(
        table_sets,
        rack,
        SolveOptions {
            objective: Objective::MaxTiles,
            initial_meld: false,
            minimize_disruption: true,
            allow_table_repair: false,
        },
    );

    if !full_tiles.playable {
        // Mid-turn recovery: if the table currently has incomplete/loose sets (e.g. a tile
        // already pulled from rack or parked on felt), check whether the table alone can be
        // repaired into 100% valid sets so the player can finish their turn legally.
        if table_sets.iter().any(|s| TileSet::try_from_tiles(s).is_none()) {
            let repair = solve_board(
                table_sets,
                rack,
                SolveOptions {
                    objective: Objective::MaxTiles,
                    initial_meld: false,
                    minimize_disruption: true,
                    allow_table_repair: true,
                },
            );
            if repair.playable {
                let repair_plan = make_plan(
                    PlanKind::RepairTable,
                    "Repair Table",
                    "Fixes incomplete table sets without spending more rack tiles",
                    table_sets,
                    repair,
                );
                let drags = repair_plan.move_plan.total_drags;
                let touched = repair_plan.solution.touched_sets.len() as u32;
                let tip = format!(
                    "{drags} drag{} across {touched} set{} — restores a legal board",
                    plural(drags),
                    plural(touched)
                );
                return StrategicAdvice {
                    mode,
                    playable: true,
                    headline: "Repair table to finish turn".to_string(),
                    tip,
                    rack_now,
                    plans: vec![repair_plan],
                };
            }
        }
        return StrategicAdvice {
            mode,
            playable: false,
            headline: "Draw a tile".to_string(),
            tip: format_no_move_tip(rack, &rack_now),
            rack_now,
            plans: Vec::new(),
        };
    }

    // Instant WIN detection: emptying the entire rack always wins the game!
    if full_tiles.remaining_rack.is_empty() {
        let win_plan = make_plan(
            PlanKind::Win,
            "Win Now",
            format!(
                "Empties your rack ({} tile{}, {} pts)",
                full_tiles.tiles_played,
                plural(full_tiles.tiles_played),
                full_tiles.points_played
            ),
            table_sets,
            full_tiles,
        );
        let tip = if win_plan.move_plan.total_drags <= 4 {
            format!(
                "Clean finish — only {} tile drag{}.",
                win_plan.move_plan.total_drags,
                plural(win_plan.move_plan.total_drags)
            )
        } else if win_plan.solution.touched_sets.is_empty() {
            let ns = win_plan.solution.new_sets.len() as u32;
            if win_plan.move_plan.steps.len() <= 1 {
                format!(
                    "Pure rack finish — {} drag{} into {} new set{}.",
                    win_plan.move_plan.total_drags,
                    plural(win_plan.move_plan.total_drags),
                    ns,
                    plural(ns)
                )
            } else {
                format!(
                    "Follow steps 1–{} ({} drag{}, {} new set{}).",
                    win_plan.move_plan.steps.len(),
                    win_plan.move_plan.total_drags,
                    plural(win_plan.move_plan.total_drags),
                    ns,
                    plural(ns)
                )
            }
        } else {
            let ts = win_plan.solution.touched_sets.len() as u32;
            format!(
                "Follow steps 1–{} ({} drag{} across {} set{}).",
                win_plan.move_plan.steps.len(),
                win_plan.move_plan.total_drags,
                plural(win_plan.move_plan.total_drags),
                ts,
                plural(ts)
            )
        };
        let mut plans = vec![win_plan];
        // If the winning rearrangement is complex (>= 8 drags), also offer a quick 1-set backup
        // in case the turn clock is almost out!
        if plans[0].move_plan.total_drags >= 8
            && let Some(quick) = find_quick_one_set_play(table_sets, rack, true)
            && !same_move(&plans[0].solution, &quick)
        {
            let qp = make_plan(
                PlanKind::QuickPlay,
                format!(
                    "Quick ({} tile{})",
                    quick.tiles_played,
                    plural(quick.tiles_played)
                ),
                if quick.touched_sets.is_empty() {
                    "Backup if low on time — pure rack play".to_string()
                } else {
                    format!(
                        "Backup if low on time — touches {} set{}",
                        quick.touched_sets.len(),
                        plural(quick.touched_sets.len() as u32)
                    )
                },
                table_sets,
                quick,
            );
            if qp.move_plan.total_drags < plans[0].move_plan.total_drags {
                plans.push(qp);
            }
        }
        return StrategicAdvice {
            mode,
            playable: true,
            headline: "Winning move!".to_string(),
            tip,
            rack_now,
            plans,
        };
    }

    let mut plans: Vec<StrategyPlan> = Vec::new();
    let rack_has_joker = rack.iter().any(|t| t.is_joker());

    // Candidate: Hold Joker (solve without spending any joker from rack)
    let hold_joker_sol = if rack_has_joker && full_tiles.jokers_played > 0 {
        let non_joker_rack: Vec<Tile> = rack.iter().copied().filter(|t| !t.is_joker()).collect();
        let rack_jokers: Vec<Tile> = rack.iter().copied().filter(|t| t.is_joker()).collect();
        let mut s = solve_board(
            table_sets,
            &non_joker_rack,
            SolveOptions {
                objective: Objective::MaxTiles,
                initial_meld: false,
                minimize_disruption: true,
                allow_table_repair: false,
            },
        );
        if s.playable {
            s.remaining_rack.extend(rack_jokers);
            Some(s)
        } else {
            None
        }
    } else {
        None
    };

    // Candidate: Max Points (Endgame deadwood dump)
    let max_pts_sol = solve_board(
        table_sets,
        rack,
        SolveOptions {
            objective: Objective::MaxPoints,
            initial_meld: false,
            minimize_disruption: true,
            allow_table_repair: false,
        },
    );

    if mode == GameMode::Endgame {
        // Endgame: shedding maximum penalty points (especially jokers = -30!) comes first
        let mut primary = max_pts_sol.clone();
        let primary_after = evaluate_rack(&primary.remaining_rack);
        let full_after = evaluate_rack(&full_tiles.remaining_rack);
        if full_after.deadwood_points < primary_after.deadwood_points {
            primary = full_tiles.clone();
        }
        let primary_deadwood_drop = rack_now
            .deadwood_points
            .saturating_sub(evaluate_rack(&primary.remaining_rack).deadwood_points);
        plans.push(make_plan(
            PlanKind::MaxPoints,
            "Dump Risk",
            format!(
                "Drops {} penalty pts (leaves {} pts in hand)",
                primary_deadwood_drop,
                evaluate_rack(&primary.remaining_rack).deadwood_points
            ),
            table_sets,
            primary,
        ));
        if !same_move(&plans[0].solution, &full_tiles) {
            plans.push(make_plan(
                PlanKind::BestPlay,
                format!("Max Tiles ({})", full_tiles.tiles_played),
                format!(
                    "Plays {} tiles, leaves {} pts",
                    full_tiles.tiles_played, full_after.deadwood_points
                ),
                table_sets,
                full_tiles.clone(),
            ));
        }
    } else {
        // Smart mode:
        // 1) If a Joker-free move exists, hold rack Joker(s) unless spending them unlocks
        //    strictly more than `jokers_played` total tiles (i.e. >= 1 extra real tile per Joker).
        // 2) If NO Joker-free move exists, don't burn a rack Joker in Smart mode just to
        //    dump 0-1 real tiles (e.g. handing opponents a free Joker on the table): recommend
        //    drawing & holding the Joker first, with "Spend Joker" as a 1-click alternate tab.
        let should_hold_with_play = hold_joker_sol.as_ref().is_some_and(|hj| {
            full_tiles.tiles_played.saturating_sub(hj.tiles_played) <= full_tiles.jokers_played
        });
        let real_tiles_with_joker = full_tiles
            .tiles_played
            .saturating_sub(full_tiles.jokers_played);
        let should_draw_to_hold_joker =
            hold_joker_sol.is_none() && full_tiles.jokers_played > 0 && real_tiles_with_joker < 2;

        if should_hold_with_play {
            let hj = hold_joker_sol.unwrap();
            let extra = full_tiles.tiles_played - hj.tiles_played;
            plans.push(make_plan(
                PlanKind::HoldJoker,
                format!("Hold Joker ({})", hj.tiles_played),
                format!(
                    "Saves your Joker — spending it only gains {} tile{}",
                    extra,
                    plural(extra)
                ),
                table_sets,
                hj,
            ));
            plans.push(make_plan(
                PlanKind::UseJoker,
                format!("Spend Joker ({})", full_tiles.tiles_played),
                format!(
                    "Plays {} tile{} ({} pts) by using a Joker",
                    full_tiles.tiles_played,
                    plural(full_tiles.tiles_played),
                    full_tiles.points_played
                ),
                table_sets,
                full_tiles.clone(),
            ));
        } else if should_draw_to_hold_joker {
            let draw_sol = crate::unplayable_result(table_sets, rack);
            let draw_reason = if real_tiles_with_joker == 0 {
                "Don't hand opponents a free Joker — draw instead".to_string()
            } else {
                "Saves your Joker — spending it only plays 1 real tile".to_string()
            };
            plans.push(make_plan(
                PlanKind::HoldJoker,
                "Hold Joker (Draw)",
                draw_reason,
                table_sets,
                draw_sol,
            ));
            plans.push(make_plan(
                PlanKind::UseJoker,
                format!("Spend Joker ({})", full_tiles.tiles_played),
                format!(
                    "Plays {} tile{} ({} pts) by using a Joker",
                    full_tiles.tiles_played,
                    plural(full_tiles.tiles_played),
                    full_tiles.points_played
                ),
                table_sets,
                full_tiles.clone(),
            ));
        } else {
            let full_plan = make_plan(
                PlanKind::BestPlay,
                format!("Best ({} tile{})", full_tiles.tiles_played, plural(full_tiles.tiles_played)),
                if full_tiles.jokers_played > 0 {
                    format!(
                        "Worth spending Joker: plays {} tile{} ({} pts)",
                        full_tiles.tiles_played,
                        plural(full_tiles.tiles_played),
                        full_tiles.points_played
                    )
                } else {
                    format!(
                        "Plays {} tile{} ({} pts)",
                        full_tiles.tiles_played,
                        plural(full_tiles.tiles_played),
                        full_tiles.points_played
                    )
                },
                table_sets,
                full_tiles.clone(),
            );
            plans.push(full_plan);

            if let Some(hj) = hold_joker_sol
                && !same_move(&plans[0].solution, &hj)
            {
                plans.push(make_plan(
                    PlanKind::HoldJoker,
                    format!("Hold Joker ({})", hj.tiles_played),
                    format!("Keeps Joker in hand ({} tiles played)", hj.tiles_played),
                    table_sets,
                    hj,
                ));
            }
        }

        // Offer Max Points if it sheds >= 8 more deadwood points than our primary playable plan
        let baseline_deadwood = if plans[0].solution.playable {
            plans[0].rack_after.deadwood_points
        } else {
            evaluate_rack(&full_tiles.remaining_rack).deadwood_points
        };
        let max_pts_deadwood = evaluate_rack(&max_pts_sol.remaining_rack).deadwood_points;
        if max_pts_sol.playable
            && !plans.iter().any(|p| same_move(&p.solution, &max_pts_sol))
            && max_pts_deadwood + 8 <= baseline_deadwood
        {
            plans.push(make_plan(
                PlanKind::MaxPoints,
                format!("Shed {} pts", rack_now.deadwood_points.saturating_sub(max_pts_deadwood)),
                format!(
                    "Leaves {} fewer deadwood pts ({} tiles)",
                    baseline_deadwood - max_pts_deadwood,
                    max_pts_sol.tiles_played
                ),
                table_sets,
                max_pts_sol,
            ));
        }
    }

    // Candidate: Quick Play (<= 1 table set touched!) when the primary plan is complex (>= 3 sets or >= 6 drags)
    if plans[0].solution.touched_sets.len() >= 3 || plans[0].move_plan.total_drags >= 6 {
        let allow_joker = mode == GameMode::Endgame;
        if let Some(quick) = find_quick_one_set_play(table_sets, rack, allow_joker)
            && !plans.iter().any(|p| same_move(&p.solution, &quick))
        {
            let qp = make_plan(
                PlanKind::QuickPlay,
                format!(
                    "Quick ({} tile{})",
                    quick.tiles_played,
                    plural(quick.tiles_played)
                ),
                if quick.touched_sets.is_empty() {
                    "Fast under timer — pure rack play".to_string()
                } else {
                    format!(
                        "Fast under timer — touches {} table set{}",
                        quick.touched_sets.len(),
                        plural(quick.touched_sets.len() as u32)
                    )
                },
                table_sets,
                quick,
            );
            if qp.move_plan.total_drags < plans[0].move_plan.total_drags {
                plans.push(qp);
            }
        }
    }

    let primary = &plans[0];
    let headline = match primary.kind {
        PlanKind::HoldJoker if !primary.solution.playable => "Hold Joker — draw a tile".to_string(),
        PlanKind::HoldJoker => format!(
            "Hold Joker — play {} tile{}",
            primary.solution.tiles_played,
            plural(primary.solution.tiles_played)
        ),
        PlanKind::MaxPoints => format!(
            "Dump {} pts ({} tile{})",
            rack_now
                .deadwood_points
                .saturating_sub(primary.rack_after.deadwood_points),
            primary.solution.tiles_played,
            plural(primary.solution.tiles_played)
        ),
        _ => format!(
            "Play {} tile{} ({} pts)",
            primary.solution.tiles_played,
            plural(primary.solution.tiles_played),
            primary.solution.points_played
        ),
    };

    let tip = match primary.kind {
        PlanKind::HoldJoker if !primary.solution.playable => format!(
            "{} · {} pts in hand",
            primary.reason, primary.rack_after.deadwood_points
        ),
        PlanKind::BestPlay => {
            if primary.solution.jokers_played > 0 {
                format!(
                    "Uses {} Joker{} · {} drag{} · {} pts left",
                    primary.solution.jokers_played,
                    plural(primary.solution.jokers_played),
                    primary.move_plan.total_drags,
                    plural(primary.move_plan.total_drags),
                    primary.rack_after.deadwood_points
                )
            } else if primary.solution.touched_sets.is_empty() {
                let ns = primary.solution.new_sets.len().max(1) as u32;
                format!(
                    "{} drag{} · {} new set{} · {} pts left",
                    primary.move_plan.total_drags,
                    plural(primary.move_plan.total_drags),
                    ns,
                    plural(ns),
                    primary.rack_after.deadwood_points
                )
            } else {
                let ts = primary.solution.touched_sets.len() as u32;
                format!(
                    "{} drag{} across {} set{} · {} pts left",
                    primary.move_plan.total_drags,
                    plural(primary.move_plan.total_drags),
                    ts,
                    plural(ts),
                    primary.rack_after.deadwood_points
                )
            }
        }
        _ => format!(
            "{} · {} drag{} · {} pts left",
            primary.reason,
            primary.move_plan.total_drags,
            plural(primary.move_plan.total_drags),
            primary.rack_after.deadwood_points
        ),
    };

    StrategicAdvice {
        mode,
        playable: true,
        headline,
        tip,
        rack_now,
        plans,
    }
}

fn recommend_initial_meld(
    table_sets: &[Vec<Tile>],
    rack: &[Tile],
    rack_now: RackHealth,
) -> StrategicAdvice {
    let opts_tiles = SolveOptions {
        objective: Objective::MaxTiles,
        initial_meld: true,
        minimize_disruption: true,
        allow_table_repair: false,
    };
    let opts_pts = SolveOptions {
        objective: Objective::MaxPoints,
        initial_meld: true,
        minimize_disruption: true,
        allow_table_repair: false,
    };

    let full_meld = solve_board(table_sets, rack, opts_tiles);
    if !full_meld.playable {
        return StrategicAdvice {
            mode: GameMode::InitialMeld,
            playable: false,
            headline: "No 30-pt meld yet — draw".to_string(),
            tip: format_no_move_tip(rack, &rack_now),
            rack_now,
            plans: Vec::new(),
        };
    }

    // Emptying the entire rack on the opening meld wins immediately — always rank Win first!
    if full_meld.remaining_rack.is_empty() {
        let win_plan = make_plan(
            PlanKind::Win,
            "Win Now",
            format!(
                "Clears 30-pt rule and empties your rack ({} tile{}, {} pts)",
                full_meld.tiles_played,
                plural(full_meld.tiles_played),
                full_meld.points_played
            ),
            table_sets,
            full_meld,
        );
        let ns = win_plan.solution.new_sets.len() as u32;
        let tip = format!(
            "{} drag{} into {} new set{}.",
            win_plan.move_plan.total_drags,
            plural(win_plan.move_plan.total_drags),
            ns,
            plural(ns)
        );
        return StrategicAdvice {
            mode: GameMode::InitialMeld,
            playable: true,
            headline: "Winning move!".to_string(),
            tip,
            rack_now,
            plans: vec![win_plan],
        };
    }

    let mut plans = Vec::new();
    let rack_has_joker = rack.iter().any(|t| t.is_joker());
    let joker_free = if rack_has_joker && full_meld.jokers_played > 0 {
        let non_joker_rack: Vec<Tile> = rack.iter().copied().filter(|t| !t.is_joker()).collect();
        let rack_jokers: Vec<Tile> = rack.iter().copied().filter(|t| t.is_joker()).collect();
        let mut s = solve_board(table_sets, &non_joker_rack, opts_tiles);
        if s.playable {
            s.remaining_rack.extend(rack_jokers);
            Some(s)
        } else {
            None
        }
    } else {
        None
    };

    if let Some(jf) = joker_free {
        plans.push(make_plan(
            PlanKind::HoldJoker,
            format!("Meld & Hold Joker ({} pts)", jf.points_played),
            format!(
                "Clears 30-pt meld without spending your Joker ({} tiles)",
                jf.tiles_played
            ),
            table_sets,
            jf,
        ));
        if !same_move(&plans[0].solution, &full_meld) {
            plans.push(make_plan(
                PlanKind::UseJoker,
                format!("With Joker ({} tiles)", full_meld.tiles_played),
                format!("Plays {} tiles ({} pts)", full_meld.tiles_played, full_meld.points_played),
                table_sets,
                full_meld.clone(),
            ));
        }
    } else {
        plans.push(make_plan(
            PlanKind::BestPlay,
            format!("Initial Meld ({} pts)", full_meld.points_played),
            format!(
                "Clears 30-pt rule ({} tiles, {} pts)",
                full_meld.tiles_played, full_meld.points_played
            ),
            table_sets,
            full_meld.clone(),
        ));
    }

    let max_pts = solve_board(table_sets, rack, opts_pts);
    if max_pts.playable && !plans.iter().any(|p| same_move(&p.solution, &max_pts)) {
        plans.push(make_plan(
            PlanKind::MaxPoints,
            format!("Max Pts ({} pts)", max_pts.points_played),
            format!("Dumps {} points on opening turn", max_pts.points_played),
            table_sets,
            max_pts,
        ));
    }

    let primary = &plans[0];
    StrategicAdvice {
        mode: GameMode::InitialMeld,
        playable: true,
        headline: format!(
            "Open with {} pts ({} tiles)",
            primary.solution.points_played, primary.solution.tiles_played
        ),
        tip: primary.reason.clone(),
        rack_now,
        plans,
    }
}

/// Fast search for the best move touching at most 1 table set (0 or 1 set),
/// ideal when the player is short on time on the turn clock.
fn find_quick_one_set_play(
    table_sets: &[Vec<Tile>],
    rack: &[Tile],
    allow_rack_joker: bool,
) -> Option<SolveResult> {
    // Require all existing table sets to be parseable so untouched sets stay consistent in full_table
    if table_sets.iter().any(|s| TileSet::try_from_tiles(s).is_none()) {
        return None;
    }
    let eff_rack: Vec<Tile> = if allow_rack_joker {
        rack.to_vec()
    } else {
        rack.iter().copied().filter(|t| !t.is_joker()).collect()
    };
    let held_jokers: Vec<Tile> = if allow_rack_joker {
        Vec::new()
    } else {
        rack.iter().copied().filter(|t| t.is_joker()).collect()
    };
    let rack_counts = TileCounts::from_tiles(&eff_rack);

    let mut best_choice: Option<(Option<usize>, crate::dp::Score)> = None;

    // 0-set play (pure rack)
    if let Some(sc) = solve_dp_score_only(&TileCounts::default(), &rack_counts, Objective::MaxTiles, false)
        && sc.tiles_played > 0
    {
        best_choice = Some((None, sc));
    }

    // 1-set plays (touching only a single existing table set)
    for (idx, set) in table_sets.iter().enumerate() {
        if TileSet::try_from_tiles(set).is_none() {
            continue;
        }
        let tc = TileCounts::from_tiles(set);
        if let Some(sc) = solve_dp_score_only(&tc, &rack_counts, Objective::MaxTiles, false)
            && sc.tiles_played > 0
        {
            let take = match best_choice {
                None => true,
                Some((_, bsc)) => sc.better_than(bsc, Objective::MaxTiles),
            };
            if take {
                best_choice = Some((Some(idx), sc));
            }
        }
    }

    let (chosen_idx, _) = best_choice?;

    // Reconstruct the chosen 0-or-1-set solution
    let sub_table_tiles: Vec<Tile> = match chosen_idx {
        Some(idx) => table_sets[idx].clone(),
        None => Vec::new(),
    };
    let sub_counts = TileCounts::from_tiles(&sub_table_tiles);
    let mut jokers = Vec::new();
    for &t in sub_table_tiles.iter().chain(eff_rack.iter()) {
        if let Tile::Joker { color } = t {
            jokers.push(color);
        }
    }
    let dp_sol = solve_dp(&sub_counts, &rack_counts, Objective::MaxTiles, false, &jokers)?;
    let (played_from_rack, mut remaining_rack) =
        crate::split_rack(&eff_rack, &dp_sol.played_real, dp_sol.jokers_played);
    remaining_rack.extend(held_jokers);

    let mut kept_sets = Vec::new();
    let mut touched_sets = Vec::new();
    let mut full_table = Vec::new();
    for (i, raw) in table_sets.iter().enumerate() {
        if Some(i) == chosen_idx {
            touched_sets.push(i);
        } else {
            kept_sets.push(i);
            if let Some(ts) = TileSet::try_from_tiles(raw) {
                full_table.push(ts);
            }
        }
    }
    full_table.extend(dp_sol.sets.iter().cloned());

    let res = SolveResult {
        playable: true,
        tiles_played: dp_sol.score.tiles_played as u32,
        points_played: dp_sol.score.points_played as u32,
        jokers_played: dp_sol.score.jokers_played as u32,
        played_from_rack,
        remaining_rack,
        kept_sets,
        touched_sets,
        new_sets: dp_sol.sets,
        full_table,
    };

    if verify_solution(table_sets, rack, &res, SolveOptions::default()).is_ok() {
        Some(res)
    } else {
        None
    }
}

fn make_plan(
    kind: PlanKind,
    label: impl Into<String>,
    reason: impl Into<String>,
    table_sets: &[Vec<Tile>],
    solution: SolveResult,
) -> StrategyPlan {
    let move_plan = compile_move_plan(table_sets, &solution);
    let rack_after = evaluate_rack(&solution.remaining_rack);
    StrategyPlan {
        kind,
        label: label.into(),
        reason: reason.into(),
        solution,
        move_plan,
        rack_after,
    }
}

fn same_move(a: &SolveResult, b: &SolveResult) -> bool {
    a.tiles_played == b.tiles_played
        && a.points_played == b.points_played
        && a.jokers_played == b.jokers_played
        && a.touched_sets == b.touched_sets
        && a.played_from_rack == b.played_from_rack
}

fn format_no_move_tip(rack: &[Tile], health: &RackHealth) -> String {
    if rack.is_empty() {
        return "No rack tiles detected.".to_string();
    }
    let mut parts = vec![format!("{} penalty pts in rack", health.deadwood_points)];
    if health.jokers_held > 0 {
        parts.push(format!(
            "{} Joker{} ready",
            health.jokers_held,
            plural(health.jokers_held)
        ));
    }
    if health.connected_tiles > 0 {
        parts.push(format!("{} paired tiles", health.connected_tiles));
    }
    if health.orphan_tiles > 0 {
        parts.push(format!("{} isolated", health.orphan_tiles));
    }
    // Check if there is a near-group or near-run to watch for
    let mut counts = [[0u8; 4]; 13];
    for &t in rack {
        if let Tile::Number { color, value } = t
            && (1..=13).contains(&value)
        {
            counts[(value - 1) as usize][color as usize] += 1;
        }
    }
    let mut best_hint: Option<String> = None;
    'outer: for n in (0..13).rev() {
        let cols: Vec<Color> = Color::ALL
            .into_iter()
            .filter(|&c| counts[n][c as usize] > 0)
            .collect();
        if cols.len() >= 2 {
            best_hint = Some(format!("watch for another {}", n + 1));
            break 'outer;
        }
    }
    if let Some(hint) = best_hint {
        parts.push(hint);
    }
    parts.join(" · ")
}

fn plural(n: u32) -> &'static str {
    if n == 1 { "" } else { "s" }
}
