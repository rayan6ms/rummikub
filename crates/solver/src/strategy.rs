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
            tip: format_no_move_tip(table_sets, rack, &rack_now, None),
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
        // If the winning rearrangement is complex (>= 8 drags), also offer a quick backup
        // in case the turn clock is almost out!
        if plans[0].move_plan.total_drags >= 8
            && let Some(quick) = find_quick_play(
                table_sets,
                rack,
                true,
                plans[0].solution.touched_sets.len() >= 4,
            )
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
    let table_tile_count: usize = table_sets.iter().map(Vec::len).sum();
    let rack_jokers: Vec<Tile> = rack.iter().copied().filter(|t| t.is_joker()).collect();
    let non_joker_rack: Vec<Tile> = rack.iter().copied().filter(|t| !t.is_joker()).collect();

    // Candidate: Hold ALL Jokers (solve without spending any joker from rack)
    let hold_joker_sol = if !rack_jokers.is_empty() && full_tiles.jokers_played > 0 {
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
            s.remaining_rack.extend(rack_jokers.iter().copied());
            Some(s)
        } else {
            None
        }
    } else {
        None
    };

    // Candidate: Hold 1 of 2 Jokers when both rack jokers were spent in `full_tiles`
    let hold_one_joker_sol = if rack_jokers.len() >= 2 && full_tiles.jokers_played >= 2 {
        let mut one_joker_rack = non_joker_rack.clone();
        one_joker_rack.push(rack_jokers[0]);
        let held_rest = &rack_jokers[1..];
        let mut s = solve_board(
            table_sets,
            &one_joker_rack,
            SolveOptions {
                objective: Objective::MaxTiles,
                initial_meld: false,
                minimize_disruption: true,
                allow_table_repair: false,
            },
        );
        if s.playable && s.jokers_played == 1 {
            s.remaining_rack.extend(held_rest.iter().copied());
            Some(s)
        } else {
            None
        }
    } else {
        None
    };

    if mode == GameMode::Endgame {
        // Endgame: shedding maximum penalty points (especially jokers = -30!) comes first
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
        let mut primary = max_pts_sol;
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
        // Smart mode: wise Joker discipline based on extra REAL tiles unlocked per Joker,
        // match-point pressure (down to <= 1 tile), and late-game deadwood risk.
        let use_all_wise = if full_tiles.jokers_played == 0 {
            true
        } else if let Some(ref one_j) = hold_one_joker_sol {
            is_joker_spend_wise(&full_tiles, Some(one_j), table_tile_count, rack.len())
                && is_joker_spend_wise(&full_tiles, hold_joker_sol.as_ref(), table_tile_count, rack.len())
        } else {
            is_joker_spend_wise(&full_tiles, hold_joker_sol.as_ref(), table_tile_count, rack.len())
        };

        let use_one_wise = hold_one_joker_sol.as_ref().is_some_and(|one_j| {
            is_joker_spend_wise(one_j, hold_joker_sol.as_ref(), table_tile_count, rack.len())
        });

        if !use_all_wise && use_one_wise {
            let one_j = hold_one_joker_sol.unwrap();
            let extra_real_2nd =
                real_tiles_played(&full_tiles).saturating_sub(real_tiles_played(&one_j));
            plans.push(make_plan(
                PlanKind::HoldJoker,
                format!("Hold 1 Joker ({})", one_j.tiles_played),
                format!(
                    "Keeps 1 Joker in reserve — 2nd Joker only unlocks {} extra tile{}",
                    extra_real_2nd,
                    plural(extra_real_2nd)
                ),
                table_sets,
                one_j,
            ));
            plans.push(make_plan(
                PlanKind::UseJoker,
                format!("Spend Both ({})", full_tiles.tiles_played),
                format!(
                    "Plays {} tile{} ({} pts) using both Jokers",
                    full_tiles.tiles_played,
                    plural(full_tiles.tiles_played),
                    full_tiles.points_played
                ),
                table_sets,
                full_tiles.clone(),
            ));
            if let Some(hj) = hold_joker_sol
                && !plans.iter().any(|p| same_move(&p.solution, &hj))
            {
                plans.push(make_plan(
                    PlanKind::HoldJoker,
                    format!("Hold Both ({})", hj.tiles_played),
                    format!("Keeps both Jokers in hand ({} tiles played)", hj.tiles_played),
                    table_sets,
                    hj,
                ));
            }
        } else if !use_all_wise {
            if let Some(hj) = hold_joker_sol {
                let extra_real =
                    real_tiles_played(&full_tiles).saturating_sub(real_tiles_played(&hj));
                plans.push(make_plan(
                    PlanKind::HoldJoker,
                    format!("Hold Joker ({})", hj.tiles_played),
                    format!(
                        "Saves your Joker — spending it only unlocks {} extra real tile{}",
                        extra_real,
                        plural(extra_real)
                    ),
                    table_sets,
                    hj,
                ));
            } else {
                let real_with_j = real_tiles_played(&full_tiles);
                let draw_sol = crate::unplayable_result(table_sets, rack);
                let draw_reason = if real_with_j == 0 {
                    "Don't hand opponents a free Joker — draw instead".to_string()
                } else {
                    format!(
                        "Saves your Joker — spending it only plays {} real tile{}",
                        real_with_j,
                        plural(real_with_j)
                    )
                };
                plans.push(make_plan(
                    PlanKind::HoldJoker,
                    "Hold Joker (Draw)",
                    draw_reason,
                    table_sets,
                    draw_sol,
                ));
            }
            plans.push(make_plan(
                PlanKind::UseJoker,
                format!("Spend Joker ({})", full_tiles.tiles_played),
                format!(
                    "Plays {} tile{} ({} pts) by using {} Joker{}",
                    full_tiles.tiles_played,
                    plural(full_tiles.tiles_played),
                    full_tiles.points_played,
                    full_tiles.jokers_played,
                    plural(full_tiles.jokers_played)
                ),
                table_sets,
                full_tiles.clone(),
            ));
        } else {
            let full_plan = make_plan(
                PlanKind::BestPlay,
                format!(
                    "Best ({} tile{})",
                    full_tiles.tiles_played,
                    plural(full_tiles.tiles_played)
                ),
                if full_tiles.jokers_played > 0 {
                    if full_tiles.remaining_rack.len() <= 1 {
                        format!(
                            "Drops to {} tile — worth spending Joker ({} pts)",
                            full_tiles.remaining_rack.len(),
                            full_tiles.points_played
                        )
                    } else {
                        format!(
                            "Worth spending Joker: plays {} tile{} ({} pts)",
                            full_tiles.tiles_played,
                            plural(full_tiles.tiles_played),
                            full_tiles.points_played
                        )
                    }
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

            if let Some(one_j) = hold_one_joker_sol
                && !same_move(&plans[0].solution, &one_j)
            {
                plans.push(make_plan(
                    PlanKind::HoldJoker,
                    format!("Hold 1 Joker ({})", one_j.tiles_played),
                    format!("Keeps 1 Joker in hand ({} tiles played)", one_j.tiles_played),
                    table_sets,
                    one_j,
                ));
            }
            if let Some(hj) = hold_joker_sol
                && !plans.iter().any(|p| same_move(&p.solution, &hj))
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

        // Offer Max Points only when a fast score-only probe confirms it can shed >= 8 more
        // deadwood points than our primary playable plan (avoids an expensive 2nd full solve
        // on dense boards when MaxTiles already sheds near-maximum deadwood).
        let baseline_deadwood = if plans[0].solution.playable {
            plans[0].rack_after.deadwood_points
        } else {
            evaluate_rack(&full_tiles.remaining_rack).deadwood_points
        };
        if baseline_deadwood >= 8 {
            let all_table_tiles: Vec<Tile> = table_sets.iter().flatten().copied().collect();
            let total_table_c = TileCounts::from_tiles(&all_table_tiles);
            let rack_c = TileCounts::from_tiles(rack);
            let worth_max_pts = solve_dp_score_only(
                &total_table_c,
                &rack_c,
                Objective::MaxPoints,
                false,
            )
            .is_some_and(|sc| {
                sc.tiles_played > 0
                    && rack_now
                        .deadwood_points
                        .saturating_sub(sc.points_played as u32)
                        + 8
                        <= baseline_deadwood
            });
            if worth_max_pts {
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
                let max_pts_deadwood = evaluate_rack(&max_pts_sol.remaining_rack).deadwood_points;
                if max_pts_sol.playable
                    && !plans.iter().any(|p| same_move(&p.solution, &max_pts_sol))
                    && max_pts_deadwood + 8 <= baseline_deadwood
                {
                    plans.push(make_plan(
                        PlanKind::MaxPoints,
                        format!(
                            "Shed {} pts",
                            rack_now.deadwood_points.saturating_sub(max_pts_deadwood)
                        ),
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
        }

        // Anti-feeding guard: if our recommended plan frees a previously pinned table Joker
        // (turning it into an opponent-stealable loose Joker), offer a safe alternative that
        // keeps table Joker sets locked (when playable) and clearly flag the risk.
        if plans[0].solution.playable && freed_table_jokers(table_sets, &plans[0].solution) > 0 {
            if let Some(safe) = find_safe_no_joker_unlock_play(table_sets, rack)
                && !plans.iter().any(|p| same_move(&p.solution, &safe))
                && freed_table_jokers(table_sets, &safe) == 0
            {
                let safe_plan = make_plan(
                    PlanKind::QuickPlay,
                    format!(
                        "Safe ({} tile{})",
                        safe.tiles_played,
                        plural(safe.tiles_played)
                    ),
                    "Keeps table Joker pinned from opponents".to_string(),
                    table_sets,
                    safe,
                );
                // If primary only shed 1 low/mid tile while freeing a table Joker, rank Safe first!
                if plans[0].solution.tiles_played <= 1
                    && plans[0].solution.points_played <= 10
                    && safe_plan.solution.tiles_played >= 1
                {
                    plans.insert(0, safe_plan);
                } else {
                    plans.push(safe_plan);
                }
            }
            for plan in &mut plans {
                if plan.solution.playable && freed_table_jokers(table_sets, &plan.solution) > 0 {
                    if plan.solution.tiles_played == 1
                        && plan.solution.remaining_rack.len() >= 2
                        && table_tile_count < 55
                    {
                        plan.reason = format!(
                            "{} · Caution: frees a table Joker (consider drawing)",
                            plan.reason
                        );
                    } else {
                        plan.reason = format!("{} · Caution: frees a table Joker", plan.reason);
                    }
                }
            }
        }
    }

    // Candidate: Quick Play (<= 1 table set, or <= 2 sets for very complex moves) under turn clock
    if plans[0].solution.touched_sets.len() >= 3 || plans[0].move_plan.total_drags >= 6 {
        let allow_joker = mode == GameMode::Endgame;
        let allow_two_sets =
            plans[0].move_plan.total_drags >= 8 && plans[0].solution.touched_sets.len() >= 4;
        if let Some(quick) = find_quick_play(table_sets, rack, allow_joker, allow_two_sets)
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

    let primary_frees_joker =
        primary.solution.playable && freed_table_jokers(table_sets, &primary.solution) > 0;
    let tip = match primary.kind {
        PlanKind::HoldJoker if !primary.solution.playable => format!(
            "{} · {} pts in hand",
            primary.reason, primary.rack_after.deadwood_points
        ),
        PlanKind::BestPlay => {
            let base_tip = if primary.solution.jokers_played > 0 {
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
            };
            if primary_frees_joker {
                format!("Caution: frees a table Joker · {base_tip}")
            } else {
                base_tip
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
        // Compute exact best sub-30 meld currently sitting in hand for actionable coaching
        let sub_meld_pts = best_sub_30_meld_points(rack);
        return StrategicAdvice {
            mode: GameMode::InitialMeld,
            playable: false,
            headline: "No 30-pt meld yet — draw".to_string(),
            tip: format_no_move_tip(table_sets, rack, &rack_now, sub_meld_pts),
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

#[inline]
fn real_tiles_played(sol: &SolveResult) -> u32 {
    sol.tiles_played.saturating_sub(sol.jokers_played)
}

/// Returns how many additional loose (opponent-stealable) Jokers `sol` introduces on the
/// table compared to the touched input sets. Always 0 on a winning turn.
fn freed_table_jokers(table_sets: &[Vec<Tile>], sol: &SolveResult) -> u32 {
    if !sol.playable || sol.remaining_rack.is_empty() {
        return 0;
    }
    let before_parsed: Vec<TileSet> = sol
        .touched_sets
        .iter()
        .filter_map(|&idx| table_sets.get(idx).and_then(|s| TileSet::try_from_tiles(s)))
        .collect();
    let before_loose = crate::count_loose_jokers(&before_parsed);
    let after_loose = crate::count_loose_jokers(&sol.new_sets);
    after_loose.saturating_sub(before_loose)
}

/// Find the best Joker-free play that leaves every table set containing a Joker untouched,
/// used as a safe fallback when the primary play would unlock a pinned table Joker.
fn find_safe_no_joker_unlock_play(table_sets: &[Vec<Tile>], rack: &[Tile]) -> Option<SolveResult> {
    if table_sets.iter().any(|s| TileSet::try_from_tiles(s).is_none()) {
        return None;
    }
    let mut safe_indices: Vec<usize> = Vec::new();
    let mut safe_table: Vec<Vec<Tile>> = Vec::new();
    for (i, set) in table_sets.iter().enumerate() {
        if !set.iter().any(|t| t.is_joker()) {
            safe_indices.push(i);
            safe_table.push(set.clone());
        }
    }
    if safe_indices.len() == table_sets.len() {
        return None;
    }
    let non_joker_rack: Vec<Tile> = rack.iter().copied().filter(|t| !t.is_joker()).collect();
    let held_jokers: Vec<Tile> = rack.iter().copied().filter(|t| t.is_joker()).collect();
    let sub = solve_board(&safe_table, &non_joker_rack, SolveOptions::default());
    if !sub.playable {
        return None;
    }

    let touched_orig: Vec<usize> = sub.touched_sets.iter().map(|&si| safe_indices[si]).collect();
    let mut kept_sets = Vec::new();
    let mut full_table = Vec::new();
    for (i, raw) in table_sets.iter().enumerate() {
        if !touched_orig.contains(&i) {
            kept_sets.push(i);
            if let Some(ts) = TileSet::try_from_tiles(raw) {
                full_table.push(ts);
            }
        }
    }
    full_table.extend(sub.new_sets.iter().cloned());
    let mut remaining_rack = sub.remaining_rack;
    remaining_rack.extend(held_jokers);

    let res = SolveResult {
        playable: true,
        tiles_played: sub.tiles_played,
        points_played: sub.points_played,
        jokers_played: sub.jokers_played,
        played_from_rack: sub.played_from_rack,
        remaining_rack,
        kept_sets,
        touched_sets: touched_orig,
        new_sets: sub.new_sets,
        full_table,
    };
    verify_solution(table_sets, rack, &res, SolveOptions::default())
        .ok()
        .map(|()| res)
}

/// Decides whether spending additional rack Joker(s) in `cand` over `base` is strategically
/// justified in Smart mode:
/// - Always yes on an immediate win or match point (leaves <= 1 tile and sheds >= 1 real tile)
/// - Yes when each extra Joker unlocks >= 2 extra real tiles
/// - Yes in late game (>= 55 table tiles, <= 5 rack tiles) when shedding >= 11 real pts per Joker
fn is_joker_spend_wise(
    cand: &SolveResult,
    base: Option<&SolveResult>,
    table_tile_count: usize,
    rack_len: usize,
) -> bool {
    let base_j = base.map_or(0, |b| b.jokers_played);
    let j_extra = cand.jokers_played.saturating_sub(base_j);
    if j_extra == 0 {
        return true;
    }
    if cand.remaining_rack.is_empty() {
        return true;
    }
    let real_extra = real_tiles_played(cand).saturating_sub(base.map_or(0, real_tiles_played));
    if cand.remaining_rack.len() <= 1 && real_extra >= 1 {
        return true;
    }
    if real_extra >= 2 * j_extra {
        return true;
    }
    let pts_extra = cand
        .points_played
        .saturating_sub(base.map_or(0, |b| b.points_played));
    let real_pts_extra = pts_extra.saturating_sub(j_extra * 30);
    table_tile_count >= 55
        && rack_len <= 5
        && real_extra >= j_extra
        && real_pts_extra >= 11 * j_extra
}

/// Compute the highest official point value of any pure-rack meld currently in hand (when < 30).
fn best_sub_30_meld_points(rack: &[Tile]) -> Option<u32> {
    let rack_counts = TileCounts::from_tiles(rack);
    let jokers: Vec<_> = rack
        .iter()
        .filter_map(|t| match t {
            Tile::Joker { color } => Some(*color),
            _ => None,
        })
        .collect();
    let sol = solve_dp(
        &TileCounts::default(),
        &rack_counts,
        Objective::MaxPoints,
        false,
        &jokers,
    )?;
    let pts: u32 = sol.sets.iter().map(TileSet::points).sum();
    (pts > 0).then_some(pts)
}

/// Fast search for the best low-disruption play touching at most 1 table set (0 or 1 set),
/// optionally falling back to top-affinity 2-set combos when `allow_two_sets` is true.
fn find_quick_play(
    table_sets: &[Vec<Tile>],
    rack: &[Tile],
    allow_rack_joker: bool,
    allow_two_sets: bool,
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

    let mut best_choice: Option<(Vec<usize>, crate::dp::Score)> = None;

    // 0-set play (pure rack)
    if let Some(sc) =
        solve_dp_score_only(&TileCounts::default(), &rack_counts, Objective::MaxTiles, false)
        && sc.tiles_played > 0
    {
        best_choice = Some((Vec::new(), sc));
    }

    // 1-set plays (touching only a single existing table set)
    let set_counts: Vec<TileCounts> = table_sets
        .iter()
        .map(|s| TileCounts::from_tiles(s))
        .collect();
    for (idx, tc) in set_counts.iter().enumerate() {
        if let Some(sc) = solve_dp_score_only(tc, &rack_counts, Objective::MaxTiles, false)
            && sc.tiles_played > 0
        {
            let take = match &best_choice {
                None => true,
                Some((_, bsc)) => sc.better_than(*bsc, Objective::MaxTiles),
            };
            if take {
                best_choice = Some((vec![idx], sc));
            }
        }
    }

    // 2-set fallback (only when 0/1-set found nothing and the main plan is heavy)
    if best_choice.is_none() && allow_two_sets && table_sets.len() >= 2 {
        let mut ranked: Vec<(usize, u32)> = table_sets
            .iter()
            .enumerate()
            .map(|(i, s)| (i, crate::set_rack_affinity(s, &rack_counts)))
            .collect();
        ranked.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        ranked.truncate(6);
        for i in 0..ranked.len() {
            for j in (i + 1)..ranked.len() {
                let a = ranked[i].0;
                let b = ranked[j].0;
                let mut pair_tc = set_counts[a];
                pair_tc.add_counts(&set_counts[b]);
                if let Some(sc) =
                    solve_dp_score_only(&pair_tc, &rack_counts, Objective::MaxTiles, false)
                    && sc.tiles_played > 0
                {
                    let take = match &best_choice {
                        None => true,
                        Some((_, bsc)) => sc.better_than(*bsc, Objective::MaxTiles),
                    };
                    if take {
                        best_choice = Some((vec![a, b], sc));
                    }
                }
            }
        }
    }

    let (chosen_indices, _) = best_choice?;

    // Reconstruct the chosen quick solution
    let mut sub_table_tiles: Vec<Tile> = Vec::new();
    for &idx in &chosen_indices {
        sub_table_tiles.extend_from_slice(&table_sets[idx]);
    }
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
        if chosen_indices.contains(&i) {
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

fn format_no_move_tip(
    table_sets: &[Vec<Tile>],
    rack: &[Tile],
    health: &RackHealth,
    sub_30_pts: Option<u32>,
) -> String {
    if rack.is_empty() {
        return "No rack tiles detected.".to_string();
    }
    let mut parts = Vec::new();
    if let Some(pts) = sub_30_pts {
        let short = 30u32.saturating_sub(pts);
        parts.push(format!("Best meld: {pts}/30 pts ({short} short)"));
    } else {
        parts.push(format!("{} penalty pts in rack", health.deadwood_points));
    }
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

    // Card-counted live watch hint: find highest-value near-group or near-run whose
    // completing tile still has unseen copies left in the deck.
    let rack_counts = TileCounts::from_tiles(rack);
    let mut visible = rack_counts;
    for set in table_sets {
        visible.add_counts(&TileCounts::from_tiles(set));
    }
    let unseen = |n: usize, c: usize| -> u8 { 2u8.saturating_sub(visible.counts[n][c]) };

    let mut best_hint: Option<(u32, String)> = None;

    // 1. Check live near-groups (2+ colors of same number with >= 1 unseen missing color)
    for n in (0..13).rev() {
        let present = Color::ALL
            .iter()
            .filter(|&&c| rack_counts.counts[n][c as usize] > 0)
            .count();
        if present < 2 {
            continue;
        }
        let live_outs: u32 = Color::ALL
            .iter()
            .filter(|&&c| rack_counts.counts[n][c as usize] == 0)
            .map(|&c| unseen(n, c as usize) as u32)
            .sum();
        if live_outs > 0 {
            let score = ((n as u32 + 1) * 4) + live_outs;
            if best_hint.as_ref().is_none_or(|(bs, _)| score > *bs) {
                best_hint = Some((score, format!("watch for another {}", n + 1)));
            }
        }
    }

    // 2. Check live near-runs (adjacent pair or gapped pair with >= 1 unseen completing tile)
    for c in Color::ALL {
        let ci = c as usize;
        for n in 0..12 {
            if rack_counts.counts[n][ci] > 0 && rack_counts.counts[n + 1][ci] > 0 {
                let mut outs = Vec::new();
                let mut live_cnt = 0u32;
                if n >= 1 && unseen(n - 1, ci) > 0 {
                    outs.push(Tile::number(c, n as u8).code());
                    live_cnt += unseen(n - 1, ci) as u32;
                }
                if n + 2 < 13 && unseen(n + 2, ci) > 0 {
                    outs.push(Tile::number(c, (n + 3) as u8).code());
                    live_cnt += unseen(n + 2, ci) as u32;
                }
                if !outs.is_empty() {
                    let score = ((n as u32 + 2) * 4) + live_cnt;
                    if best_hint.as_ref().is_none_or(|(bs, _)| score > *bs) {
                        best_hint = Some((score, format!("watch for {}", outs.join("/"))));
                    }
                }
            }
            if n + 2 < 13
                && rack_counts.counts[n][ci] > 0
                && rack_counts.counts[n + 2][ci] > 0
                && unseen(n + 1, ci) > 0
            {
                let score = ((n as u32 + 2) * 3) + (unseen(n + 1, ci) as u32);
                if best_hint.as_ref().is_none_or(|(bs, _)| score > *bs) {
                    best_hint = Some((
                        score,
                        format!("watch for {}", Tile::number(c, (n + 2) as u8).code()),
                    ));
                }
            }
        }
    }

    if let Some((_, hint)) = best_hint {
        parts.push(hint);
    }
    parts.join(" · ")
}

fn plural(n: u32) -> &'static str {
    if n == 1 { "" } else { "s" }
}
