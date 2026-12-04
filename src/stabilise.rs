//! Phase 2 (Rebound Outbound / Neutral-Bit Completion):
//! Still-life stabilizer (`stabilise-results` / `minimise-results`) that respects all
//! accumulated `StableOptions` key-equivalence constraints, exact solution verification,
//! LifeHistory RLE rendering, combined summary tiling, and multi-round `metasearch`.

use std::collections::HashSet;
use std::time::{Duration, Instant};

use crate::bitgrid::{BitGrid, NBHD9_OFFSETS};
use crate::config::FilterType;
use crate::rle::encode_lifehistory_rle;
use crate::search::{CompiledProblem, PartialSolution, SearchStats, run_search};
use crate::stable::{OPT_DEAD0, StableState};

#[derive(Clone, Debug)]
pub struct FinalSolution {
    /// Complete (or partial, if `stabilise-results = false`) catalyst ON grid.
    pub k_on: BitGrid,
    /// Known mask (all 1s if stabilised).
    pub k_known: BitGrid,
    /// True if `k_on` is a complete verified still life `R(K) == K`.
    pub is_stabilised: bool,
    /// Population of newly placed catalyst cells (`k_on & search_area`).
    pub catalyst_pop: usize,
    pub first_active: usize,
    pub last_active: usize,
    #[allow(dead_code)]
    pub accept_gen: usize,
    pub oscillator_period: Option<usize>,
    #[allow(dead_code)]
    pub trail_signature: u64,
}

/// Verify that a complete still-life `k_full` satisfies `R(k_full) == k_full`,
/// avoids all `[[forbidden]]` patterns, respects stator cells, and reproduces
/// valid filters/recovery over `0..=sol.accept_gen`.
pub fn verify_complete_solution(
    prob: &CompiledProblem,
    k_full: &BitGrid,
    sol: &PartialSolution,
) -> bool {
    if k_full.step_life() != *k_full {
        return false;
    }

    for fb in &prob.forbiddens {
        let mut all_match = true;
        for &(fx, fy, must_on) in &fb.cells {
            if k_full.get(fx, fy) != must_on {
                all_match = false;
                break;
            }
        }
        if all_match {
            return false;
        }
    }

    let mut s = k_full.xor(&prob.init_delta);
    let mut filter_passed = vec![false; prob.filters.len()];
    let cat_zoi = prob.constrained_cat_zoi(k_full);
    let mut first_active: Option<usize> = None;
    let mut last_active: Option<usize> = None;

    for g in 0..=sol.accept_gen {
        let delta = s.xor(k_full);
        if delta.intersects(&prob.stator_cells) {
            return false;
        }
        let active = delta.and(&cat_zoi);
        if !active.is_empty() {
            if first_active.is_none() {
                if g < prob.config.first_active_range.0 || g > prob.config.first_active_range.1 {
                    return false;
                }
                first_active = Some(g);
            }
            last_active = Some(g);
        }

        for (fi, f) in prob.filters.iter().enumerate() {
            if filter_passed[fi] {
                continue;
            }
            let matches = s.and(&f.on_mask) == f.on_mask && !s.intersects(&f.off_mask);
            match f.filter_type {
                FilterType::Exact => {
                    if g == f.filter_gen {
                        if matches {
                            filter_passed[fi] = true;
                        } else {
                            return false;
                        }
                    }
                }
                FilterType::Ever => {
                    if first_active.is_some() && g <= f.filter_gen && matches {
                        filter_passed[fi] = true;
                    }
                }
            }
        }

        if g < sol.accept_gen {
            s = s.step_life();
        }
    }

    if !prob.config.report_oscillators {
        let (Some(t0), Some(tl)) = (first_active, last_active) else {
            return false;
        };
        let window = tl - t0 + 1;
        if window < prob.config.active_window_range.0
            || window > prob.config.active_window_range.1
            || sol.accept_gen - tl < prob.config.min_stable_interval
        {
            return false;
        }
    }

    filter_passed.iter().all(|&p| p)
}

/// Complete a partial `StableState` into a full valid still life `R(K) == K`.
/// Respects all accumulated `StableOptions` constraints (which already enforce the
/// exact differential reaction!) and uses iterative deepening when `minimise_results = true`.
pub fn stabilise_solution(
    prob: &CompiledProblem,
    sol: &PartialSolution,
) -> Option<FinalSolution> {
    let cfg = &prob.config;
    if !cfg.stabilise_results {
        return Some(FinalSolution {
            k_on: sol.stable.k_on,
            k_known: sol.stable.k_known,
            is_stabilised: sol.stable.k_on.step_life() == sol.stable.k_on,
            catalyst_pop: sol.stable.k_on.and(&prob.search_area).popcount(),
            first_active: sol.first_active,
            last_active: sol.last_active,
            accept_gen: sol.accept_gen,
            oscillator_period: sol.oscillator_period,
            trail_signature: sol.trail_signature,
        });
    }

    let deadline =
        Instant::now() + Duration::from_secs_f64(cfg.stabilise_results_timeout.max(0.05));

    // Fast path: check if zero-filling all remaining unknowns ALREADY satisfies `opts` + still life!
    if sol.stable.in_zoi().and_not(&sol.stable.k_on.zoi()).is_empty()
        && verify_complete_solution(prob, &sol.stable.k_on, sol)
    {
        let pop = sol.stable.k_on.and(&prob.search_area).popcount();
        return Some(FinalSolution {
            k_on: sol.stable.k_on,
            k_known: BitGrid::FULL,
            is_stabilised: true,
            catalyst_pop: pop,
            first_active: sol.first_active,
            last_active: sol.last_active,
            accept_gen: sol.accept_gen,
            oscillator_period: sol.oscillator_period,
            trail_signature: sol.trail_signature,
        });
    }

    struct StabCtx<'a> {
        prob: &'a CompiledProblem,
        sol: &'a PartialSolution,
        deadline: Instant,
        max_pop: usize,
        best: Option<(usize, BitGrid)>,
        nodes: u64,
    }

    fn stab_dfs(ctx: &mut StabCtx<'_>, stable: StableState) {
        ctx.nodes += 1;
        if ctx.nodes & 0x3FF == 0 && Instant::now() >= ctx.deadline {
            return;
        }
        if ctx.best.is_some() {
            return;
        }

        let cur_pop = stable.k_on.and(&ctx.prob.search_area).popcount();
        if cur_pop > ctx.max_pop {
            return;
        }

        // Unsatisfied cells if all remaining unknowns were set to 0:
        // 1) Still-life defects (`k_on.step_life() ^ k_on`)
        // 2) Cells whose `opts` currently forbid `(k_on[x,y], on_neighbors)` (e.g. `OPT_DEAD0` ruled out
        //    yet 0 ON neighbors so far!).
        let mut defects = stable.k_on.step_life().xor(&stable.k_on);
        let need_zoi = stable.in_zoi().and_not(&stable.k_on.zoi());
        defects.or_assign(&need_zoi);

        if defects.is_empty() {
            // Double check every restricted cell's current `(k_on, on_n)` is in `opts`
            let mut opts_ok = true;
            for (x, y) in stable.in_zoi().iter_ones() {
                let (on_n, _) = stable.neighbor_counts(x, y);
                let live = stable.k_on.get(x, y);
                let bit = match (live, on_n) {
                    (true, 2) => 0,
                    (true, 3) => 1,
                    (false, 0) => 2,
                    (false, 1) => 3,
                    (false, 2) => 4,
                    (false, 4) => 5,
                    (false, 5) => 6,
                    (false, 6) => 7,
                    _ => {
                        opts_ok = false;
                        defects.set(x, y);
                        continue;
                    }
                };
                if ((stable.get_opts(x, y) >> bit) & 1) == 0 {
                    opts_ok = false;
                    defects.set(x, y);
                }
            }
            if opts_ok {
                if verify_complete_solution(ctx.prob, &stable.k_on, ctx.sol) {
                    ctx.best = Some((cur_pop, stable.k_on));
                }
                return;
            }
        }

        if cur_pop == ctx.max_pop {
            return;
        }

        // Pick the defect cell with the tightest `opts` (fewest allowed options, fewest unknown neighbors)
        let mut best_pick: Option<(usize, usize, u32)> = None;
        for (dx, dy) in defects.iter_ones() {
            let kk = stable.k_known.neighborhood9(dx, dy);
            let unk = (!kk) & 0x1FF;
            if unk == 0 {
                return;
            }
            let score = (stable.get_opts(dx, dy).count_ones() << 4) + unk.count_ones();
            if best_pick.is_none() || score < best_pick.unwrap().2 {
                best_pick = Some((dx, dy, score));
            }
        }

        let Some((dx, dy, _)) = best_pick else {
            return;
        };

        let unk = (!stable.k_known.neighborhood9(dx, dy)) & 0x1FF;
        let mut branch_cell: Option<(usize, usize, i32)> = None;
        for bit in 0..9 {
            if ((unk >> bit) & 1) != 0 {
                let (ox, oy) = NBHD9_OFFSETS[bit];
                let nx = (dx as i32 + ox) as usize;
                let ny = (dy as i32 + oy) as usize;
                if stable.k_known.get(nx, ny) {
                    continue;
                }
                let on_around = stable.k_on.neighborhood9(nx, ny).count_ones() as i32;
                let in_zoi_bonus = if (stable.get_opts(nx, ny) & OPT_DEAD0) == 0 {
                    20
                } else {
                    0
                };
                let s = on_around * 10 + in_zoi_bonus;
                if branch_cell.is_none() || s > branch_cell.unwrap().2 {
                    branch_cell = Some((nx, ny, s));
                }
            }
        }

        let Some((bx, by, _)) = branch_cell else {
            return;
        };

        for val in [true, false] {
            if ctx.best.is_some() || Instant::now() >= ctx.deadline {
                return;
            }
            let mut next_stable = stable.clone();
            if next_stable.assign_cell(bx, by, val)
                && next_stable.propagate(&ctx.prob.forbiddens, &[(bx, by)])
            {
                stab_dfs(ctx, next_stable);
            }
        }
    }

    let base_pop = sol.stable.k_on.and(&prob.search_area).popcount();
    let best = if cfg.minimise_results {
        let mut found = None;
        for extra in 1..=28 {
            if Instant::now() >= deadline {
                break;
            }
            let mut ctx = StabCtx {
                prob,
                sol,
                deadline,
                max_pop: base_pop + extra,
                best: None,
                nodes: 0,
            };
            stab_dfs(&mut ctx, sol.stable.clone());
            if ctx.best.is_some() {
                found = ctx.best;
                break;
            }
        }
        found
    } else {
        let mut ctx = StabCtx {
            prob,
            sol,
            deadline,
            max_pop: base_pop + 40,
            best: None,
            nodes: 0,
        };
        stab_dfs(&mut ctx, sol.stable.clone());
        ctx.best
    };

    best.map(|(pop, k_full)| FinalSolution {
        k_on: k_full,
        k_known: BitGrid::FULL,
        is_stabilised: true,
        catalyst_pop: pop,
        first_active: sol.first_active,
        last_active: sol.last_active,
        accept_gen: sol.accept_gen,
        oscillator_period: sol.oscillator_period,
        trail_signature: sol.trail_signature,
    })
}

pub fn render_solution_rle(prob: &CompiledProblem, sol: &FinalSolution) -> String {
    let relevant = prob.init_delta.or(&sol.k_on).or(&prob.stator_cells);
    let Some((x0, y0, x1, y1)) = relevant.bounding_box() else {
        return "x = 1, y = 1, rule = LifeHistory\n.!\n".to_string();
    };
    let w = x1 - x0 + 1;
    let h = y1 - y0 + 1;
    let mut grid = vec![vec![0u8; w]; h];

    for y in y0..=y1 {
        for x in x0..=x1 {
            let st = if prob.stator_cells.get(x, y) {
                5
            } else if sol.k_on.get(x, y) {
                if prob.init_delta.get(x, y) { 4 } else { 3 }
            } else if prob.init_delta.get(x, y) {
                1
            } else if !sol.is_stabilised && prob.search_area.get(x, y) && !sol.k_known.get(x, y) {
                2
            } else {
                0
            };
            grid[y - y0][x - x0] = st;
        }
    }

    encode_lifehistory_rle(w, h, &grid)
}

pub fn render_summary_rle(prob: &CompiledProblem, sols: &[FinalSolution]) -> String {
    if sols.is_empty() {
        return String::new();
    }

    let mut union = prob.init_delta.or(&prob.stator_cells);
    for s in sols {
        union.or_assign(&s.k_on);
    }
    let Some((x0, y0, x1, y1)) = union.bounding_box() else {
        return String::new();
    };
    let cell_w = x1 - x0 + 1;
    let cell_h = y1 - y0 + 1;
    let pad = 6usize;
    let cols = ((sols.len() as f64).sqrt().ceil() as usize).clamp(1, 8);
    let rows = sols.len().div_ceil(cols);

    let total_w = cols * cell_w + (cols.saturating_sub(1)) * pad;
    let total_h = rows * cell_h + (rows.saturating_sub(1)) * pad;
    let mut canvas = vec![vec![0u8; total_w]; total_h];

    for (idx, sol) in sols.iter().enumerate() {
        let col = idx % cols;
        let row = idx / cols;
        let ox = col * (cell_w + pad);
        let oy = row * (cell_h + pad);

        for y in y0..=y1 {
            for x in x0..=x1 {
                let st = if prob.stator_cells.get(x, y) {
                    5
                } else if sol.k_on.get(x, y) {
                    if prob.init_delta.get(x, y) { 4 } else { 3 }
                } else if prob.init_delta.get(x, y) {
                    1
                } else {
                    0
                };
                canvas[oy + (y - y0)][ox + (x - x0)] = st;
            }
        }
    }

    encode_lifehistory_rle(total_w, total_h, &canvas)
}

#[allow(dead_code)]
pub fn run_full_pipeline(
    prob: &CompiledProblem,
    max_solutions: Option<usize>,
) -> (Vec<FinalSolution>, SearchStats) {
    run_full_pipeline_with_limits(prob, max_solutions, None, false)
}

pub fn run_full_pipeline_with_limits(
    prob: &CompiledProblem,
    max_solutions: Option<usize>,
    max_nodes: Option<u64>,
    early_first: bool,
) -> (Vec<FinalSolution>, SearchStats) {
    let (partials, mut total_stats) =
        crate::search::run_search_with_limits(prob, max_solutions, max_nodes, early_first);
    let mut finals = Vec::new();
    let mut seen_k = HashSet::new();

    for p in &partials {
        if let Some(f) = stabilise_solution(prob, p) {
            if !prob.config.trim_results || seen_k.insert(f.k_on) {
                finals.push(f);
            }
        }
    }

    if !prob.config.metasearch || prob.config.metasearch_rounds <= 1 {
        return (finals, total_stats);
    }

    let mut current_round = finals;
    for _round in 2..=prob.config.metasearch_rounds {
        let mut next_round = Vec::new();
        let mut next_seen = HashSet::new();

        for prev in &current_round {
            let mut next_prob = prob.clone();
            if let Some(mr) = prob.config.meta_first_active_range {
                next_prob.config.first_active_range = mr;
            }
            let added = prev.k_on.and(&prob.search_area);
            next_prob.existing_cat.or_assign(&added);
            next_prob.init_k_on.or_assign(&added);
            let keep_open = prob.search_area.and_not(&added.zoi());
            next_prob.search_area = keep_open;
            next_prob.init_k_known = keep_open.not();
            next_prob.init_k_on = next_prob.init_k_on.and(&next_prob.init_k_known);
            if next_prob.config.exempt_existing {
                next_prob.exempt = next_prob
                    .existing_cat
                    .or(&next_prob.stator_cells)
                    .zoi()
                    .and_not(&next_prob.stator_cells);
            }

            let (sub_partials, sub_stats) = run_search(&next_prob, max_solutions);
            total_stats.nodes += sub_stats.nodes;
            total_stats.ddt_forced += sub_stats.ddt_forced;
            total_stats.key_recovery_prunes += sub_stats.key_recovery_prunes;
            total_stats.still_life_prunes += sub_stats.still_life_prunes;
            total_stats.constraint_prunes += sub_stats.constraint_prunes;
            total_stats.raw_solutions += sub_stats.raw_solutions;
            total_stats.trimmed_duplicates += sub_stats.trimmed_duplicates;
            total_stats.elapsed_secs += sub_stats.elapsed_secs;

            for sp in &sub_partials {
                if let Some(sf) = stabilise_solution(&next_prob, sp) {
                    if !prob.config.trim_results || next_seen.insert(sf.k_on) {
                        next_round.push(sf);
                    }
                }
            }
        }

        current_round = next_round;
        if current_round.is_empty() {
            break;
        }
    }

    (current_round, total_stats)
}
