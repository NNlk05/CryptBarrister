//! Cryptanalysis-inspired Barrister catalyst search engine.
//!
//! Core algorithm (Symmetric S-Box Equivalence Classes + Differential-Transition Branching):
//! - Decomposes state as `S^(t) = K ^ Delta^(t)` with the exact invariant:
//!   `Delta^(t)[x,y] == 1  ==>  K[x,y] is KNOWN`.
//! - Therefore, for every active frontier cell `(x, y)`, the neighbor-sum shift
//!   `sigma(S^(t)) - sigma(K) = sum_{Delta=1} (1 - 2*K_i)` is an EXACT invariant
//!   independent of all unknown neighbors!
//! - Consequently, restricting the 8-bit `StableOptions` equivalence class `opts[x, y]`
//!   losslessly encodes the differential transition `Delta^(t) -> Delta^(t+1)` across
//!   all `2^8` unknown neighbor assignments simultaneously!
//! - Branches only on 2-3 differential transitions per frontier cell (instead of `2^8`
//!   key bits), with `ForcedInactive` / `OPT_DEAD0` deduction, pre-interaction
//!   fast-forward, and speed-of-light backward light-cone pruning for `EXACT` filters.

use std::collections::HashSet;
use std::time::Instant;

use crate::bitgrid::{BitGrid, GRID_SIZE};
use crate::config::{BarristerConfig, FilterType};
use crate::ddt::tables;
use crate::stable::{
    OPT_DEAD, OPT_DEAD0, OPT_LIVE, StableState, Transition, options_for_transition,
};

/// Compiled forbidden pattern in grid coordinates.
#[derive(Clone, Debug)]
pub struct CompiledForbidden {
    /// Cells as `(gx, gy, must_be_on)`.
    pub cells: Vec<(usize, usize, bool)>,
}

/// Compiled filter pattern in grid coordinates.
#[derive(Clone, Debug)]
pub struct CompiledFilter {
    pub on_mask: BitGrid,
    pub off_mask: BitGrid,
    pub filter_type: FilterType,
    pub filter_gen: usize,
}

/// Prepared problem instance mapped onto the 128x128 `BitGrid`.
#[derive(Clone)]
pub struct CompiledProblem {
    pub config: BarristerConfig,
    /// Translation from world `(wx, wy)` to grid `(gx, gy) = (wx + ox, wy + oy)`.
    #[allow(dead_code)]
    pub offset: (i32, i32),
    /// Initial `k_known` (0 for state-2 unknown search cells, 1 elsewhere).
    pub init_k_known: BitGrid,
    /// Initial `k_on` (1 for states 3, 4, 5).
    pub init_k_on: BitGrid,
    /// Initial active difference `Delta^(0)` (1 for states 1 and 4).
    pub init_delta: BitGrid,
    /// Unknown search area (state 2).
    pub search_area: BitGrid,
    /// Existing supplied catalyst cells (states 3 and 4).
    pub existing_cat: BitGrid,
    /// Unrelated stator cells (state 5) that must never have `Delta = 1`.
    pub stator_cells: BitGrid,
    /// Cells exempt from active/changed constraints (ZOI of existing/stator if exempt-existing=true, minus stator).
    pub exempt: BitGrid,
    /// Precomputed unperturbed trajectory `Delta_unpert[0..=max_gen]` (with K_search = 0).
    pub unpert_deltas: Vec<BitGrid>,
    /// For each EXACT filter whose unperturbed state FAILS at `filter_gen`, stores
    /// `(filter_gen, disagree_cells_mask)` for speed-of-light backward light-cone pruning.
    pub exact_filter_disagrees: Vec<(usize, BitGrid)>,
    /// Compiled filters & forbiddens.
    pub filters: Vec<CompiledFilter>,
    pub forbiddens: Vec<CompiledForbidden>,
    /// Maximum generation to simulate.
    pub max_gen: usize,
    /// Latest filter generation.
    pub max_filter_gen: usize,
    /// Whether any component-level constraint is active.
    pub has_component_constraints: bool,
}

#[derive(Clone)]
pub struct PartialSolution {
    pub stable: StableState,
    pub first_active: usize,
    pub last_active: usize,
    pub accept_gen: usize,
    pub oscillator_period: Option<usize>,
    pub trail_signature: u64,
}

#[derive(Default, Clone, Debug)]
pub struct SearchStats {
    pub nodes: u64,
    pub ddt_forced: u64,
    pub key_recovery_prunes: u64,
    pub still_life_prunes: u64,
    pub constraint_prunes: u64,
    pub raw_solutions: u64,
    pub trimmed_duplicates: u64,
    pub elapsed_secs: f64,
}

impl CompiledProblem {
    pub fn compile(config: &BarristerConfig) -> Result<Self, String> {
        let (cx, cy) = config.pattern_center;

        let mut min_wx = i32::MAX;
        let mut max_wx = i32::MIN;
        let mut min_wy = i32::MAX;
        let mut max_wy = i32::MIN;

        for &(rx, ry, _) in &config.pattern.cells {
            let wx = rx - cx;
            let wy = ry - cy;
            min_wx = min_wx.min(wx);
            max_wx = max_wx.max(wx);
            min_wy = min_wy.min(wy);
            max_wy = max_wy.max(wy);
        }
        for f in &config.filters {
            for &(rx, ry, _) in &f.pattern.cells {
                let wx = f.filter_pos.0 + rx;
                let wy = f.filter_pos.1 + ry;
                min_wx = min_wx.min(wx);
                max_wx = max_wx.max(wx);
                min_wy = min_wy.min(wy);
                max_wy = max_wy.max(wy);
            }
        }
        for fb in &config.forbiddens {
            for &(rx, ry, _) in &fb.pattern.cells {
                let wx = fb.forbidden_pos.0 + rx;
                let wy = fb.forbidden_pos.1 + ry;
                min_wx = min_wx.min(wx);
                max_wx = max_wx.max(wx);
                min_wy = min_wy.min(wy);
                max_wy = max_wy.max(wy);
            }
        }

        if min_wx == i32::MAX {
            return Err("pattern contains no non-zero cells".to_string());
        }

        let span_x = max_wx - min_wx + 1;
        let span_y = max_wy - min_wy + 1;
        if span_x > (GRID_SIZE as i32) - 4 || span_y > (GRID_SIZE as i32) - 4 {
            return Err(format!(
                "pattern span ({span_x}x{span_y}) exceeds 124x124 margin inside 128x128 bitboard"
            ));
        }

        let mid_wx = (min_wx + max_wx) / 2;
        let mid_wy = (min_wy + max_wy) / 2;
        let ox = (GRID_SIZE as i32 / 2) - mid_wx;
        let oy = (GRID_SIZE as i32 / 2) - mid_wy;

        let to_grid = |wx: i32, wy: i32| -> Result<(usize, usize), String> {
            let gx = wx + ox;
            let gy = wy + oy;
            if gx < 1 || gx >= (GRID_SIZE as i32 - 1) || gy < 1 || gy >= (GRID_SIZE as i32 - 1) {
                return Err(format!(
                    "coordinate ({wx}, {wy}) -> grid ({gx}, {gy}) out of bounds"
                ));
            }
            Ok((gx as usize, gy as usize))
        };

        let mut init_k_known = BitGrid::FULL;
        let mut init_k_on = BitGrid::EMPTY;
        let mut init_delta = BitGrid::EMPTY;
        let mut search_area = BitGrid::EMPTY;
        let mut existing_cat = BitGrid::EMPTY;
        let mut stator_cells = BitGrid::EMPTY;

        for &(rx, ry, st) in &config.pattern.cells {
            let (gx, gy) = to_grid(rx - cx, ry - cy)?;
            match st {
                1 => {
                    init_delta.set(gx, gy);
                }
                2 => {
                    init_k_known.clear(gx, gy);
                    search_area.set(gx, gy);
                }
                3 => {
                    init_k_on.set(gx, gy);
                    existing_cat.set(gx, gy);
                }
                4 => {
                    init_k_on.set(gx, gy);
                    init_delta.set(gx, gy);
                    existing_cat.set(gx, gy);
                }
                5 => {
                    init_k_on.set(gx, gy);
                    stator_cells.set(gx, gy);
                }
                _ => {}
            }
        }

        let mut filters = Vec::with_capacity(config.filters.len());
        let mut max_filter_gen = 0usize;
        for f in &config.filters {
            let mut on_mask = BitGrid::EMPTY;
            let mut off_mask = BitGrid::EMPTY;
            for &(rx, ry, st) in &f.pattern.cells {
                let (gx, gy) = to_grid(f.filter_pos.0 + rx, f.filter_pos.1 + ry)?;
                match st {
                    1 | 3 => on_mask.set(gx, gy),
                    4 => off_mask.set(gx, gy),
                    _ => {}
                }
            }
            max_filter_gen = max_filter_gen.max(f.filter_gen);
            filters.push(CompiledFilter {
                on_mask,
                off_mask,
                filter_type: f.filter_type,
                filter_gen: f.filter_gen,
            });
        }

        let mut forbiddens = Vec::with_capacity(config.forbiddens.len());
        for fb in &config.forbiddens {
            let mut cells = Vec::new();
            for &(rx, ry, st) in &fb.pattern.cells {
                let (gx, gy) = to_grid(fb.forbidden_pos.0 + rx, fb.forbidden_pos.1 + ry)?;
                match st {
                    1 | 3 => cells.push((gx, gy, true)),
                    4 => cells.push((gx, gy, false)),
                    _ => {}
                }
            }
            if !cells.is_empty() {
                forbiddens.push(CompiledForbidden { cells });
            }
        }

        let base_max_gen = config.first_active_range.1
            + config.active_window_range.1
            + if config.report_oscillators {
                config.report_oscillators_min_period.max(5) * 3
            } else {
                config.min_stable_interval
            };
        let max_gen = base_max_gen.max(max_filter_gen);

        let has_component_constraints = config.max_component_active_cells > 0
            || config.max_component_ever_active > 0
            || config.max_component_changes > 0
            || config.component_active_bounds != (0, 0)
            || config.component_ever_active_bounds != (0, 0)
            || config.component_changes_bounds != (0, 0);

        let exempt = if config.exempt_existing {
            existing_cat.or(&stator_cells).zoi().and_not(&stator_cells)
        } else {
            BitGrid::EMPTY
        };

        let mut unpert_deltas = Vec::with_capacity(max_gen + 1);
        let mut s_u = init_k_on.xor(&init_delta);
        unpert_deltas.push(init_delta);
        for _ in 0..max_gen {
            s_u = s_u.step_life();
            unpert_deltas.push(s_u.xor(&init_k_on));
        }

        let mut exact_filter_disagrees = Vec::new();
        for f in &filters {
            if f.filter_type == FilterType::Exact && f.filter_gen <= max_gen {
                let s_fg = init_k_on.xor(&unpert_deltas[f.filter_gen]);
                let disagree = f.on_mask.and_not(&s_fg).or(&f.off_mask.and(&s_fg));
                if !disagree.is_empty() {
                    exact_filter_disagrees.push((f.filter_gen, disagree));
                }
            }
        }

        Ok(Self {
            config: config.clone(),
            offset: (ox, oy),
            init_k_known,
            init_k_on,
            init_delta,
            search_area,
            existing_cat,
            stator_cells,
            exempt,
            unpert_deltas,
            exact_filter_disagrees,
            filters,
            forbiddens,
            max_gen,
            max_filter_gen,
            has_component_constraints,
        })
    }

    /// Non-exempt ZOI of a complete still life `k_on` (for final verification).
    #[inline]
    pub fn constrained_cat_zoi(&self, k_on: &BitGrid) -> BitGrid {
        let cat_cells = k_on.and(&self.search_area.or(&self.existing_cat));
        cat_cells.zoi().and_not(&self.exempt)
    }
}

#[inline]
fn check_bounds(grid: &BitGrid, limit: (usize, usize)) -> bool {
    if limit == (0, 0) {
        return true;
    }
    let (w, h) = grid.bounds_wh();
    if limit.0 > 0 && w > limit.0 {
        return false;
    }
    if limit.1 > 0 && h > limit.1 {
        return false;
    }
    true
}

struct ConstraintEval {
    ok: bool,
    first_active: Option<usize>,
    last_active: Option<usize>,
    stable_streak: usize,
    all_filters_passed: bool,
    oscillator_period: Option<usize>,
    ever_active: BitGrid,
    active_t: BitGrid,
    #[allow(dead_code)]
    changed_t: BitGrid,
}

impl ConstraintEval {
    #[inline]
    fn fail() -> Self {
        Self {
            ok: false,
            first_active: None,
            last_active: None,
            stable_streak: 0,
            all_filters_passed: false,
            oscillator_period: None,
            ever_active: BitGrid::EMPTY,
            active_t: BitGrid::EMPTY,
            changed_t: BitGrid::EMPTY,
        }
    }
}

fn evaluate_constraints(
    prob: &CompiledProblem,
    stable: &StableState,
    deltas: &[BitGrid],
    t: usize,
) -> ConstraintEval {
    let cfg = &prob.config;
    // Cells PROVABLY in the catalyst ZOI (`OPT_DEAD0` ruled out), excluding exempt cells!
    let cat_zoi = stable.in_zoi().and_not(&prob.exempt);

    let mut first_active: Option<usize> = None;
    let mut last_active: Option<usize> = None;
    let mut ever_active = BitGrid::EMPTY;
    let mut active_t = BitGrid::EMPTY;
    let mut changed_t = BitGrid::EMPTY;

    let track_cell_win = cfg.max_cell_active_window > 0;
    let track_cell_streak = cfg.max_cell_active_streak > 0;
    let mut cell_stats: Vec<(u16, u16, u16)> = Vec::new();

    let mut filter_passed: u64 = 0;
    let mut filter_passed_vec: Vec<bool> = if prob.filters.len() > 64 {
        vec![false; prob.filters.len()]
    } else {
        Vec::new()
    };

    // Fast-skip pre-interaction generations `0..g_start` (already proven unperturbed & valid)
    // unless a filter is scheduled earlier.
    let min_filter_gen = prob
        .filters
        .iter()
        .map(|f| f.filter_gen)
        .min()
        .unwrap_or(usize::MAX);
    let g_start = if cfg.first_active_range.0 > 1 && min_filter_gen >= cfg.first_active_range.0 {
        cfg.first_active_range.0 - 1
    } else {
        0
    };

    for g in g_start..=t {
        let d = &deltas[g];

        if d.intersects(&prob.stator_cells) {
            return ConstraintEval::fail();
        }

        let active = d.and(&cat_zoi);
        if g == t {
            active_t = active;
        }
        let is_active = !active.is_empty();

        if is_active {
            if first_active.is_none() {
                if g < cfg.first_active_range.0 || g > cfg.first_active_range.1 {
                    return ConstraintEval::fail();
                }
                first_active = Some(g);
            }
            last_active = Some(g);
            let t0 = first_active.unwrap();
            let window = g - t0 + 1;
            if !cfg.report_oscillators && window > cfg.active_window_range.1 {
                return ConstraintEval::fail();
            }

            if cfg.max_active_cells > 0 && active.popcount() > cfg.max_active_cells {
                return ConstraintEval::fail();
            }
            if !check_bounds(&active, cfg.active_bounds) {
                return ConstraintEval::fail();
            }

            ever_active.or_assign(&active);
            if cfg.max_ever_active_cells > 0 && ever_active.popcount() > cfg.max_ever_active_cells {
                return ConstraintEval::fail();
            }
            if !check_bounds(&ever_active, cfg.ever_active_bounds) {
                return ConstraintEval::fail();
            }
        }

        let changed = if g > 0 {
            d.xor(&deltas[g - 1]).and(&cat_zoi)
        } else {
            BitGrid::EMPTY
        };
        if g == t {
            changed_t = changed;
        }
        if !changed.is_empty() {
            if cfg.max_changes > 0 && changed.popcount() > cfg.max_changes {
                return ConstraintEval::fail();
            }
            if !check_bounds(&changed, cfg.changes_bounds) {
                return ConstraintEval::fail();
            }
        }

        if cfg.max_cell_stationary_distance > 0 && g > 0 && is_active {
            let stationary = active.and_not(&changed);
            if !stationary.is_empty() {
                let near_changed = changed.dilate(cfg.max_cell_stationary_distance);
                if !stationary.and_not(&near_changed).is_empty() {
                    return ConstraintEval::fail();
                }
            }
        }

        if prob.has_component_constraints && (is_active || !changed.is_empty()) {
            if cfg.max_component_active_cells > 0 || cfg.component_active_bounds != (0, 0) {
                for comp in active.connected_components() {
                    if cfg.max_component_active_cells > 0
                        && comp.popcount() > cfg.max_component_active_cells
                    {
                        return ConstraintEval::fail();
                    }
                    if !check_bounds(&comp, cfg.component_active_bounds) {
                        return ConstraintEval::fail();
                    }
                }
            }
            if cfg.max_component_ever_active > 0 || cfg.component_ever_active_bounds != (0, 0) {
                for comp in ever_active.connected_components() {
                    if cfg.max_component_ever_active > 0
                        && comp.popcount() > cfg.max_component_ever_active
                    {
                        return ConstraintEval::fail();
                    }
                    if !check_bounds(&comp, cfg.component_ever_active_bounds) {
                        return ConstraintEval::fail();
                    }
                }
            }
            if cfg.max_component_changes > 0 || cfg.component_changes_bounds != (0, 0) {
                for comp in changed.connected_components() {
                    if cfg.max_component_changes > 0
                        && comp.popcount() > cfg.max_component_changes
                    {
                        return ConstraintEval::fail();
                    }
                    if !check_bounds(&comp, cfg.component_changes_bounds) {
                        return ConstraintEval::fail();
                    }
                }
            }
        }

        if (track_cell_win || track_cell_streak) && !ever_active.is_empty() {
            for entry in &mut cell_stats {
                let x = (entry.0 as usize) % GRID_SIZE;
                let y = (entry.0 as usize) / GRID_SIZE;
                if active.get(x, y) {
                    if track_cell_win && g - (entry.1 as usize) >= cfg.max_cell_active_window {
                        return ConstraintEval::fail();
                    }
                    if track_cell_streak {
                        entry.2 += 1;
                        if (entry.2 as usize) > cfg.max_cell_active_streak {
                            return ConstraintEval::fail();
                        }
                    }
                } else {
                    entry.2 = 0;
                }
            }
            for (x, y) in active.iter_ones() {
                let idx = (y * GRID_SIZE + x) as u16;
                if !cell_stats.iter().any(|e| e.0 == idx) {
                    if track_cell_streak && cfg.max_cell_active_streak == 0 {
                        return ConstraintEval::fail();
                    }
                    cell_stats.push((idx, g as u16, 1));
                }
            }
        }

        // Evaluate filters at generation g (only checking KNOWN cells of S^(g)!)
        if !prob.filters.is_empty() {
            let state_g = stable.k_on.xor(d);
            let known_g = stable.k_known;
            for (fi, f) in prob.filters.iter().enumerate() {
                let already = if prob.filters.len() <= 64 {
                    ((filter_passed >> fi) & 1) != 0
                } else {
                    filter_passed_vec[fi]
                };
                if already {
                    continue;
                }
                // Check if any KNOWN cell already violates the filter
                let known_on_req = f.on_mask.and(&known_g);
                let known_off_req = f.off_mask.and(&known_g);
                let violated = !known_on_req.and_not(&state_g).is_empty()
                    || known_off_req.intersects(&state_g);
                let all_known = f.on_mask.or(&f.off_mask).and_not(&known_g).is_empty();
                let matches_now = all_known && !violated;

                match f.filter_type {
                    FilterType::Exact => {
                        if g == f.filter_gen {
                            if violated {
                                return ConstraintEval::fail();
                            }
                            if matches_now {
                                if prob.filters.len() <= 64 {
                                    filter_passed |= 1u64 << fi;
                                } else {
                                    filter_passed_vec[fi] = true;
                                }
                            } else {
                                // Some filter cell is still unknown at filter_gen: allow for now,
                                // or check if we can force it! (For exactness, treat unknown as
                                // not yet passed so we force it in `expand_node`.)
                                return ConstraintEval::fail();
                            }
                        }
                    }
                    FilterType::Ever => {
                        if first_active.is_some() && g <= f.filter_gen && matches_now {
                            if prob.filters.len() <= 64 {
                                filter_passed |= 1u64 << fi;
                            } else {
                                filter_passed_vec[fi] = true;
                            }
                        } else if g >= f.filter_gen {
                            return ConstraintEval::fail();
                        }
                    }
                }
            }
        }
    }

    if first_active.is_none() && t >= cfg.first_active_range.1 {
        return ConstraintEval::fail();
    }

    let stable_streak = match last_active {
        Some(tl) => t - tl,
        None => 0,
    };

    let mut oscillator_period = None;
    if cfg.report_oscillators && first_active.is_some() {
        let min_p = cfg.report_oscillators_min_period.max(1);
        let cur = &deltas[t];
        if !cur.is_empty() {
            for p in min_p..=t {
                if t >= first_active.unwrap() + p && deltas[t - p] == *cur {
                    let mut is_min = true;
                    for sub_p in 1..p {
                        if p % sub_p == 0 && t >= sub_p && deltas[t - sub_p] == *cur {
                            is_min = false;
                            break;
                        }
                    }
                    if is_min && p >= min_p {
                        oscillator_period = Some(p);
                        break;
                    }
                }
            }
        }
    }

    let all_filters_passed = if prob.filters.len() <= 64 {
        let full_mask = if prob.filters.len() == 64 {
            u64::MAX
        } else {
            (1u64 << prob.filters.len()) - 1
        };
        filter_passed == full_mask
    } else {
        filter_passed_vec.iter().all(|&p| p)
    };

    ConstraintEval {
        ok: true,
        first_active,
        last_active,
        stable_streak,
        all_filters_passed,
        oscillator_period,
        ever_active,
        active_t,
        changed_t,
    }
}

fn hash_trail(deltas: &[BitGrid]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for d in deltas {
        for (y, &row) in d.rows.iter().enumerate() {
            if row != 0 {
                h ^= y as u64;
                h = h.wrapping_mul(0x100000001b3);
                h ^= row as u64;
                h = h.wrapping_mul(0x100000001b3);
                h ^= (row >> 64) as u64;
                h = h.wrapping_mul(0x100000001b3);
            }
        }
        h ^= 0xff;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// A concrete differential transition choice on a single frontier cell `(x, y)`.
#[derive(Clone, Copy)]
struct TransBranch {
    /// Required `StableOptions` mask for `(x, y)` under this transition.
    req_opts: u8,
    /// Resulting output difference `dy` at `t + 1` (`0` or `1`).
    dy: u8,
    /// Optional forced center `K[x, y]` (`Some(false)` for OffToOn, `Some(true)` for OnToOff).
    force_k_center: Option<bool>,
    /// True if this transition represents an actual perturbation (differs from unperturbed).
    is_perturbation: bool,
}

struct SearchCtx<'a> {
    prob: &'a CompiledProblem,
    f_life: &'a [u8; 512],
    stats: &'a mut SearchStats,
    solutions: &'a mut Vec<PartialSolution>,
    seen_trails: &'a mut HashSet<u64>,
    max_solutions: Option<usize>,
    early_first: bool,
}

/// Main search driver (heap DFS stack + pre-interaction fast-forward + S-box transition branching).
#[allow(dead_code)]
pub fn run_search(
    prob: &CompiledProblem,
    max_solutions: Option<usize>,
) -> (Vec<PartialSolution>, SearchStats) {
    run_search_with_limits(prob, max_solutions, None, false)
}

pub fn run_search_with_limits(
    prob: &CompiledProblem,
    max_solutions: Option<usize>,
    max_nodes: Option<u64>,
    early_first: bool,
) -> (Vec<PartialSolution>, SearchStats) {
    let t0 = Instant::now();
    let tbl = tables();
    let mut stats = SearchStats::default();
    let mut solutions = Vec::new();
    let mut seen_trails: HashSet<u64> = HashSet::new();

    let mut stable = StableState::new(prob.init_k_known, prob.init_k_on);

    // Initial key-schedule propagation around existing catalysts, stators, and search borders
    let init_seeds: Vec<(usize, usize)> = prob
        .search_area
        .zoi()
        .or(&prob.existing_cat.zoi())
        .or(&prob.stator_cells.zoi())
        .iter_ones()
        .collect();
    if !stable.propagate(&prob.forbiddens, &init_seeds) {
        stats.still_life_prunes += 1;
        stats.elapsed_secs = t0.elapsed().as_secs_f64();
        return (solutions, stats);
    }

    // PRE-INTERACTION FAST-FORWARD for g < first_active_range.0:
    // No perturbation or new catalyst ZOI activation may occur before `first_active_range.0`.
    let pre_gens = prob.config.first_active_range.0;
    let mut deltas = Vec::with_capacity(prob.max_gen + 2);
    deltas.push(prob.init_delta);
    let mut start_t = 0usize;

    if pre_gens > 0 {
        let non_exempt = prob.exempt.not();
        let mut seeds = Vec::new();

        for g in 0..pre_gens {
            let d_g = prob.unpert_deltas[g];
            if d_g.intersects(&prob.stator_cells) {
                stats.constraint_prunes += 1;
                stats.elapsed_secs = t0.elapsed().as_secs_f64();
                return (solutions, stats);
            }
            // Any non-exempt cell with `d_g == 1` at `g < pre_gens` CANNOT be in `cat_zoi`!
            // That means its `StableOptions` MUST be `OPT_DEAD0` (forcing all 9 cells in N(x,y) to K=0)!
            for (x, y) in d_g.and(&non_exempt).iter_ones() {
                let (ok, changed) = stable.restrict_opts(x, y, OPT_DEAD0);
                if !ok {
                    stats.still_life_prunes += 1;
                    stats.elapsed_secs = t0.elapsed().as_secs_f64();
                    return (solutions, stats);
                }
                if changed {
                    seeds.push((x, y));
                }
            }
            if g + 1 < pre_gens {
                deltas.push(prob.unpert_deltas[g + 1]);
            }
        }

        if !seeds.is_empty() {
            stats.ddt_forced += seeds.len() as u64;
            if !stable.propagate(&prob.forbiddens, &seeds) {
                stats.still_life_prunes += 1;
                stats.elapsed_secs = t0.elapsed().as_secs_f64();
                return (solutions, stats);
            }
        }

        // Enforce unperturbed transitions across `g = 0 .. pre_gens - 1` onto `stable.opts`!
        start_t = pre_gens - 1;
        for g in 0..start_t {
            let d_cur = deltas[g];
            let d_nxt = deltas[g + 1];
            let cone = d_cur.zoi();
            let mut tseeds = Vec::new();
            for (x, y) in cone.iter_ones() {
                let kk = stable.k_known.neighborhood9(x, y);
                if kk == 0x1FF {
                    continue;
                }
                let ko = stable.k_on.neighborhood9(x, y);
                let dx = d_cur.neighborhood9(x, y);
                let cur_s_on = ((ko ^ dx) & kk & 0x1FE).count_ones() as u8;
                let stable_k_on = (ko & kk & 0x1FE).count_ones() as u8;
                let unk_n = ((!kk) & 0x1FE).count_ones() as u8;
                let center_unk = (kk & 1) == 0;
                let req_dy = u8::from(d_nxt.get(x, y));

                let req_opts = if center_unk {
                    if req_dy == 0 {
                        options_for_transition(
                            cur_s_on,
                            unk_n,
                            stable_k_on,
                            true,
                            Transition::StableToStable,
                        )
                    } else {
                        // req_dy == 1 on unknown center at g+1 < pre_gens: must be OffToOn with OPT_DEAD0
                        options_for_transition(
                            cur_s_on,
                            unk_n,
                            stable_k_on,
                            true,
                            Transition::OffToOn,
                        ) & OPT_DEAD0
                    }
                } else {
                    let kc = (ko & 1) != 0;
                    let prev_s = kc ^ ((dx & 1) != 0);
                    let next_s = kc ^ (req_dy != 0);
                    let trans = match (prev_s, next_s) {
                        (false, false) => Transition::OffToOff,
                        (false, true) => Transition::OffToOn,
                        (true, false) => Transition::OnToOff,
                        (true, true) => Transition::OnToOn,
                    };
                    let mut o = options_for_transition(cur_s_on, unk_n, stable_k_on, false, trans);
                    if req_dy == 1 && !prob.exempt.get(x, y) {
                        o &= OPT_DEAD0;
                    }
                    o
                };

                let (ok, changed) = stable.restrict_opts(x, y, req_opts);
                if !ok {
                    stats.key_recovery_prunes += 1;
                    stats.elapsed_secs = t0.elapsed().as_secs_f64();
                    return (solutions, stats);
                }
                if changed {
                    tseeds.push((x, y));
                }
            }
            if !tseeds.is_empty() && !stable.propagate(&prob.forbiddens, &tseeds) {
                stats.still_life_prunes += 1;
                stats.elapsed_secs = t0.elapsed().as_secs_f64();
                return (solutions, stats);
            }
        }
    }

    let mut ctx = SearchCtx {
        prob,
        f_life: &tbl.f_life,
        stats: &mut stats,
        solutions: &mut solutions,
        seen_trails: &mut seen_trails,
        max_solutions,
        early_first,
    };

    struct StackNode {
        stable: StableState,
        t: usize,
        deltas_len: usize,
    }

    let mut stack: Vec<StackNode> = Vec::with_capacity(256);
    stack.push(StackNode {
        stable,
        t: start_t,
        deltas_len: deltas.len(),
    });

    while let Some(node) = stack.pop() {
        if let Some(limit) = ctx.max_solutions {
            if ctx.solutions.len() >= limit {
                break;
            }
        }
        if let Some(nlim) = max_nodes {
            if ctx.stats.nodes >= nlim {
                break;
            }
        }
        deltas.truncate(node.deltas_len);

        if let Some(children) = expand_node(&mut ctx, node.stable, &mut deltas, node.t) {
            let cur_len = deltas.len();
            for (c_stable, ct) in children.into_iter().rev() {
                stack.push(StackNode {
                    stable: c_stable,
                    t: ct,
                    deltas_len: cur_len,
                });
            }
        }
    }

    stats.elapsed_secs = t0.elapsed().as_secs_f64();
    (solutions, stats)
}

fn expand_node(
    ctx: &mut SearchCtx<'_>,
    mut stable: StableState,
    deltas: &mut Vec<BitGrid>,
    mut t: usize,
) -> Option<Vec<(StableState, usize)>> {
    ctx.stats.nodes += 1;
    let cfg = &ctx.prob.config;

    loop {
        let eval = evaluate_constraints(ctx.prob, &stable, deltas, t);
        if !eval.ok {
            ctx.stats.constraint_prunes += 1;
            return None;
        }

        // Check acceptance!
        if cfg.report_oscillators {
            if let Some(period) = eval.oscillator_period {
                if eval.all_filters_passed && t >= ctx.prob.max_filter_gen {
                    record_solution(ctx, stable, deltas, t, &eval, Some(period));
                    return None;
                }
            }
        } else if let (Some(t0), Some(tl)) = (eval.first_active, eval.last_active) {
            let window = tl - t0 + 1;
            if window >= cfg.active_window_range.0
                && window <= cfg.active_window_range.1
                && eval.stable_streak >= cfg.min_stable_interval
                && eval.all_filters_passed
                && t >= ctx.prob.max_filter_gen
            {
                record_solution(ctx, stable, deltas, t, &eval, None);
                return None;
            }
        }

        // Backward light-cone pruning for EXACT filters
        if !ctx.prob.exact_filter_disagrees.is_empty() {
            let diff_from_unpert = stable
                .k_on
                .xor(&deltas[t])
                .xor(&ctx.prob.init_k_on.xor(&ctx.prob.unpert_deltas[t]));
            let unknown_b = ctx.prob.search_area.and_not(&stable.k_known);
            for &(fg, ref disagree) in &ctx.prob.exact_filter_disagrees {
                if t < fg {
                    let rem = fg - t;
                    if rem <= 20 {
                        let light_cone = disagree.dilate(rem);
                        if !diff_from_unpert.intersects(&light_cone)
                            && !unknown_b.intersects(&light_cone)
                        {
                            ctx.stats.constraint_prunes += 1;
                            return None;
                        }
                    }
                }
            }
        }

        if t >= ctx.prob.max_gen {
            return None;
        }

        let d_cur = deltas[t];
        if d_cur.is_empty() {
            deltas.push(BitGrid::EMPTY);
            t += 1;
            continue;
        }

        // Compute `forced_inactive_now` (gen `t`) and `forced_inactive_next` (gen `t + 1`)
        let non_exempt = ctx.prob.exempt.not();
        let mut forced_inactive_now = BitGrid::EMPTY;
        let mut forced_inactive_next = BitGrid::EMPTY;

        if t < cfg.first_active_range.0 {
            forced_inactive_now.or_assign(&non_exempt);
        }
        if t + 1 < cfg.first_active_range.0 {
            forced_inactive_next.or_assign(&non_exempt);
        }
        if !cfg.report_oscillators {
            if let Some(t0) = eval.first_active {
                if t >= t0 + cfg.active_window_range.1 {
                    forced_inactive_now.or_assign(&non_exempt);
                }
                if t + 1 >= t0 + cfg.active_window_range.1 {
                    forced_inactive_next.or_assign(&non_exempt);
                }
            }
        }
        if cfg.ever_active_bounds != (0, 0) && !eval.ever_active.is_empty() {
            let outside = eval
                .ever_active
                .buffer_around(cfg.ever_active_bounds)
                .not()
                .and(&non_exempt);
            forced_inactive_now.or_assign(&outside);
            forced_inactive_next.or_assign(&outside);
        }
        if cfg.max_ever_active_cells > 0
            && eval.ever_active.popcount() == cfg.max_ever_active_cells
        {
            let outside = eval.ever_active.not().and(&non_exempt);
            forced_inactive_now.or_assign(&outside);
            forced_inactive_next.or_assign(&outside);
        }
        if cfg.active_bounds != (0, 0) && !eval.active_t.is_empty() {
            let outside = eval
                .active_t
                .buffer_around(cfg.active_bounds)
                .not()
                .and(&non_exempt);
            forced_inactive_now.or_assign(&outside);
        }
        if cfg.max_active_cells > 0 && eval.active_t.popcount() == cfg.max_active_cells {
            let outside = eval.active_t.not().and(&non_exempt);
            forced_inactive_now.or_assign(&outside);
        }

        // DEDUCTION RULE #1: Any cell with `d_cur == 1` inside `forced_inactive_now`
        // CANNOT be in `cat_zoi` -> MUST have `OPT_DEAD0`!
        if !forced_inactive_now.is_empty() {
            let must_dead0 = d_cur.and(&forced_inactive_now);
            let mut zseeds = Vec::new();
            for (zx, zy) in must_dead0.iter_ones() {
                if !stable.is_dead0(zx, zy) {
                    let (ok, changed) = stable.restrict_opts(zx, zy, OPT_DEAD0);
                    if !ok {
                        ctx.stats.key_recovery_prunes += 1;
                        return None;
                    }
                    if changed {
                        zseeds.push((zx, zy));
                    }
                }
            }
            if !zseeds.is_empty() {
                ctx.stats.ddt_forced += zseeds.len() as u64;
                if !stable.propagate(&ctx.prob.forbiddens, &zseeds) {
                    ctx.stats.still_life_prunes += 1;
                    return None;
                }
                continue;
            }
        }

        // Precompute EXACT filter masks at `t + 1`
        let mut exact_filter_on = BitGrid::EMPTY;
        let mut exact_filter_off = BitGrid::EMPTY;
        for f in &ctx.prob.filters {
            if f.filter_type == FilterType::Exact && f.filter_gen == t + 1 {
                exact_filter_on.or_assign(&f.on_mask);
                exact_filter_off.or_assign(&f.off_mask);
            }
        }
        let has_exact_filter = !exact_filter_on.is_empty() || !exact_filter_off.is_empty();

        // Also enforce EXACT filter on cells OUTSIDE `cone` (where dy == 0, so S^(t+1) == K!)
        if has_exact_filter {
            let outside_cone = d_cur.zoi().not();
            let mut fseeds = Vec::new();
            for (fx, fy) in exact_filter_on.and(&outside_cone).iter_ones() {
                if !stable.k_known.get(fx, fy) {
                    if !stable.assign_cell(fx, fy, true) {
                        ctx.stats.key_recovery_prunes += 1;
                        return None;
                    }
                    fseeds.push((fx, fy));
                } else if !stable.k_on.get(fx, fy) {
                    ctx.stats.constraint_prunes += 1;
                    return None;
                }
            }
            for (fx, fy) in exact_filter_off.and(&outside_cone).iter_ones() {
                if !stable.k_known.get(fx, fy) {
                    if !stable.assign_cell(fx, fy, false) {
                        ctx.stats.key_recovery_prunes += 1;
                        return None;
                    }
                    fseeds.push((fx, fy));
                } else if stable.k_on.get(fx, fy) {
                    ctx.stats.constraint_prunes += 1;
                    return None;
                }
            }
            if !fseeds.is_empty() {
                if !stable.propagate(&ctx.prob.forbiddens, &fseeds) {
                    ctx.stats.still_life_prunes += 1;
                    return None;
                }
                continue;
            }
        }

        // Evaluate every cell in active cone `Delta^(t).zoi()` using S-box `StableOptions`!
        // We compute `d_next` and incrementally track `next_active = d_next & cat_zoi` so that
        // `max-active-cells`, `active-bounds`, `ever-active-bounds`, `max-ever-active-cells`,
        // and `has_interacted` tighten `forced_inactive_next` IMMEDIATELY within generation `t`!
        let cone = d_cur.zoi();
        let mut d_next = BitGrid::EMPTY;
        let mut prop_seeds: Vec<(usize, usize)> = Vec::new();
        let mut frontier: Vec<(usize, usize, Vec<TransBranch>)> = Vec::new();

        // First pass: check if already-determined cells in `d_next` tighten `forced_inactive_next`
        let cat_zoi_cur = stable.in_zoi().and_not(&ctx.prob.exempt);
        let mut next_active = BitGrid::EMPTY;
        let mut next_ever_active = eval.ever_active;

        for (x, y) in cone.iter_ones() {
            let kk = stable.k_known.neighborhood9(x, y);
            let ko = stable.k_on.neighborhood9(x, y);
            let dx = d_cur.neighborhood9(x, y);

            let is_stator = ctx.prob.stator_cells.get(x, y);
            let is_fi_next = forced_inactive_next.get(x, y);
            let req_f_on = has_exact_filter && exact_filter_on.get(x, y);
            let req_f_off = has_exact_filter && exact_filter_off.get(x, y);

            if kk == 0x1FF {
                let dy = ctx.f_life[(ko ^ dx) as usize] ^ ((ko & 1) as u8);
                if is_stator && dy != 0 {
                    ctx.stats.constraint_prunes += 1;
                    return None;
                }
                if is_fi_next && dy != 0 && cat_zoi_cur.get(x, y) {
                    ctx.stats.constraint_prunes += 1;
                    return None;
                }
                let s_next = ((ko & 1) as u8) ^ dy;
                if (req_f_on && s_next == 0) || (req_f_off && s_next == 1) {
                    ctx.stats.constraint_prunes += 1;
                    return None;
                }
                if dy != 0 {
                    d_next.set(x, y);
                    if cat_zoi_cur.get(x, y) {
                        next_active.set(x, y);
                        next_ever_active.set(x, y);
                    }
                }
                continue;
            }

            // Active S-box with unknown-stable neighbors and/or unknown-stable center!
            let cur_s_on = ((ko ^ dx) & kk & 0x1FE).count_ones() as u8;
            let stable_k_on = (ko & kk & 0x1FE).count_ones() as u8;
            let unk_n = ((!kk) & 0x1FE).count_ones() as u8;
            let center_unk = (kk & 1) == 0;
            let cur_opts = stable.get_opts(x, y);
            let unpert_dy = ctx.f_life[dx as usize];

            let mut branches: Vec<TransBranch> = Vec::with_capacity(3);

            if !center_unk {
                let kc = (ko & 1) != 0;
                let prev_s = kc ^ ((dx & 1) != 0);

                // Branch dy = 0 (next_s = kc)
                let t0 = match (prev_s, kc) {
                    (false, false) => Transition::OffToOff,
                    (false, true) => Transition::OffToOn,
                    (true, false) => Transition::OnToOff,
                    (true, true) => Transition::OnToOn,
                };
                let mut o0 =
                    cur_opts & options_for_transition(cur_s_on, unk_n, stable_k_on, false, t0);
                if (req_f_on && !kc) || (req_f_off && kc) {
                    o0 = 0;
                }
                if o0 != 0 {
                    branches.push(TransBranch {
                        req_opts: o0,
                        dy: 0,
                        force_k_center: None,
                        is_perturbation: kc || unpert_dy != 0,
                    });
                }

                // Branch dy = 1 (next_s = !kc)
                if !is_stator {
                    let t1 = match (prev_s, !kc) {
                        (false, false) => Transition::OffToOff,
                        (false, true) => Transition::OffToOn,
                        (true, false) => Transition::OnToOff,
                        (true, true) => Transition::OnToOn,
                    };
                    let mut o1 =
                        cur_opts & options_for_transition(cur_s_on, unk_n, stable_k_on, false, t1);
                    if is_fi_next {
                        o1 &= OPT_DEAD0;
                    }
                    if (req_f_on && kc) || (req_f_off && !kc) {
                        o1 = 0;
                    }
                    if o1 != 0 {
                        branches.push(TransBranch {
                            req_opts: o1,
                            dy: 1,
                            force_k_center: None,
                            is_perturbation: kc || (o1 & OPT_DEAD0) == 0 || unpert_dy != 1,
                        });
                    }
                }
            } else {
                // Center K[x,y] is UNKNOWN (dx & 1 == 0, so S^(t)[x,y] == K[x,y])
                let mut o_st = cur_opts
                    & options_for_transition(
                        cur_s_on,
                        unk_n,
                        stable_k_on,
                        true,
                        Transition::StableToStable,
                    );
                if req_f_on {
                    o_st &= OPT_LIVE;
                }
                if req_f_off {
                    o_st &= OPT_DEAD;
                }
                if o_st != 0 {
                    branches.push(TransBranch {
                        req_opts: o_st,
                        dy: 0,
                        force_k_center: if req_f_on {
                            Some(true)
                        } else if req_f_off {
                            Some(false)
                        } else {
                            None
                        },
                        is_perturbation: (o_st & OPT_DEAD0) == 0 || unpert_dy != 0,
                    });
                }

                if !is_stator && !req_f_off {
                    let mut o_01 = cur_opts
                        & options_for_transition(
                            cur_s_on,
                            unk_n,
                            stable_k_on,
                            true,
                            Transition::OffToOn,
                        );
                    if is_fi_next {
                        o_01 &= OPT_DEAD0;
                    }
                    if o_01 != 0 {
                        branches.push(TransBranch {
                            req_opts: o_01,
                            dy: 1,
                            force_k_center: Some(false),
                            is_perturbation: (o_01 & OPT_DEAD0) == 0 || unpert_dy != 1,
                        });
                    }
                }

                if !is_stator && !is_fi_next && !req_f_on {
                    let o_10 = cur_opts
                        & options_for_transition(
                            cur_s_on,
                            unk_n,
                            stable_k_on,
                            true,
                            Transition::OnToOff,
                        );
                    if o_10 != 0 {
                        branches.push(TransBranch {
                            req_opts: o_10,
                            dy: 1,
                            force_k_center: Some(true),
                            is_perturbation: true,
                        });
                    }
                }
            }

            if branches.is_empty() {
                ctx.stats.key_recovery_prunes += 1;
                return None;
            }

            if branches.len() == 1 {
                let b = branches[0];
                if b.dy != 0 {
                    d_next.set(x, y);
                    if !ctx.prob.exempt.get(x, y) && (b.req_opts & OPT_DEAD0) == 0 {
                        next_active.set(x, y);
                        next_ever_active.set(x, y);
                    }
                }
                let mut changed_here = false;
                if let Some(kv) = b.force_k_center {
                    if !stable.k_known.get(x, y) {
                        if !stable.assign_cell(x, y, kv) {
                            ctx.stats.key_recovery_prunes += 1;
                            return None;
                        }
                        changed_here = true;
                    }
                }
                let (ok, ch2) = stable.restrict_opts(x, y, b.req_opts);
                if !ok {
                    ctx.stats.key_recovery_prunes += 1;
                    return None;
                }
                if changed_here || ch2 {
                    ctx.stats.ddt_forced += 1;
                    prop_seeds.push((x, y));
                }
            } else {
                frontier.push((x, y, branches));
            }
        }

        // Incremental next-gen constraint checks! (Prunes BEFORE branching on remaining frontier!)
        if !next_active.is_empty() {
            if eval.first_active.is_none()
                && (t + 1 < cfg.first_active_range.0 || t + 1 > cfg.first_active_range.1)
            {
                ctx.stats.constraint_prunes += 1;
                return None;
            }
            if cfg.max_active_cells > 0 && next_active.popcount() > cfg.max_active_cells {
                ctx.stats.constraint_prunes += 1;
                return None;
            }
            if !check_bounds(&next_active, cfg.active_bounds) {
                ctx.stats.constraint_prunes += 1;
                return None;
            }
            if cfg.max_ever_active_cells > 0
                && next_ever_active.popcount() > cfg.max_ever_active_cells
            {
                ctx.stats.constraint_prunes += 1;
                return None;
            }
            if !check_bounds(&next_ever_active, cfg.ever_active_bounds) {
                ctx.stats.constraint_prunes += 1;
                return None;
            }
        }

        // If any single-transition deduction tightened `stable`, propagate and re-evaluate `t`!
        if !prop_seeds.is_empty() {
            if !stable.propagate(&ctx.prob.forbiddens, &prop_seeds) {
                ctx.stats.still_life_prunes += 1;
                return None;
            }
            continue;
        }

        // Check if `next_active` / `next_ever_active` newly tightens `forced_inactive_next`
        // for any remaining frontier cells (e.g. `next_active.popcount() == max_active_cells`
        // or `next_ever_active` just became non-empty with `ever_active_bounds`!).
        let mut extra_fi_next = BitGrid::EMPTY;
        if cfg.max_active_cells > 0 && next_active.popcount() == cfg.max_active_cells {
            extra_fi_next.or_assign(&next_active.not().and(&non_exempt));
        }
        if cfg.active_bounds != (0, 0) && !next_active.is_empty() {
            extra_fi_next.or_assign(
                &next_active
                    .buffer_around(cfg.active_bounds)
                    .not()
                    .and(&non_exempt),
            );
        }
        if cfg.max_ever_active_cells > 0
            && next_ever_active.popcount() == cfg.max_ever_active_cells
        {
            extra_fi_next.or_assign(&next_ever_active.not().and(&non_exempt));
        }
        if cfg.ever_active_bounds != (0, 0) && !next_ever_active.is_empty() {
            extra_fi_next.or_assign(
                &next_ever_active
                    .buffer_around(cfg.ever_active_bounds)
                    .not()
                    .and(&non_exempt),
            );
        }

        // Filter remaining frontier branches with `extra_fi_next` immediately!
        if !extra_fi_next.is_empty() && !frontier.is_empty() {
            let mut filtered_seeds = Vec::new();
            let mut new_frontier = Vec::with_capacity(frontier.len());
            for (fx, fy, brs) in frontier {
                if extra_fi_next.get(fx, fy) {
                    let mut kept = Vec::with_capacity(brs.len());
                    for mut b in brs {
                        if b.dy == 1 {
                            b.req_opts &= OPT_DEAD0;
                            if b.force_k_center == Some(true) {
                                b.req_opts = 0;
                            }
                        }
                        if b.req_opts != 0 {
                            kept.push(b);
                        }
                    }
                    if kept.is_empty() {
                        ctx.stats.key_recovery_prunes += 1;
                        return None;
                    }
                    if kept.len() == 1 {
                        let b = kept[0];
                        if b.dy != 0 {
                            d_next.set(fx, fy);
                        }
                        if let Some(kv) = b.force_k_center {
                            if !stable.assign_cell(fx, fy, kv) {
                                ctx.stats.key_recovery_prunes += 1;
                                return None;
                            }
                        }
                        let (ok, ch) = stable.restrict_opts(fx, fy, b.req_opts);
                        if !ok {
                            ctx.stats.key_recovery_prunes += 1;
                            return None;
                        }
                        if ch || b.force_k_center.is_some() {
                            ctx.stats.ddt_forced += 1;
                            filtered_seeds.push((fx, fy));
                        }
                    } else {
                        new_frontier.push((fx, fy, kept));
                    }
                } else {
                    new_frontier.push((fx, fy, brs));
                }
            }
            frontier = new_frontier;
            if !filtered_seeds.is_empty() {
                if !stable.propagate(&ctx.prob.forbiddens, &filtered_seeds) {
                    ctx.stats.still_life_prunes += 1;
                    return None;
                }
                continue;
            }
        }

        // If no ambiguous frontier cells remain, advance deterministically to `t + 1`!
        if frontier.is_empty() {
            deltas.push(d_next);
            t += 1;
            continue;
        }

        // Choose the best frontier cell to branch on:
        // Prefer fewest branches (2 before 3), then cells already in `cat_zoi` / tightest `opts`.
        frontier.sort_by_key(|(x, y, brs)| {
            let opts = stable.get_opts(*x, *y);
            let in_zoi = (opts & OPT_DEAD0) == 0;
            (brs.len(), !in_zoi, opts.count_ones())
        });

        let (bx, by, mut branches) = frontier.swap_remove(0);

        let has_interacted = eval.first_active.is_some() || !next_active.is_empty();
        if ctx.early_first && !has_interacted {
            branches.sort_by_key(|b| (!b.is_perturbation, b.dy));
        } else {
            branches.sort_by_key(|b| (b.is_perturbation, b.dy));
        }

        let mut children = Vec::with_capacity(branches.len());
        for b in branches {
            let mut next_stable = stable.clone();
            if let Some(kv) = b.force_k_center {
                if !next_stable.assign_cell(bx, by, kv) {
                    ctx.stats.key_recovery_prunes += 1;
                    continue;
                }
            }
            if !next_stable.restrict_opts(bx, by, b.req_opts).0 {
                ctx.stats.key_recovery_prunes += 1;
                continue;
            }
            if next_stable.propagate(&ctx.prob.forbiddens, &[(bx, by)]) {
                children.push((next_stable, t));
            } else {
                ctx.stats.still_life_prunes += 1;
            }
        }

        return Some(children);
    }
}

fn record_solution(
    ctx: &mut SearchCtx<'_>,
    stable: StableState,
    deltas: &[BitGrid],
    t: usize,
    eval: &ConstraintEval,
    oscillator_period: Option<usize>,
) {
    ctx.stats.raw_solutions += 1;
    let sig = hash_trail(&deltas[..=t]);
    if ctx.prob.config.trim_results && !ctx.seen_trails.insert(sig) {
        ctx.stats.trimmed_duplicates += 1;
        return;
    }
    ctx.solutions.push(PartialSolution {
        stable,
        first_active: eval.first_active.unwrap_or(0),
        last_active: eval.last_active.unwrap_or(t),
        accept_gen: t,
        oscillator_period,
        trail_signature: sig,
    });
}
