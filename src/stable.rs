//! Symmetric S-box key-equivalence representation (`StableState`) for Conway's Game of Life.
//!
//! Because `f_Life(c, n1..n8)` is invariant under S_8 permutations of the 8 Moore neighbors,
//! the 284 valid still-life 9-bit neighborhoods collapse into 8 local equivalence classes:
//!   LIVE2, LIVE3, DEAD0, DEAD1, DEAD2, DEAD4, DEAD5, DEAD6.
//!
//! Storing this 8-bit bitmask per cell enables **Differential-Transition Branching**:
//! we branch on a frontier cell's transition `(prev -> next)` (2-4 choices) instead of
//! branching on individual unknown catalyst bits (up to 2^8 choices), and propagate
//! key-schedule deductions (`R(K) = K`) and `[[forbidden]]` unit clauses incrementally.

use crate::bitgrid::{BitGrid, GRID_SIZE, NBHD9_OFFSETS};
use crate::search::CompiledForbidden;

pub const OPT_LIVE2: u8 = 1 << 0;
pub const OPT_LIVE3: u8 = 1 << 1;
pub const OPT_DEAD0: u8 = 1 << 2;
pub const OPT_DEAD1: u8 = 1 << 3;
pub const OPT_DEAD2: u8 = 1 << 4;
pub const OPT_DEAD4: u8 = 1 << 5;
pub const OPT_DEAD5: u8 = 1 << 6;
pub const OPT_DEAD6: u8 = 1 << 7;

pub const OPT_LIVE: u8 = OPT_LIVE2 | OPT_LIVE3;
pub const OPT_DEAD: u8 = OPT_DEAD0 | OPT_DEAD1 | OPT_DEAD2 | OPT_DEAD4 | OPT_DEAD5 | OPT_DEAD6;
#[allow(dead_code)]
pub const OPT_ALL: u8 = OPT_LIVE | OPT_DEAD;

/// Neighbor count corresponding to each option bit (0..8).
const OPT_NEIGHBOR_COUNT: [u8; 8] = [2, 3, 0, 1, 2, 4, 5, 6];

/// Bitmask of options whose neighbor count lies in `[lo, hi]`.
#[inline(always)]
fn opts_for_count_range(lo: u8, hi: u8) -> u8 {
    let mut m = 0u8;
    for bit in 0..8 {
        let c = OPT_NEIGHBOR_COUNT[bit];
        if c >= lo && c <= hi {
            m |= 1u8 << bit;
        }
    }
    m
}

/// Minimum and maximum neighbor count allowed by non-zero option mask `opts`.
#[inline(always)]
fn opts_min_max_count(opts: u8) -> (u8, u8) {
    let mut lo = 8u8;
    let mut hi = 0u8;
    let mut m = opts;
    while m != 0 {
        let bit = m.trailing_zeros() as usize;
        m &= m - 1;
        let c = OPT_NEIGHBOR_COUNT[bit];
        if c < lo {
            lo = c;
        }
        if c > hi {
            hi = c;
        }
    }
    (lo, hi)
}

/// Bitmask of `StableOptions` consistent with a known stable neighbor count mask `stable_cnt_mask`
/// (bit `s` set iff neighbor count `s` in `0..=8` is possible).
#[inline(always)]
pub fn opts_from_stable_count_mask(stable_cnt_mask: u16) -> u8 {
    let mut r = 0u8;
    if (stable_cnt_mask & (1 << 2)) != 0 {
        r |= OPT_LIVE2 | OPT_DEAD2;
    }
    if (stable_cnt_mask & (1 << 3)) != 0 {
        r |= OPT_LIVE3;
    }
    if (stable_cnt_mask & (1 << 0)) != 0 {
        r |= OPT_DEAD0;
    }
    if (stable_cnt_mask & (1 << 1)) != 0 {
        r |= OPT_DEAD1;
    }
    if (stable_cnt_mask & (1 << 4)) != 0 {
        r |= OPT_DEAD4;
    }
    if (stable_cnt_mask & (1 << 5)) != 0 {
        r |= OPT_DEAD5;
    }
    if (stable_cnt_mask & (1 << 6)) != 0 {
        r |= OPT_DEAD6;
    }
    r
}

/// Compact symmetric-equivalence still-life state.
/// Maintains `k_known`, `k_on`, and 8 bit-planes `opt_planes[0..8]` (1 = option POSSIBLE).
#[derive(Clone)]
pub struct StableState {
    pub k_known: BitGrid,
    pub k_on: BitGrid,
    /// Bit-planes for the 8 `StableOptions` bits (`1` = still possible, `0` = ruled out).
    /// In particular, `!opt_planes[2]` (`!OPT_DEAD0`) is the exact bitboard of cells
    /// PROVABLY INSIDE the catalyst ZOI!
    pub opt_planes: [BitGrid; 8],
}

impl StableState {
    pub fn new(init_k_known: BitGrid, init_k_on: BitGrid) -> Self {
        let mut opt_planes = [BitGrid::FULL; 8];
        // Known ON cells cannot be DEAD; known OFF cells cannot be LIVE
        let known_on = init_k_on.and(&init_k_known);
        let known_off = init_k_known.and_not(&init_k_on);
        for bit in 0..2 {
            opt_planes[bit] = opt_planes[bit].and_not(&known_off);
        }
        for bit in 2..8 {
            opt_planes[bit] = opt_planes[bit].and_not(&known_on);
        }
        // Any known-OFF cell whose 3x3 neighborhood has NO unknown and NO ON cells
        // has sigma(K) == 0 identically -> strictly OPT_DEAD0!
        let could_have_on_neighbor = init_k_on.or(&init_k_known.not()).zoi();
        let strictly_empty_space = known_off.and_not(&could_have_on_neighbor);
        for bit in 3..8 {
            opt_planes[bit] = opt_planes[bit].and_not(&strictly_empty_space);
        }
        Self {
            k_known: init_k_known,
            k_on: init_k_on,
            opt_planes,
        }
    }

    #[inline(always)]
    pub fn get_opts(&self, x: usize, y: usize) -> u8 {
        let mut m = 0u8;
        for bit in 0..8 {
            if self.opt_planes[bit].get(x, y) {
                m |= 1u8 << bit;
            }
        }
        m
    }

    #[inline(always)]
    pub fn set_opts(&mut self, x: usize, y: usize, opts: u8) {
        for bit in 0..8 {
            self.opt_planes[bit].set_val(x, y, ((opts >> bit) & 1) != 0);
        }
    }

    /// Restrict `opts[x, y] &= mask`. Returns `(consistent, changed)`.
    #[inline(always)]
    pub fn restrict_opts(&mut self, x: usize, y: usize, mask: u8) -> (bool, bool) {
        let cur = self.get_opts(x, y);
        let next = cur & mask;
        if next == 0 {
            return (false, true);
        }
        if next != cur {
            self.set_opts(x, y, next);
            return (true, true);
        }
        (true, false)
    }

    /// Bitboard of cells PROVABLY inside the catalyst ZOI (`OPT_DEAD0` ruled out).
    #[inline]
    pub fn in_zoi(&self) -> BitGrid {
        self.opt_planes[2].not()
    }

    /// Bitboard of cells KNOWN to be outside the catalyst ZOI (only `OPT_DEAD0` allowed).
    #[inline]
    pub fn is_dead0(&self, x: usize, y: usize) -> bool {
        self.get_opts(x, y) == OPT_DEAD0
    }

    /// Set a single cell `(x, y)` to known `val`. Returns `false` on immediate conflict.
    #[inline]
    pub fn assign_cell(&mut self, x: usize, y: usize, val: bool) -> bool {
        if self.k_known.get(x, y) {
            return self.k_on.get(x, y) == val;
        }
        self.k_known.set(x, y);
        self.k_on.set_val(x, y, val);
        let mask = if val { OPT_LIVE } else { OPT_DEAD };
        self.restrict_opts(x, y, mask).0
    }

    /// Count `(known_on_neighbors, unknown_neighbors)` in the 8 Moore neighbors of `(x, y)`.
    #[inline(always)]
    pub fn neighbor_counts(&self, x: usize, y: usize) -> (u8, u8) {
        let kk = self.k_known.neighborhood9(x, y) >> 1;
        let ko = self.k_on.neighborhood9(x, y) >> 1;
        let on_n = (ko & kk).count_ones() as u8;
        let unk_n = ((!kk) & 0xFF).count_ones() as u8;
        (on_n, unk_n)
    }

    /// Propagate all `StableOptions` <-> `(k_known, k_on)` deductions and `[[forbidden]]`
    /// unit clauses starting from `seeds`. Returns `false` on conflict.
    pub fn propagate(&mut self, forbiddens: &[CompiledForbidden], seeds: &[(usize, usize)]) -> bool {
        let mut queue: Vec<(usize, usize)> = Vec::with_capacity(seeds.len() * 9 + 16);
        let mut in_queue = BitGrid::EMPTY;

        let enqueue = |cx: usize, cy: usize, q: &mut Vec<(usize, usize)>, iq: &mut BitGrid| {
            if cx >= 1 && cx < GRID_SIZE - 1 && cy >= 1 && cy < GRID_SIZE - 1 && !iq.get(cx, cy) {
                iq.set(cx, cy);
                q.push((cx, cy));
            }
        };
        let enqueue_nbhd = |cx: usize, cy: usize, q: &mut Vec<(usize, usize)>, iq: &mut BitGrid| {
            for &(dx, dy) in &NBHD9_OFFSETS {
                let nx = cx as i32 + dx;
                let ny = cy as i32 + dy;
                if (1..(GRID_SIZE as i32 - 1)).contains(&nx)
                    && (1..(GRID_SIZE as i32 - 1)).contains(&ny)
                {
                    let (ux, uy) = (nx as usize, ny as usize);
                    if !iq.get(ux, uy) {
                        iq.set(ux, uy);
                        q.push((ux, uy));
                    }
                }
            }
        };

        for &(sx, sy) in seeds {
            enqueue_nbhd(sx, sy, &mut queue, &mut in_queue);
        }

        let mut head = 0usize;
        while head < queue.len() {
            let (x, y) = queue[head];
            head += 1;
            in_queue.clear(x, y);

            let mut opts = self.get_opts(x, y);
            if opts == 0 {
                return false;
            }

            // 1. Sync center cell with `opts`
            if self.k_known.get(x, y) {
                let mask = if self.k_on.get(x, y) {
                    OPT_LIVE
                } else {
                    OPT_DEAD
                };
                opts &= mask;
                if opts == 0 {
                    return false;
                }
            } else if (opts & OPT_LIVE) == 0 {
                self.k_known.set(x, y);
                self.k_on.clear(x, y);
                enqueue_nbhd(x, y, &mut queue, &mut in_queue);
            } else if (opts & OPT_DEAD) == 0 {
                self.k_known.set(x, y);
                self.k_on.set(x, y);
                enqueue_nbhd(x, y, &mut queue, &mut in_queue);
            }

            // 2. Restrict `opts` using current neighbor counts `[on_n, on_n + unk_n]`
            let (on_n, unk_n) = self.neighbor_counts(x, y);
            let count_mask = opts_for_count_range(on_n, on_n + unk_n);
            let new_opts = opts & count_mask;
            if new_opts == 0 {
                return false;
            }
            if new_opts != self.get_opts(x, y) {
                self.set_opts(x, y, new_opts);
                // Re-sync center if `new_opts` just ruled out LIVE or DEAD
                if !self.k_known.get(x, y) {
                    if (new_opts & OPT_LIVE) == 0 {
                        self.k_known.set(x, y);
                        self.k_on.clear(x, y);
                        enqueue_nbhd(x, y, &mut queue, &mut in_queue);
                    } else if (new_opts & OPT_DEAD) == 0 {
                        self.k_known.set(x, y);
                        self.k_on.set(x, y);
                        enqueue_nbhd(x, y, &mut queue, &mut in_queue);
                    }
                }
                enqueue(x, y, &mut queue, &mut in_queue);
            }

            // 3. Force unknown neighbors if `on_n == max_allowed` or `on_n + unk_n == min_allowed`
            if unk_n > 0 {
                let (min_a, max_a) = opts_min_max_count(new_opts);
                if on_n == max_a {
                    // All remaining unknown neighbors MUST be OFF
                    for &(dx, dy) in &NBHD9_OFFSETS[1..] {
                        let nx = (x as i32 + dx) as usize;
                        let ny = (y as i32 + dy) as usize;
                        if !self.k_known.get(nx, ny) {
                            if !self.assign_cell(nx, ny, false) {
                                return false;
                            }
                            enqueue_nbhd(nx, ny, &mut queue, &mut in_queue);
                        }
                    }
                } else if on_n + unk_n == min_a {
                    // All remaining unknown neighbors MUST be ON
                    for &(dx, dy) in &NBHD9_OFFSETS[1..] {
                        let nx = (x as i32 + dx) as usize;
                        let ny = (y as i32 + dy) as usize;
                        if !self.k_known.get(nx, ny) {
                            if !self.assign_cell(nx, ny, true) {
                                return false;
                            }
                            enqueue_nbhd(nx, ny, &mut queue, &mut in_queue);
                        }
                    }
                }
            }

            // 4. Forbidden-pattern unit propagation when local queue settles
            if head == queue.len() && !forbiddens.is_empty() {
                for fb in forbiddens {
                    let mut unk_cell: Option<(usize, usize, bool)> = None;
                    let mut unk_count = 0usize;
                    let mut broken = false;
                    for &(fx, fy, must_on) in &fb.cells {
                        if !self.k_known.get(fx, fy) {
                            unk_count += 1;
                            unk_cell = Some((fx, fy, must_on));
                            if unk_count > 1 {
                                break;
                            }
                        } else if self.k_on.get(fx, fy) != must_on {
                            broken = true;
                            break;
                        }
                    }
                    if broken {
                        continue;
                    }
                    if unk_count == 0 {
                        return false;
                    }
                    if unk_count == 1 {
                        let (ux, uy, must_on) = unk_cell.unwrap();
                        if !self.assign_cell(ux, uy, !must_on) {
                            return false;
                        }
                        enqueue_nbhd(ux, uy, &mut queue, &mut in_queue);
                    }
                }
            }
        }

        true
    }
}

/// 4 concrete state transitions plus `STABLE_TO_STABLE` (unknown-stable stays unknown-stable).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Transition {
    OffToOff,
    OffToOn,
    OnToOff,
    OnToOn,
    StableToStable,
}

/// Exact `StableOptions` mask required at cell `(x, y)` for a given `Transition`,
/// given:
/// - `cur_s_on`: count of KNOWN-ON neighbors in `S^(t)`
/// - `unk_n`: count of UNKNOWN-STABLE neighbors (`S^(t) == K`, unknown)
/// - `stable_k_on`: count of KNOWN-ON neighbors in `K`
/// - `center_unk_stable`: true iff cell `(x, y)` itself is currently UNKNOWN-STABLE (`S^(t) == K`).
///
/// Exploits the exact differential identity:
///   `sigma(S^(t)) - sigma(K) == cur_s_on - stable_k_on` (constant across all `u_on in 0..=unk_n`!)
#[inline]
pub fn options_for_transition(
    cur_s_on: u8,
    unk_n: u8,
    stable_k_on: u8,
    center_unk_stable: bool,
    trans: Transition,
) -> u8 {
    let eval_pair = |prev_on: bool, next_on: bool| -> u8 {
        // Possible `sigma(S^(t))` lies in `[cur_s_on, cur_s_on + unk_n]`
        let mut s_mask: u16 = (((1u16 << (unk_n + 1)) - 1) << cur_s_on) & 0x1FF;
        // Filter by Conway's Life rule `f_Life(prev_on, sigma) == next_on`
        s_mask &= match (prev_on, next_on) {
            (false, false) => 0b1_1111_0111, // sigma != 3
            (false, true) => 0b0_0000_1000,  // sigma == 3
            (true, false) => 0b1_1111_0011,  // sigma != 2, 3
            (true, true) => 0b0_0000_1100,   // sigma in {2, 3}
        };
        if s_mask == 0 {
            return 0;
        }
        // Shift from `sigma(S^(t))` to `sigma(K) = (sigma(S^(t)) - cur_s_on) + stable_k_on`
        let k_mask = (s_mask >> cur_s_on) << stable_k_on;
        opts_from_stable_count_mask(k_mask)
    };

    match trans {
        Transition::OffToOff => {
            let mut o = eval_pair(false, false);
            if center_unk_stable {
                o &= OPT_DEAD;
            }
            o
        }
        Transition::OffToOn => {
            let mut o = eval_pair(false, true);
            if center_unk_stable {
                o &= OPT_DEAD;
            }
            o
        }
        Transition::OnToOff => {
            let mut o = eval_pair(true, false);
            if center_unk_stable {
                o &= OPT_LIVE;
            }
            o
        }
        Transition::OnToOn => {
            let mut o = eval_pair(true, true);
            if center_unk_stable {
                o &= OPT_LIVE;
            }
            o
        }
        Transition::StableToStable => {
            let o_dead = eval_pair(false, false) & OPT_DEAD;
            let o_live = eval_pair(true, true) & OPT_LIVE;
            o_dead | o_live
        }
    }
}
