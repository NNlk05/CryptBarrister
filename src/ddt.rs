#![allow(dead_code)]
//! Cryptanalytic lookup tables & exact S-box propagators for Conway's Game of Life:
//! 1. `STILL_PROP_LUT` (3^9 = 19,683 entries): O(1) arc-consistent still-life key-schedule
//!    propagation (R(K) = K) on any partially-known 9-cell neighborhood.
//! 2. Exact Still-Life Differential Distribution Table (DDT) propagator:
//!    - Forward: given partial K and input difference dx (possibly partial), computes
//!      whether output difference dy = f(K ^ dx) ^ K_c is forced to 0, forced to 1,
//!      or ambiguous (and counts compatible keys for MRV/entropy branching).
//!    - Backward (Differential Key Recovery): given a required dy (e.g. 0 during recovery
//!      or on a stator cell, or filter-forced), intersects all compatible still-life keys K
//!      to deduce forced bits of K (automatically capturing AI=2 Birth-XOR & still-life rules).

use std::sync::OnceLock;

/// Result of querying the 3^9 still-life propagator table.
#[derive(Clone, Copy, Debug)]
pub struct StillPropEntry {
    /// True iff at least one valid still-life assignment matches the partial neighborhood.
    pub satisfiable: bool,
    /// Number of compatible still-life assignments (0..=284).
    pub compat_count: u16,
    /// Bitmask (9 bits) of cells forced to 1 across all compatible assignments.
    pub forced_on: u16,
    /// Bitmask (9 bits) of cells forced to 0 across all compatible assignments.
    pub forced_off: u16,
}

/// Result of querying the exact Still-Life DDT on a 9-cell neighborhood.
#[derive(Clone, Copy, Debug)]
pub struct DdtResult {
    pub can_dy0: bool,
    pub can_dy1: bool,
    pub count_dy0: u16,
    pub count_dy1: u16,
    /// Forced K bits if dy == 0 is required.
    pub k_on_if_dy0: u16,
    pub k_off_if_dy0: u16,
    /// Forced K bits if dy == 1 is required.
    pub k_on_if_dy1: u16,
    pub k_off_if_dy1: u16,
}

pub struct CryptoTables {
    /// Exact truth table of f_Life: bit 0 = center, bits 1..=8 = 8 neighbors.
    pub f_life: [u8; 512],
    /// True iff f_Life(k) == (k & 1) (284 valid still-life 9-bit neighborhoods).
    pub still_ok: [bool; 512],
    /// List of all 284 valid still-life 9-bit keys.
    pub still_keys: Vec<u16>,
    /// O(1) still-life key-schedule propagator indexed by base-3 encoding of 9 cells:
    /// trit 0 = known OFF, trit 1 = known ON, trit 2 = UNKNOWN.
    pub still_prop: Vec<StillPropEntry>,
}

const POW3: [usize; 9] = [1, 3, 9, 27, 81, 243, 729, 2187, 6561];

static TABLES: OnceLock<CryptoTables> = OnceLock::new();

pub fn tables() -> &'static CryptoTables {
    TABLES.get_or_init(CryptoTables::build)
}

impl CryptoTables {
    fn build() -> Self {
        let mut f_life = [0u8; 512];
        let mut still_ok = [false; 512];
        let mut still_keys = Vec::with_capacity(284);

        for x in 0u16..512 {
            let c = x & 1;
            let n = (x >> 1).count_ones();
            let y = u8::from(n == 3 || (c == 1 && n == 2));
            f_life[x as usize] = y;
            if y == (c as u8) {
                still_ok[x as usize] = true;
                still_keys.push(x);
            }
        }

        // Build 3^9 = 19,683 entry arc-consistent still-life propagation table.
        // We compute it bottom-up via dynamic programming in < 1 ms!
        let n_entries = 19_683usize;
        let mut count = vec![0u16; n_entries];
        let mut and_on = vec![0x1FFu16; n_entries];
        let mut and_off = vec![0x1FFu16; n_entries];

        // Base cases: all 9 cells known (only trits 0 and 1)
        for &k in &still_keys {
            let mut idx = 0usize;
            for bit in 0..9 {
                if ((k >> bit) & 1) != 0 {
                    idx += POW3[bit];
                }
            }
            count[idx] = 1;
            and_on[idx] = k;
            and_off[idx] = (!k) & 0x1FF;
        }

        // Propagate over unknown trits (trit == 2 = union of trit 0 and trit 1)
        for bit in 0..9 {
            let stride = POW3[bit];
            let block = stride * 3;
            let mut base = 0;
            while base < n_entries {
                for off in 0..stride {
                    let i0 = base + off;
                    let i1 = i0 + stride;
                    let i2 = i1 + stride;
                    let c0 = count[i0];
                    let c1 = count[i1];
                    let c2 = c0 + c1;
                    count[i2] = c2;
                    if c0 > 0 && c1 > 0 {
                        and_on[i2] = and_on[i0] & and_on[i1];
                        and_off[i2] = and_off[i0] & and_off[i1];
                    } else if c0 > 0 {
                        and_on[i2] = and_on[i0];
                        and_off[i2] = and_off[i0];
                    } else if c1 > 0 {
                        and_on[i2] = and_on[i1];
                        and_off[i2] = and_off[i1];
                    } else {
                        and_on[i2] = 0;
                        and_off[i2] = 0;
                    }
                }
                base += block;
            }
        }

        let mut still_prop = Vec::with_capacity(n_entries);
        for i in 0..n_entries {
            still_prop.push(StillPropEntry {
                satisfiable: count[i] > 0,
                compat_count: count[i],
                forced_on: and_on[i],
                forced_off: and_off[i],
            });
        }

        Self {
            f_life,
            still_ok,
            still_keys,
            still_prop,
        }
    }

    /// Encode `(k_known, k_on)` 9-bit masks into base-3 index `0..19683`.
    #[inline(always)]
    pub fn ternary_index(k_known: u16, k_on: u16) -> usize {
        let mut idx = 0usize;
        for bit in 0..9 {
            if ((k_known >> bit) & 1) == 0 {
                idx += 2 * POW3[bit];
            } else if ((k_on >> bit) & 1) != 0 {
                idx += POW3[bit];
            }
        }
        idx
    }

    /// O(1) arc-consistent still-life key-schedule lookup on a 9-cell neighborhood.
    #[inline(always)]
    pub fn prop_still_life(&self, k_known: u16, k_on: u16) -> StillPropEntry {
        self.still_prop[Self::ternary_index(k_known, k_on)]
    }

    /// Exact Still-Life DDT evaluation for a cell whose 9-bit input difference `dx` is KNOWN,
    /// and whose catalyst key `K` is partially known (`k_known`, `k_on`).
    /// Also computes backward Differential Key Recovery forced bits for both `dy = 0` and `dy = 1`.
    pub fn eval_still_ddt(&self, k_known: u16, k_on: u16, dx: u16) -> DdtResult {
        let k_fixed_on = k_on & k_known;
        let k_unknown = (!k_known) & 0x1FF;

        let mut count_dy0 = 0u16;
        let mut count_dy1 = 0u16;
        let mut on0 = 0x1FFu16;
        let mut off0 = 0x1FFu16;
        let mut on1 = 0x1FFu16;
        let mut off1 = 0x1FFu16;

        // Iterate over all submasks of `k_unknown` (at most 2^u iterations, typically 2..32!).
        // Even when u=9 (512 iterations), we instead iterate over the 284 `still_keys`.
        if k_unknown.count_ones() <= 7 {
            let mut sub = k_unknown;
            loop {
                let k = k_fixed_on | sub;
                if self.still_ok[k as usize] {
                    // Since k is a still life, f(k) == (k & 1).
                    // So dy = f(k ^ dx) ^ f(k) = f(k ^ dx) ^ (k & 1).
                    let dy = self.f_life[(k ^ dx) as usize] ^ ((k & 1) as u8);
                    if dy == 0 {
                        count_dy0 += 1;
                        on0 &= k;
                        off0 &= !k;
                    } else {
                        count_dy1 += 1;
                        on1 &= k;
                        off1 &= !k;
                    }
                }
                if sub == 0 {
                    break;
                }
                sub = (sub - 1) & k_unknown;
            }
        } else {
            for &k in &self.still_keys {
                if (k & k_known) == k_fixed_on {
                    let dy = self.f_life[(k ^ dx) as usize] ^ ((k & 1) as u8);
                    if dy == 0 {
                        count_dy0 += 1;
                        on0 &= k;
                        off0 &= !k;
                    } else {
                        count_dy1 += 1;
                        on1 &= k;
                        off1 &= !k;
                    }
                }
            }
        }

        DdtResult {
            can_dy0: count_dy0 > 0,
            can_dy1: count_dy1 > 0,
            count_dy0,
            count_dy1,
            k_on_if_dy0: if count_dy0 > 0 { on0 & 0x1FF } else { 0 },
            k_off_if_dy0: if count_dy0 > 0 { off0 & 0x1FF } else { 0 },
            k_on_if_dy1: if count_dy1 > 0 { on1 & 0x1FF } else { 0 },
            k_off_if_dy1: if count_dy1 > 0 { off1 & 0x1FF } else { 0 },
        }
    }

    /// Exact general (non-still-life-restricted) DDT when the center cell is NOT required
    /// to be a still life (not used inside K, since all of K is a still life — kept for testing).
    #[allow(dead_code)]
    pub fn eval_life_mask(&self, mask9: u16) -> u8 {
        self.f_life[(mask9 & 0x1FF) as usize]
    }
}
