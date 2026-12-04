//! 128x128 bitboard (`[u128; 128]`) with SWAR bit-parallel Conway's Game of Life,
//! 3-valued propagation, ZOI dilation, bounding boxes, and connected components.

use std::fmt;

pub const GRID_SIZE: usize = 128;

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct BitGrid {
    pub rows: [u128; GRID_SIZE],
}

impl fmt::Debug for BitGrid {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "BitGrid(pop={}, bbox={:?})",
            self.popcount(),
            self.bounding_box()
        )
    }
}

impl Default for BitGrid {
    fn default() -> Self {
        Self::EMPTY
    }
}

impl BitGrid {
    pub const EMPTY: Self = Self {
        rows: [0u128; GRID_SIZE],
    };

    pub const FULL: Self = Self {
        rows: [u128::MAX; GRID_SIZE],
    };

    #[inline(always)]
    pub fn get(&self, x: usize, y: usize) -> bool {
        debug_assert!(x < GRID_SIZE && y < GRID_SIZE);
        ((self.rows[y] >> x) & 1) != 0
    }

    #[inline(always)]
    pub fn set(&mut self, x: usize, y: usize) {
        debug_assert!(x < GRID_SIZE && y < GRID_SIZE);
        self.rows[y] |= 1u128 << x;
    }

    #[inline(always)]
    pub fn clear(&mut self, x: usize, y: usize) {
        debug_assert!(x < GRID_SIZE && y < GRID_SIZE);
        self.rows[y] &= !(1u128 << x);
    }

    #[inline(always)]
    pub fn set_val(&mut self, x: usize, y: usize, val: bool) {
        if val {
            self.set(x, y);
        } else {
            self.clear(x, y);
        }
    }

    #[allow(dead_code)]
    #[inline(always)]
    pub fn get_checked(&self, x: i32, y: i32) -> bool {
        if (0..GRID_SIZE as i32).contains(&x) && (0..GRID_SIZE as i32).contains(&y) {
            self.get(x as usize, y as usize)
        } else {
            false
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.rows.iter().all(|&r| r == 0)
    }

    #[inline]
    pub fn popcount(&self) -> usize {
        let mut total = 0usize;
        for &r in &self.rows {
            total += r.count_ones() as usize;
        }
        total
    }

    #[inline]
    pub fn and(&self, other: &Self) -> Self {
        let mut out = Self::EMPTY;
        for y in 0..GRID_SIZE {
            out.rows[y] = self.rows[y] & other.rows[y];
        }
        out
    }

    #[inline]
    pub fn or(&self, other: &Self) -> Self {
        let mut out = Self::EMPTY;
        for y in 0..GRID_SIZE {
            out.rows[y] = self.rows[y] | other.rows[y];
        }
        out
    }

    #[inline]
    pub fn xor(&self, other: &Self) -> Self {
        let mut out = Self::EMPTY;
        for y in 0..GRID_SIZE {
            out.rows[y] = self.rows[y] ^ other.rows[y];
        }
        out
    }

    #[inline]
    pub fn and_not(&self, other: &Self) -> Self {
        let mut out = Self::EMPTY;
        for y in 0..GRID_SIZE {
            out.rows[y] = self.rows[y] & !other.rows[y];
        }
        out
    }

    #[inline]
    pub fn not(&self) -> Self {
        let mut out = Self::EMPTY;
        for y in 0..GRID_SIZE {
            out.rows[y] = !self.rows[y];
        }
        out
    }

    #[inline]
    pub fn or_assign(&mut self, other: &Self) {
        for y in 0..GRID_SIZE {
            self.rows[y] |= other.rows[y];
        }
    }

    #[inline]
    pub fn intersects(&self, other: &Self) -> bool {
        for y in 0..GRID_SIZE {
            if (self.rows[y] & other.rows[y]) != 0 {
                return true;
            }
        }
        false
    }

    /// 3x3 Moore neighborhood dilation (Zone of Influence).
    #[inline]
    pub fn zoi(&self) -> Self {
        let mut horiz = [0u128; GRID_SIZE];
        for y in 0..GRID_SIZE {
            let r = self.rows[y];
            if r != 0 {
                horiz[y] = r | (r << 1) | (r >> 1);
            }
        }
        let mut out = Self::EMPTY;
        for y in 0..GRID_SIZE {
            let mut v = horiz[y];
            if y > 0 {
                v |= horiz[y - 1];
            }
            if y + 1 < GRID_SIZE {
                v |= horiz[y + 1];
            }
            out.rows[y] = v;
        }
        out
    }

    /// Chebyshev-distance-`radius` dilation.
    pub fn dilate(&self, radius: usize) -> Self {
        let mut cur = *self;
        for _ in 0..radius {
            cur = cur.zoi();
        }
        cur
    }

    /// Bounding box `(min_x, min_y, max_x, max_y)` inclusive, or `None` if empty.
    pub fn bounding_box(&self) -> Option<(usize, usize, usize, usize)> {
        let mut min_y = GRID_SIZE;
        let mut max_y = 0usize;
        let mut or_all = 0u128;
        for y in 0..GRID_SIZE {
            let r = self.rows[y];
            if r != 0 {
                if min_y == GRID_SIZE {
                    min_y = y;
                }
                max_y = y;
                or_all |= r;
            }
        }
        if or_all == 0 {
            return None;
        }
        let min_x = or_all.trailing_zeros() as usize;
        let max_x = (GRID_SIZE - 1) - (or_all.leading_zeros() as usize);
        Some((min_x, min_y, max_x, max_y))
    }

    /// Width and height of bounding box (`(0, 0)` if empty).
    #[inline]
    pub fn bounds_wh(&self) -> (usize, usize) {
        match self.bounding_box() {
            Some((x0, y0, x1, y1)) => (x1 - x0 + 1, y1 - y0 + 1),
            None => (0, 0),
        }
    }

    /// Rectangle bitmask of all cells `(x, y)` that can be added to `self` without
    /// exceeding bounding box `(max_w, max_h)`. Returns `BitGrid::FULL` if `self` is empty.
    pub fn buffer_around(&self, limit: (usize, usize)) -> Self {
        if limit == (0, 0) {
            return Self::FULL;
        }
        let Some((x0, y0, x1, y1)) = self.bounding_box() else {
            return Self::FULL;
        };
        let (rx0, rx1) = if limit.0 > 0 {
            if x1 - x0 + 1 > limit.0 {
                return Self::EMPTY;
            }
            let lo = (x1 + 1).saturating_sub(limit.0);
            let hi = (x0 + limit.0 - 1).min(GRID_SIZE - 1);
            (lo, hi)
        } else {
            (0, GRID_SIZE - 1)
        };
        let (ry0, ry1) = if limit.1 > 0 {
            if y1 - y0 + 1 > limit.1 {
                return Self::EMPTY;
            }
            let lo = (y1 + 1).saturating_sub(limit.1);
            let hi = (y0 + limit.1 - 1).min(GRID_SIZE - 1);
            (lo, hi)
        } else {
            (0, GRID_SIZE - 1)
        };

        let width = rx1 - rx0 + 1;
        let row_mask = if width >= GRID_SIZE {
            u128::MAX
        } else {
            ((1u128 << width) - 1) << rx0
        };
        let mut out = Self::EMPTY;
        for y in ry0..=ry1 {
            out.rows[y] = row_mask;
        }
        out
    }

    /// SWAR bit-parallel 1-generation Conway's Game of Life step (B3/S23, dead border).
    pub fn step_life(&self) -> Self {
        // Precompute horizontal 2-bit sums (left + center + right) per row:
        // h0 = l ^ c ^ r  (bit 0 of 3-cell horizontal count)
        // h1 = maj(l,c,r) (bit 1 of 3-cell horizontal count)
        let mut h0 = [0u128; GRID_SIZE];
        let mut h1 = [0u128; GRID_SIZE];
        let mut non_empty_min = GRID_SIZE;
        let mut non_empty_max = 0usize;

        for y in 0..GRID_SIZE {
            let c = self.rows[y];
            if c != 0 {
                if non_empty_min == GRID_SIZE {
                    non_empty_min = y;
                }
                non_empty_max = y;
                let l = c << 1;
                let r = c >> 1;
                let x = l ^ r;
                h0[y] = x ^ c;
                h1[y] = (l & r) | (c & x);
            }
        }

        if non_empty_min == GRID_SIZE {
            return Self::EMPTY;
        }

        let mut out = Self::EMPTY;
        let y_start = non_empty_min.saturating_sub(1);
        let y_end = (non_empty_max + 1).min(GRID_SIZE - 1);

        for y in y_start..=y_end {
            let c = self.rows[y];
            let l = c << 1;
            let r = c >> 1;
            // Side neighbors (left + right): 2-bit sum (s0, s1)
            let s0 = l ^ r;
            let s1 = l & r;

            // Top row horizontal 3-sum (t0, t1)
            let (t0, t1) = if y > 0 { (h0[y - 1], h1[y - 1]) } else { (0, 0) };
            // Bottom row horizontal 3-sum (b0, b1)
            let (b0, b1) = if y + 1 < GRID_SIZE {
                (h0[y + 1], h1[y + 1])
            } else {
                (0, 0)
            };

            // Sum bit-0s: (t0, b0, s0) -> bit0 = sum0, carry1 = c1a
            let tb0 = t0 ^ b0;
            let sum0 = tb0 ^ s0;
            let c1a = (t0 & b0) | (s0 & tb0);

            // Sum bit-1s: (t1, b1, s1) -> temp1, carry2 = c2a
            let tb1 = t1 ^ b1;
            let tmp1 = tb1 ^ s1;
            let c2a = (t1 & b1) | (s1 & tb1);

            // Add c1a into tmp1 -> sum1, carry2 = c2b
            let sum1 = tmp1 ^ c1a;
            let c2b = tmp1 & c1a;

            // Overflow bit (>= 4 neighbors) = c2a | c2b
            let ge4 = c2a | c2b;

            // Alive iff !ge4 && sum1 && (sum0 || center)
            // Wait: sum == 2 => ge4=0, sum1=1, sum0=0 (alive iff c==1)
            //       sum == 3 => ge4=0, sum1=1, sum0=1 (alive always)
            out.rows[y] = (!ge4) & sum1 & (sum0 | c);
        }

        out
    }

    /// Compute 8-connected components of the set cells.
    pub fn connected_components(&self) -> Vec<BitGrid> {
        let mut remaining = *self;
        let mut comps = Vec::new();
        while let Some((x, y)) = remaining.first_one() {
            let mut comp = BitGrid::EMPTY;
            comp.set(x, y);
            loop {
                let expanded = comp.zoi().and(&remaining);
                if expanded == comp {
                    break;
                }
                comp = expanded;
            }
            remaining = remaining.and_not(&comp);
            comps.push(comp);
        }
        comps
    }

    /// First set bit `(x, y)` in row-major order.
    #[inline]
    pub fn first_one(&self) -> Option<(usize, usize)> {
        for y in 0..GRID_SIZE {
            let r = self.rows[y];
            if r != 0 {
                return Some((r.trailing_zeros() as usize, y));
            }
        }
        None
    }

    /// Iterate over all set `(x, y)` coordinates.
    pub fn iter_ones(&self) -> BitGridIter<'_> {
        BitGridIter {
            grid: self,
            y: 0,
            cur: self.rows[0],
        }
    }

    /// Extract 9-bit Moore neighborhood bitmask around `(x, y)`:
    /// bit 0 = center (x, y)
    /// bits 1..=8 = NW, N, NE, W, E, SW, S, SE
    #[inline(always)]
    pub fn neighborhood9(&self, x: usize, y: usize) -> u16 {
        let mut m = 0u16;
        if self.get(x, y) {
            m |= 1 << 0;
        }
        if y > 0 {
            let r = self.rows[y - 1];
            if x > 0 && ((r >> (x - 1)) & 1) != 0 {
                m |= 1 << 1;
            }
            if ((r >> x) & 1) != 0 {
                m |= 1 << 2;
            }
            if x + 1 < GRID_SIZE && ((r >> (x + 1)) & 1) != 0 {
                m |= 1 << 3;
            }
        }
        let r = self.rows[y];
        if x > 0 && ((r >> (x - 1)) & 1) != 0 {
            m |= 1 << 4;
        }
        if x + 1 < GRID_SIZE && ((r >> (x + 1)) & 1) != 0 {
            m |= 1 << 5;
        }
        if y + 1 < GRID_SIZE {
            let r = self.rows[y + 1];
            if x > 0 && ((r >> (x - 1)) & 1) != 0 {
                m |= 1 << 6;
            }
            if ((r >> x) & 1) != 0 {
                m |= 1 << 7;
            }
            if x + 1 < GRID_SIZE && ((r >> (x + 1)) & 1) != 0 {
                m |= 1 << 8;
            }
        }
        m
    }
}

/// Bit-parallel 3-valued Game of Life step.
/// `on` has 1s for known-ON cells (`on & !known == 0`), `known` has 1s for known cells.
/// Returns `(next_on, next_known)`.
#[allow(dead_code)]
pub fn step_life_3val(on: &BitGrid, known: &BitGrid) -> (BitGrid, BitGrid) {
    let poss = on.or(&known.not());

    // Helper: compute neighbor counts (bit0, bit1, bit2, ge4) for a BitGrid row-wise
    // Wait: we only need exact counts up to 4:
    //   cnt == 0, 1, 2, 3, or >= 4 -> 3 bits (c0, c1, ge4_or_c2)
    // Specifically: ge4 = (cnt >= 4), c1 = bit1 when cnt < 4, c0 = bit0 when cnt < 4.
    // Let's compute (h0, h1) for both `on` (min) and `poss` (max).
    let mut min_h0 = [0u128; GRID_SIZE];
    let mut min_h1 = [0u128; GRID_SIZE];
    let mut max_h0 = [0u128; GRID_SIZE];
    let mut max_h1 = [0u128; GRID_SIZE];

    for y in 0..GRID_SIZE {
        let c = on.rows[y];
        if c != 0 {
            let l = c << 1;
            let r = c >> 1;
            let x = l ^ r;
            min_h0[y] = x ^ c;
            min_h1[y] = (l & r) | (c & x);
        }
        let p = poss.rows[y];
        if p != 0 {
            let l = p << 1;
            let r = p >> 1;
            let x = l ^ r;
            max_h0[y] = x ^ p;
            max_h1[y] = (l & r) | (p & x);
        }
    }

    let mut next_on = BitGrid::EMPTY;
    let mut next_known = BitGrid::EMPTY;

    for y in 0..GRID_SIZE {
        // Min neighbor count (from `on`)
        let mc = on.rows[y];
        let ml = mc << 1;
        let mr = mc >> 1;
        let ms0 = ml ^ mr;
        let ms1 = ml & mr;
        let (mt0, mt1) = if y > 0 {
            (min_h0[y - 1], min_h1[y - 1])
        } else {
            (0, 0)
        };
        let (mb0, mb1) = if y + 1 < GRID_SIZE {
            (min_h0[y + 1], min_h1[y + 1])
        } else {
            (0, 0)
        };
        let mtb0 = mt0 ^ mb0;
        let msum0 = mtb0 ^ ms0;
        let mc1a = (mt0 & mb0) | (ms0 & mtb0);
        let mtb1 = mt1 ^ mb1;
        let mtmp1 = mtb1 ^ ms1;
        let mc2a = (mt1 & mb1) | (ms1 & mtb1);
        let msum1 = mtmp1 ^ mc1a;
        let mc2b = mtmp1 & mc1a;
        let min_ge4 = mc2a | mc2b;
        let min_eq3 = (!min_ge4) & msum1 & msum0;
        let min_ge2 = min_ge4 | msum1;

        // Max neighbor count (from `poss`)
        let pc = poss.rows[y];
        let pl = pc << 1;
        let pr = pc >> 1;
        let ps0 = pl ^ pr;
        let ps1 = pl & pr;
        let (pt0, pt1) = if y > 0 {
            (max_h0[y - 1], max_h1[y - 1])
        } else {
            (0, 0)
        };
        let (pb0, pb1) = if y + 1 < GRID_SIZE {
            (max_h0[y + 1], max_h1[y + 1])
        } else {
            (0, 0)
        };
        let ptb0 = pt0 ^ pb0;
        let psum0 = ptb0 ^ ps0;
        let pc1a = (pt0 & pb0) | (ps0 & ptb0);
        let ptb1 = pt1 ^ pb1;
        let ptmp1 = ptb1 ^ ps1;
        let pc2a = (pt1 & pb1) | (ps1 & ptb1);
        let psum1 = ptmp1 ^ pc1a;
        let pc2b = ptmp1 & pc1a;
        let max_ge4 = pc2a | pc2b;
        let max_le1 = (!max_ge4) & (!psum1);
        let max_eq2 = (!max_ge4) & psum1 & (!psum0);
        let max_eq3 = (!max_ge4) & psum1 & psum0;
        let max_le3 = !max_ge4;

        // Definitely DEAD:
        //   min >= 4  OR  max <= 1  OR  (max == 2 && !poss_center)
        let def_dead = min_ge4 | max_le1 | (max_eq2 & !pc);

        // Definitely ALIVE:
        //   (min == 3 && max == 3)  OR  (min >= 2 && max <= 3 && on_center)
        let def_alive = (min_eq3 & max_eq3) | (min_ge2 & max_le3 & mc);

        next_on.rows[y] = def_alive;
        next_known.rows[y] = def_dead | def_alive;
    }

    (next_on, next_known)
}

pub struct BitGridIter<'a> {
    grid: &'a BitGrid,
    y: usize,
    cur: u128,
}

impl<'a> Iterator for BitGridIter<'a> {
    type Item = (usize, usize);

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        while self.cur == 0 {
            self.y += 1;
            if self.y >= GRID_SIZE {
                return None;
            }
            self.cur = self.grid.rows[self.y];
        }
        let x = self.cur.trailing_zeros() as usize;
        self.cur &= self.cur - 1;
        Some((x, self.y))
    }
}

/// Offsets for the 9-cell Moore neighborhood matching `neighborhood9`:
/// idx 0 = (0, 0), 1..=8 = NW, N, NE, W, E, SW, S, SE.
pub const NBHD9_OFFSETS: [(i32, i32); 9] = [
    (0, 0),
    (-1, -1),
    (0, -1),
    (1, -1),
    (-1, 0),
    (1, 0),
    (-1, 1),
    (0, 1),
    (1, 1),
];
