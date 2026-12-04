"""Exact cryptographic characterization of Conway's Game of Life (B3/S23)
as a 9-to-1 Boolean round function f_Life: F_2^9 -> F_2.

Computes:
1. Truth table balance, entropy, and sensitivity / avalanche profile.
2. Exact Algebraic Normal Form (ANF) over F_2 (Mobius transform), degree, monomials.
3. Exact Algebraic Immunity (AI) and dimension of low-degree annihilators & implicit
   algebraic equations g(x, y) = 0 of degree <= d.
4. Exact Walsh-Hadamard transform (Linear Approximation Table / nonlinearity).
5. Exact Differential Distribution Table (DDT) for input differences Delta_x -> Delta_y,
   including impossible differentials and differential key-recovery information gain
   for catalyst decomposition S^(t) = K xor Delta^(t).
6. Local surjectivity / compression ratio on small patches (2x2, 3x3) for rewinding.
"""

from __future__ import annotations

import math
from collections import Counter
from itertools import combinations


# Bit layout for 9-bit input x in 0..511:
# bit 0 = center cell c
# bits 1..8 = 8 Moore neighbors n_1..n_8
def f_life(x: int) -> int:
    c = x & 1
    neighbors = (x >> 1).bit_count()
    return 1 if (neighbors == 3 or (c == 1 and neighbors == 2)) else 0


def build_truth_table() -> list[int]:
    return [f_life(x) for x in range(512)]


def mobius_transform_anf(tt: list[int], n_bits: int = 9) -> list[int]:
    """Fast Mobius transform over F_2 to compute Algebraic Normal Form."""
    anf = tt[:]
    for i in range(n_bits):
        step = 1 << i
        for mask in range(1 << n_bits):
            if mask & step:
                anf[mask] ^= anf[mask ^ step]
    return anf


def walsh_hadamard(tt: list[int], n_bits: int = 9) -> list[int]:
    """Compute W_f(a) = sum_{x} (-1)^{f(x) xor (a . x)}."""
    w = [1 if y == 0 else -1 for y in tt]
    for i in range(n_bits):
        step = 1 << i
        for base in range(0, 1 << n_bits, step << 1):
            for j in range(step):
                u = w[base + j]
                v = w[base + j + step]
                w[base + j] = u + v
                w[base + j + step] = u - v
    return w


def gf2_nullspace_dim(rows: list[int], n_cols: int) -> int:
    """Compute dimension of nullspace of binary matrix given as list of row bitmasks."""
    pivots: dict[int, int] = {}
    for row in rows:
        r = row
        while r:
            lsb = r & -r
            col = lsb.bit_length() - 1
            if col in pivots:
                r ^= pivots[col]
            else:
                pivots[col] = r
                break
    rank = len(pivots)
    return n_cols - rank


def monomials_up_to_degree(n_vars: int, max_deg: int) -> list[int]:
    mons = [0]
    for d in range(1, max_deg + 1):
        for comb in combinations(range(n_vars), d):
            m = 0
            for idx in comb:
                m |= 1 << idx
            mons.append(m)
    return mons


def eval_monomials_on_points(points: list[int], mons: list[int]) -> list[int]:
    """For each point x, build row bitmask of monomial evaluations m(x)."""
    rows = []
    for x in points:
        row = 0
        for col_idx, m in enumerate(mons):
            if (x & m) == m:
                row |= 1 << col_idx
        rows.append(row)
    return rows


def analyze_algebraic_immunity(tt: list[int]) -> None:
    print("=== 2. ALGEBRAIC NORMAL FORM (ANF) & ALGEBRAIC IMMUNITY ===")
    anf = mobius_transform_anf(tt, 9)
    deg_counts = Counter(m.bit_count() for m, coeff in enumerate(anf) if coeff)
    max_deg = max(deg_counts)
    total_mons = sum(deg_counts.values())
    print(f"Total ANF monomials: {total_mons} / 512, Algebraic degree: {max_deg}")
    print(f"Monomials by degree: {dict(sorted(deg_counts.items()))}")

    # Split ANF into center-free and center-containing terms
    c0_degs = Counter(
        m.bit_count() for m, coeff in enumerate(anf) if coeff and not (m & 1)
    )
    c1_degs = Counter(
        (m >> 1).bit_count() for m, coeff in enumerate(anf) if coeff and (m & 1)
    )
    print(f"  Terms without c (by neighbor degree): {dict(sorted(c0_degs.items()))}")
    print(f"  Terms with c (by neighbor degree):    {dict(sorted(c1_degs.items()))}")

    # Annihilators of f (vanish on support of f: tt[x] == 1)
    # and annihilators of 1+f (vanish on zeros of f: tt[x] == 0)
    ones = [x for x, y in enumerate(tt) if y == 1]
    zeros = [x for x, y in enumerate(tt) if y == 0]
    print("\nAnnihilators (g(x) * f(x) = 0) and (g(x) * (1+f(x)) = 0):")
    ai = None
    for d in range(1, 6):
        mons = monomials_up_to_degree(9, d)
        rows_f = eval_monomials_on_points(ones, mons)
        dim_ann_f = gf2_nullspace_dim(rows_f, len(mons))
        rows_1f = eval_monomials_on_points(zeros, mons)
        dim_ann_1f = gf2_nullspace_dim(rows_1f, len(mons))
        if ai is None and (dim_ann_f > 0 or dim_ann_1f > 0):
            ai = d
        print(
            f"  deg <= {d} ({len(mons):3d} mons): "
            f"dim Ann(f) = {dim_ann_f:3d}, dim Ann(1+f) = {dim_ann_1f:3d}"
        )
    print(f"Exact Algebraic Immunity AI(f_Life) = {ai} (max possible for 9 vars is 5)")

    # Implicit algebraic equations g(c, n1..n8, y) = 0 over F_2 (10 variables!)
    # Used in Courtois-Pieprzyk XSL / XL / algebraic cryptanalysis
    print("\nImplicit algebraic equations g(x, y) = 0 holding with prob 1 (10 vars):")
    graph_points = [x | (tt[x] << 9) for x in range(512)]
    for d in range(1, 5):
        mons = monomials_up_to_degree(10, d)
        rows = eval_monomials_on_points(graph_points, mons)
        dim_eq = gf2_nullspace_dim(rows, len(mons))
        print(f"  deg <= {d} ({len(mons):3d} mons): {dim_eq:3d} linearly independent equations")


def analyze_balance_and_avalanche(tt: list[int]) -> None:
    print("=== 1. BALANCE, ENTROPY & AVALANCHE (SAC) ===")
    wt = sum(tt)
    p1 = wt / 512
    h = -(p1 * math.log2(p1) + (1 - p1) * math.log2(1 - p1))
    print(f"Weight: {wt}/512 = {p1:.4f} (bias from 0.5: {0.5 - p1:.4f})")
    print(f"Output Shannon entropy (uniform input): {h:.4f} bits")

    # Strict Avalanche Criterion (flipping 1 bit)
    center_flips = sum(tt[x] ^ tt[x ^ 1] for x in range(512))
    neigh_flips = sum(tt[x] ^ tt[x ^ 2] for x in range(512))
    print(
        f"Pr[f(x ^ e_center) != f(x)]   = {center_flips}/512 = {center_flips/512:.4f} "
        f"(invariant {(512-center_flips)/512:.4f}!)"
    )
    print(
        f"Pr[f(x ^ e_neighbor) != f(x)] = {neigh_flips}/512 = {neigh_flips/512:.4f} "
        f"(invariant {(512-neigh_flips)/512:.4f})"
    )

    # Sparse regime (realistic Life / catalyst density p = 0.1, 0.2)
    for p in (0.10, 0.20, 0.30):
        p_out = 0.0
        p_center_flip = 0.0
        p_neigh_flip = 0.0
        for x in range(512):
            k = x.bit_count()
            prob = (p**k) * ((1 - p) ** (9 - k))
            if tt[x]:
                p_out += prob
            if tt[x] ^ tt[x ^ 1]:
                p_center_flip += prob
            if tt[x] ^ tt[x ^ 2]:
                p_neigh_flip += prob
        print(
            f"  Density p={p:.2f}: Pr[y=1]={p_out:.4f}, "
            f"Pr[dy=1|dc=1]={p_center_flip:.4f}, Pr[dy=1|dn_i=1]={p_neigh_flip:.4f}"
        )


def analyze_linear(tt: list[int]) -> None:
    print("\n=== 3. LINEAR CRYPTANALYSIS (WALSH-HADAMARD / LAT) ===")
    w = walsh_hadamard(tt, 9)
    # Correlation = W_f(a) / 512, bias epsilon = |W_f(a)| / 1024
    # Group by (c_mask, neighbor_mask_weight) because of S_8 symmetry
    by_class: dict[tuple[int, int], int] = {}
    for a, val in enumerate(w):
        cls = (a & 1, (a >> 1).bit_count())
        by_class[cls] = val

    print("Walsh spectrum by mask class (center_bit, #neighbors_in_mask):")
    for cls, val in sorted(by_class.items(), key=lambda kv: -abs(kv[1])):
        corr = val / 512
        bias = abs(val) / 1024
        prob_eq = 0.5 + val / 1024  # Pr[a.x == f(x)]
        print(
            f"  c={cls[0]}, wt(n)={cls[1]}: W={val:+4d}, "
            f"corr={corr:+.4f}, bias={bias:.4f}, Pr[a.x = y]={prob_eq:.4f}"
        )
    max_abs_w = max(abs(v) for v in w)
    nonlinearity = 256 - max_abs_w // 2
    print(f"Nonlinearity NL(f_Life) = {nonlinearity} (Bent bound for n=9 is <= 240)")


def analyze_differential(tt: list[int]) -> None:
    print("\n=== 4. DIFFERENTIAL CRYPTANALYSIS & CATALYST KEY-RECOVERY ===")
    # Group input differences dx by (dc, wt(dn)) due to S_8 symmetry
    print("DDT by input difference class (dc, wt(dn)) -> Pr[dy=1], plus key entropy:")
    seen = set()
    for dx in range(512):
        cls = (dx & 1, (dx >> 1).bit_count())
        if cls in seen:
            continue
        seen.add(cls)
        count_dy1 = sum(tt[x] ^ tt[x ^ dx] for x in range(512))
        count_dy0 = 512 - count_dy1
        p1 = count_dy1 / 512
        # Suppose in a catalyst search we observe dx and dy: how many bits of key K
        # (9-bit neighborhood) are eliminated? Info gain = 9 - log2(compatible_K)
        ig1 = (9.0 - math.log2(count_dy1)) if count_dy1 > 0 else float("inf")
        ig0 = (9.0 - math.log2(count_dy0)) if count_dy0 > 0 else float("inf")
        print(
            f"  dx=(dc={cls[0]}, wt(dn)={cls[1]}): "
            f"dy=1: {count_dy1:3d}/512 ({p1:.4f}, K-info={ig1:4.2f}b) | "
            f"dy=0: {count_dy0:3d}/512 ({1-p1:.4f}, K-info={ig0:4.2f}b)"
        )

    # Now condition on K BEING A STILL LIFE CELL: f_Life(K) == K_c !
    # In a catalyst search, the unperturbed state K satisfies R(K) = K!
    still_k = [k for k in range(512) if tt[k] == (k & 1)]
    print(
        f"\nConditioned on still-life catalyst cell (f(K) = K_c): "
        f"{len(still_k)}/512 valid local K ({len(still_k)/512:.4f}, {math.log2(len(still_k)):.2f} bits)"
    )
    h_still = math.log2(len(still_k))
    seen.clear()
    for dx in range(512):
        cls = (dx & 1, (dx >> 1).bit_count())
        if cls in seen:
            continue
        seen.add(cls)
        c1 = sum((tt[k] ^ tt[k ^ dx]) for k in still_k)
        c0 = len(still_k) - c1
        p1 = c1 / len(still_k)
        ig1 = (h_still - math.log2(c1)) if c1 > 0 else float("inf")
        ig0 = (h_still - math.log2(c0)) if c0 > 0 else float("inf")
        if cls[1] <= 4:  # most relevant in sparse reactions
            print(
                f"  dx=(dc={cls[0]}, wt(dn)={cls[1]}): "
                f"dy=1: {c1:3d}/{len(still_k)} ({p1:.4f}, K-info=+{ig1:4.2f}b) | "
                f"dy=0: {c0:3d}/{len(still_k)} ({1-p1:.4f}, K-info=+{ig0:4.2f}b)"
            )


def analyze_patch_irreversibility() -> None:
    print("\n=== 5. LOCAL IRREVERSIBILITY / COMPRESSION FACTOR ===")
    # A 2x2 output patch depends on a 4x4 input patch (16 bits -> 4 bits).
    # Wait: even better, check toroidal 3x3 (9 -> 9) and 4x4 (16 -> 16) maps!
    for n in (3, 4):
        n_cells = n * n
        images: Counter[int] = Counter()
        for state in range(1 << n_cells):
            nxt = 0
            for r in range(n):
                for c in range(n):
                    cnt = 0
                    for dr in (-1, 0, 1):
                        for dc in (-1, 0, 1):
                            if dr == 0 and dc == 0:
                                continue
                            rr = (r + dr) % n
                            cc = (c + dc) % n
                            if (state >> (rr * n + cc)) & 1:
                                cnt += 1
                    center = (state >> (r * n + c)) & 1
                    if cnt == 3 or (center and cnt == 2):
                        nxt |= 1 << (r * n + c)
            images[nxt] += 1
        img_size = len(images)
        total = 1 << n_cells
        # Check image size after 2 and 3 rounds on torus
        cur = set(images.keys())
        round_sizes = [total, img_size]
        # Build transition map for quick iteration
        trans: dict[int, int] = {}
        for state in cur:
            nxt = 0
            for r in range(n):
                for c in range(n):
                    cnt = 0
                    for dr in (-1, 0, 1):
                        for dc in (-1, 0, 1):
                            if dr == 0 and dc == 0:
                                continue
                            rr = (r + dr) % n
                            cc = (c + dc) % n
                            if (state >> (rr * n + cc)) & 1:
                                cnt += 1
                    center = (state >> (r * n + c)) & 1
                    if cnt == 3 or (center and cnt == 2):
                        nxt |= 1 << (r * n + c)
            trans[state] = nxt
        for _ in range(3):
            cur = {trans[s] for s in cur}
            round_sizes.append(len(cur))
        print(
            f"  {n}x{n} torus ({n_cells} bits): reachable states per round t=0..4: "
            + " -> ".join(f"{s} ({math.log2(s):.2f}b)" for s in round_sizes)
        )
        max_pre = max(images.values())
        zero_pre = total - img_size
        print(
            f"    1-round Garden-of-Eden states: {zero_pre}/{total} ({zero_pre/total:.2%}), "
            f"max preimages of a single state: {max_pre}"
        )


def main() -> None:
    tt = build_truth_table()
    analyze_balance_and_avalanche(tt)
    print()
    analyze_algebraic_immunity(tt)
    analyze_linear(tt)
    analyze_differential(tt)
    analyze_patch_irreversibility()


if __name__ == "__main__":
    main()
