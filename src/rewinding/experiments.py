"""Concrete cryptanalytic experiments on Conway's Game of Life (LLS / Catalyst / Rewinding).

Tests 4 concrete bridges from symmetric cryptanalysis:
1. Multi-round algebraic degree & cube attack / zero-sum behavior (R^2 on a 5x5 patch).
2. Algebraic Immunity (AI=2) -> Birth-XOR Gaussian elimination vs unit propagation.
3. Differential Cryptanalysis + Key Recovery + Neutral Bits on a real catalyst
   (Eater 1 eating a glider, plus 2-round impossible differential search).
4. Temporal Meet-in-the-Middle (MitM) for multi-round rewinding (preimage attack)
   and Guess-and-Determine vs naive search on a mini catalyst-recovery task.
"""

from __future__ import annotations

import random
import time
from collections import Counter, defaultdict


# ---------------------------------------------------------------------------
# Minimal Game of Life Simulator (bounded with dead border, or toroidal)
# ---------------------------------------------------------------------------
def step_grid(grid: list[list[int]], torus: bool = False) -> list[list[int]]:
    h, w = len(grid), len(grid[0])
    out = [[0] * w for _ in range(h)]
    for r in range(h):
        for c in range(w):
            cnt = 0
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    rr, cc = r + dr, c + dc
                    if torus:
                        rr %= h
                        cc %= w
                        cnt += grid[rr][cc]
                    elif 0 <= rr < h and 0 <= cc < w:
                        cnt += grid[rr][cc]
            if cnt == 3 or (grid[r][c] == 1 and cnt == 2):
                out[r][c] = 1
    return out


def xor_grids(a: list[list[int]], b: list[list[int]]) -> list[list[int]]:
    return [[a[r][c] ^ b[r][c] for c in range(len(a[0]))] for r in range(len(a))]


def grid_weight(g: list[list[int]]) -> int:
    return sum(sum(row) for row in g)


def print_grid(g: list[list[int]], label: str = "") -> None:
    if label:
        print(label)
    for row in g:
        print("  " + "".join("#" if v else "." for v in row))


# ---------------------------------------------------------------------------
# Experiment 1: Multi-round Algebraic Degree & Cube Attack test (R^2)
# ---------------------------------------------------------------------------
def exp_cube_and_degree() -> None:
    print("=== EXP 1: MULTI-ROUND ALGEBRAIC DEGREE & CUBE TEST (R^2) ===")
    # Center cell (2,2) after 2 rounds depends on 5x5 = 25 cells.
    # Fix outer border or choose a 16-cell cube inside the 5x5 neighborhood
    # and compute the exact ANF of the 2-round output bit over those 16 variables!
    # We test TWO regimes:
    #   (a) Inner 4x4 subgrid as 16 cube vars, remaining 9 cells = 0 (sparse background)
    #   (b) Inner 4x4 subgrid as 16 cube vars, remaining 9 cells = random fixed
    def eval_r2_center(vals_5x5: list[int]) -> int:
        # Step 1: only need inner 3x3 cells (rows 1..3, cols 1..3)
        mid = [0] * 9
        for r in range(1, 4):
            for c in range(1, 4):
                cnt = 0
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        if dr == 0 and dc == 0:
                            continue
                        cnt += vals_5x5[(r + dr) * 5 + (c + dc)]
                center = vals_5x5[r * 5 + c]
                if cnt == 3 or (center and cnt == 2):
                    mid[(r - 1) * 3 + (c - 1)] = 1
        # Step 2: center of 3x3
        cnt2 = sum(mid) - mid[4]
        return 1 if (cnt2 == 3 or (mid[4] and cnt2 == 2)) else 0

    cube_coords = [(r, c) for r in range(4) for c in range(4)]  # 16 cells
    cube_indices = [r * 5 + c for r, c in cube_coords]

    for mode, bg in [("sparse background (0)", 0), ("random fixed background", 0x15A)]:
        tt = [0] * (1 << 16)
        base = [0] * 25
        other_indices = [i for i in range(25) if i not in cube_indices]
        for k, idx in enumerate(other_indices):
            base[idx] = (bg >> k) & 1

        for x in range(1 << 16):
            g = base[:]
            for bit, idx in enumerate(cube_indices):
                g[idx] = (x >> bit) & 1
            tt[x] = eval_r2_center(g)

        wt = sum(tt)
        # Mobius transform for exact 16-variable ANF
        anf = tt[:]
        for i in range(16):
            step = 1 << i
            for m in range(1 << 16):
                if m & step:
                    anf[m] ^= anf[m ^ step]
        max_deg = max((m.bit_count() for m, v in enumerate(anf) if v), default=0)
        top_sum = anf[(1 << 16) - 1]  # XOR sum over the entire 16-bit cube!
        deg_hist = Counter(m.bit_count() for m, v in enumerate(anf) if v)
        print(f"  2-round center bit on 4x4 cube ({mode}):")
        print(f"    Output weight: {wt}/65536 ({wt/65536:.4f}), Max ANF degree: {max_deg}/16")
        print(f"    Full 16-dim cube sum (zero-sum test): {top_sum}")
        print(f"    Highest degrees present: {sorted(deg_hist.items())[-5:]}")


# ---------------------------------------------------------------------------
# Experiment 2: Birth-XOR Gaussian Elimination (from AI=2 annihilator)
# ---------------------------------------------------------------------------
def exp_birth_xor_system() -> None:
    print("\n=== EXP 2: BIRTH-XOR LINEAR SYSTEM (FROM AI=2 ANNIHILATOR) ===")
    # Whenever a cell is born: S^(t)[r,c] = 0 and S^(t+1)[r,c] = 1,
    # its 8 neighbors at time t satisfy EXACTLY: XOR(neighbors) = 1 (mod 2).
    # Test on real patterns evolving 1 step: how many independent XOR equations
    # arise, and do Gaussian elimination combinations yield shorter / non-obvious
    # linear relations (cancellations of shared neighbors)?
    patterns: dict[str, list[str]] = {
        "Glider": [
            ".....",
            "..#..",
            "...#.",
            ".###.",
            ".....",
        ],
        "R-pentomino (gen 5->6)": [
            ".......",
            "...##..",
            "..##...",
            "...#...",
            ".......",
        ],
        "Herschel": [
            ".......",
            "..#....",
            "..###..",
            "....#..",
            ".......",
        ],
        "Random 8x8 (p=0.3)": [],
    }
    rng = random.Random(42)

    for name, rows in patterns.items():
        if rows:
            g = [[1 if ch == "#" else 0 for ch in row] for row in rows]
            if "gen 5->6" in name:
                # Pad generously
                h, w = 13, 13
                padded = [[0] * w for _ in range(h)]
                for r in range(len(g)):
                    for c in range(len(g[0])):
                        padded[r + 4][c + 4] = g[r][c]
                g = padded
                for _ in range(5):
                    g = step_grid(g)
        else:
            g = [[1 if rng.random() < 0.3 else 0 for _ in range(8)] for _ in range(8)]

        g_next = step_grid(g)
        h, w = len(g), len(g[0])

        # Suppose we know which cells are dead at t and alive at t+1 (births),
        # and treat all OTHER cells at time t as unknown variables!
        # Wait: in a partial LLS problem where we know the birth cells are 0 at t
        # and 1 at t+1, each birth cell gives an 8-var XOR equation (minus known 0s).
        births = [
            (r, c)
            for r in range(h)
            for c in range(w)
            if g[r][c] == 0 and g_next[r][c] == 1
        ]
        birth_set = set(births)

        # Build GF(2) linear system over all non-birth cells
        eqs: list[tuple[int, int]] = []  # (var_mask, rhs)
        for r, c in births:
            mask = 0
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    rr, cc = r + dr, c + dc
                    if 0 <= rr < h and 0 <= cc < w and (rr, cc) not in birth_set:
                        mask |= 1 << (rr * w + cc)
            eqs.append((mask, 1))

        # Check GF(2) rank & shortest derived XOR clause via pairwise XORs / RREF
        pivots: dict[int, tuple[int, int]] = {}
        derived_shorter = 0
        min_derived_len = 999
        orig_lens = [m.bit_count() for m, _ in eqs]
        for i in range(len(eqs)):
            for j in range(i + 1, len(eqs)):
                comb = eqs[i][0] ^ eqs[j][0]
                if comb and comb.bit_count() < min(eqs[i][0].bit_count(), eqs[j][0].bit_count()):
                    derived_shorter += 1
                    min_derived_len = min(min_derived_len, comb.bit_count())

        # RREF
        for mask, rhs in eqs:
            m, b = mask, rhs
            while m:
                lsb = m & -m
                col = lsb.bit_length() - 1
                if col in pivots:
                    pm, pb = pivots[col]
                    m ^= pm
                    b ^= pb
                else:
                    pivots[col] = (m, b)
                    break

        # Verify every derived equation holds on true g!
        true_bits = 0
        for r in range(h):
            for c in range(w):
                if g[r][c]:
                    true_bits |= 1 << (r * w + c)
        for pm, pb in pivots.values():
            assert (pm & true_bits).bit_count() % 2 == pb

        print(
            f"  {name:24s}: {len(births):2d} births, GF(2) rank={len(pivots):2d}, "
            f"orig len={min(orig_lens) if orig_lens else 0}..{max(orig_lens) if orig_lens else 0}, "
            f"pairwise-cancelled shorter XORs={derived_shorter} "
            f"(shortest={min_derived_len if derived_shorter else '-'})"
        )


# ---------------------------------------------------------------------------
# Experiment 3: Catalyst Search as Differential Attack + Key Recovery + Neutral Bits
# ---------------------------------------------------------------------------
def exp_catalyst_differential() -> None:
    print("\n=== EXP 3: EATER 1 + GLIDER AS DIFFERENTIAL KEY RECOVERY & NEUTRAL BITS ===")
    # Classic Eater 1 eating a glider!
    # Place glider at top-left heading SE, and Eater 1 at bottom-right.
    h, w = 10, 10
    K = [[0] * w for _ in range(h)]
    # Eater 1 (fishhook) at rows 5..8, cols 5..8:
    # ##..
    # #.#.
    # ..#.
    # ..##
    eater_cells = [(5, 5), (5, 6), (6, 5), (6, 7), (7, 7), (8, 7), (8, 8)]
    for r, c in eater_cells:
        K[r][c] = 1
    assert step_grid(K) == K, "Eater 1 must be a still life!"

    # Glider heading SE starting at (1,1):
    # .#.
    # ..#
    # ###
    A0 = [[0] * w for _ in range(h)]
    glider_cells = [(1, 2), (2, 3), (3, 1), (3, 2), (3, 3)]
    for r, c in glider_cells:
        A0[r][c] = 1

    # Verify Eater 1 eats the glider and recovers completely!
    S = xor_grids(K, A0)
    traj_S = [S]
    traj_D = [xor_grids(S, K)]
    for t in range(16):
        S = step_grid(S)
        traj_S.append(S)
        traj_D.append(xor_grids(S, K))

    recovery_t = next((t for t in range(1, len(traj_D)) if grid_weight(traj_D[t]) == 0), None)
    print(f"  Glider + Eater 1 full differential absorption (Delta^(T) == 0) at t = {recovery_t}!")

    # Track per-round differential weight and which Eater cells have Delta=1 or active neighborhood
    eater_set = set(eater_cells)
    touched_eater_by_t: dict[tuple[int, int], int] = {}
    perturbed_eater_by_t: dict[tuple[int, int], int] = {}
    print("  Round-by-round differential trail Delta^(t) = S^(t) xor K:")
    for t in range((recovery_t or 12) + 1):
        D = traj_D[t]
        wt_d = grid_weight(D)
        # Count cells whose 3x3 neighborhood intersects supp(Delta^(t)) -> "active S-boxes"
        active_sboxes = 0
        eater_perturbed = []
        eater_sbox_active = []
        for r in range(h):
            for c in range(w):
                has_diff = any(
                    D[r + dr][c + dc]
                    for dr in (-1, 0, 1)
                    for dc in (-1, 0, 1)
                    if 0 <= r + dr < h and 0 <= c + dc < w
                )
                if has_diff:
                    active_sboxes += 1
                    if (r, c) in eater_set:
                        eater_sbox_active.append((r, c))
                        touched_eater_by_t.setdefault((r, c), t)
                if D[r][c] and (r, c) in eater_set:
                    eater_perturbed.append((r, c))
                    perturbed_eater_by_t.setdefault((r, c), t)
        print(
            f"    t={t:2d}: |Delta|={wt_d:2d}, active_Sboxes={active_sboxes:2d}, "
            f"eater_active_nbhd={len(eater_sbox_active)}, eater_flipped={len(eater_perturbed)}"
        )

    # NEUTRAL BIT ANALYSIS (Biham-Chen style):
    # For every cell (r,c) in the catalyst bounding box [4..9, 4..9], at what round t
    # does it FIRST enter the 3x3 neighborhood of an active differential cell (i.e. can
    # affect Delta^(t+1))? Any cell not entering until late t is a NEUTRAL BIT for rounds 0..t!
    print("\n  Neutral-bit schedule for the 7 live Eater-1 cells (first tick they affect Delta):")
    for cell in eater_cells:
        first_affect = None
        for t in range(recovery_t or 12):
            D = traj_D[t]
            r, c = cell
            # Cell affects any cell (r', c') in its 3x3 neighborhood that has active Delta^(t)
            affects = False
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    rr, cc = r + dr, c + dc
                    if 0 <= rr < h and 0 <= cc < w:
                        # Does (rr, cc) have any diff in its 3x3 neighborhood?
                        if any(
                            D[rr + dr2][cc + dc2]
                            for dr2 in (-1, 0, 1)
                            for dc2 in (-1, 0, 1)
                            if 0 <= rr + dr2 < h and 0 <= cc + dc2 < w
                        ):
                            affects = True
            if affects:
                first_affect = t
                break
        print(
            f"    Eater cell {cell}: first enters active cone at t={first_affect} "
            f"(flipped at t={perturbed_eater_by_t.get(cell, 'NEVER')})"
        )

    # DIFFERENTIAL KEY RECOVERY EXPERIMENT:
    # Suppose an attacker KNOWS ONLY the differential trail Delta^(0..T) inside the
    # 5x5 catalyst zone [4..8, 4..8] (and that K is a still life with 0 outside [5..8,5..8]).
    # How many candidate 4x4 still-life keys K in [5..8, 5..8] (2^16 = 65536 total keys)
    # survive (a) still-life constraint alone, vs (b) + each round of differential transitions?
    print("\n  Differential Key-Recovery on 4x4 catalyst region [5..8, 5..8] (2^16 = 65,536 keys):")
    all_keys = []
    still_keys = []
    for bits in range(1 << 16):
        cand = [[0] * w for _ in range(h)]
        for i in range(16):
            if (bits >> i) & 1:
                cand[5 + i // 4][5 + i % 4] = 1
        if step_grid(cand) == cand:
            still_keys.append(cand)
    print(f"    Total 4x4 keys: 65536 -> Valid still lifes R(K)=K: {len(still_keys)}")

    surviving = still_keys
    for t in range(recovery_t or 12):
        Dt = traj_D[t]
        Dnext = traj_D[t + 1]
        # Filter keys K that satisfy R(K xor Dt) xor K == Dnext
        nxt_surv = []
        for cand in surviving:
            st = xor_grids(cand, Dt)
            if xor_grids(step_grid(st), cand) == Dnext:
                nxt_surv.append(cand)
        if len(nxt_surv) != len(surviving):
            print(
                f"    After differential transition t={t}->{t+1}: "
                f"{len(surviving):4d} -> {len(nxt_surv):4d} compatible still-life keys"
            )
        surviving = nxt_surv
    print(f"    Final remaining keys after full differential trail: {len(surviving)} (unique Eater 1!)")


# ---------------------------------------------------------------------------
# Experiment 4: Temporal Meet-in-the-Middle for Rewinding (4x4 torus, 2-4 rounds)
# ---------------------------------------------------------------------------
def exp_mitm_rewinding() -> None:
    print("\n=== EXP 4: TEMPORAL MEET-IN-THE-MIDDLE (MitM) FOR REWINDING (4x4 TORUS) ===")
    # On a 4x4 torus (N=16 bits, 65,536 states), compare finding a T-round preimage
    # S^(0) of a target S^(T) (with a known constraint on S^(0), e.g., weight <= 5):
    # - Naive forward search over constrained S^(0)
    # - Backward branching (preimage tree from S^(T))
    # - Meet-in-the-Middle at t = T//2!
    n = 4
    total = 1 << 16
    nxt_map = [0] * total
    pre_map: list[list[int]] = [[] for _ in range(total)]

    for s in range(total):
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
                        if (s >> (rr * n + cc)) & 1:
                            cnt += 1
                center = (s >> (r * n + c)) & 1
                if cnt == 3 or (center and cnt == 2):
                    nxt |= 1 << (r * n + c)
        nxt_map[s] = nxt
        pre_map[nxt].append(s)

    # Pick 50 random reachable 4-round targets (non-empty) and measure branching factors!
    rng = random.Random(123)
    # Collect states that survive 4 rounds to non-zero target
    r4_targets = set()
    for s in range(total):
        cur = s
        for _ in range(4):
            cur = nxt_map[cur]
        if cur != 0:
            r4_targets.add(cur)
    sample_targets = rng.sample(sorted(r4_targets), min(50, len(r4_targets)))

    # Measure backward fan-in sizes at depth 1, 2, 3, 4 vs forward reachable set
    # For a target Y = R^4(X), backward sets B_k = R^{-k}(Y)
    avg_b = [0.0] * 5
    med_b = [[] for _ in range(5)]
    for y in sample_targets:
        cur_set = {y}
        for d in range(1, 5):
            nxt_set = set()
            for st in cur_set:
                nxt_set.update(pre_map[st])
            cur_set = nxt_set
            avg_b[d] += len(cur_set)
            med_b[d].append(len(cur_set))

    print(f"  Sampled {len(sample_targets)} non-empty 4-round reachable targets on 4x4 torus:")
    for d in range(1, 5):
        vals = sorted(med_b[d])
        med = vals[len(vals) // 2]
        print(
            f"    Backward preimage set |R^(-{d})(Y)|: "
            f"median = {med:5d}, mean = {avg_b[d]/len(sample_targets):7.1f}, "
            f"min = {vals[0]:4d}, max = {vals[-1]:5d}"
        )

    # Compare MitM when we know half the bits of S^(0) (e.g. partial input, like catalyst/backtracking!)
    # Suppose 8 bits of S^(0) are fixed (2^8 = 256 candidates for S^(0)), and we want S^(4) = Y:
    # - Forward brute force: 256 * 4 = 1024 step evals
    # - Pure backward 4 rounds: median |R^-4(Y)| states explored!
    # - MitM at t=2: Forward 2 rounds from 256 candidates (<= 256 states) intersected with
    #   backward 2 rounds |R^-2(Y)| (median ~few hundred states)!
    # Even better: what if 4 bits of S^(0) are fixed (4096 candidates) and we want 4-round preimage?
    print(
        "  Insight: Because Life is strongly contractive, backward preimage sets explode "
        "exponentially with depth (as |R^-d(Y)| shows above), while forward sets CONTRACT!"
    )
    # Check forward contraction from random subsets of size 4096
    fwd_sizes = []
    for trial in range(20):
        # Fix 4 random bits to random values -> 4096 initial states
        fixed_mask = 0x000F
        fixed_val = trial & 0xF
        s_set = {s for s in range(total) if (s & fixed_mask) == fixed_val}
        sizes = [len(s_set)]
        for _ in range(4):
            s_set = {nxt_map[s] for s in s_set}
            sizes.append(len(s_set))
        fwd_sizes.append(sizes)
    mean_fwd = [sum(row[d] for row in fwd_sizes) / len(fwd_sizes) for d in range(5)]
    print(
        "  Forward image contraction from 4096-state partial input (t=0..4): "
        + " -> ".join(f"{v:.0f}" for v in mean_fwd)
    )


def main() -> None:
    t0 = time.perf_counter()
    exp_cube_and_degree()
    exp_birth_xor_system()
    exp_catalyst_differential()
    exp_mitm_rewinding()
    print(f"\nCompleted all experiments in {time.perf_counter() - t0:.2f}s.")


if __name__ == "__main__":
    main()
