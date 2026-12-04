"""Focused follow-up checks:
1. Impossible differentials across 2 adjacent cells under still-life catalyst K.
2. Basin-weighted vs uniform backward preimage explosion on 4x4 torus (MitM analysis).
3. Micro-benchmark: Neutral-bit / Active-cone Guess-and-Determine vs naive search
   for discovering Eater 1 (and all 4x4 glider-eating catalysts) in a 4x4 catalyst box.
"""

from __future__ import annotations

import random
import time
from collections import Counter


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


# ---------------------------------------------------------------------------
# Check 1: Joint 2-cell Impossible Differentials (3x4 patch -> 2 adjacent outputs)
# ---------------------------------------------------------------------------
def check_2cell_impossible_diffs() -> None:
    print("=== CHECK 1: 2-CELL IMPOSSIBLE DIFFERENTIALS (3x4 INPUT -> 1x2 OUTPUT) ===")
    # 3 rows x 4 cols = 12 input bits; two center cells are (1,1) and (1,2).
    # Precompute f(K) for the two center cells across all 2^12 = 4096 keys K.
    # Also filter to still-life-compatible keys: f_0(K) == K[1,1] and f_1(K) == K[1,2].
    def eval_two(bits: int) -> tuple[int, int]:
        # index = r*4 + c
        # cell0 = (1,1) -> idx 5, neighbors: 0,1,2,4,6,8,9,10
        # cell1 = (1,2) -> idx 6, neighbors: 1,2,3,5,7,9,10,11
        c0 = (bits >> 5) & 1
        c1 = (bits >> 6) & 1
        n0 = (bits & 0b0111_0101_0111).bit_count()
        n1 = (bits & 0b1110_1010_1110).bit_count()
        y0 = 1 if (n0 == 3 or (c0 and n0 == 2)) else 0
        y1 = 1 if (n1 == 3 or (c1 and n1 == 2)) else 0
        return y0, y1

    outs = [eval_two(k) for k in range(4096)]
    still_keys = [
        k for k in range(4096)
        if outs[k][0] == ((k >> 5) & 1) and outs[k][1] == ((k >> 6) & 1)
    ]
    print(f"  Valid still-life 3x4 local keys: {len(still_keys)} / 4096 ({len(still_keys)/4096:.4f})")

    # Check all low-weight input differences dx (weight 1..3) for impossible 2-bit outputs (dy0, dy1)
    impossible_general = 0
    impossible_still = 0
    total_checked = 0
    examples = []
    for dx in range(1, 4096):
        if dx.bit_count() > 3:
            continue
        # Only count dx that touches BOTH neighborhoods (non-trivial joint diff)
        if not (dx & 0b0111_0111_0111) or not (dx & 0b1110_1110_1110):
            continue
        total_checked += 1
        seen_gen = set()
        for k in range(4096):
            y_a = outs[k]
            y_b = outs[k ^ dx]
            seen_gen.add((y_a[0] ^ y_b[0], y_a[1] ^ y_b[1]))
            if len(seen_gen) == 4:
                break
        if len(seen_gen) < 4:
            impossible_general += 1

        seen_still = set()
        for k in still_keys:
            y_a = outs[k]
            y_b = outs[k ^ dx]
            seen_still.add((y_a[0] ^ y_b[0], y_a[1] ^ y_b[1]))
            if len(seen_still) == 4:
                break
        if len(seen_still) < 4:
            impossible_still += 1
            if len(examples) < 5:
                missing = {(0, 0), (0, 1), (1, 0), (1, 1)} - seen_still
                examples.append((dx, dx.bit_count(), sorted(missing)))

    print(
        f"  Checked {total_checked} joint diffs (wt <= 3): "
        f"{impossible_general} have impossible outputs (general K), "
        f"{impossible_still} have impossible outputs (still-life K)"
    )
    for dx, wt, miss in examples:
        coords = [(i // 4, i % 4) for i in range(12) if (dx >> i) & 1]
        print(f"    Example (wt={wt}) dx at {coords}: IMPOSSIBLE (dy0, dy1) = {miss}")


# ---------------------------------------------------------------------------
# Check 2: Basin-weighted vs Uniform Rewinding Preimage Growth (4x4 torus)
# ---------------------------------------------------------------------------
def check_basin_weighted_rewinding() -> None:
    print("\n=== CHECK 2: BASIN-WEIGHTED VS UNIFORM BACKWARD PREIMAGE GROWTH (4x4 TORUS) ===")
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

    # Sample 100 targets Y = R^4(X) by picking random X (basin-weighted, realistic rewinding!)
    rng = random.Random(7)
    xs = [rng.randrange(total) for _ in range(200)]
    nonempty_ys = []
    empty_count = 0
    for x in xs:
        y = x
        for _ in range(4):
            y = nxt_map[y]
        if y == 0:
            empty_count += 1
        else:
            nonempty_ys.append(y)
    print(f"  From 200 random X: {empty_count} died to 0 by t=4, {len(nonempty_ys)} survived non-empty.")

    for d in range(1, 5):
        sizes = []
        for y in nonempty_ys:
            cur = {y}
            for _ in range(d):
                nxt = set()
                for st in cur:
                    nxt.update(pre_map[st])
                cur = nxt
            sizes.append(len(cur))
        sizes.sort()
        med = sizes[len(sizes) // 2]
        mean = sum(sizes) / len(sizes)
        print(
            f"    Basin-weighted non-empty |R^(-{d})(Y)|: "
            f"median={med:5d}, mean={mean:7.1f}, max={sizes[-1]:5d}"
        )


# ---------------------------------------------------------------------------
# Check 3: Guess-and-Determine (Active-Cone / Neutral-Bit Ordering) Catalyst Search
# ---------------------------------------------------------------------------
def check_catalyst_search_benchmark() -> None:
    print("\n=== CHECK 3: CATALYST SEARCH BENCHMARK (NAIVE VS ACTIVE-CONE GUESS-AND-DETERMINE) ===")
    # Task: Find ALL 4x4 still-life catalysts in box [5..8, 5..8] of a 10x10 grid
    # that absorb a glider starting at (1,1) within T=10 ticks (Delta^(10) == 0,
    # and the catalyst actually interacts with the glider, i.e., K != 0).
    h, w = 10, 10
    T = 10
    A0 = [[0] * w for _ in range(h)]
    for r, c in [(1, 2), (2, 3), (3, 1), (3, 2), (3, 3)]:
        A0[r][c] = 1

    # Free glider trajectory (when K = 0)
    free_traj = [A0]
    for _ in range(T):
        free_traj.append(step_grid(free_traj[-1]))

    # Baseline 1: Brute-force all 2^16 catalyst assignments
    t0 = time.perf_counter()
    sols_brute = []
    evals_brute = 0
    for bits in range(1, 1 << 16):
        K = [[0] * w for _ in range(h)]
        for i in range(16):
            if (bits >> i) & 1:
                K[5 + i // 4][5 + i % 4] = 1
        evals_brute += 1
        if step_grid(K) != K:
            continue
        S = [[K[r][c] ^ A0[r][c] for c in range(w)] for r in range(h)]
        for _ in range(T):
            S = step_grid(S)
        if S == K:
            sols_brute.append(bits)
    dt_brute = time.perf_counter() - t0
    print(f"  1. Naive brute force: {evals_brute} nodes, {len(sols_brute)} solutions, {dt_brute*1000:.1f} ms")

    # Baseline 2: Row-major backtracking with incremental local still-life checking ONLY
    # (standard spatial backtracking without active-cone / neutral-bit awareness)
    # A cell (r,c) in [4..9, 4..9] is fully determined once all its 3x3 neighbors in [5..8,5..8] are assigned.
    def run_backtrack(var_order: list[tuple[int, int]], use_early_interaction_check: bool) -> tuple[int, list[int], float]:
        t_start = time.perf_counter()
        # Grid values: -1 unknown, 0 dead, 1 alive. Outside [5..8,5..8] is fixed 0.
        K = [[0] * w for _ in range(h)]
        for r in range(5, 9):
            for c in range(5, 9):
                K[r][c] = -1

        # Precompute for each step idx in 0..15 which cells' 3x3 neighborhoods become complete
        assigned_so_far: set[tuple[int, int]] = set()
        checks_at_step: list[list[tuple[int, int]]] = [[] for _ in range(16)]
        checked_cells: set[tuple[int, int]] = set()
        for step_idx, cell in enumerate(var_order):
            assigned_so_far.add(cell)
            for r in range(4, 10):
                for c in range(4, 10):
                    if (r, c) in checked_cells:
                        continue
                    # All unknown vars in [5..8,5..8] within 3x3 of (r,c) must be in assigned_so_far
                    complete = True
                    for dr in (-1, 0, 1):
                        for dc in (-1, 0, 1):
                            rr, cc = r + dr, c + dc
                            if 5 <= rr <= 8 and 5 <= cc <= 8 and (rr, cc) not in assigned_so_far:
                                complete = False
                                break
                        if not complete:
                            break
                    if complete:
                        checked_cells.add((r, c))
                        checks_at_step[step_idx].append((r, c))

        # For active-cone Guess-and-Determine: using three-valued propagation (0, 1, -1=unknown)
        # we can simulate S^(0..T) with UNKNOWN cells! Whenever a cell at t=T becomes KNOWN and
        # disagrees with KNOWN K (or whenever the glider escapes past row 8 / col 8 without dying),
        # PRUNE IMMEDIATELY!
        nodes = 0
        sols: list[int] = []

        def check_partial_sim() -> bool:
            # Propagate 3-valued Game of Life from t=0..T!
            # Only cells touched by unknown K become unknown. Neutral bits stay outside!
            S = [[0 if K[r][c] == 0 else (1 if K[r][c] == 1 else -1) for c in range(w)] for r in range(h)]
            for r in range(h):
                for c in range(w):
                    if A0[r][c]:
                        # A0 is disjoint from [5..8, 5..8]
                        S[r][c] = 1
            for _t in range(T):
                nxt = [[0] * w for _ in range(h)]
                for r in range(h):
                    for c in range(w):
                        min_n = 0
                        max_n = 0
                        for dr in (-1, 0, 1):
                            for dc in (-1, 0, 1):
                                if dr == 0 and dc == 0:
                                    continue
                                rr, cc = r + dr, c + dc
                                if 0 <= rr < h and 0 <= cc < w:
                                    v = S[rr][cc]
                                    if v == 1:
                                        min_n += 1
                                        max_n += 1
                                    elif v == -1:
                                        max_n += 1
                        cen = S[r][c]
                        if min_n > 3 or max_n < 2 or (max_n == 2 and cen == 0):
                            nxt[r][c] = 0
                        elif min_n == 3 and max_n == 3:
                            nxt[r][c] = 1
                        elif min_n == 2 and max_n == 3 and cen == 1:
                            nxt[r][c] = 1
                        else:
                            nxt[r][c] = -1
                S = nxt
            # Check consistency at t=T: every KNOWN S[r][c] must match KNOWN K[r][c]!
            for r in range(h):
                for c in range(w):
                    if S[r][c] != -1 and K[r][c] != -1 and S[r][c] != K[r][c]:
                        return False
            return True

        def dfs(idx: int) -> None:
            nonlocal nodes
            nodes += 1
            if idx == 16:
                bits = 0
                for i in range(16):
                    if K[5 + i // 4][5 + i % 4] == 1:
                        bits |= 1 << i
                if bits == 0:
                    return
                S = [[K[r][c] ^ A0[r][c] for c in range(w)] for r in range(h)]
                for _ in range(T):
                    S = step_grid(S)
                if S == K:
                    sols.append(bits)
                return

            r, c = var_order[idx]
            for val in (0, 1):
                K[r][c] = val
                ok = True
                # Local still-life check on newly completed neighborhoods
                for cr, cc in checks_at_step[idx]:
                    cnt = 0
                    for dr in (-1, 0, 1):
                        for dc in (-1, 0, 1):
                            if dr == 0 and dc == 0:
                                continue
                            rr, cc2 = cr + dr, cc + dc
                            if 0 <= rr < h and 0 <= cc2 < w:
                                cnt += K[rr][cc2]
                    cen = K[cr][cc]
                    nxt_v = 1 if (cnt == 3 or (cen and cnt == 2)) else 0
                    if nxt_v != cen:
                        ok = False
                        break
                if ok and use_early_interaction_check and idx in (3, 6, 9, 12):
                    if not check_partial_sim():
                        ok = False
                if ok:
                    dfs(idx + 1)
            K[r][c] = -1

        dfs(0)
        return nodes, sorted(sols), time.perf_counter() - t_start

    # Order A: Row-major (standard naive ordering)
    row_major = [(r, c) for r in range(5, 9) for c in range(5, 9)]
    n_rm, s_rm, dt_rm = run_backtrack(row_major, use_early_interaction_check=False)
    print(f"  2. Row-major still-life backtrack:         {n_rm:5d} nodes, {len(s_rm)} solutions, {dt_rm*1000:.1f} ms")

    # Order B: Reverse row-major (guessing neutral tail bits FIRST - worst case!)
    rev_major = list(reversed(row_major))
    n_rev, s_rev, dt_rev = run_backtrack(rev_major, use_early_interaction_check=True)
    print(f"  3. Tail-first + 3-val partial sim:         {n_rev:5d} nodes, {len(s_rev)} solutions, {dt_rev*1000:.1f} ms")

    # Order C: Active-cone / Guess-and-Determine order (closest to glider nose FIRST,
    # keeping neutral tail bits LAST so 3-valued differential propagation prunes early!)
    cone_order = sorted(row_major, key=lambda rc: (rc[0] + rc[1], max(rc[0], rc[1])))
    n_cone, s_cone, dt_cone = run_backtrack(cone_order, use_early_interaction_check=True)
    print(f"  4. Active-cone Guess-and-Determine + 3val: {n_cone:5d} nodes, {len(s_cone)} solutions, {dt_cone*1000:.1f} ms")
    assert s_rm == sols_brute == s_rev == s_cone
    print(f"  All 4 methods found identical {len(sols_brute)} catalyst solutions!")
    for idx, bits in enumerate(sols_brute):
        print(f"    Solution {idx+1} (4x4 box):")
        for r in range(4):
            print("      " + "".join("#" if (bits >> (r * 4 + c)) & 1 else "." for c in range(4)))


def main() -> None:
    check_2cell_impossible_diffs()
    check_basin_weighted_rewinding()
    check_catalyst_search_benchmark()


if __name__ == "__main__":
    main()
