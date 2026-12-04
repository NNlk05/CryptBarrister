# CryptBarrister

A cryptanalysis-inspired **Barrister-compatible** catalyst search engine for Conway's Game of Life, written in zero-dependency Rust.

## Build & Run

```bash
make release          # builds optimized native binary ./CryptBarrister
./CryptBarrister inputs/eater1.toml
./CryptBarrister inputs/herschel_catalyst.toml --max-solutions 10
```

Run tests:

```bash
cargo test
```

## Architecture (Cryptanalysis Applied to Catalyst Search)

`CryptBarrister` models a Barrister catalyst search directly as a **related-input differential collision & key-recovery problem** with a constrained key schedule:

1. **Differential State Decomposition ($S^{(t)} = K \oplus \Delta^{(t)}$)**  
   Because the unknown catalyst $K$ satisfies the still-life key schedule $R(K) = K$, any cell outside the active differential cone $\Delta^{(t)}.\text{zoi}()$ automatically satisfies $\Delta^{(t+1)} = 0$ even when $K$ is completely undecided (**neutral-bit isolation**).
2. **O(1) Arc-Consistent Key-Schedule Propagator (`STILL_PROP_LUT`)**  
   A cache-resident $3^9 = 19{,}683$-entry lookup table enforces exact still-life consistency on 9-cell neighborhoods in $O(1)$, paired with unit propagation over `[[forbidden]]` patterns.
3. **Exact 9-Cell Still-Life DDT & Backward Key Recovery**  
   On the active differential boundary, `eval_still_ddt` evaluates all still-life-compatible key completions to deduce forced output differences $\Delta^{(t+1)}$ without branching, and propagates forced key bits backward when stator cells, recovery windows, or exact filters constrain $\Delta^{(t+1)}$.
4. **Outbound Neutral-Bit Still-Life Stabilizer**  
   Like the outbound phase of a hash Rebound Attack, once a partial catalyst passes all Barrister constraints and filters, neutral cells are completed into a verified full still life $R(K) = K$ (optionally minimized via branch-and-bound).

## Supported Barrister Parameters

Supports all input parameters, `[[filter]]` (`EXACT` / `EVER`), `[[forbidden]]`, component/per-cell constraints, `stabilise-results`, `minimise-results`, `trim-results`, `print-summary`, `report-oscillators`, and `metasearch` as specified in [resources/barrister.md](resources/barrister.md).
