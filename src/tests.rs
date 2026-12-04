use crate::bitgrid::{BitGrid, step_life_3val};
use crate::config::BarristerConfig;
use crate::ddt::tables;
use crate::rle::{encode_lifehistory_rle, parse_rle};
use crate::search::CompiledProblem;
use crate::stabilise::{render_solution_rle, run_full_pipeline};
use crate::toml::parse_toml;

#[test]
fn test_toml_and_rle_parsing() {
    let sample = r#"
# Example Barrister config
pattern = '''
x = 5, y = 5, rule = LifeHistory
..A..$
...A.$
.3A..$
.....$
..2B.!
'''
pattern-center = [2, 2]
first-active-range = [1, 10]
active-window-range = [1, 8]
min-stable-interval = 6
max-active-cells = 5
exempt-existing = true
stabilise-results-timeout = 1.5

[[filter]]
filter = '''
x = 2, y = 2, rule = LifeHistory
2C$
2D!
'''
filter-type = "EXACT"
filter-gen = 12
filter-pos = [-1, 3]

[[forbidden]]
forbidden = '''
x = 2, y = 1, rule = LifeHistory
CD!
'''
forbidden-pos = [0, 0]
"#;
    let tbl = parse_toml(sample).expect("toml parse");
    assert!(tbl.contains_key("pattern"));
    let cfg = BarristerConfig::from_toml_str(sample).expect("config parse");
    assert_eq!(cfg.pattern_center, (2, 2));
    assert_eq!(cfg.first_active_range, (1, 10));
    assert_eq!(cfg.active_window_range, (1, 8));
    assert_eq!(cfg.filters.len(), 1);
    assert_eq!(cfg.forbiddens.len(), 1);
    assert_eq!(cfg.filters[0].filter_pos, (-1, 3));
}

#[test]
fn test_bitgrid_life_swar_and_3val() {
    // Glider at (20, 20) moves (+1, +1) in 4 generations
    let mut g = BitGrid::EMPTY;
    for &(x, y) in &[(21, 20), (22, 21), (20, 22), (21, 22), (22, 22)] {
        g.set(x, y);
    }
    let mut cur = g;
    for _ in 0..4 {
        cur = cur.step_life();
    }
    let mut expected = BitGrid::EMPTY;
    for &(x, y) in &[(22, 21), (23, 22), (21, 23), (22, 23), (23, 23)] {
        expected.set(x, y);
    }
    assert_eq!(cur, expected);

    // 3-valued step with all cells known must match exact step_life
    let (on3, known3) = step_life_3val(&g, &BitGrid::FULL);
    assert_eq!(known3, BitGrid::FULL);
    assert_eq!(on3, g.step_life());

    // Eater 1 is a still life
    let mut eater = BitGrid::EMPTY;
    for &(x, y) in &[(50, 50), (51, 50), (50, 51), (52, 51), (52, 52), (52, 53), (53, 53)] {
        eater.set(x, y);
    }
    assert_eq!(eater.step_life(), eater);
}

#[test]
fn test_ddt_and_still_life_lut_exactness() {
    let tbl = tables();
    assert_eq!(tbl.still_keys.len(), 284);

    // Exhaustively verify STILL_PROP_LUT against brute force on a deterministic sample of masks
    for seed in 0u32..500 {
        let k_known = ((seed.wrapping_mul(1103515245) >> 7) & 0x1FF) as u16;
        let k_on = (((seed.wrapping_mul(2654435761)) >> 11) as u16) & k_known;
        let entry = tbl.prop_still_life(k_known, k_on);

        let mut cnt = 0u16;
        let mut fon = 0x1FFu16;
        let mut foff = 0x1FFu16;
        for &k in &tbl.still_keys {
            if (k & k_known) == k_on {
                cnt += 1;
                fon &= k;
                foff &= !k;
            }
        }
        assert_eq!(entry.compat_count, cnt);
        assert_eq!(entry.satisfiable, cnt > 0);
        if cnt > 0 {
            assert_eq!(entry.forced_on, fon);
            assert_eq!(entry.forced_off, foff);
        }
    }

    // Verify eval_still_ddt against brute force
    for dx in [0x001u16, 0x002, 0x007, 0x055, 0x123] {
        for k_known in [0x000u16, 0x01F, 0x181, 0x1FE] {
            let k_on = 0x055 & k_known;
            let res = tbl.eval_still_ddt(k_known, k_on, dx);
            let mut c0 = 0u16;
            let mut c1 = 0u16;
            for &k in &tbl.still_keys {
                if (k & k_known) == k_on {
                    let dy = tbl.f_life[(k ^ dx) as usize] ^ ((k & 1) as u8);
                    if dy == 0 {
                        c0 += 1;
                    } else {
                        c1 += 1;
                    }
                }
            }
            assert_eq!(res.count_dy0, c0);
            assert_eq!(res.count_dy1, c1);
            assert_eq!(res.can_dy0, c0 > 0);
            assert_eq!(res.can_dy1, c1 > 0);
        }
    }
}

#[test]
fn test_discover_eater1_from_barrister_toml() {
    // Glider heading SE into a 4x4 unknown catalyst box (state 2 = B)
    // Exact geometry where Eater 1 eats the glider in 6 ticks!
    let toml_input = r#"
pattern = '''
x = 8, y = 8, rule = LifeHistory
.A......$
..A.....$
3A......$
........$
....4B..$
....4B..$
....4B..$
....4B..!
'''
pattern-center = [0, 0]
first-active-range = [1, 6]
active-window-range = [1, 6]
min-stable-interval = 6
max-active-cells = 8
max-ever-active-cells = 10
stabilise-results = true
minimise-results = true
trim-results = true
print-summary = false
"#;
    let cfg = BarristerConfig::from_toml_str(toml_input).expect("cfg");
    let prob = CompiledProblem::compile(&cfg).expect("compile");
    let (sols, stats) = run_full_pipeline(&prob, None);

    assert!(!sols.is_empty(), "should discover Eater 1! stats={stats:?}");
    assert!(sols.iter().all(|s| s.is_stabilised));
    // Verify Eater 1 (7-cell still life) is among the discovered solutions and eats the glider completely!
    let has_eater1 = sols.iter().any(|s| {
        if s.catalyst_pop != 7 {
            return false;
        }
        let mut st = s.k_on.xor(&prob.init_delta);
        for _ in 0..10 {
            st = st.step_life();
        }
        st == s.k_on
    });
    assert!(has_eater1, "Eater 1 (7-cell glider eater) must be discovered!");
}

#[test]
fn test_forbidden_blocks_eater1() {
    // Same 4x4 box, but forbid Eater 1's nose cell (4,4)=ON & (5,4)=ON & (4,5)=ON & (6,5)=ON
    let toml_input = r#"
pattern = '''
x = 8, y = 8, rule = LifeHistory
.A......$
..A.....$
3A......$
........$
....4B..$
....4B..$
....4B..$
....4B..!
'''
pattern-center = [0, 0]
first-active-range = [1, 6]
active-window-range = [1, 6]
min-stable-interval = 6
max-active-cells = 8
stabilise-results = true
trim-results = true

[[forbidden]]
forbidden = '''
x = 3, y = 2, rule = LifeHistory
2C.$
C.C!
'''
forbidden-pos = [4, 4]
"#;
    let cfg = BarristerConfig::from_toml_str(toml_input).expect("cfg");
    let prob = CompiledProblem::compile(&cfg).expect("compile");
    let (sols, _) = run_full_pipeline(&prob, None);
    for s in &sols {
        // Eater 1 nose (4,4),(5,4),(4,5),(6,5) must NOT all be ON!
        let (ox, oy) = prob.offset;
        let all_on = s.k_on.get((4 + ox) as usize, (4 + oy) as usize)
            && s.k_on.get((5 + ox) as usize, (4 + oy) as usize)
            && s.k_on.get((4 + ox) as usize, (5 + oy) as usize)
            && s.k_on.get((6 + ox) as usize, (5 + oy) as usize);
        assert!(!all_on, "forbidden Eater 1 nose was not excluded!");
    }
}

#[test]
fn test_exact_filter_and_rle_roundtrip() {
    // Glider eaten by Eater 1: at gen 10, the glider's lane at (4,4) has Eater 1 nose ON
    // and (2,2) OFF. Require EXACT filter at gen 10!
    let toml_input = r#"
pattern = '''
x = 8, y = 8, rule = LifeHistory
.A......$
..A.....$
3A......$
........$
....4B..$
....4B..$
....4B..$
....4B..!
'''
pattern-center = [0, 0]
first-active-range = [1, 6]
active-window-range = [1, 6]
min-stable-interval = 5
max-active-cells = 8
stabilise-results = true

[[filter]]
filter = '''
x = 2, y = 2, rule = LifeHistory
2D$
2D!
'''
filter-type = "EXACT"
filter-gen = 10
filter-pos = [1, 1]
"#;
    let cfg = BarristerConfig::from_toml_str(toml_input).expect("cfg");
    let prob = CompiledProblem::compile(&cfg).expect("compile");
    let (sols, _) = run_full_pipeline(&prob, Some(10));
    assert!(!sols.is_empty());
    let fin = &sols[0];
    let rle_out = render_solution_rle(&prob, fin);
    let reparsed = parse_rle(&rle_out).expect("reparse output rle");
    assert!(!reparsed.cells.is_empty());

    // Roundtrip check on encode_lifehistory_rle
    let grid = vec![vec![1, 2, 3], vec![4, 5, 0]];
    let enc = encode_lifehistory_rle(3, 2, &grid);
    let dec = parse_rle(&enc).expect("roundtrip");
    assert_eq!(dec.cells.len(), 5);
}
