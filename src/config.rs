//! Barrister configuration schema parsed from TOML input files.

use crate::rle::{RlePattern, parse_rle};
use crate::toml::{TomlTable, TomlValue, parse_toml};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FilterType {
    Exact,
    Ever,
}

#[derive(Debug, Clone)]
pub struct FilterSpec {
    pub pattern: RlePattern,
    pub filter_type: FilterType,
    pub filter_gen: usize,
    pub filter_pos: (i32, i32),
}

#[derive(Debug, Clone)]
pub struct ForbiddenSpec {
    pub pattern: RlePattern,
    pub forbidden_pos: (i32, i32),
}

#[derive(Debug, Clone)]
pub struct BarristerConfig {
    pub pattern: RlePattern,
    pub pattern_center: (i32, i32),

    pub first_active_range: (usize, usize),
    pub active_window_range: (usize, usize),
    pub min_stable_interval: usize,

    pub max_active_cells: usize,
    pub max_ever_active_cells: usize,
    pub max_changes: usize,
    pub active_bounds: (usize, usize),
    pub ever_active_bounds: (usize, usize),
    pub changes_bounds: (usize, usize),

    pub max_component_active_cells: usize,
    pub max_component_ever_active: usize,
    pub max_component_changes: usize,
    pub component_active_bounds: (usize, usize),
    pub component_ever_active_bounds: (usize, usize),
    pub component_changes_bounds: (usize, usize),

    pub max_cell_active_window: usize,
    pub max_cell_active_streak: usize,
    pub max_cell_stationary_distance: usize,

    pub exempt_existing: bool,
    pub print_summary: bool,
    pub stabilise_results: bool,
    pub minimise_results: bool,
    pub stabilise_results_timeout: f64,
    pub trim_results: bool,
    pub report_oscillators: bool,
    pub report_oscillators_min_period: usize,

    pub filters: Vec<FilterSpec>,
    pub forbiddens: Vec<ForbiddenSpec>,

    pub metasearch: bool,
    pub metasearch_rounds: usize,
    pub meta_first_active_range: Option<(usize, usize)>,
}

fn get_pair_i32(tbl: &TomlTable, key: &str, default: (i32, i32)) -> Result<(i32, i32), String> {
    let Some(v) = tbl.get(key) else {
        return Ok(default);
    };
    let arr = v
        .as_array()
        .ok_or_else(|| format!("'{key}' must be an array [x, y]"))?;
    if arr.len() != 2 {
        return Err(format!("'{key}' must have length 2"));
    }
    let a = arr[0]
        .as_int()
        .ok_or_else(|| format!("'{key}[0]' must be an integer"))? as i32;
    let b = arr[1]
        .as_int()
        .ok_or_else(|| format!("'{key}[1]' must be an integer"))? as i32;
    Ok((a, b))
}

fn get_pair_usize(
    tbl: &TomlTable,
    key: &str,
    default: (usize, usize),
) -> Result<(usize, usize), String> {
    let (a, b) = get_pair_i32(tbl, key, (default.0 as i32, default.1 as i32))?;
    if a < 0 || b < 0 {
        return Err(format!("'{key}' values must be non-negative"));
    }
    Ok((a as usize, b as usize))
}

fn get_usize(tbl: &TomlTable, key: &str, default: usize) -> Result<usize, String> {
    let Some(v) = tbl.get(key) else {
        return Ok(default);
    };
    let n = v
        .as_int()
        .ok_or_else(|| format!("'{key}' must be an integer"))?;
    if n < 0 {
        return Err(format!("'{key}' must be non-negative"));
    }
    Ok(n as usize)
}

fn get_bool(tbl: &TomlTable, key: &str, default: bool) -> Result<bool, String> {
    let Some(v) = tbl.get(key) else {
        return Ok(default);
    };
    v.as_bool()
        .ok_or_else(|| format!("'{key}' must be a boolean"))
}

fn get_f64(tbl: &TomlTable, key: &str, default: f64) -> Result<f64, String> {
    let Some(v) = tbl.get(key) else {
        return Ok(default);
    };
    v.as_float()
        .ok_or_else(|| format!("'{key}' must be a number"))
}

impl BarristerConfig {
    pub fn from_toml_str(input: &str) -> Result<Self, String> {
        let root = parse_toml(input)?;

        let pat_str = root
            .get("pattern")
            .and_then(TomlValue::as_str)
            .ok_or_else(|| "missing required 'pattern' string".to_string())?;
        let pattern = parse_rle(pat_str)?;
        let pattern_center = get_pair_i32(&root, "pattern-center", (0, 0))?;

        let first_active_range = get_pair_usize(&root, "first-active-range", (0, 100))?;
        let active_window_range = get_pair_usize(&root, "active-window-range", (0, 100))?;
        let min_stable_interval = get_usize(&root, "min-stable-interval", 4)?;

        let mut filters = Vec::new();
        if let Some(arr) = root.get("filter").and_then(TomlValue::as_array) {
            for item in arr {
                let ft = item
                    .as_table()
                    .ok_or_else(|| "[[filter]] entry must be a table".to_string())?;
                let rle_s = ft
                    .get("filter")
                    .and_then(TomlValue::as_str)
                    .ok_or_else(|| "[[filter]] missing 'filter' RLE".to_string())?;
                let ftype = match ft.get("filter-type").and_then(TomlValue::as_str) {
                    None | Some("EVER") | Some("ever") => FilterType::Ever,
                    Some("EXACT") | Some("exact") => FilterType::Exact,
                    Some(other) => {
                        return Err(format!("unknown filter-type '{other}' (expected EXACT or EVER)"));
                    }
                };
                let filter_gen = get_usize(ft, "filter-gen", 0)?;
                let filter_pos = get_pair_i32(ft, "filter-pos", (0, 0))?;
                filters.push(FilterSpec {
                    pattern: parse_rle(rle_s)?,
                    filter_type: ftype,
                    filter_gen,
                    filter_pos,
                });
            }
        }

        let mut forbiddens = Vec::new();
        if let Some(arr) = root.get("forbidden").and_then(TomlValue::as_array) {
            for item in arr {
                let ft = item
                    .as_table()
                    .ok_or_else(|| "[[forbidden]] entry must be a table".to_string())?;
                let rle_s = ft
                    .get("forbidden")
                    .and_then(TomlValue::as_str)
                    .ok_or_else(|| "[[forbidden]] missing 'forbidden' RLE".to_string())?;
                let forbidden_pos = get_pair_i32(ft, "forbidden-pos", (0, 0))?;
                forbiddens.push(ForbiddenSpec {
                    pattern: parse_rle(rle_s)?,
                    forbidden_pos,
                });
            }
        }

        let meta_first_active_range = if root.contains_key("meta-first-active-range") {
            Some(get_pair_usize(&root, "meta-first-active-range", (0, 30))?)
        } else {
            None
        };

        Ok(Self {
            pattern,
            pattern_center,
            first_active_range,
            active_window_range,
            min_stable_interval,
            max_active_cells: get_usize(&root, "max-active-cells", 0)?,
            max_ever_active_cells: get_usize(&root, "max-ever-active-cells", 0)?,
            max_changes: get_usize(&root, "max-changes", 0)?,
            active_bounds: get_pair_usize(&root, "active-bounds", (0, 0))?,
            ever_active_bounds: get_pair_usize(&root, "ever-active-bounds", (0, 0))?,
            changes_bounds: get_pair_usize(&root, "changes-bounds", (0, 0))?,
            max_component_active_cells: get_usize(&root, "max-component-active-cells", 0)?,
            max_component_ever_active: get_usize(&root, "max-component-ever-active", 0)?,
            max_component_changes: get_usize(&root, "max-component-changes", 0)?,
            component_active_bounds: get_pair_usize(&root, "component-active-bounds", (0, 0))?,
            component_ever_active_bounds: get_pair_usize(
                &root,
                "component-ever-active-bounds",
                (0, 0),
            )?,
            component_changes_bounds: get_pair_usize(&root, "component-changes-bounds", (0, 0))?,
            max_cell_active_window: get_usize(&root, "max-cell-active-window", 0)?,
            max_cell_active_streak: get_usize(&root, "max-cell-active-streak", 0)?,
            max_cell_stationary_distance: get_usize(&root, "max-cell-stationary-distance", 0)?,
            exempt_existing: get_bool(&root, "exempt-existing", true)?,
            print_summary: get_bool(&root, "print-summary", true)?,
            stabilise_results: get_bool(&root, "stabilise-results", true)?,
            minimise_results: get_bool(&root, "minimise-results", false)?,
            stabilise_results_timeout: get_f64(&root, "stabilise-results-timeout", 3.0)?,
            trim_results: get_bool(&root, "trim-results", true)?,
            report_oscillators: get_bool(&root, "report-oscillators", false)?,
            report_oscillators_min_period: get_usize(&root, "report-oscillators-min-period", 5)?,
            filters,
            forbiddens,
            metasearch: get_bool(&root, "metasearch", false)?,
            metasearch_rounds: get_usize(&root, "metasearch-rounds", 1)?,
            meta_first_active_range,
        })
    }
}
