//! `CryptBarrister` — Cryptanalysis-inspired Barrister catalyst search engine for Conway's Game of Life.
//!
//! Usage:
//!   CryptBarrister <input.toml> [--max-solutions N] [--no-stats]

mod bitgrid;
mod config;
mod ddt;
mod rle;
mod search;
mod stabilise;
mod stable;
mod toml;

use std::env;
use std::fs;
use std::process;

use crate::config::BarristerConfig;
use crate::search::CompiledProblem;
use crate::stabilise::{render_solution_rle, render_summary_rle};

fn print_usage(prog: &str) {
    eprintln!("Usage: {prog} <input.toml> [--max-solutions N] [--max-nodes N] [--early-first] [--no-stabilise] [--stabilise-timeout SECS] [--no-stats]");
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        print_usage(&args[0]);
        process::exit(1);
    }

    let mut input_path: Option<String> = None;
    let mut max_solutions: Option<usize> = None;
    let mut max_nodes: Option<u64> = None;
    let mut early_first = false;
    let mut show_stats = true;
    let mut override_no_stabilise = false;
    let mut override_stab_timeout: Option<f64> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                print_usage(&args[0]);
                return;
            }
            "--no-stats" => {
                show_stats = false;
            }
            "--no-stabilise" => {
                override_no_stabilise = true;
            }
            "--early-first" => {
                early_first = true;
            }
            "--max-nodes" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("Error: --max-nodes requires an integer argument");
                    process::exit(1);
                }
                match args[i].parse::<u64>() {
                    Ok(n) => max_nodes = Some(n),
                    Err(_) => {
                        eprintln!("Error: invalid --max-nodes value '{}'", args[i]);
                        process::exit(1);
                    }
                }
            }
            "--stabilise-timeout" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("Error: --stabilise-timeout requires a float argument");
                    process::exit(1);
                }
                match args[i].parse::<f64>() {
                    Ok(v) => override_stab_timeout = Some(v),
                    Err(_) => {
                        eprintln!("Error: invalid --stabilise-timeout value '{}'", args[i]);
                        process::exit(1);
                    }
                }
            }
            "--max-solutions" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("Error: --max-solutions requires an integer argument");
                    process::exit(1);
                }
                match args[i].parse::<usize>() {
                    Ok(n) => max_solutions = Some(n),
                    Err(_) => {
                        eprintln!("Error: invalid --max-solutions value '{}'", args[i]);
                        process::exit(1);
                    }
                }
            }
            other if other.starts_with('-') => {
                eprintln!("Error: unknown flag '{other}'");
                print_usage(&args[0]);
                process::exit(1);
            }
            path => {
                if input_path.is_some() {
                    eprintln!("Error: multiple input files specified");
                    process::exit(1);
                }
                input_path = Some(path.to_string());
            }
        }
        i += 1;
    }

    let Some(path) = input_path else {
        print_usage(&args[0]);
        process::exit(1);
    };

    let content = match fs::read_to_string(&path) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("Error reading '{path}': {e}");
            process::exit(1);
        }
    };

    let mut config = match BarristerConfig::from_toml_str(&content) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("Config error in '{path}': {e}");
            process::exit(1);
        }
    };
    if override_no_stabilise {
        config.stabilise_results = false;
    }
    if let Some(t) = override_stab_timeout {
        config.stabilise_results_timeout = t;
    }

    let prob = match CompiledProblem::compile(&config) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("Compile error: {e}");
            process::exit(1);
        }
    };

    let (solutions, stats) = crate::stabilise::run_full_pipeline_with_limits(
        &prob,
        max_solutions,
        max_nodes,
        early_first,
    );

    for (idx, sol) in solutions.iter().enumerate() {
        if let Some(p) = sol.oscillator_period {
            println!(
                "# Solution {} (oscillator period={}, first_active={}, pop={}, stabilised={})",
                idx + 1,
                p,
              sol.first_active,
                sol.catalyst_pop,
                sol.is_stabilised
            );
        } else {
            println!(
                "# Solution {} (first_active={}, window={}, pop={}, stabilised={})",
                idx + 1,
                sol.first_active,
                sol.last_active - sol.first_active + 1,
                sol.catalyst_pop,
                sol.is_stabilised
            );
        }
        print!("{}", render_solution_rle(&prob, sol));
    }

    if config.print_summary && !solutions.is_empty() {
        println!("# Summary ({} solutions):", solutions.len());
        print!("{}", render_summary_rle(&prob, &solutions));
    }

    if show_stats {
        eprintln!(
            "[rewinding] solutions={} (raw={}, trimmed={}) | nodes={} | ddt_forced={} | key_rec_prunes={} | still_prunes={} | constraint_prunes={} | time={:.3}s",
            solutions.len(),
            stats.raw_solutions,
            stats.trimmed_duplicates,
            stats.nodes,
            stats.ddt_forced,
            stats.key_recovery_prunes,
            stats.still_life_prunes,
            stats.constraint_prunes,
            stats.elapsed_secs
        );
    }
}

#[cfg(test)]
mod tests;
