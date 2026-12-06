use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
use mmx_engine::{RunReport, SimConfig, run};
use mmx_policy::{
    AgentMeta, HybridMaker, PolicyConfig, PpoNet, PpoTrainer, SavedAgent, TrainingConfig,
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

#[derive(Parser, Debug)]
#[command(name = "mmx", about = "Avellaneda–Stoikov + PPO market maker")]
struct Cli {
    /// Path to the TOML config.
    #[arg(long, global = true, default_value = "config/default.toml")]
    config: PathBuf,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand, Debug)]
enum Cmd {
    /// Train the PPO overlay and write weights + config JSON.
    Train {
        #[arg(long)]
        iters: Option<usize>,
        #[arg(long, default_value = "target/ppo.json")]
        out: PathBuf,
        #[arg(long)]
        seed: Option<u64>,
    },
    /// Exhaustive 18-cell evaluation grid.
    Eval {
        #[arg(long)]
        no_rl: bool,
        #[arg(long, default_value_t = 5)]
        seeds: usize,
        #[arg(long, default_value = "target/ppo.json")]
        weights: PathBuf,
        #[arg(long, default_value = "reports/eval.md")]
        out: PathBuf,
    },
    /// One simulation run for one grid cell.
    Sim {
        #[arg(long)]
        cell: usize,
        #[arg(long)]
        seed: u64,
        #[arg(long)]
        no_rl: bool,
        #[arg(long, default_value = "target/ppo.json")]
        weights: PathBuf,
    },
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
struct Config {
    engine: SimConfig,
    policy: PolicyConfig,
    training: TrainingConfig,
}

fn parse_value(raw: &str) -> Result<Value> {
    let s = raw.trim();
    if let Some(inner) = s.strip_prefix('[').and_then(|x| x.strip_suffix(']')) {
        let mut arr = Vec::new();
        for part in inner.split(',') {
            if !part.trim().is_empty() {
                arr.push(parse_value(part)?);
            }
        }
        return Ok(Value::Array(arr));
    }
    if s.starts_with('"') && s.ends_with('"') && s.len() >= 2 {
        return Ok(Value::String(s[1..s.len() - 1].to_string()));
    }
    if s == "true" {
        return Ok(Value::Bool(true));
    }
    if s == "false" {
        return Ok(Value::Bool(false));
    }
    if let Ok(i) = s.parse::<i64>() {
        return Ok(Value::from(i));
    }
    if let Ok(f) = s.parse::<f64>() {
        return Ok(Value::from(f));
    }
    bail!("unsupported TOML value: {s}")
}

/// Tiny TOML subset loader: `[section]`, `key = scalar`, `key = [a, b]`,
/// comments. Enough for config/default.toml and deliberately dependency-free.
fn parse_toml(text: &str) -> Result<Value> {
    let mut root: BTreeMap<String, Map<String, Value>> = BTreeMap::new();
    let mut section = String::new();
    for (lineno, raw) in text.lines().enumerate() {
        let line = raw.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if let Some(inner) = line.strip_prefix('[').and_then(|x| x.strip_suffix(']')) {
            section = inner.trim().to_string();
            root.entry(section.clone()).or_default();
            continue;
        }
        let (key, value) = line
            .split_once('=')
            .with_context(|| format!("line {} is not key = value", lineno + 1))?;
        let obj = root.entry(section.clone()).or_default();
        obj.insert(key.trim().to_string(), parse_value(value)?);
    }
    let mut out = Map::new();
    for (k, v) in root {
        out.insert(k, Value::Object(v));
    }
    Ok(Value::Object(out))
}

fn load_config(path: &Path) -> Result<Config> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("reading config {}", path.display()))?;
    let value = parse_toml(&text)?;
    serde_json::from_value(value).with_context(|| format!("decoding {}", path.display()))
}

fn load_agent(path: &Path) -> Result<Option<SavedAgent>> {
    if !path.exists() {
        return Ok(None);
    }
    let text = std::fs::read_to_string(path)?;
    Ok(Some(serde_json::from_str(&text).with_context(|| {
        format!("decoding weights {}", path.display())
    })?))
}

fn set_cell(cfg: &mut SimConfig, cell: usize) -> (f64, i64, usize) {
    let informed = [0.0, 0.1, 0.3][cell / 6];
    let jump = [1i64, 2, 4][(cell / 2) % 3];
    let rivals = [0usize, 2][cell % 2];
    cfg.informed_mu = informed;
    cfg.jump_scale = jump;
    cfg.rival_makers = rivals;
    (informed, jump, rivals)
}

fn cell_name(informed: f64, jump: i64, rivals: usize) -> String {
    format!("inf={informed:.1} jump={jump} rivals={rivals}")
}

fn run_one(cfg: &SimConfig, seed: u64, maker: &mut dyn mmx_engine::Maker) -> Result<RunReport> {
    run(cfg, seed, maker).map_err(Into::into)
}

fn cmd_train(cfg: Config, iters: Option<usize>, out: PathBuf, seed: Option<u64>) -> Result<()> {
    let mut cfg = cfg;
    if let Some(i) = iters {
        cfg.training.iters = i.max(1);
    }
    if let Some(s) = seed {
        cfg.training.seed = s;
    }
    cfg.policy.validate().map_err(anyhow::Error::msg)?;
    if cfg.policy.max_position != cfg.engine.max_position {
        eprintln!(
            "note: policy.max_position={} engine.max_position={} (engine limit wins)",
            cfg.policy.max_position, cfg.engine.max_position
        );
    }
    let mut trainer = PpoTrainer::new(&cfg.training);
    let mut last_reward = 0i64;
    let mut last_inv = 0i64;
    println!("iter  reward   inv   loss     entropy  kl");
    for it in 0..cfg.training.iters {
        let net = trainer.net();
        let seed_it = cfg.training.seed.wrapping_add(it as u64);
        let mut maker = HybridMaker::training(cfg.policy.clone(), net, seed_it);
        let report = run_one(&cfg.engine, seed_it.wrapping_add(10_000), &mut maker)?;
        let records = maker.end_episode(report.pnl);
        let stats = trainer.train(&records, 0.0, seed_it);
        last_reward = report.pnl;
        last_inv = report.position;
        println!(
            "{:>4}  {:>7}  {:>3}  {:>8.4}  {:>7.4}  {:>6.4}",
            it, report.pnl, report.position, stats.total_loss, stats.entropy, stats.approx_kl
        );
    }
    let saved = SavedAgent {
        policy: cfg.policy.clone(),
        training: cfg.training.clone(),
        weights: trainer.weights(),
        meta: AgentMeta {
            iterations: cfg.training.iters,
            seed: cfg.training.seed,
            final_reward: last_reward,
            note: format!("final inventory {last_inv}; deterministic ChaCha8 PPO"),
        },
    };
    if let Some(parent) = out.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(&out, serde_json::to_vec_pretty(&saved)?)?;
    println!("wrote {}", out.display());
    Ok(())
}

fn cmd_sim(cfg: Config, cell: usize, seed: u64, no_rl: bool, weights: PathBuf) -> Result<()> {
    if cell >= 18 {
        bail!("cell must be 0..17");
    }
    let mut engine = cfg.engine.clone();
    let (informed, jump, rivals) = set_cell(&mut engine, cell);
    let agent = if no_rl { None } else { load_agent(&weights)? };
    let mut maker: Box<dyn mmx_engine::Maker> = match &agent {
        Some(a) => Box::new(HybridMaker::eval(
            a.policy.clone(),
            PpoNet::from_weights(&a.weights).context("bad weights")?,
            seed,
        )),
        None => Box::new(HybridMaker::pure(cfg.policy.clone(), seed)),
    };
    let report = run_one(&engine, seed, maker.as_mut())?;
    println!(
        "cell {cell} ({}), seed {seed}, mode {}",
        cell_name(informed, jump, rivals),
        if agent.is_some() {
            "A–S+PPO"
        } else {
            "A–S"
        }
    );
    println!(
        "fills={} trades={} pos={} cash={} pnl={} max_abs_inv={} mean_abs_inv={:.2}",
        report.num_fills(),
        report.fills.len(),
        report.position,
        report.cash,
        report.pnl,
        report.max_abs_inventory,
        report.mean_abs_inventory()
    );
    let first = report
        .inventory_path
        .iter()
        .take(5)
        .copied()
        .collect::<Vec<_>>();
    let last = report
        .inventory_path
        .iter()
        .rev()
        .take(5)
        .copied()
        .collect::<Vec<_>>();
    println!("inventory head={first:?} tail={last:?}");
    println!(
        "quotes={} clipped={} skips={} max_dd={} killed={} at={:?}",
        report.quotes_placed,
        report.quotes_clipped,
        report.quoting_skips,
        report.max_drawdown,
        report.killed,
        report.kill_step
    );
    Ok(())
}

fn seed_for(cell: usize, s: usize) -> u64 {
    1_013 + (cell as u64) * 7_919 + (s as u64) * 104_729
}

#[derive(Default, Clone, Copy)]
struct CellResult {
    as_sum: f64,
    ppo_sum: f64,
    ppo_n: usize,
}

fn cmd_eval(cfg: Config, no_rl: bool, seeds: usize, weights: PathBuf, out: PathBuf) -> Result<()> {
    let seeds = seeds.max(1);
    let agent = if no_rl { None } else { load_agent(&weights)? };
    if !no_rl && agent.is_none() {
        bail!(
            "{} not found; train first or pass --no-rl",
            weights.display()
        );
    }
    if let Some(a) = &agent {
        a.policy.validate().map_err(anyhow::Error::msg)?;
    }
    let mut rows = Vec::new();
    for cell in 0..18usize {
        let mut engine = cfg.engine.clone();
        let (informed, jump, rivals) = set_cell(&mut engine, cell);
        let mut res = CellResult::default();
        for s in 0..seeds {
            let seed = seed_for(cell, s);
            let mut as_maker = HybridMaker::pure(cfg.policy.clone(), seed);
            let as_run = run_one(&engine, seed, &mut as_maker)?;
            res.as_sum += as_run.pnl as f64;
            if let Some(a) = &agent {
                let mut ppo_maker = HybridMaker::eval(
                    a.policy.clone(),
                    PpoNet::from_weights(&a.weights).context("bad weights")?,
                    seed,
                );
                let ppo_run = run_one(&engine, seed, &mut ppo_maker)?;
                res.ppo_sum += ppo_run.pnl as f64;
                res.ppo_n += 1;
            }
        }
        rows.push((cell, informed, jump, rivals, res));
    }

    let mean_as = rows.iter().map(|r| r.4.as_sum / seeds as f64).sum::<f64>() / 18.0;
    let mean_ppo = if agent.is_some() {
        Some(
            rows.iter()
                .map(|r| r.4.ppo_sum / r.4.ppo_n as f64)
                .sum::<f64>()
                / 18.0,
        )
    } else {
        None
    };

    println!(
        "{:<4} {:<9} {:<5} {:<7} {:>10} {:>10} {:>10}",
        "cell", "informed", "jump", "rivals", "A-S", "A-S+PPO", "delta"
    );
    for (cell, informed, jump, rivals, res) in &rows {
        let as_mean = res.as_sum / seeds as f64;
        let ppo_mean = if res.ppo_n > 0 {
            Some(res.ppo_sum / res.ppo_n as f64)
        } else {
            None
        };
        match ppo_mean {
            Some(p) => println!(
                "{:<4} {:<9.1} {:<5} {:<7} {:>10.1} {:>10.1} {:>+10.1}",
                cell,
                informed,
                jump,
                rivals,
                as_mean,
                p,
                p - as_mean
            ),
            None => println!(
                "{:<4} {:<9.1} {:<5} {:<7} {:>10.1} {:>10} {:>10}",
                cell, informed, jump, rivals, as_mean, "n/a", "n/a"
            ),
        }
    }

    let worst = rows
        .iter()
        .min_by(|a, b| {
            let av = if a.4.ppo_n > 0 {
                a.4.ppo_sum / a.4.ppo_n as f64
            } else {
                a.4.as_sum / seeds as f64
            };
            let bv = if b.4.ppo_n > 0 {
                b.4.ppo_sum / b.4.ppo_n as f64
            } else {
                b.4.as_sum / seeds as f64
            };
            av.total_cmp(&bv)
        })
        .context("no cells")?;
    let worst_as = worst.4.as_sum / seeds as f64;
    let worst_ppo = if worst.4.ppo_n > 0 {
        Some(worst.4.ppo_sum / worst.4.ppo_n as f64)
    } else {
        None
    };
    println!();
    println!("mean A–S: {mean_as:.2} ticks");
    if let Some(p) = mean_ppo {
        println!("mean A–S+PPO: {p:.2} ticks (delta {:+.2})", p - mean_as);
    }
    println!(
        "worst cell: {} (cell {}) A–S {:.2}{}",
        cell_name(worst.1, worst.2, worst.3),
        worst.0,
        worst_as,
        worst_ppo
            .map(|p| format!(", PPO {p:.2}"))
            .unwrap_or_default()
    );

    if let Some(parent) = out.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut md = String::from("# Evaluation grid\n\n");
    md.push_str(&format!(
        "Fixed seeds per cell: {seeds}. Cell = informed rate × jump scale × rival makers. PnL in ticks, 3,000 steps.\n\n"
    ));
    md.push_str("| cell | informed | jump | rivals | A–S | A–S+PPO | delta |\n|---:|---:|---:|---:|---:|---:|---:|\n");
    for (cell, informed, jump, rivals, res) in &rows {
        let as_mean = res.as_sum / seeds as f64;
        let ppo_mean = if res.ppo_n > 0 {
            res.ppo_sum / res.ppo_n as f64
        } else {
            f64::NAN
        };
        if ppo_mean.is_nan() {
            md.push_str(&format!(
                "| {cell} | {informed:.1} | {jump} | {rivals} | {as_mean:.1} | n/a | n/a |\n"
            ));
        } else {
            md.push_str(&format!(
                "| {cell} | {informed:.1} | {jump} | {rivals} | {as_mean:.1} | {ppo_mean:.1} | {:+.1} |\n",
                ppo_mean - as_mean
            ));
        }
    }
    md.push_str(&format!("\nMean A–S: **{mean_as:.2}**. "));
    if let Some(p) = mean_ppo {
        md.push_str(&format!(
            "Mean A–S+PPO: **{p:.2}** (delta {:+.2}). ",
            p - mean_as
        ));
    }
    md.push_str(&format!(
        "Worst cell (by {}): {} (cell {}) with A–S {:.2}",
        if worst_ppo.is_some() {
            "PPO PnL"
        } else {
            "A–S PnL"
        },
        cell_name(worst.1, worst.2, worst.3),
        worst.0,
        worst_as
    ));
    if let Some(p) = worst_ppo {
        md.push_str(&format!(" and A–S+PPO {p:.2}."));
    } else {
        md.push('.');
    }
    md.push('\n');
    std::fs::write(&out, md)?;
    println!("wrote {}", out.display());
    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let cfg = load_config(&cli.config)?;
    match cli.cmd {
        Cmd::Train { iters, out, seed } => cmd_train(cfg, iters, out, seed),
        Cmd::Eval {
            no_rl,
            seeds,
            weights,
            out,
        } => cmd_eval(cfg, no_rl, seeds, weights, out),
        Cmd::Sim {
            cell,
            seed,
            no_rl,
            weights,
        } => cmd_sim(cfg, cell, seed, no_rl, weights),
    }
}
