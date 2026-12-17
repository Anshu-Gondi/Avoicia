use avoicia_packs::{PackError, Result, default_model_sources, default_product_state_dir};
use std::env;
use std::fs;
use std::path::PathBuf;
use std::process;

#[cfg(all(not(target_arch = "wasm32"), feature = "native-integrity"))]
use avoicia_packs::{
    activate_product_license, deactivate_product_machine, recover_product_binding,
    verify_product_startup,
};

fn take_arg(args: &[String], i: &mut usize, flag: &str) -> std::result::Result<String, PackError> {
    *i += 1;
    args.get(*i)
        .cloned()
        .ok_or_else(|| PackError::InvalidPack(format!("missing value for {flag}")))
}

fn resolve_state_dir(override_dir: Option<PathBuf>) -> Result<PathBuf> {
    match override_dir {
        Some(dir) => Ok(dir),
        None => default_product_state_dir(),
    }
}

fn cmd_sources() -> Result<()> {
    for spec in default_model_sources() {
        println!(
            "{} | lang={} kind={} min_tier={} subdir={} url={}",
            spec.id, spec.lang, spec.kind, spec.min_tier, spec.target_subdir, spec.url
        );
    }
    Ok(())
}

#[cfg(all(not(target_arch = "wasm32"), feature = "native-integrity"))]
fn cmd_activate(args: &[String]) -> Result<()> {
    let mut state_dir: Option<PathBuf> = None;
    let mut token_path: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--state-dir" => {
                state_dir = Some(PathBuf::from(take_arg(args, &mut i, "--state-dir")?))
            }
            "--token" => token_path = Some(PathBuf::from(take_arg(args, &mut i, "--token")?)),
            other => return Err(PackError::InvalidPack(format!("unknown flag '{other}'"))),
        }
        i += 1;
    }

    let state_dir = resolve_state_dir(state_dir)?;
    let token_path =
        token_path.ok_or_else(|| PackError::InvalidPack("--token is required".into()))?;
    let token_bytes = fs::read(&token_path)?;
    let (payload, _key) = activate_product_license(&state_dir, &token_bytes)?;
    println!(
        "Activated license tier={} max_devices={} issued={} expires={}",
        payload.tier, payload.max_devices, payload.issued_unix, payload.expires_unix
    );
    Ok(())
}

#[cfg(all(not(target_arch = "wasm32"), feature = "native-integrity"))]
fn cmd_verify(args: &[String]) -> Result<()> {
    let mut state_dir: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--state-dir" => {
                state_dir = Some(PathBuf::from(take_arg(args, &mut i, "--state-dir")?))
            }
            other => return Err(PackError::InvalidPack(format!("unknown flag '{other}'"))),
        }
        i += 1;
    }

    let state_dir = resolve_state_dir(state_dir)?;
    let (payload, _key, action) = verify_product_startup(&state_dir)?;
    println!(
        "Verified license tier={} max_devices={} expires={} action={action:?}",
        payload.tier, payload.max_devices, payload.expires_unix
    );
    Ok(())
}

#[cfg(all(not(target_arch = "wasm32"), feature = "native-integrity"))]
fn cmd_recover(args: &[String]) -> Result<()> {
    let mut state_dir: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--state-dir" => {
                state_dir = Some(PathBuf::from(take_arg(args, &mut i, "--state-dir")?))
            }
            other => return Err(PackError::InvalidPack(format!("unknown flag '{other}'"))),
        }
        i += 1;
    }

    let state_dir = resolve_state_dir(state_dir)?;
    let (payload, _key) = recover_product_binding(&state_dir)?;
    println!("Recovered hardware binding for tier={}", payload.tier);
    Ok(())
}

#[cfg(all(not(target_arch = "wasm32"), feature = "native-integrity"))]
fn cmd_deactivate(args: &[String]) -> Result<()> {
    let mut state_dir: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--state-dir" => {
                state_dir = Some(PathBuf::from(take_arg(args, &mut i, "--state-dir")?))
            }
            other => return Err(PackError::InvalidPack(format!("unknown flag '{other}'"))),
        }
        i += 1;
    }

    let state_dir = resolve_state_dir(state_dir)?;
    deactivate_product_machine(&state_dir)?;
    println!(
        "Deactivated local machine binding in {}",
        state_dir.display()
    );
    Ok(())
}

fn print_usage() {
    eprintln!(
        "\
avoicia-packs CLI

USAGE:
  avoicia-packs sources
  avoicia-packs activate   [--state-dir <dir>] --token <license.bin>
  avoicia-packs verify     [--state-dir <dir>]
  avoicia-packs recover    [--state-dir <dir>]
  avoicia-packs deactivate [--state-dir <dir>]"
    );
}

fn run() -> Result<()> {
    let mut args = env::args().skip(1).collect::<Vec<_>>();
    if args.is_empty() {
        print_usage();
        process::exit(2);
    }

    let subcmd = args.remove(0);
    match subcmd.as_str() {
        "sources" => cmd_sources(),
        #[cfg(all(not(target_arch = "wasm32"), feature = "native-integrity"))]
        "activate" => cmd_activate(&args),
        #[cfg(all(not(target_arch = "wasm32"), feature = "native-integrity"))]
        "verify" => cmd_verify(&args),
        #[cfg(all(not(target_arch = "wasm32"), feature = "native-integrity"))]
        "recover" => cmd_recover(&args),
        #[cfg(all(not(target_arch = "wasm32"), feature = "native-integrity"))]
        "deactivate" => cmd_deactivate(&args),
        "-h" | "--help" | "help" => {
            print_usage();
            Ok(())
        }
        other => Err(PackError::InvalidPack(format!(
            "unknown subcommand '{other}'"
        ))),
    }
}

fn main() {
    if let Err(err) = run() {
        eprintln!("error: {err}");
        process::exit(1);
    }
}
