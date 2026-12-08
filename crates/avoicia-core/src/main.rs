use anyhow::{bail, ensure, Context, Result};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Debug)]
struct ResolvedTransducerFiles {
    model_dir: PathBuf,
    encoder: PathBuf,
    decoder: PathBuf,
    joiner: PathBuf,
    tokens: PathBuf,
}

fn model_root_dir() -> PathBuf {
    // Points to `kinetib_voice/sherpa_onnx_asr_model` when compiled from there.
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn download_archive(url: &str, archive_path: &Path) -> Result<()> {
    println!("Downloading {url} -> {}", archive_path.display());

    let curl_status = Command::new("curl")
        .args(["-fSL", "--progress-bar", "-o"])
        .arg(archive_path)
        .arg(url)
        .status();

    match curl_status {
        Ok(status) if status.success() => return Ok(()),
        Ok(status) => {
            eprintln!("curl exited with {status}, trying wget...");
        }
        Err(_) => {
            eprintln!("curl not found, trying wget...");
        }
    }

    let wget_status = Command::new("wget")
        .args(["-q", "--show-progress", "-O"])
        .arg(archive_path)
        .arg(url)
        .status()
        .context("failed to run both curl and wget")?;

    ensure!(
        wget_status.success(),
        "wget failed with status {wget_status}"
    );
    Ok(())
}

fn extract_archive(archive_path: &Path, dest_dir: &Path) -> Result<()> {
    println!(
        "Extracting {} into {}",
        archive_path.display(),
        dest_dir.display()
    );
    let status = Command::new("tar")
        .args(["-xvf"])
        .arg(archive_path)
        .arg("-C")
        .arg(dest_dir)
        .status()
        .context("failed to run tar")?;
    ensure!(
        status.success(),
        "tar extraction failed with status {status}"
    );
    Ok(())
}

fn find_file_recursive(dir: &Path, predicate: &impl Fn(&Path) -> bool) -> Result<Option<PathBuf>> {
    if !dir.is_dir() {
        return Ok(None);
    }
    let mut entries: Vec<PathBuf> = fs::read_dir(dir)?
        .filter_map(|e| e.ok().map(|entry| entry.path()))
        .collect();
    entries.sort();

    for path in &entries {
        if path.is_file() && predicate(path) {
            return Ok(Some(path.clone()));
        }
    }
    for path in &entries {
        if path.is_dir() {
            if let Some(found) = find_file_recursive(path, predicate)? {
                return Ok(Some(found));
            }
        }
    }
    Ok(None)
}

fn resolve_transducer_files(search_root: &Path) -> Result<ResolvedTransducerFiles> {
    let tokens = find_file_recursive(search_root, &|p| {
        p.file_name().and_then(|n| n.to_str()) == Some("tokens.txt")
    })?
    .context("tokens.txt not found after extraction")?;

    let model_dir = tokens
        .parent()
        .context("tokens.txt has no parent directory")?
        .to_path_buf();

    let encoder = find_file_recursive(&model_dir, &|p| {
        p.file_name()
            .and_then(|n| n.to_str())
            .map(|n| n.starts_with("encoder") && n.ends_with(".onnx"))
            .unwrap_or(false)
    })?
    .context("encoder*.onnx not found in extracted model directory")?;

    let decoder = find_file_recursive(&model_dir, &|p| {
        p.file_name()
            .and_then(|n| n.to_str())
            .map(|n| n.starts_with("decoder") && n.ends_with(".onnx"))
            .unwrap_or(false)
    })?
    .context("decoder*.onnx not found in extracted model directory")?;

    let joiner = find_file_recursive(&model_dir, &|p| {
        p.file_name()
            .and_then(|n| n.to_str())
            .map(|n| n.starts_with("joiner") && n.ends_with(".onnx"))
            .unwrap_or(false)
    })?
    .context("joiner*.onnx not found in extracted model directory")?;

    Ok(ResolvedTransducerFiles {
        model_dir,
        encoder,
        decoder,
        joiner,
        tokens,
    })
}

fn main() -> Result<()> {
    // Usage:
    //   cargo run --manifest-path sherpa_onnx_asr_model/Cargo.toml -- <model_archive_url> [--keep-archive]
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        bail!(
            "usage: sherpa_onnx_asr_model <model_tar_bz2_url> [--keep-archive]\n\
             Example URL from sherpa-onnx streaming zipformer releases:\n\
             https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-streaming-zipformer-en-20M-2023-02-17.tar.bz2"
        );
    }

    let url = &args[0];
    let keep_archive = args.iter().any(|a| a == "--keep-archive");

    let file_name = url
        .split('/')
        .next_back()
        .filter(|s| !s.is_empty())
        .context("could not determine archive file name from URL")?;

    let dest_dir = model_root_dir();
    fs::create_dir_all(&dest_dir)?;
    let archive_path = dest_dir.join(file_name);

    download_archive(url, &archive_path)?;
    extract_archive(&archive_path, &dest_dir)?;

    if !keep_archive && archive_path.exists() {
        let _ = fs::remove_file(&archive_path);
    }

    let resolved = resolve_transducer_files(&dest_dir)?;
    println!("\nModel ready in: {}", resolved.model_dir.display());
    println!("  encoder: {}", resolved.encoder.display());
    println!("  decoder: {}", resolved.decoder.display());
    println!("  joiner:  {}", resolved.joiner.display());
    println!("  tokens:  {}", resolved.tokens.display());
    println!("\nRun live_voice_e2e with:");
    println!(
        "cargo run -p kinetib_voice --example live_voice_e2e --features asr-sherpa-onnx -- mic en 128 \\\n  {} {} {} {}",
        resolved.encoder.display(),
        resolved.decoder.display(),
        resolved.joiner.display(),
        resolved.tokens.display()
    );

    Ok(())
}
