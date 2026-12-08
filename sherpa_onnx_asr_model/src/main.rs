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

#[derive(Debug)]
struct ResolvedOfflineFiles {
    model_dir: PathBuf,
    model: PathBuf,
    tokens: PathBuf,
}

fn model_root_dir() -> PathBuf {
    // Points to `kinetib_voice/sherpa_onnx_asr_model` when compiled from there.
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn download_file(url: &str, out_path: &Path) -> Result<()> {
    println!("Downloading {url} -> {}", out_path.display());

    let curl_status = Command::new("curl")
        .args(["-fSL", "--progress-bar", "-o"])
        .arg(out_path)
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
        .arg(out_path)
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

fn resolve_offline_files(search_root: &Path) -> Result<ResolvedOfflineFiles> {
    let tokens = find_file_recursive(search_root, &|p| {
        p.file_name()
            .and_then(|n| n.to_str())
            .map(|n| n == "tokens.txt" || n.ends_with("-tokens.txt"))
            .unwrap_or(false)
    })?
    .context("tokens file (*tokens.txt) not found")?;

    let model_dir = tokens
        .parent()
        .context("tokens file has no parent directory")?
        .to_path_buf();

    let model = find_file_recursive(&model_dir, &|p| {
        p.file_name()
            .and_then(|n| n.to_str())
            .map(|n| n.ends_with(".onnx"))
            .unwrap_or(false)
    })?
    .context("*.onnx model file not found")?;

    Ok(ResolvedOfflineFiles {
        model_dir,
        model,
        tokens,
    })
}

fn file_name_from_url(url: &str) -> Result<String> {
    let clean = url.split('?').next().unwrap_or(url);
    let name = clean
        .split('/')
        .next_back()
        .filter(|s| !s.is_empty())
        .context("could not determine file name from URL")?;
    Ok(name.to_owned())
}

fn run_offline_helper(kind: &str, args: &[String]) -> Result<()> {
    // Usage:
    //   sherpa_onnx_asr_model <nemo-ctc|dolphin> <model_url> <tokens_url> [--keep-archive]
    //   sherpa_onnx_asr_model <nemo-ctc|dolphin> <archive_url.tar.bz2> [--keep-archive]
    ensure!(
        args.len() >= 2,
        "usage:\n  sherpa_onnx_asr_model {kind} <model_url> <tokens_url> [--keep-archive]\n  sherpa_onnx_asr_model {kind} <archive_url.tar.bz2> [--keep-archive]"
    );

    let keep_archive = args.iter().any(|a| a == "--keep-archive");
    let dest_dir = model_root_dir().join(kind);
    fs::create_dir_all(&dest_dir)?;

    let first_url = &args[0];
    let has_second_url = args.get(1).is_some_and(|a| !a.starts_with("--"));

    if has_second_url {
        let tokens_url = &args[1];
        let model_name = file_name_from_url(first_url)?;
        let tokens_name = file_name_from_url(tokens_url)?;

        let model_path = dest_dir.join(model_name);
        let tokens_path = dest_dir.join(tokens_name);

        download_file(first_url, &model_path)?;
        download_file(tokens_url, &tokens_path)?;

        println!("\nOffline ({kind}) model ready in: {}", dest_dir.display());
        println!("  model:  {}", model_path.display());
        println!("  tokens: {}", tokens_path.display());
        println!("\nRun live_voice_e2e with:");
        println!(
            "cargo run --release -p kinetib_voice --example live_voice_e2e --features asr-sherpa-onnx -- \\\n  mic hi 128 {kind} {} {}",
            model_path.display(),
            tokens_path.display()
        );
    } else {
        let archive_name = file_name_from_url(first_url)?;
        let archive_path = dest_dir.join(archive_name);

        download_file(first_url, &archive_path)?;
        extract_archive(&archive_path, &dest_dir)?;

        if !keep_archive && archive_path.exists() {
            let _ = fs::remove_file(&archive_path);
        }

        let resolved = resolve_offline_files(&dest_dir)?;
        println!(
            "\nOffline ({kind}) model ready in: {}",
            resolved.model_dir.display()
        );
        println!("  model:  {}", resolved.model.display());
        println!("  tokens: {}", resolved.tokens.display());
        println!("\nRun live_voice_e2e with:");
        println!(
            "cargo run --release -p kinetib_voice --example live_voice_e2e --features asr-sherpa-onnx -- \\\n  mic hi 128 {kind} {} {}",
            resolved.model.display(),
            resolved.tokens.display()
        );
    }

    Ok(())
}

fn main() -> Result<()> {
    // Usage:
    //   sherpa_onnx_asr_model <transducer_tar_bz2_url> [--keep-archive]
    //   sherpa_onnx_asr_model <nemo-ctc|dolphin> <model_url> <tokens_url> [--keep-archive]
    //   sherpa_onnx_asr_model <nemo-ctc|dolphin> <archive_url.tar.bz2> [--keep-archive]
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        bail!(
            "usage:\n  sherpa_onnx_asr_model <model_tar_bz2_url> [--keep-archive]\n  sherpa_onnx_asr_model <nemo-ctc|dolphin> <model_url> <tokens_url> [--keep-archive]\n  sherpa_onnx_asr_model <nemo-ctc|dolphin> <archive_url.tar.bz2> [--keep-archive]"
        );
    }

    match args[0].as_str() {
        "nemo-ctc" | "dolphin" => return run_offline_helper(&args[0], &args[1..]),
        _ => {}
    }

    let url = &args[0];
    let keep_archive = args.iter().any(|a| a == "--keep-archive");
    let file_name = file_name_from_url(url)?;

    let dest_dir = model_root_dir();
    fs::create_dir_all(&dest_dir)?;
    let archive_path = dest_dir.join(&file_name);

    download_file(url, &archive_path)?;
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
