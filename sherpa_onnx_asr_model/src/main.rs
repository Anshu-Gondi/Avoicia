use anyhow::{Context, Result, bail, ensure};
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
    if let Some(dir) = std::env::var_os("AVOICIA_MODEL_DIR") {
        return PathBuf::from(dir);
    }
    // Fall back to the OS models dir the UI and kernel use.
    avoicia_packs::default_models_dir()
        .unwrap_or_else(|_| PathBuf::from(env!("CARGO_MANIFEST_DIR")))
}

fn emit_progress(model_id: &str, progress: f32, installed: bool, status: &str) {
    println!(
        "MODEL_PROGRESS id={model_id} progress={:.3} installed={installed} status={status}",
        progress.clamp(0.0, 1.0)
    );
}

fn download_file(url: &str, out_path: &Path) -> Result<()> {
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent)?;
    }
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
    fs::create_dir_all(dest_dir)?;
    println!(
        "Extracting {} into {}",
        archive_path.display(),
        dest_dir.display()
    );
    let status = Command::new("tar")
        .args(["-xf"])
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

fn inspect_installed_models() -> Result<()> {
    let root = model_root_dir();
    println!("Inspecting models in: {}", root.display());

    for kind in ["nemo-ctc", "dolphin"] {
        let dir = root.join(kind);
        match resolve_offline_files(&dir) {
            Ok(res) => println!(
                "  [{kind}] READY -> model: {} | tokens: {}",
                res.model.display(),
                res.tokens.display()
            ),
            Err(_) => println!("  [{kind}] missing or incomplete in {}", dir.display()),
        }
    }

    let mut entries: Vec<PathBuf> = fs::read_dir(&root)?
        .filter_map(|e| e.ok().map(|entry| entry.path()))
        .filter(|p| {
            p.is_dir()
                && p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with("sherpa-onnx-streaming-"))
        })
        .collect();
    entries.sort();

    for dir in entries {
        match resolve_transducer_files(&dir) {
            Ok(res) => println!(
                "  [streaming:{}] READY -> {}",
                dir.file_name().and_then(|n| n.to_str()).unwrap_or("?"),
                res.model_dir.display()
            ),
            Err(_) => println!("  [streaming] incomplete in {}", dir.display()),
        }
    }

    Ok(())
}

fn run_offline_helper(kind: &str, args: &[String]) -> Result<()> {
    ensure!(
        args.len() >= 2,
        "usage:\n  sherpa_onnx_asr_model {kind} <model_url> <tokens_url> [--keep-archive]\n  sherpa_onnx_asr_model {kind} <archive_url.tar.bz2> [--keep-archive]"
    );

    let keep_archive = args.iter().any(|a| a == "--keep-archive");
    let root = model_root_dir();
    let dest_dir = root.join(kind);
    let stage_dir = root.join(format!(".stage-{kind}"));
    if stage_dir.exists() {
        let _ = fs::remove_dir_all(&stage_dir);
    }
    fs::create_dir_all(&stage_dir)?;
    fs::create_dir_all(&dest_dir)?;

    emit_progress(kind, 0.15, false, "Downloading model pack");

    let first_url = &args[0];
    let has_second_url = args.get(1).is_some_and(|a| !a.starts_with("--"));

    let res = if has_second_url {
        let tokens_url = &args[1];
        let model_name = file_name_from_url(first_url)?;
        let tokens_name = file_name_from_url(tokens_url)?;

        let staged_model = stage_dir.join(&model_name);
        let staged_tokens = stage_dir.join(&tokens_name);

        download_file(first_url, &staged_model)?;
        emit_progress(kind, 0.65, false, "Downloading tokens");
        download_file(tokens_url, &staged_tokens)?;

        let final_model = dest_dir.join(&model_name);
        let final_tokens = dest_dir.join(&tokens_name);
        fs::rename(&staged_model, &final_model)?;
        fs::rename(&staged_tokens, &final_tokens)?;
        let _ = fs::remove_dir_all(&stage_dir);

        resolve_offline_files(&dest_dir)?
    } else {
        let archive_name = file_name_from_url(first_url)?;
        let staged_archive = stage_dir.join(&archive_name);

        download_file(first_url, &staged_archive)?;
        emit_progress(kind, 0.60, false, "Extracting archive");
        extract_archive(&staged_archive, &stage_dir)?;

        let extracted = resolve_offline_files(&stage_dir)?;
        let model_file_name = extracted
            .model
            .file_name()
            .context("missing model file name")?
            .to_owned();
        let tokens_file_name = extracted
            .tokens
            .file_name()
            .context("missing tokens file name")?
            .to_owned();

        let final_model = dest_dir.join(model_file_name);
        let final_tokens = dest_dir.join(tokens_file_name);
        fs::rename(&extracted.model, &final_model)?;
        fs::rename(&extracted.tokens, &final_tokens)?;

        if keep_archive {
            let _ = fs::rename(&staged_archive, dest_dir.join(archive_name));
        }
        let _ = fs::remove_dir_all(&stage_dir);

        resolve_offline_files(&dest_dir)?
    };

    emit_progress(kind, 1.0, true, "Active");
    println!(
        "\nOffline ({kind}) model ready in: {}",
        res.model_dir.display()
    );
    println!("  model:  {}", res.model.display());
    println!("  tokens: {}", res.tokens.display());
    println!("\nRun live_voice_e2e with:");
    println!(
        "cargo run --release -p avoicia-core --example live_voice_e2e --features asr-sherpa-onnx -- \\\n  mic hi 128 {kind} {} {}",
        res.model.display(),
        res.tokens.display()
    );

    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        bail!(
            "usage:\n  sherpa_onnx_asr_model list\n  sherpa_onnx_asr_model <model_tar_bz2_url> [--keep-archive]\n  sherpa_onnx_asr_model <nemo-ctc|dolphin> <model_url> <tokens_url> [--keep-archive]\n  sherpa_onnx_asr_model <nemo-ctc|dolphin> <archive_url.tar.bz2> [--keep-archive]"
        );
    }

    if args[0] == "list" {
        return inspect_installed_models();
    }

    match args[0].as_str() {
        "nemo-ctc" | "dolphin" => return run_offline_helper(&args[0], &args[1..]),
        _ => {}
    }

    let url = &args[0];
    let keep_archive = args.iter().any(|a| a == "--keep-archive");
    let file_name = file_name_from_url(url)?;

    let root = model_root_dir();
    let stage_dir = root.join(".stage-transducer");
    if stage_dir.exists() {
        let _ = fs::remove_dir_all(&stage_dir);
    }
    fs::create_dir_all(&stage_dir)?;
    fs::create_dir_all(&root)?;

    emit_progress("transducer", 0.15, false, "Downloading archive");
    let staged_archive = stage_dir.join(&file_name);
    download_file(url, &staged_archive)?;

    emit_progress("transducer", 0.65, false, "Extracting archive");
    extract_archive(&staged_archive, &stage_dir)?;

    let staged_resolved = resolve_transducer_files(&stage_dir)?;
    let folder_name = staged_resolved
        .model_dir
        .file_name()
        .context("could not resolve extracted model folder name")?
        .to_owned();
    let final_model_dir = root.join(folder_name);

    if final_model_dir.exists() {
        fs::remove_dir_all(&final_model_dir)?;
    }
    fs::rename(&staged_resolved.model_dir, &final_model_dir)?;

    if keep_archive {
        let _ = fs::rename(&staged_archive, root.join(file_name));
    }
    let _ = fs::remove_dir_all(&stage_dir);

    let resolved = resolve_transducer_files(&final_model_dir)?;
    emit_progress("transducer", 1.0, true, "Active");

    println!("\nModel ready in: {}", resolved.model_dir.display());
    println!("  encoder: {}", resolved.encoder.display());
    println!("  decoder: {}", resolved.decoder.display());
    println!("  joiner:  {}", resolved.joiner.display());
    println!("  tokens:  {}", resolved.tokens.display());
    println!("\nRun live_voice_e2e with:");
    println!(
        "cargo run -p avoicia-core --example live_voice_e2e --features asr-sherpa-onnx -- mic en 128 \\\n  {} {} {} {}",
        resolved.encoder.display(),
        resolved.decoder.display(),
        resolved.joiner.display(),
        resolved.tokens.display()
    );

    Ok(())
}
