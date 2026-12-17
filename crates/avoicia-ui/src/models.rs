use avoicia_packs::{
    DownloadProgress, ModelDownloadSpec, PackError, default_model_sources, default_models_dir,
    download_and_install_model, install_tar_pack,
};
use reqwest::blocking::Client;
use std::fs;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[derive(Debug, Clone)]
pub struct ModelSpec {
    pub id: &'static str,
    pub label: &'static str,
    pub lang: &'static str,
    pub mode: &'static str,
    pub size_label: &'static str,
    pub relative_path: &'static str,
    pub tokens_path: &'static str,
    pub download_spec: Option<ModelDownloadSpec>,
}

#[derive(Debug, Clone)]
pub struct ModelState {
    pub spec: Arc<ModelSpec>,
    pub installed: bool,
    pub downloading: bool,
    pub progress: f32,
    pub status_text: String,
}

#[derive(Clone)]
pub struct ModelCatalog {
    pub root_dir: PathBuf,
    pub cache_dir: PathBuf,
    pub items: Vec<ModelState>,
}

impl ModelCatalog {
    pub fn new(root_dir: PathBuf) -> Self {
        let cache_dir = root_dir.join(".download_cache");
        let mut sources = default_model_sources();
        let mut take_source = |id: &str| -> Option<ModelDownloadSpec> {
            sources
                .iter()
                .position(|s| s.id == id)
                .map(|idx| sources.swap_remove(idx))
        };

        let specs = [
            ModelSpec {
                id: "en_zipformer_f32",
                label: "Streaming Zipformer (f32)",
                lang: "en",
                mode: "streaming",
                size_label: "~433 MiB HWM",
                relative_path: "sherpa-onnx-streaming-zipformer-en-2023-06-26/encoder-epoch-99-avg-1-chunk-16-left-128.onnx",
                tokens_path: "sherpa-onnx-streaming-zipformer-en-2023-06-26/tokens.txt",
                download_spec: take_source("zipformer-en-streaming"),
            },
            ModelSpec {
                id: "fr_zipformer_f32",
                label: "Streaming Zipformer (f32)",
                lang: "fr",
                mode: "streaming",
                size_label: "~436 MiB HWM",
                relative_path: "sherpa-onnx-streaming-zipformer-fr-2023-04-14/encoder-epoch-29-avg-9-with-averaged-model.onnx",
                tokens_path: "sherpa-onnx-streaming-zipformer-fr-2023-04-14/tokens.txt",
                download_spec: take_source("zipformer-fr-streaming"),
            },
            ModelSpec {
                id: "hi_dolphin_int8",
                label: "Dolphin Offline (int8)",
                lang: "hi",
                mode: "offline (~0.95s)",
                size_label: "~425-480 MiB HWM",
                relative_path: "dolphin/model.int8.onnx",
                tokens_path: "dolphin/tokens.txt",
                download_spec: take_source("dolphin-hi"),
            },
            ModelSpec {
                id: "hi_nemo_ctc_int8",
                label: "NeMo-CTC IndicConformer (int8)",
                lang: "hi",
                mode: "offline (~2.55s)",
                size_label: "~983 MiB HWM",
                relative_path: "nemo-ctc/indicconformer-hi.int8.onnx",
                tokens_path: "nemo-ctc/indicconformer-tokens.txt",
                download_spec: take_source("nemo-ctc-hi"),
            },
        ];

        let mut catalog = Self {
            root_dir,
            cache_dir,
            items: specs
                .into_iter()
                .map(|spec| ModelState {
                    spec: Arc::new(spec),
                    installed: false,
                    downloading: false,
                    progress: 0.0,
                    status_text: "Not downloaded (on-demand)".to_string(),
                })
                .collect(),
        };
        catalog.refresh_installed_state();
        catalog
    }

    pub fn new_default() -> Result<Self, PackError> {
        Ok(Self::new(default_models_dir()?))
    }

    pub fn refresh_installed_state(&mut self) {
        for item in &mut self.items {
            if item.downloading {
                continue;
            }
            let installed = self.root_dir.join(item.spec.relative_path).is_file()
                && self.root_dir.join(item.spec.tokens_path).is_file();
            item.installed = installed;
            if installed {
                item.progress = 1.0;
                item.status_text = "Installed on disk".to_string();
            } else {
                item.progress = 0.0;
                item.status_text = "Not downloaded (on-demand)".to_string();
            }
        }
    }

    /// Update a single row in place (used by the event-drain path).
    /// Returns `true` if the model id was found.
    pub fn set_progress(
        &mut self,
        model_id: &str,
        progress: f32,
        status: &str,
        installed: bool,
    ) -> bool {
        if let Some(m) = self.items.iter_mut().find(|m| m.spec.id == model_id) {
            m.progress = progress.clamp(0.0, 1.0);
            m.installed = installed;
            m.downloading = !installed;
            m.status_text.clear();
            m.status_text.push_str(status);
            true
        } else {
            false
        }
    }

    pub fn download_model(
        &mut self,
        client: &Client,
        model_id: &str,
        license_tier: u8,
        mut on_progress: impl FnMut(&str, f32, &str),
    ) -> Result<PathBuf, PackError> {
        let Some(idx) = self.items.iter().position(|m| m.spec.id == model_id) else {
            return Err(PackError::InvalidPack(format!(
                "unknown model id: {model_id}"
            )));
        };
        let Some(dl_spec) = self.items[idx].spec.download_spec.clone() else {
            return Err(PackError::InvalidPack(format!(
                "no download source configured for model '{model_id}'; use local import"
            )));
        };

        self.items[idx].downloading = true;
        self.items[idx].progress = 0.05;
        self.items[idx].status_text = "Starting download...".to_string();

        let res = download_and_install_model(
            client,
            &dl_spec,
            license_tier,
            &self.root_dir,
            &self.cache_dir,
            |p: DownloadProgress| {
                let frac = match p.total_bytes {
                    Some(total) if total > 0 => {
                        (p.downloaded_bytes as f32 / total as f32).clamp(0.0, 1.0)
                    }
                    _ => self.items[idx].progress,
                };
                self.items[idx].progress = frac;
                self.items[idx].status_text = format!("Downloading {:.0}%", frac * 100.0);
                on_progress(model_id, frac, &self.items[idx].status_text);
            },
        );

        match res {
            Ok(path) => {
                self.items[idx].downloading = false;
                self.refresh_installed_state();
                Ok(path)
            }
            Err(err) => {
                self.items[idx].downloading = false;
                self.items[idx].status_text = format!("Download failed: {err}");
                Err(err)
            }
        }
    }

    pub fn import_archive(
        &mut self,
        model_id: &str,
        archive_path: &Path,
    ) -> Result<PathBuf, PackError> {
        let Some(idx) = self.items.iter().position(|m| m.spec.id == model_id) else {
            return Err(PackError::InvalidPack(format!(
                "unknown model id: {model_id}"
            )));
        };
        let subdir = self.items[idx]
            .spec
            .download_spec
            .as_ref()
            .map(|d| d.target_subdir)
            .unwrap_or(model_id);
        let dest_dir = self.root_dir.join(subdir);
        let installed = install_tar_pack(archive_path, &dest_dir)?;
        self.refresh_installed_state();
        Ok(installed)
    }

    pub fn import_files(
        &mut self,
        model_id: &str,
        model_file: &Path,
        tokens_file: &Path,
    ) -> Result<PathBuf, PackError> {
        let Some(idx) = self.items.iter().position(|m| m.spec.id == model_id) else {
            return Err(PackError::InvalidPack(format!(
                "unknown model id: {model_id}"
            )));
        };
        let dest_model = self.root_dir.join(self.items[idx].spec.relative_path);
        let dest_tokens = self.root_dir.join(self.items[idx].spec.tokens_path);
        install_file_fast(model_file, &dest_model)?;
        install_file_fast(tokens_file, &dest_tokens)?;
        self.refresh_installed_state();
        Ok(dest_model.parent().unwrap_or(&self.root_dir).to_path_buf())
    }

    pub fn clear_download_cache(&self) -> io::Result<()> {
        if self.cache_dir.exists() {
            fs::remove_dir_all(&self.cache_dir)?;
        }
        Ok(())
    }

    pub fn start_download(&mut self, model_id: &str) {
        if let Some(item) = self.items.iter_mut().find(|m| m.spec.id == model_id) {
            if item.installed {
                item.status_text = "Already installed".to_string();
                return;
            }
            item.downloading = true;
            item.progress = 0.05;
            item.status_text = "Starting download...".to_string();
        }
    }

    pub fn cancel_download(&mut self, model_id: &str) {
        if let Some(item) = self.items.iter_mut().find(|m| m.spec.id == model_id) {
            item.downloading = false;
            item.progress = 0.0;
            item.status_text = "Download cancelled".to_string();
        }
    }
}

fn install_file_fast(src: &Path, dest: &Path) -> io::Result<()> {
    let parent = dest.parent().ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("destination has no parent directory: {}", dest.display()),
        )
    })?;
    fs::create_dir_all(parent)?;

    let tmp_path = parent.join(format!(
        ".avoicia_stage_{}",
        dest.file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("asset.bin")
    ));
    if tmp_path.exists() {
        let _ = fs::remove_file(&tmp_path);
    }

    if fs::hard_link(src, &tmp_path).is_err() {
        let mut reader = fs::File::open(src)?;
        let mut writer = fs::File::create(&tmp_path)?;
        // Use a stack buffer instead of a heap Vec per install.
        let mut buf = [0u8; 64 * 1024];
        loop {
            let n = reader.read(&mut buf)?;
            if n == 0 {
                break;
            }
            writer.write_all(&buf[..n])?;
        }
        writer.flush()?;
    }

    if dest.exists() {
        let _ = fs::remove_file(dest);
    }
    fs::rename(&tmp_path, dest)
}
