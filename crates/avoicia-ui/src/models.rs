use std::path::PathBuf;

#[derive(Debug, Clone)]
pub struct ModelSpec {
    pub id: &'static str,
    pub label: &'static str,
    pub lang: &'static str,
    pub mode: &'static str,
    pub size_label: &'static str,
    pub relative_path: &'static str,
    pub tokens_path: &'static str,
}

#[derive(Debug, Clone)]
pub struct ModelState {
    pub spec: ModelSpec,
    pub installed: bool,
    pub downloading: bool,
    pub progress: f32,
    pub status_text: String,
}

pub struct ModelCatalog {
    pub root_dir: PathBuf,
    pub items: Vec<ModelState>,
}

impl ModelCatalog {
    pub fn new(root_dir: PathBuf) -> Self {
        let specs = [
            ModelSpec {
                id: "en_zipformer_f32",
                label: "Streaming Zipformer (f32)",
                lang: "en",
                mode: "streaming",
                size_label: "~433 MiB HWM",
                relative_path: "sherpa-onnx-streaming-zipformer-en-2023-02-21/encoder-epoch-99-avg-1.onnx",
                tokens_path: "sherpa-onnx-streaming-zipformer-en-2023-02-21/tokens.txt",
            },
            ModelSpec {
                id: "fr_zipformer_f32",
                label: "Streaming Zipformer (f32)",
                lang: "fr",
                mode: "streaming",
                size_label: "~436 MiB HWM",
                relative_path: "sherpa-onnx-streaming-zipformer-fr-2023-04-14/encoder-epoch-29-avg-9-with-averaged-model.onnx",
                tokens_path: "sherpa-onnx-streaming-zipformer-fr-2023-04-14/tokens.txt",
            },
            ModelSpec {
                id: "hi_dolphin_int8",
                label: "Dolphin Offline (int8)",
                lang: "hi",
                mode: "offline (~0.95s)",
                size_label: "~425-480 MiB HWM",
                relative_path: "dolphin/model.int8.onnx",
                tokens_path: "dolphin/tokens.txt",
            },
            ModelSpec {
                id: "hi_nemo_ctc_int8",
                label: "NeMo-CTC IndicConformer (int8)",
                lang: "hi",
                mode: "offline (~2.55s)",
                size_label: "~983 MiB HWM",
                relative_path: "nemo-ctc/indicconformer-hi.int8.onnx",
                tokens_path: "nemo-ctc/indicconformer-tokens.txt",
            },
        ];

        let items = specs
            .into_iter()
            .map(|spec| {
                let model_exists = root_dir.join(spec.relative_path).exists();
                let tokens_exist = root_dir.join(spec.tokens_path).exists();
                let installed = model_exists && tokens_exist;
                ModelState {
                    spec,
                    installed,
                    downloading: false,
                    progress: if installed { 1.0 } else { 0.0 },
                    status_text: if installed {
                        "Installed on disk".to_string()
                    } else {
                        "Not downloaded (on-demand)".to_string()
                    },
                }
            })
            .collect();

        Self { root_dir, items }
    }

    pub fn is_downloading(&self, model_id: &str) -> bool {
        self.items
            .iter()
            .find(|m| m.spec.id == model_id)
            .map_or(false, |m| m.downloading)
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

    pub fn set_progress(&mut self, model_id: &str, progress: f32, done: bool) {
        if let Some(item) = self.items.iter_mut().find(|m| m.spec.id == model_id) {
            let clamped = progress.clamp(0.0, 1.0);
            item.progress = clamped;
            if done {
                item.downloading = false;
                item.installed = true;
                item.status_text = "Ready".to_string();
            } else {
                item.downloading = true;
                item.status_text = format!("Downloading {:.0}%", clamped * 100.0);
            }
        }
    }
}
