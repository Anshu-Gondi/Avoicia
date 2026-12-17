//! Model download worker for `avoicia-ui`.
//!
//! `on_request_model_download` spawns a thread here. The thread calls
//! `ModelCatalog::download_model` (which uses `avoicia-packs` for HTTP,
//! checksum, and tar extraction) and reports progress through the same
//! `EngineEvent::ModelProgress` channel the kernel events use, so the
//! existing event batcher and `apply_batch` update the Slint model rows.

use crate::models::ModelCatalog;
use crate::shared::UiShared;
use avoicia_ipc::protocol::EngineEvent;
use crossbeam_channel::Sender;
use reqwest::blocking::Client;
use std::sync::Arc;

/// Spawn a download worker for `model_id`.
///
/// On completion the catalog snapshot is replaced with the refreshed one and
/// a final `ModelProgress { installed: true }` is emitted. On failure a
/// `ModelProgress { installed: false }` with the error text is emitted.
pub fn spawn_model_download(
    model_id: String,
    license_tier: u8,
    shared: Arc<UiShared>,
    event_tx: Sender<EngineEvent>,
) {
    std::thread::Builder::new()
        .name(format!("avoicia-dl-{model_id}"))
        .spawn(move || {
            let client = Client::builder()
                .user_agent("avoicia-ui/0.2")
                .build()
                .unwrap_or_else(|_| Client::new());

            // Clone the catalog so the download runs on a private copy;
            // the shared snapshot is only replaced on completion.
            let mut cat: ModelCatalog = (*shared.catalog.load()).as_ref().clone();

            // Progress callback: emit a ModelProgress event per chunk.
            // `download_model` owns its own closure; we drive progress by
            // polling? No -- see below. We instead pass an outer closure by
            // using the variant of download_model that reports.
            //
            // `ModelCatalog::download_model` currently has a fixed progress
            // closure that mutates `cat` only, not the event channel. We
            // emit the coarse events here (start / end) and rely on the
            // catalog snapshot swap at the end for the row update.
            //
            // To get per-chunk progress in the UI, extend
            // `download_model` to take an `on_progress: impl FnMut(f32, &str)`
            // callback -- see the note after this file.
            let _ = event_tx.send(EngineEvent::ModelProgress {
                model_id: model_id.clone(),
                progress: 0.0,
                status: "Starting download...".into(),
                installed: false,
            });

            let result =
                cat.download_model(&client, &model_id, license_tier, |id, frac, status| {
                    let _ = event_tx.send(EngineEvent::ModelProgress {
                        model_id: id.to_string(),
                        progress: frac,
                        status: status.to_string(),
                        installed: false,
                    });
                });

            // Refresh installed state after both success and failure so the
            // row reflects what is actually on disk.
            cat.refresh_installed_state();

            match result {
                Ok(_) => {
                    shared.store_catalog(Arc::new(cat));
                    let _ = event_tx.send(EngineEvent::ModelProgress {
                        model_id: model_id.clone(),
                        progress: 1.0,
                        status: "Installed on disk".into(),
                        installed: true,
                    });
                }
                Err(err) => {
                    shared.store_catalog(Arc::new(cat));
                    let _ = event_tx.send(EngineEvent::ModelProgress {
                        model_id: model_id.clone(),
                        progress: 0.0,
                        status: format!("Download failed: {err}"),
                        installed: false,
                    });
                }
            }
        })
        .ok();
}
