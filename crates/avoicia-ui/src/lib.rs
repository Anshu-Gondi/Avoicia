pub mod download;
pub mod models;
pub mod prefs_io;
pub mod shared;
pub mod transport;

use avoicia_ipc::protocol::{EngineEvent, TransportKind, UiCommand};
use models::ModelCatalog;
use shared::{CatalogSnapshot, LicenseGateState, UiShared};
use slint::{Model, ModelRc, VecModel};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Instant;
use transport::TransportClient;

#[cfg(all(not(target_arch = "wasm32"), feature = "native-integrity"))]
use avoicia_packs::{
    activate_product_license, deactivate_product_machine, default_product_state_dir,
    recover_product_binding, verify_product_startup,
};

slint::include_modules!();

// ───────────────────────────── License gate ─────────────────────────────

#[cfg(all(not(target_arch = "wasm32"), feature = "native-integrity"))]
pub fn check_startup_license() -> LicenseGateState {
    let state_dir = match default_product_state_dir() {
        Ok(dir) => dir,
        Err(err) => return LicenseGateState::Unconfigured(err.to_string()),
    };

    if let Ok((payload, _key, _action)) = verify_product_startup(&state_dir) {
        return LicenseGateState::Licensed {
            tier: payload.tier,
            max_devices: payload.max_devices,
            expires_unix: payload.expires_unix,
        };
    }

    #[cfg(feature = "embed-license-token")]
    if !avoicia_packs::AVOICIA_EMBEDDED_LICENSE.is_empty() {
        let _ = activate_product_license(&state_dir, avoicia_packs::AVOICIA_EMBEDDED_LICENSE);
    }

    match verify_product_startup(&state_dir) {
        Ok((payload, _key, _action)) => LicenseGateState::Licensed {
            tier: payload.tier,
            max_devices: payload.max_devices,
            expires_unix: payload.expires_unix,
        },
        Err(avoicia_packs::PackError::Config(msg)) => LicenseGateState::Unconfigured(msg),
        Err(err) if err.to_string().contains("KeyMismatch") => LicenseGateState::NeedsRecovery(
            "Hardware fingerprint changed; recover binding on this device or deactivate.".into(),
        ),
        Err(err) => {
            LicenseGateState::NeedsActivation(format!("License verification failed ({err})."))
        }
    }
}

#[cfg(not(all(not(target_arch = "wasm32"), feature = "native-integrity")))]
pub fn check_startup_license() -> LicenseGateState {
    LicenseGateState::Unconfigured("native-integrity feature is disabled".into())
}

#[cfg(all(not(target_arch = "wasm32"), feature = "native-integrity"))]
pub fn apply_license_recovery() -> Result<LicenseGateState, String> {
    let state_dir = default_product_state_dir().map_err(|e| e.to_string())?;
    let (payload, _key) = recover_product_binding(&state_dir).map_err(|e| e.to_string())?;
    Ok(LicenseGateState::Licensed {
        tier: payload.tier,
        max_devices: payload.max_devices,
        expires_unix: payload.expires_unix,
    })
}

#[cfg(not(all(not(target_arch = "wasm32"), feature = "native-integrity")))]
pub fn apply_license_recovery() -> Result<LicenseGateState, String> {
    Err("native-integrity feature is disabled".into())
}

#[cfg(all(not(target_arch = "wasm32"), feature = "native-integrity"))]
pub fn apply_license_deactivation() -> Result<LicenseGateState, String> {
    let state_dir = default_product_state_dir().map_err(|e| e.to_string())?;
    deactivate_product_machine(&state_dir).map_err(|e| e.to_string())?;
    Ok(LicenseGateState::NeedsActivation(
        "Device deactivated.".into(),
    ))
}

#[cfg(not(all(not(target_arch = "wasm32"), feature = "native-integrity")))]
pub fn apply_license_deactivation() -> Result<LicenseGateState, String> {
    Err("native-integrity feature is disabled".into())
}

// ───────────────────────────── UI sync helpers ─────────────────────────────

#[inline]
fn push_responsiveness_point(ui: &MainWindow, y_coord: f32) {
    let clamped_y = y_coord.clamp(8.0, 34.0);
    let p2 = ui.get_p2_y();
    let p3 = ui.get_p3_y();
    let p4 = ui.get_p4_y();
    let p5 = ui.get_p5_y();
    let p6 = ui.get_p6_y();
    ui.set_p1_y(p2);
    ui.set_p2_y(p3);
    ui.set_p3_y(p4);
    ui.set_p4_y(p5);
    ui.set_p5_y(p6);
    ui.set_p6_y(clamped_y);
    ui.set_sample_count(ui.get_sample_count() + 1);
}

fn sync_license_ui(ui: &MainWindow, shared: &UiShared) {
    let state = shared.license.load();
    let active = state.is_licensed();
    shared.licensed.store(active, Ordering::Release);
    ui.set_is_licensed(active);
    ui.set_needs_recovery(matches!(**state, LicenseGateState::NeedsRecovery(_)));
    let summary = state.summary();
    ui.set_license_status_text(summary.clone().into());
    ui.set_intent_summary(summary.into());
}

fn sync_models_to_ui(ui: &MainWindow, shared: &UiShared) {
    let cat = shared.catalog.load();
    let prefs = shared.prefs.load();
    let slint_items: Vec<ModelItem> = cat
        .items
        .iter()
        .map(|m| {
            let enabled = if m.downloading || !m.installed {
                false
            } else {
                prefs.get_model_enabled(m.spec.id)
            };
            let status_text = if m.downloading || !m.installed {
                m.status_text.clone()
            } else if enabled {
                "Active".to_string()
            } else {
                "Inactive".to_string()
            };
            ModelItem {
                id: m.spec.id.into(),
                label: m.spec.label.into(),
                lang: m.spec.lang.into(),
                mode: m.spec.mode.into(),
                size_label: m.spec.size_label.into(),
                installed: m.installed && !m.downloading,
                enabled,
                downloading: m.downloading,
                progress: m.progress,
                status_text: status_text.into(),
            }
        })
        .collect();
    ui.set_models(ModelRc::new(VecModel::from(slint_items)));
}

// ───────────────────────────── Event batching ─────────────────────────────

/// Coalesced event batch produced by the transport thread and applied on the UI thread.
struct EventBatch {
    transport_kind: Option<TransportKind>,
    partial: Option<String>,
    final_: Option<(String, f64)>,
    intent: Option<(String, String, f32, bool)>,
    telemetry: Option<(f64, f64)>,
    model_progress: Vec<(String, f32, String, bool)>,
    kernel_error: Option<String>,
    len: u64,
}

impl EventBatch {
    fn empty() -> Self {
        Self {
            transport_kind: None,
            partial: None,
            final_: None,
            intent: None,
            telemetry: None,
            model_progress: Vec::with_capacity(4),
            kernel_error: None,
            len: 0,
        }
    }

    fn push(&mut self, ev: EngineEvent) {
        self.len += 1;
        match ev {
            EngineEvent::TransportConnected { kind } => self.transport_kind = Some(kind),
            EngineEvent::PartialTranscript { text } => self.partial = Some(text),
            EngineEvent::FinalTranscript { text, elapsed_ms } => {
                self.final_ = Some((text, elapsed_ms));
            }
            EngineEvent::IntentResult {
                kind,
                decision,
                confidence,
                requires_approval,
            } => self.intent = Some((kind, decision, confidence, requires_approval)),
            EngineEvent::Telemetry { rss_mib, hwm_mib } => {
                self.telemetry = Some((rss_mib, hwm_mib))
            }
            EngineEvent::ModelProgress {
                model_id,
                progress,
                status,
                installed,
            } => self
                .model_progress
                .push((model_id, progress, status, installed)),
            EngineEvent::KernelError { message } => self.kernel_error = Some(message),
        }
    }
}

/// Spawn the transport-thread receiver + batcher. Posts one `invoke_from_event_loop`
/// per batch (~4 ms or 64 events, whichever first).
#[cfg(not(target_arch = "wasm32"))]
fn spawn_event_batcher(
    ui_weak: slint::Weak<MainWindow>,
    shared: Arc<UiShared>,
    rx: crossbeam_channel::Receiver<EngineEvent>,
) {
    std::thread::Builder::new()
        .name("avoicia-events".into())
        .spawn(move || {
            let mut batch = EventBatch::empty();
            let mut last_flush = Instant::now();
            loop {
                match rx.recv_timeout(std::time::Duration::from_millis(4)) {
                    Ok(ev) => {
                        UiShared::incr(&shared.metrics.events_received);
                        batch.push(ev);
                        if batch.len >= 64 {
                            flush_batch(&mut batch, &ui_weak, &shared, &mut last_flush);
                        }
                    }
                    Err(crossbeam_channel::RecvTimeoutError::Timeout) => {
                        if batch.len > 0 {
                            flush_batch(&mut batch, &ui_weak, &shared, &mut last_flush);
                        }
                    }
                    Err(crossbeam_channel::RecvTimeoutError::Disconnected) => break,
                }
            }
            if batch.len > 0 {
                flush_batch(&mut batch, &ui_weak, &shared, &mut last_flush);
            }
        })
        .ok();
}

#[cfg(not(target_arch = "wasm32"))]
fn flush_batch(
    batch: &mut EventBatch,
    ui_weak: &slint::Weak<MainWindow>,
    shared: &Arc<UiShared>,
    last_flush: &mut Instant,
) {
    let taken = std::mem::replace(batch, EventBatch::empty());
    *last_flush = Instant::now();
    let ui_weak = ui_weak.clone();
    let shared = shared.clone();
    let _ = slint::invoke_from_event_loop(move || {
        let t0 = Instant::now();
        if let Some(ui) = ui_weak.upgrade() {
            apply_batch(&ui, &shared, taken);
        }
        let ns = t0.elapsed().as_nanos() as u64;
        shared.metrics.record_drain_ns(ns);
        UiShared::incr(&shared.metrics.ui_drains);
        shared.last_batch_len.store(0, Ordering::Relaxed);
    });
}

fn apply_batch(ui: &MainWindow, shared: &UiShared, batch: EventBatch) {
    if let Some(kind) = batch.transport_kind {
        ui.set_transport_mode(kind.label().into());
        push_responsiveness_point(ui, 16.0);
    }
    if let Some(msg) = batch.kernel_error {
        ui.set_intent_summary(format!("Kernel error: {msg}").into());
        push_responsiveness_point(ui, 8.0);
    }
    if let Some(text) = batch.partial {
        ui.set_transcript(text.into());
        push_responsiveness_point(ui, 14.0);
    }
    if let Some((text, elapsed_ms)) = batch.final_ {
        ui.set_transcript(format!("{text} ({elapsed_ms:.1} ms)").into());
        let clamped_ms = elapsed_ms.clamp(50.0, 2000.0);
        let next_y = 8.0 + (((clamped_ms - 50.0) / 1950.0) * 26.0) as f32;
        push_responsiveness_point(ui, next_y);
    }
    if let Some((kind, decision, confidence, requires_approval)) = batch.intent {
        let gate = if requires_approval {
            "Approval required"
        } else {
            "No approval required"
        };
        ui.set_intent_summary(
            format!("{kind} | {decision} | conf={confidence:.3} | {gate}").into(),
        );
    }
    if let Some((rss_mib, hwm_mib)) = batch.telemetry {
        ui.set_telemetry_summary(format!("RSS: {rss_mib:.2} MiB | HWM: {hwm_mib:.2} MiB").into());
        let mem_ratio = ((rss_mib / 512.0).clamp(0.05, 1.0)) as f32;
        let next_y = 10.0 + (mem_ratio * 22.0);
        push_responsiveness_point(ui, next_y);
    }

    if !batch.model_progress.is_empty() {
        // Apply to the shared catalog snapshot once, then rebuild rows only for changed ids.
        let mut cat = (*shared.catalog.load()).as_ref().clone(); // ModelCatalog (deep clone)
        for (model_id, progress, status, installed) in &batch.model_progress {
            cat.set_progress(model_id, *progress, status, *installed);
        }
        shared.store_catalog(Arc::new(cat));

        // Targeted row updates on the Slint model.
        let model_rc = ui.get_models();
        if let Some(vec_model) = model_rc.as_any().downcast_ref::<VecModel<ModelItem>>() {
            let prefs = shared.prefs.load();
            for (model_id, progress, status, installed) in &batch.model_progress {
                let clamped = progress.clamp(0.0, 1.0);
                let done = *installed && clamped >= 1.0;
                let saved_enabled = prefs.get_model_enabled(model_id);
                let next_enabled = if done { saved_enabled } else { false };
                let next_status = if done {
                    if next_enabled { "Active" } else { "Inactive" }
                } else {
                    status.as_str()
                };
                for row_idx in 0..vec_model.row_count() {
                    if let Some(mut item) = vec_model.row_data(row_idx) {
                        if item.id.as_str() == model_id {
                            item.progress = clamped;
                            item.installed = done;
                            item.downloading = !done;
                            item.enabled = next_enabled;
                            item.status_text = next_status.into();
                            vec_model.set_row_data(row_idx, item);
                            break;
                        }
                    }
                }
            }
        }
    }
}

// ───────────────────────────── App entry ─────────────────────────────

pub fn run_app() -> Result<(), slint::PlatformError> {
    let ui = MainWindow::new()?;

    let initial_prefs = prefs_io::load_prefs();
    let initial_license = check_startup_license();
    let default_models_dir = avoicia_packs::default_models_dir()
        .unwrap_or_else(|_| PathBuf::from("sherpa_onnx_asr_model"));
    let initial_catalog: CatalogSnapshot = ModelCatalog::new(default_models_dir);

    let shared = UiShared::new(initial_prefs, initial_license, initial_catalog);

    // Debounced off-thread prefs writer.
    prefs_io::spawn_prefs_writer(shared.clone());

    // Initial UI population.
    {
        let prefs = shared.prefs.load();
        if let Some(ref lang) = prefs.selected_lang {
            if !lang.is_empty() {
                ui.set_selected_lang(lang.clone().into());
            }
        }
        ui.set_terms_accepted(prefs.terms_accepted);
        ui.set_active_tab(if prefs.terms_accepted { 0 } else { 3 });
    }
    sync_license_ui(&ui, &shared);
    sync_models_to_ui(&ui, &shared);

    let transport = Arc::new(TransportClient::connect_and_spawn());
    ui.set_transport_mode(transport.active_kind.label().into());
    if !transport.is_connected() {
        ui.set_transcript(
            "Kernel did not connect within 5 seconds. Restart Avoicia to retry.".into(),
        );
    }

    // Event batcher.
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(rx) = transport.take_event_receiver() {
        spawn_event_batcher(ui.as_weak(), shared.clone(), rx);
    }

    // ── License callbacks ──
    {
        let ui_weak = ui.as_weak();
        let shared = shared.clone();
        ui.on_recover_license(move || {
            let next = match apply_license_recovery() {
                Ok(state) => state,
                Err(err) => LicenseGateState::NeedsRecovery(err),
            };
            shared.set_license(next);
            if let Some(ui) = ui_weak.upgrade() {
                sync_license_ui(&ui, &shared);
            }
        });
    }
    {
        let ui_weak = ui.as_weak();
        let shared = shared.clone();
        ui.on_deactivate_license(move || {
            if let Ok(state) = apply_license_deactivation() {
                shared.set_license(state);
                if let Some(ui) = ui_weak.upgrade() {
                    sync_license_ui(&ui, &shared);
                }
            }
        });
    }

    // ── Capture toggle ──
    {
        let ui_weak = ui.as_weak();
        let transport = transport.clone();
        let shared = shared.clone();
        ui.on_toggle_capture(move || {
            let Some(ui) = ui_weak.upgrade() else { return };
            let next_recording = !ui.get_recording();
            let lang = ui.get_selected_lang().to_string();

            if next_recording {
                if !shared.is_licensed() {
                    ui.set_transcript("License is not active yet.".into());
                    return;
                }
                let model_rc = ui.get_models();
                let mut any_matching = false;
                let mut any_enabled = false;
                if let Some(vec_model) = model_rc.as_any().downcast_ref::<VecModel<ModelItem>>() {
                    for i in 0..vec_model.row_count() {
                        if let Some(item) = vec_model.row_data(i) {
                            if item.lang.as_str() == lang {
                                any_matching = true;
                                if item.installed && !item.downloading && item.enabled {
                                    any_enabled = true;
                                    break;
                                }
                            }
                        }
                    }
                }
                if any_matching && !any_enabled {
                    ui.set_transcript(
                        format!("Language pack for '{lang}' is turned off — open Languages and tap Inactive to turn it back on.")
                            .into(),
                    );
                    return;
                }
            }

            ui.set_recording(next_recording);
            push_responsiveness_point(&ui, if next_recording { 12.0 } else { 22.0 });
            let cmd = if next_recording {
                UiCommand::StartCapture { lang }
            } else {
                UiCommand::StopCapture
            };
            match transport.send_command(&cmd) {
                Ok(()) => UiShared::incr(&shared.metrics.commands_sent),
                Err(_) => UiShared::incr(&shared.metrics.commands_failed),
            }
        });
    }

    // ── Language select ──
    {
        let transport = transport.clone();
        let shared = shared.clone();
        ui.on_select_language(move |lang| {
            let lang_str = lang.to_string();
            shared.update_prefs(|p| {
                if p.selected_lang.as_deref() != Some(lang_str.as_str()) {
                    p.selected_lang = Some(lang_str.clone());
                }
            });
            let _ = transport.send_command(&UiCommand::SelectLanguage { lang: lang_str });
        });
    }

    // ── Model download ──
    {
        let transport = transport.clone();
        let shared = shared.clone();
        ui.on_request_model_download(move |model_id| {
            if !shared.is_licensed() {
                return;
            }
            let id_str = model_id.to_string();
            let license_tier = match &**shared.license.load() {
                LicenseGateState::Licensed { tier, .. } => *tier,
                _ => return,
            };

            // The download worker emits `ModelProgress { progress: 0.0,
            // status: "Starting download...", installed: false }` as its first
            // event, which flips the row to "downloading" via the batcher. No
            // pre-spawn mutation here, so a failed thread spawn leaves the row in
            // its previous (not-downloaded) state rather than stuck at "Starting".
            download::spawn_model_download(
                id_str,
                license_tier,
                shared.clone(),
                transport.event_sender(),
            );
        });
    }
    {
        let transport = transport.clone();
        let shared = shared.clone();
        let ui_weak = ui.as_weak();
        ui.on_cancel_model_download(move |model_id| {
            let id_str = model_id.to_string();
            let mut cat = (*shared.catalog.load()).as_ref().clone(); // ModelCatalog (deep clone)
            cat.cancel_download(&id_str);
            shared.store_catalog(Arc::new(cat));
            if let Some(ui) = ui_weak.upgrade() {
                sync_models_to_ui(&ui, &shared);
            }
            let _ = transport.send_command(&UiCommand::CancelModelDownload { model_id: id_str });
        });
    }

    // ── Toggle model active ──
    {
        let ui_weak = ui.as_weak();
        let shared = shared.clone();
        ui.on_toggle_model_active(move |model_id| {
            let Some(ui) = ui_weak.upgrade() else { return };
            let id_str = model_id.to_string();
            let model_rc = ui.get_models();
            if let Some(vec_model) = model_rc.as_any().downcast_ref::<VecModel<ModelItem>>() {
                for row_idx in 0..vec_model.row_count() {
                    if let Some(mut item) = vec_model.row_data(row_idx) {
                        if item.id.as_str() == id_str && item.installed && !item.downloading {
                            item.enabled = !item.enabled;
                            item.status_text = if item.enabled {
                                "Active".into()
                            } else {
                                "Inactive".into()
                            };
                            shared.update_prefs(|p| p.set_model_enabled(&id_str, item.enabled));
                            vec_model.set_row_data(row_idx, item);
                            break;
                        }
                    }
                }
            }
        });
    }

    // ── Approve / reject ──
    {
        let ui_weak = ui.as_weak();
        let transport = transport.clone();
        let shared = shared.clone();
        ui.on_approve_intent(move || {
            if !shared.is_licensed() {
                if let Some(ui) = ui_weak.upgrade() {
                    ui.set_intent_summary(shared.license.load().summary().into());
                }
                return;
            }
            let _ = transport.send_command(&UiCommand::ApproveIntent);
            if let Some(ui) = ui_weak.upgrade() {
                ui.set_intent_summary("Approved — action applied".into());
            }
        });
    }
    {
        let ui_weak = ui.as_weak();
        let transport = transport.clone();
        ui.on_reject_intent(move || {
            let _ = transport.send_command(&UiCommand::RejectIntent);
            if let Some(ui) = ui_weak.upgrade() {
                ui.set_intent_summary("Rejected — action skipped".into());
            }
        });
    }

    // ── Terms ──
    {
        let shared = shared.clone();
        ui.on_accept_terms(move || {
            shared.update_prefs(|p| {
                if !p.terms_accepted {
                    p.terms_accepted = true;
                }
            });
        });
    }

    // ── Docs ──
    ui.on_open_docs(move |url| {
        let url_str = url.to_string();
        #[cfg(target_os = "linux")]
        let _ = std::process::Command::new("xdg-open").arg(&url_str).spawn();
        #[cfg(target_os = "macos")]
        let _ = std::process::Command::new("open").arg(&url_str).spawn();
        #[cfg(target_os = "windows")]
        let _ = std::process::Command::new("cmd")
            .args(["/C", "start", &url_str])
            .spawn();
        let _ = url_str;
    });

    ui.run()
}
