pub mod models;
pub mod transport;

use models::ModelCatalog;
use serde::{Deserialize, Serialize};
use slint::{Model, ModelRc, VecModel};
use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;
use std::rc::Rc;
use transport::{EngineEvent, TransportClient, UiCommand};

#[cfg(all(not(target_arch = "wasm32"), feature = "native-integrity"))]
use avoicia_packs::{
    activate_product_license, deactivate_product_machine, default_product_state_dir,
    recover_product_binding, verify_product_startup,
};

slint::include_modules!();

#[derive(Debug, Default, Serialize, Deserialize)]
struct PersistedPrefs {
    #[serde(default)]
    selected_lang: Option<String>,
    #[serde(default)]
    terms_accepted: bool,
    /// Maps model `id` -> `enabled` (`true` = Active, `false` = Inactive)
    #[serde(default)]
    model_enabled: HashMap<String, bool>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LicenseGateState {
    Licensed {
        tier: u8,
        max_devices: u8,
        expires_unix: u64,
    },
    NeedsActivation(String),
    NeedsRecovery(String),
    Unconfigured(String),
}

impl LicenseGateState {
    pub fn is_licensed(&self) -> bool {
        matches!(self, Self::Licensed { .. })
    }

    pub fn summary(&self) -> String {
        match self {
            Self::Licensed {
                tier,
                max_devices,
                expires_unix,
            } => format!("Licensed (tier={tier}, max_devices={max_devices}, expires={expires_unix})"),
            Self::NeedsActivation(msg)
            | Self::NeedsRecovery(msg)
            | Self::Unconfigured(msg) => msg.clone(),
        }
    }
}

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
        Err(err) => LicenseGateState::NeedsActivation(format!(
            "License verification failed ({err})."
        )),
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

fn prefs_file_path() -> PathBuf {
    let base = std::env::var_os("XDG_DATA_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local/share")))
        .or_else(|| std::env::var_os("LOCALAPPDATA").map(PathBuf::from))
        .unwrap_or_else(|| PathBuf::from("."));
    base.join("avoicia").join("prefs.json")
}

fn load_prefs() -> PersistedPrefs {
    let path = prefs_file_path();
    fs::read_to_string(&path)
        .ok()
        .and_then(|raw| serde_json::from_str::<PersistedPrefs>(&raw).ok())
        .unwrap_or_default()
}

fn save_prefs(prefs: &PersistedPrefs) {
    let path = prefs_file_path();
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    if let Ok(json) = serde_json::to_string_pretty(prefs) {
        let _ = fs::write(path, json);
    }
}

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

pub fn run_app() -> Result<(), slint::PlatformError> {
    let ui = MainWindow::new()?;
    let prefs = Rc::new(std::cell::RefCell::new(load_prefs()));
    let license_state = Rc::new(std::cell::RefCell::new(check_startup_license()));

    {
        let p = prefs.borrow();
        if let Some(ref lang) = p.selected_lang {
            if !lang.is_empty() {
                ui.set_selected_lang(lang.clone().into());
            }
        }
        ui.set_terms_accepted(p.terms_accepted);
        ui.set_active_tab(if p.terms_accepted { 0 } else { 3 });
    }

    let sync_license_ui = {
        let ui_weak = ui.as_weak();
        let license_state = license_state.clone();
        move || {
            let Some(ui) = ui_weak.upgrade() else {
                return;
            };
            let state = license_state.borrow();
            ui.set_is_licensed(state.is_licensed());
            ui.set_needs_recovery(matches!(*state, LicenseGateState::NeedsRecovery(_)));
            ui.set_license_status_text(state.summary().into());
            ui.set_intent_summary(state.summary().into());
        }
    };
    sync_license_ui();

    let default_models_dir = std::env::var("AVOICIA_MODEL_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("sherpa_onnx_asr_model"));

    let transport = Rc::new(TransportClient::connect("ws://127.0.0.1:9001/avoicia"));
    let catalog = Rc::new(std::cell::RefCell::new(ModelCatalog::new(
        default_models_dir,
    )));

    ui.set_transport_mode(transport.active_kind.label().into());

    let sync_models_to_ui = {
        let ui_weak = ui.as_weak();
        let catalog = catalog.clone();
        let prefs = prefs.clone();
        move || {
            let Some(ui) = ui_weak.upgrade() else {
                return;
            };
            let cat = catalog.borrow();
            let saved = prefs.borrow();
            let slint_items: Vec<ModelItem> = cat
                .items
                .iter()
                .map(|m| {
                    let enabled = if !m.installed {
                        false
                    } else {
                        *saved.model_enabled.get(m.spec.id).unwrap_or(&true)
                    };
                    let status_text = if !m.installed {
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
                        installed: m.installed,
                        enabled,
                        downloading: m.downloading,
                        progress: m.progress,
                        status_text: status_text.into(),
                    }
                })
                .collect();
            ui.set_models(ModelRc::new(VecModel::from(slint_items)));
        }
    };

    sync_models_to_ui();

    #[cfg(not(target_arch = "wasm32"))]
    if let Some(rx) = transport.take_event_receiver() {
        let ui_weak = ui.as_weak();
        std::thread::spawn(move || {
            while let Ok(ev) = rx.recv() {
                let ui_weak = ui_weak.clone();
                let _ = slint::invoke_from_event_loop(move || {
                    let Some(ui) = ui_weak.upgrade() else {
                        return;
                    };
                    match ev {
                        EngineEvent::TransportConnected { kind } => {
                            ui.set_transport_mode(kind.label().into());
                            push_responsiveness_point(&ui, 16.0);
                        }
                        EngineEvent::PartialTranscript { text } => {
                            ui.set_transcript(text.into());
                            push_responsiveness_point(&ui, 14.0);
                        }
                        EngineEvent::FinalTranscript { text, elapsed_ms } => {
                            ui.set_transcript(format!("{text} ({elapsed_ms:.1} ms)").into());
                            let clamped_ms = elapsed_ms.clamp(50.0, 2000.0);
                            let next_y = 8.0 + (((clamped_ms - 50.0) / 1950.0) * 26.0) as f32;
                            push_responsiveness_point(&ui, next_y);
                        }
                        EngineEvent::IntentResult {
                            kind,
                            decision,
                            confidence,
                            requires_approval,
                        } => {
                            let gate = if requires_approval {
                                "Approval required"
                            } else {
                                "No approval required"
                            };
                            ui.set_intent_summary(
                                format!("{kind} | {decision} | conf={confidence:.3} | {gate}")
                                    .into(),
                            );
                        }
                        EngineEvent::ModelProgress {
                            model_id,
                            progress,
                            status,
                            installed,
                        } => {
                            let model_rc = ui.get_models();
                            if let Some(vec_model) =
                                model_rc.as_any().downcast_ref::<VecModel<ModelItem>>()
                            {
                                for row_idx in 0..vec_model.row_count() {
                                    if let Some(mut item) = vec_model.row_data(row_idx) {
                                        if item.id.as_str() == model_id {
                                            let clamped = progress.clamp(0.0, 1.0);
                                            item.progress = clamped;
                                            item.installed = installed;
                                            if installed {
                                                item.enabled = true;
                                            }
                                            item.downloading = !installed && clamped > 0.0;
                                            item.status_text = status.into();
                                            vec_model.set_row_data(row_idx, item);
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                        EngineEvent::Telemetry { rss_mib, hwm_mib } => {
                            ui.set_telemetry_summary(
                                format!("RSS: {rss_mib:.2} MiB | HWM: {hwm_mib:.2} MiB").into(),
                            );
                            let mem_ratio = ((rss_mib / 512.0).clamp(0.05, 1.0)) as f32;
                            let next_y = 10.0 + (mem_ratio * 22.0);
                            push_responsiveness_point(&ui, next_y);
                        }
                    }
                });
            }
        });
    }

    {
        let license_state = license_state.clone();
        let sync = sync_license_ui.clone();
        ui.on_recover_license(move || {
            let next = match apply_license_recovery() {
                Ok(state) => state,
                Err(err) => LicenseGateState::NeedsRecovery(err),
            };
            *license_state.borrow_mut() = next;
            sync();
        });
    }

    {
        let license_state = license_state.clone();
        let sync = sync_license_ui.clone();
        ui.on_deactivate_license(move || {
            if let Ok(state) = apply_license_deactivation() {
                *license_state.borrow_mut() = state;
                sync();
            }
        });
    }

    {
        let ui_weak = ui.as_weak();
        let transport = transport.clone();
        let license_state = license_state.clone();
        ui.on_toggle_capture(move || {
            let Some(ui) = ui_weak.upgrade() else {
                return;
            };
            let next_recording = !ui.get_recording();
            let lang = ui.get_selected_lang().to_string();

            if next_recording {
                if !license_state.borrow().is_licensed() {
                    ui.set_transcript(
                        "License is not active yet.".into(),
                    );
                    return;
                }

                let model_rc = ui.get_models();
                let lang_enabled = if let Some(vec_model) =
                    model_rc.as_any().downcast_ref::<VecModel<ModelItem>>()
                {
                    let matching: Vec<ModelItem> = (0..vec_model.row_count())
                        .filter_map(|i| vec_model.row_data(i))
                        .filter(|item| item.lang.as_str() == lang)
                        .collect();
                    matching.is_empty() || matching.iter().any(|item| item.installed && item.enabled)
                } else {
                    true
                };

                if !lang_enabled {
                    ui.set_transcript(
                        format!(
                            "Language pack for '{lang}' is turned off — open Languages and tap Inactive to turn it back on."
                        )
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
            let _ = transport.send_command(&cmd);
        });
    }

    {
        let transport = transport.clone();
        let prefs = prefs.clone();
        ui.on_select_language(move |lang| {
            let lang_str = lang.to_string();
            {
                let mut p = prefs.borrow_mut();
                p.selected_lang = Some(lang_str.clone());
                save_prefs(&p);
            }
            let _ = transport.send_command(&UiCommand::SelectLanguage { lang: lang_str });
        });
    }

    {
        let catalog = catalog.clone();
        let transport = transport.clone();
        let sync = sync_models_to_ui.clone();
        let license_state = license_state.clone();
        ui.on_request_model_download(move |model_id| {
            if !license_state.borrow().is_licensed() {
                return;
            }
            let id_str = model_id.to_string();
            catalog.borrow_mut().start_download(&id_str);
            let _ = transport.send_command(&UiCommand::RequestModelDownload { model_id: id_str });
            sync();
        });
    }

    {
        let catalog = catalog.clone();
        let transport = transport.clone();
        let sync = sync_models_to_ui.clone();
        ui.on_cancel_model_download(move |model_id| {
            let id_str = model_id.to_string();
            catalog.borrow_mut().cancel_download(&id_str);
            let _ = transport.send_command(&UiCommand::CancelModelDownload { model_id: id_str });
            sync();
        });
    }

    {
        let ui_weak = ui.as_weak();
        let prefs = prefs.clone();
        ui.on_toggle_model_active(move |model_id| {
            let Some(ui) = ui_weak.upgrade() else {
                return;
            };
            let id_str = model_id.to_string();
            let model_rc = ui.get_models();
            if let Some(vec_model) = model_rc.as_any().downcast_ref::<VecModel<ModelItem>>() {
                for row_idx in 0..vec_model.row_count() {
                    if let Some(mut item) = vec_model.row_data(row_idx) {
                        if item.id.as_str() == id_str && item.installed {
                            item.enabled = !item.enabled;
                            item.status_text = if item.enabled {
                                "Active".into()
                            } else {
                                "Inactive".into()
                            };
                            {
                                let mut p = prefs.borrow_mut();
                                p.model_enabled.insert(id_str.clone(), item.enabled);
                                save_prefs(&p);
                            }
                            vec_model.set_row_data(row_idx, item);
                            break;
                        }
                    }
                }
            }
        });
    }

    {
        let ui_weak = ui.as_weak();
        let transport = transport.clone();
        let license_state = license_state.clone();
        ui.on_approve_intent(move || {
            if !license_state.borrow().is_licensed() {
                if let Some(ui) = ui_weak.upgrade() {
                    ui.set_intent_summary(license_state.borrow().summary().into());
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

    {
        let prefs = prefs.clone();
        ui.on_accept_terms(move || {
            let mut p = prefs.borrow_mut();
            p.terms_accepted = true;
            save_prefs(&p);
        });
    }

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
    });

    ui.run()
}
