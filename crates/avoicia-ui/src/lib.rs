pub mod models;
pub mod transport;

use models::ModelCatalog;
use slint::{Model, ModelRc, VecModel};
use std::path::PathBuf;
use std::rc::Rc;
use transport::{EngineEvent, TransportClient, UiCommand};

slint::include_modules!();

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
        move || {
            let Some(ui) = ui_weak.upgrade() else {
                return;
            };
            let cat = catalog.borrow();
            let slint_items: Vec<ModelItem> = cat
                .items
                .iter()
                .map(|m| ModelItem {
                    id: m.spec.id.into(),
                    label: m.spec.label.into(),
                    lang: m.spec.lang.into(),
                    mode: m.spec.mode.into(),
                    size_label: m.spec.size_label.into(),
                    installed: m.installed,
                    enabled: m.installed,
                    downloading: m.downloading,
                    progress: m.progress,
                    status_text: m.status_text.clone().into(),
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
        let ui_weak = ui.as_weak();
        let transport = transport.clone();
        ui.on_toggle_capture(move || {
            let Some(ui) = ui_weak.upgrade() else {
                return;
            };
            let next_recording = !ui.get_recording();
            let lang = ui.get_selected_lang().to_string();

            if next_recording {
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
        ui.on_select_language(move |lang| {
            let _ = transport.send_command(&UiCommand::SelectLanguage {
                lang: lang.to_string(),
            });
        });
    }

    {
        let catalog = catalog.clone();
        let transport = transport.clone();
        let sync = sync_models_to_ui.clone();
        ui.on_request_model_download(move |model_id| {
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
        ui.on_approve_intent(move || {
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

    ui.run()
}
