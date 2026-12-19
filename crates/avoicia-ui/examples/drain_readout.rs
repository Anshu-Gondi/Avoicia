//! Drive N EngineEvents through the real UI event batcher and print the
//! UI-thread drain metrics: last_drain_ns / max_drain_ns vs the 300 µs target.
//!
//! Usage:
//!   cargo run -p avoicia-ui --example drain_readout --release -- [N_EVENTS]
//!
//! Defaults to 10_000 events. Requires a display (Slint's default backend).
//! Events are mixed across IntentResult / FinalTranscript / ModelProgress so
//! the drain exercises the VecModel row-update branch, which is the most
//! expensive path in `apply_batch`.

use std::sync::Arc;
use std::time::Duration;

use avoicia_ipc::protocol::{EngineEvent, TransportKind};
use avoicia_ui::models::ModelCatalog;
use avoicia_ui::shared::{LicenseGateState, PersistedPrefs, UiShared};
use avoicia_ui::{DRAIN_TARGET_NS, drain_readout};
use slint::ComponentHandle;

fn main() {
    let n: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(10_000);

    // Isolated root so the example never reads or writes the user's real
    // model directory. `ModelCatalog::new` does no network I/O; it only
    // stats files under this root.
    let root = std::env::temp_dir().join("avoicia_drain_readout_models");
    let _ = std::fs::create_dir_all(&root);

    let prefs = PersistedPrefs::default();
    let license = LicenseGateState::Licensed {
        tier: 1,
        max_devices: 1,
        expires_unix: u64::MAX,
    };
    let catalog = ModelCatalog::new(root.clone());
    let shared = UiShared::new(prefs, license, catalog);

    let ui = avoicia_ui::MainWindow::new().expect("create MainWindow");

    // Same channel + batcher path the app uses (`spawn_event_batcher` is
    // private; `spawn_event_batcher_for_bench` is the thin pub wrapper).
    let (tx, rx) = crossbeam_channel::bounded::<EngineEvent>(4096);
    avoicia_ui::spawn_event_batcher_for_bench(ui.as_weak(), shared.clone(), rx);

    // Feeder: one TransportConnected to exercise set_transport_mode, then a
    // mix that keeps every apply_batch branch warm. ModelProgress uses the
    // real catalog id `en_zipformer_f32` so set_progress and the VecModel
    // row-update loop both hit.
    let model_id = "en_zipformer_f32".to_string();
    let feeder = std::thread::spawn(move || {
        let _ = tx.send(EngineEvent::TransportConnected {
            kind: TransportKind::IpcKernel,
        });
        for i in 0..n {
            let ev = match i % 4 {
                0 => EngineEvent::IntentResult {
                    kind: "open_application".to_string(),
                    decision: "approve".to_string(),
                    confidence: 0.93,
                    requires_approval: false,
                },
                1 => EngineEvent::FinalTranscript {
                    text: "the quick brown fox jumps over the lazy dog ".repeat(10),
                    elapsed_ms: 1234.5,
                },
                2 => EngineEvent::ModelProgress {
                    model_id: model_id.clone(),
                    progress: ((i % 100) as f32) / 100.0,
                    status: "Downloading".to_string(),
                    installed: false,
                },
                _ => EngineEvent::PartialTranscript {
                    text: "partial transcript frame".to_string(),
                },
            };
            if tx.send(ev).is_err() {
                break;
            }
        }
        // Dropping `tx` here makes the batcher see Disconnected and exit
        // after one final flush_batch.
    });

    // Quit timer: hide the window after the drain has had time to finish.
    // 10 s is generous for 10k events at 64/4 ms (~0.6 s of batching) plus
    // the UI-thread drain. If you raise N past ~500k, bump this.
    let quit_handle = {
        let ui_weak = ui.as_weak();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_secs(10));
            if let Some(ui) = ui_weak.upgrade() {
                let _ = ui.window().hide();
            }
        })
    };

    let _ = ui.run();

    feeder.join().expect("feeder");
    let _ = quit_handle.join();

    let r = drain_readout(&shared);
    println!(
        "events={} ui_drains={} last_drain_ns={} max_drain_ns={} target_max_ns={} within_target={}",
        r.events_received,
        r.ui_drains,
        r.last_drain_ns,
        r.max_drain_ns,
        DRAIN_TARGET_NS,
        r.within_target,
    );

    if !r.within_target {
        std::process::exit(1);
    }
}
