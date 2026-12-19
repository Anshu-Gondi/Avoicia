//! Avoicia kernel process.
//!
//! Threading model (4 threads, matching avoicia-core's design):
//!
//! 1. IPC thread (main): creates the listener, accepts the UI, decodes
//!    `UiCommand`, encodes `EngineEvent`. Owns `Conn`.
//! 2. VoiceEngine thread: owns `VoiceEngine` (`!Send + !Sync`). Constructed
//!    here, never moved. Consumes PCM frames, produces DSP/VQ events.
//! 3. ASR thread: owns the Sherpa-ONNX backend and runs avoicia-core's
//!    deterministic intent chain on final text. Model memory (400-980 MiB)
//!    lives only here.
//! 4. I/O threads: audio capture (ffmpeg child stdout -> PCM16 frames), plus
//!    a second I/O thread for telemetry.
//!
//! Threads exchange owned messages over `crossbeam_channel`. The native
//! pipeline is never shared across threads.

mod asr_thread;
mod capture_thread;
mod engine_thread;
mod ipc;
mod messages;
mod telemetry;

use anyhow::{Context, Result};
use avoicia_ipc::codec;
use avoicia_ipc::protocol::{EngineEvent, TransportKind, UiCommand};
use avoicia_ipc::{Conn, IpcError, Listener, STARTUP_TIMEOUT};
use std::thread;
use std::time::Duration;

use ipc::send_event;
use messages::{AsrMsg, CaptureMsg, EngineMsg, PcmSender};

fn main() -> Result<()> {
    // 1. Create listener and accept the UI.
    let mut listener =
        Listener::create().map_err(|e| anyhow::anyhow!("failed to create IPC listener: {e}"))?;
    let conn: Conn = listener
        .accept(STARTUP_TIMEOUT)
        .map_err(|e| anyhow::anyhow!("UI did not connect within {STARTUP_TIMEOUT:?}: {e}"))?;

    // 2. Announce connection immediately so the UI can show progress.
    send_event(
        &conn,
        &EngineEvent::TransportConnected {
            kind: TransportKind::IpcKernel,
        },
    )?;

    // 3. Channels between the four threads.
    let (engine_tx, engine_rx) = crossbeam_channel::unbounded::<EngineMsg>();
    let (asr_tx, asr_rx) = crossbeam_channel::unbounded::<AsrMsg>();
    let (io_tx, io_rx) = crossbeam_channel::unbounded::<CaptureMsg>();
    let (pcm_tx, pcm_rx) = crossbeam_channel::unbounded::<Vec<i16>>();
    let (ev_tx, ev_rx) = crossbeam_channel::unbounded::<EngineEvent>();

    // 4. Spawn the VoiceEngine thread (owns !Send + !Sync VoiceEngine).
    let engine_handle = {
        let ev_tx = ev_tx.clone();
        let io_tx = io_tx.clone();
        thread::Builder::new()
            .name("avoicia-engine".into())
            .spawn(move || engine_thread::engine_thread_main(engine_rx, pcm_rx, io_tx, ev_tx))
            .context("failed to spawn VoiceEngine thread")?
    };

    // 5. Spawn the ASR thread (owns Sherpa-ONNX backend + intent chain).
    let asr_handle = {
        let ev_tx = ev_tx.clone();
        thread::Builder::new()
            .name("avoicia-asr".into())
            .spawn(move || asr_thread::asr_thread_main(asr_rx, ev_tx))
            .context("failed to spawn ASR thread")?
    };

    // 6. Spawn the capture I/O thread (ffmpeg child stdout -> PCM frames).
    let io_handle = {
        let ev_tx = ev_tx.clone();
        let asr_tx = asr_tx.clone();
        let pcm_tx: PcmSender = pcm_tx.clone();
        thread::Builder::new()
            .name("avoicia-capture".into())
            .spawn(move || capture_thread::capture_io_main(io_rx, pcm_tx, asr_tx, ev_tx))
            .context("failed to spawn capture I/O thread")?
    };

    // 7. Second I/O thread: telemetry.
    let io2_handle = {
        let ev_tx = ev_tx.clone();
        thread::Builder::new()
            .name("avoicia-io2".into())
            .spawn(move || telemetry::io2_thread_main(ev_tx))
            .context("failed to spawn second I/O thread")?
    };

    // 8. IPC command loop on the main thread.
    loop {
        while let Ok(ev) = ev_rx.try_recv() {
            if let Err(e) = send_event(&conn, &ev) {
                eprintln!("[kernel] failed to send event: {e}");
                break;
            }
        }

        match conn.recv_timeout(Duration::from_millis(50)) {
            Ok(frame) => {
                let cmd: UiCommand = match codec::decode(&frame) {
                    Ok(c) => c,
                    Err(e) => {
                        eprintln!("[kernel] bad command frame: {e}");
                        continue;
                    }
                };
                match cmd {
                    UiCommand::StartCapture { lang } => {
                        let _ = asr_tx.send(AsrMsg::SetLanguage { lang: lang.clone() });
                        let _ = engine_tx.send(EngineMsg::StartCapture { lang });
                    }
                    UiCommand::StopCapture => {
                        let _ = engine_tx.send(EngineMsg::StopCapture);
                    }
                    UiCommand::SelectLanguage { lang } => {
                        let _ = asr_tx.send(AsrMsg::SetLanguage { lang: lang.clone() });
                        let _ = engine_tx.send(EngineMsg::SelectLanguage { lang });
                    }
                    UiCommand::RequestModelDownload { .. }
                    | UiCommand::CancelModelDownload { .. } => {
                        // Model downloads are owned by avoicia-ui via avoicia-packs.
                    }
                    UiCommand::ApproveIntent => {
                        let _ = asr_tx.send(AsrMsg::Approve { draft_id: None });
                    }
                    UiCommand::RejectIntent => {
                        let _ = asr_tx.send(AsrMsg::Reject { draft_id: None });
                    }
                    UiCommand::ContinueCapture { lang, sep } => {
                        // Set language first so the backend reloads with the right model if
                        // it was unloaded on approval. Then set continue mode (so the next
                        // Transcribe appends), then start capture.
                        let _ = asr_tx.send(AsrMsg::SetLanguage { lang: lang.clone() });
                        let _ = asr_tx.send(AsrMsg::Continue { sep });
                        let _ = engine_tx.send(EngineMsg::StartCapture { lang });
                    }
                    UiCommand::ClearTranscript => {
                        let _ = asr_tx.send(AsrMsg::ClearTranscript);
                    }
                }
            }
            Err(IpcError::Timeout) => continue,
            Err(IpcError::Disconnected) => {
                let _ = engine_tx.send(EngineMsg::Shutdown);
                let _ = asr_tx.send(AsrMsg::Shutdown);
                let _ = io_tx.send(CaptureMsg::Shutdown);
                let _ = engine_handle.join();
                let _ = asr_handle.join();
                let _ = io_handle.join();
                let _ = io2_handle.join();
                return Ok(());
            }
            Err(e) => {
                eprintln!("[kernel] IPC recv failed: {e}");
                let _ = engine_tx.send(EngineMsg::Shutdown);
                let _ = asr_tx.send(AsrMsg::Shutdown);
                let _ = io_tx.send(CaptureMsg::Shutdown);
                return Err(anyhow::anyhow!("IPC recv failed: {e}"));
            }
        }
    }
}
