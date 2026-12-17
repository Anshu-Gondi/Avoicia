//! VoiceEngine thread.
//!
//! Owns `VoiceEngine`, which is `!Send + !Sync`. The engine is constructed on
//! this thread and never moved. Consumes PCM frames from the capture thread
//! and produces DSP/VQ work; the ASR and intent work happens on the ASR thread.

use crate::messages::{CaptureMsg, EngineMsg, EventSender, PcmReceiver};
use avoicia_ipc::protocol::EngineEvent;
use crossbeam_channel::{Receiver, Sender};
use std::thread;
use std::time::Duration;

pub fn engine_thread_main(
    engine_rx: Receiver<EngineMsg>,
    pcm_rx: PcmReceiver,
    io_tx: Sender<CaptureMsg>,
    ev_tx: EventSender,
) {
    // VoiceEngine is constructed HERE and never moved off this thread.
    let mut engine: Option<avoicia_core::engine::VoiceEngine> = None;
    let mut capturing = false;
    let mut sample_pos: u64 = 0;
    let mut frame_idx: u64 = 0;

    loop {
        // 1. Handle control messages.
        while let Ok(msg) = engine_rx.try_recv() {
            match msg {
                EngineMsg::StartCapture { lang } => {
                    // Lazy-load the engine on first capture (option a).
                    if engine.is_none() {
                        let cfg = avoicia_core::engine::EngineConfig::default();
                        match avoicia_core::engine::VoiceEngine::new(cfg) {
                            Ok(mut e) => {
                                if let Err(err) = e.select_language(&lang) {
                                    let _ = ev_tx.send(EngineEvent::KernelError {
                                        message: format!("select_language failed: {err}"),
                                    });
                                    continue;
                                }
                                if let Err(err) = e.start() {
                                    let _ = ev_tx.send(EngineEvent::KernelError {
                                        message: format!("engine start failed: {err}"),
                                    });
                                    continue;
                                }
                                engine = Some(e);
                            }
                            Err(err) => {
                                let _ = ev_tx.send(EngineEvent::KernelError {
                                    message: format!("VoiceEngine init failed: {err}"),
                                });
                                continue;
                            }
                        }
                    }
                    capturing = true;
                    sample_pos = 0;
                    frame_idx = 0;
                    // Signal the capture thread to start ffmpeg for `lang`.
                    let _ = io_tx.send(CaptureMsg::Start { lang });
                }
                EngineMsg::StopCapture => {
                    capturing = false;
                    if let Some(ref mut e) = engine {
                        let _ = e.stop();
                    }
                    // Tell the capture thread to stop ffmpeg; it will forward
                    // the utterance PCM to the ASR thread.
                    let _ = io_tx.send(CaptureMsg::Stop);
                }
                EngineMsg::SelectLanguage { lang } => {
                    if let Some(ref mut e) = engine {
                        if let Err(err) = e.select_language(&lang) {
                            let _ = ev_tx.send(EngineEvent::KernelError {
                                message: format!("select_language failed: {err}"),
                            });
                        }
                    }
                }
                EngineMsg::Shutdown => {
                    if let Some(ref mut e) = engine {
                        let _ = e.stop();
                        e.shutdown();
                    }
                    return;
                }
            }
        }

        // 2. If capturing, process one PCM frame per iteration.
        if capturing {
            if let Ok(frame) = pcm_rx.try_recv() {
                if let Some(ref mut e) = engine {
                    let ts_ns = frame_idx.saturating_mul(20_000_000);
                    match e.process_pcm16_frame(&frame, ts_ns, sample_pos) {
                        Ok(_summary) => {
                            // Drain DSP/VQ events (no heap allocation).
                            while let Ok(Some(_ev)) = e.try_pop_event() {}
                            sample_pos = sample_pos.saturating_add(frame.len() as u64);
                            frame_idx += 1;
                        }
                        Err(err) => {
                            let _ = ev_tx.send(EngineEvent::KernelError {
                                message: format!("process_pcm16_frame failed: {err}"),
                            });
                        }
                    }
                }
            }
        }

        thread::sleep(Duration::from_millis(1));
    }
}
