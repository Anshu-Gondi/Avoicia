//! Capture I/O thread.
//!
//! Spawns `ffmpeg` to capture the microphone, reads raw PCM16 mono 16 kHz
//! frames from its stdout, forwards each 20 ms frame to the VoiceEngine
//! thread, and accumulates the utterance. On `Stop`, sends the full utterance
//! to the ASR thread for transcription.

use crate::messages::{AsrMsg, CaptureMsg, EventSender, PcmSender};
use avoicia_ipc::protocol::EngineEvent;
use crossbeam_channel::Receiver;
use std::io::{Read, Write};
use std::process::{Child, Command, Stdio};
use std::time::Duration;

const CAPTURE_FRAME_SAMPLES: usize = 320; // 20 ms at 16 kHz

pub fn capture_io_main(
    io_rx: Receiver<CaptureMsg>,
    pcm_tx: PcmSender,
    asr_tx: crossbeam_channel::Sender<AsrMsg>,
    ev_tx: EventSender,
) {
    let mut active_child: Option<Child> = None;
    let mut utterance: Vec<i16> = Vec::new();
    let mut active_lang = String::new();

    loop {
        match io_rx.recv_timeout(Duration::from_millis(50)) {
            Ok(CaptureMsg::Start { lang }) => {
                active_lang = lang.clone();
                utterance.clear();
                match spawn_ffmpeg_capture(&lang) {
                    Ok(child) => {
                        active_child = Some(child);
                        let _ = ev_tx.send(EngineEvent::PartialTranscript {
                            text: format!("[{lang}] recording 16kHz mono PCM16..."),
                        });
                    }
                    Err(err) => {
                        let _ = ev_tx.send(EngineEvent::KernelError {
                            message: format!("ffmpeg capture failed: {err}"),
                        });
                        active_child = None;
                    }
                }
            }
            Ok(CaptureMsg::Stop) => {
                if let Some(mut child) = active_child.take() {
                    if let Some(mut stdin) = child.stdin.take() {
                        let _ = stdin.write_all(b"q\n");
                    }
                    // Drain remaining PCM from stdout before waiting.
                    if let Some(mut stdout) = child.stdout.take() {
                        let mut buf = [0u8; CAPTURE_FRAME_SAMPLES * 2];
                        loop {
                            match stdout.read(&mut buf) {
                                Ok(0) => break,
                                Ok(n) => {
                                    let samples = bytes_to_i16(&buf[..n]);
                                    if !samples.is_empty() {
                                        utterance.extend_from_slice(&samples);
                                    }
                                }
                                Err(_) => break,
                            }
                        }
                    }
                    let _ = child.wait();

                    if !utterance.is_empty() {
                        let pcm = std::mem::take(&mut utterance);
                        let _ = asr_tx.send(AsrMsg::Transcribe { pcm });
                    }
                    let _ = active_lang;
                }
            }
            Ok(CaptureMsg::Shutdown) => {
                if let Some(mut child) = active_child.take() {
                    if let Some(mut stdin) = child.stdin.take() {
                        let _ = stdin.write_all(b"q\n");
                    }
                    let _ = child.wait();
                }
                return;
            }
            Err(crossbeam_channel::RecvTimeoutError::Timeout) => {
                // While a child is running, read PCM frames and forward to
                // the VoiceEngine thread.
                if let Some(ref mut child) = active_child {
                    if let Some(ref mut stdout) = child.stdout {
                        let mut buf = [0u8; CAPTURE_FRAME_SAMPLES * 2];
                        match stdout.read_exact(&mut buf) {
                            Ok(()) => {
                                let samples = bytes_to_i16(&buf);
                                utterance.extend_from_slice(&samples);
                                let _ = pcm_tx.send(samples);
                            }
                            Err(_) => {
                                // ffmpeg ended; leave child in place for the
                                // Stop handler to reap.
                            }
                        }
                    }
                }
            }
            Err(crossbeam_channel::RecvTimeoutError::Disconnected) => {
                if let Some(mut child) = active_child.take() {
                    if let Some(mut stdin) = child.stdin.take() {
                        let _ = stdin.write_all(b"q\n");
                    }
                    let _ = child.wait();
                }
                return;
            }
        }
    }
}

/// Convert little-endian PCM16 bytes to i16 samples.
#[inline]
fn bytes_to_i16(bytes: &[u8]) -> Vec<i16> {
    bytes
        .chunks_exact(2)
        .map(|p| i16::from_le_bytes([p[0], p[1]]))
        .collect()
}

/// Spawn ffmpeg for `lang`, writing raw PCM16 mono 16 kHz to stdout.
#[cfg(not(any(target_os = "android", target_os = "ios")))]
fn spawn_ffmpeg_capture(_lang: &str) -> std::result::Result<Child, String> {
    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-y", "-v", "error"]);

    #[cfg(target_os = "windows")]
    {
        let device = std::env::var("AVOICIA_AUDIO_DEVICE")
            .unwrap_or_else(|_| "audio=Microphone".to_string());
        cmd.args(["-f", "dshow", "-i", &device]);
    }

    #[cfg(target_os = "macos")]
    {
        let device = std::env::var("AVOICIA_AUDIO_DEVICE").unwrap_or_else(|_| ":0".to_string());
        cmd.args(["-f", "avfoundation", "-i", &device]);
    }

    #[cfg(target_os = "linux")]
    {
        let device =
            std::env::var("AVOICIA_AUDIO_DEVICE").unwrap_or_else(|_| "default".to_string());
        cmd.args(["-f", "pulse", "-i", &device]);
    }

    cmd.args([
        "-af",
        "highpass=f=80,dynaudnorm=f=150:g=15",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-sample_fmt",
        "s16",
        "-f",
        "s16le",
        "pipe:1",
    ])
    .stdin(Stdio::piped())
    .stdout(Stdio::piped())
    .stderr(Stdio::null())
    .spawn()
    .map_err(|e| format!("ffmpeg spawn: {e}"))
}

/// Mobile capture is not wired yet; return a clear error so the UI shows it.
#[cfg(any(target_os = "android", target_os = "ios"))]
fn spawn_ffmpeg_capture(_lang: &str) -> std::result::Result<Child, String> {
    Err("mobile audio capture backend not implemented yet".to_string())
}
