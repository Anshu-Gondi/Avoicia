//! Message types exchanged between kernel threads.
//!
//! All messages are owned values sent over `crossbeam_channel`. The native
//! `VoiceEngine` is `!Send + !Sync` and is never sent across threads; only
//! these plain Rust messages cross thread boundaries.

use avoicia_ipc::protocol::EngineEvent;
use crossbeam_channel::{Receiver, Sender};

/// IPC thread -> VoiceEngine thread.
pub enum EngineMsg {
    StartCapture { lang: String },
    StopCapture,
    SelectLanguage { lang: String },
    Shutdown,
}

/// IPC thread / capture thread -> ASR thread.
pub enum AsrMsg {
    SetLanguage {
        lang: String,
    },
    /// One utterance's worth of PCM to transcribe.
    Transcribe {
        pcm: Vec<i16>,
    },
    Shutdown,
}

/// VoiceEngine thread -> capture I/O thread.
pub enum CaptureMsg {
    Start { lang: String },
    Stop,
    Shutdown,
}

/// Any thread -> IPC thread (and then to the UI).
pub type EventSender = Sender<EngineEvent>;

/// Capture thread -> VoiceEngine thread: one 20 ms PCM16 frame.
pub type PcmSender = Sender<Vec<i16>>;
pub type PcmReceiver = Receiver<Vec<i16>>;
