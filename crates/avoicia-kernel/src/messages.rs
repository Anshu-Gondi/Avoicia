//! Message types exchanged between kernel threads.
//!
//! All messages are owned values sent over `crossbeam_channel`. The native
//! `VoiceEngine` is `!Send + !Sync` and is never sent across threads; only
//! these plain Rust messages cross thread boundaries.

use avoicia_ipc::protocol::{ContinueSep, EngineEvent};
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
    /// Approve the pending draft (MakeList today; financial intents later).
    /// `draft_id` is echoed from the IntentResult so a stale approval for a
    /// superseded draft can be ignored.
    Approve {
        draft_id: Option<u64>,
    },
    Reject {
        draft_id: Option<u64>,
    },
    /// Enter continue mode. The next `Transcribe` appends the new utterance
    /// to the stored last-result transcript with `sep` instead of treating
    /// it as fresh. Single-shot: the flag clears after the next `Transcribe`.
    Continue {
        sep: ContinueSep,
    },
    /// Drop the last-result transcript and any pending draft. The backend
    /// is left loaded — the user is clearing the UI, not shutting down.
    ClearTranscript,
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
