//! Shared protocol types for the Avoicia IPC channel.
//!
//! Both `avoicia-ui` and `avoicia-kernel` encode and decode these types with
//! `postcard`. Because postcard stores no field names, the two crates must use
//! exactly one definition; this module is that definition.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum TransportKind {
    IpcKernel = 1,
    WebSocket = 2,
}

impl TransportKind {
    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::IpcKernel => "IPC",
            Self::WebSocket => "WebSocket",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum UiCommand {
    StartCapture { lang: String },
    StopCapture,
    SelectLanguage { lang: String },
    RequestModelDownload { model_id: String },
    CancelModelDownload { model_id: String },
    ApproveIntent,
    RejectIntent,
    ContinueCapture { lang: String, sep: ContinueSep },
    ClearTranscript,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum EngineEvent {
    TransportConnected {
        kind: TransportKind,
    },
    PartialTranscript {
        text: String,
    },
    FinalTranscript {
        text: String,
        elapsed_ms: f64,
        /// True when this transcript is the result of a ContinueCapture —
        /// the UI should replace the prior transcript (this event carries
        /// the already-concatenated full text, so it's "replace" either
        /// way, but the flag lets the UI animate / label it as a
        /// continuation).
        appended: bool,
    },
    IntentResult {
        kind: String,
        decision: String,
        confidence: f32,
        requires_approval: bool,
        draft_id: Option<u64>, // Some for MakeList, None otherwise
        /// True when the UI may offer a "Continue / Add more" button for
        /// this result. False for financial intents whose slots are all
        /// filled (a continue would be ambiguous — is it a second action
        /// or a slot fill?).
        continuable: bool,
    },
    ModelProgress {
        model_id: String,
        progress: f32,
        status: String,
        installed: bool,
    },
    Telemetry {
        rss_mib: f64,
        hwm_mib: f64,
    },
    /// Emitted when the kernel fails to load a model or hits an ASR error.
    KernelError {
        message: String,
    },
    // `text` is the cumulative prefix for item `index`; `done` is true on
    // the item's final prefix. The UI replaces row `index`'s text with each
    // event rather than appending.
    ListItem {
        index: u32,
        text: String,
        done: bool,
    },
    ListComplete {
        count: u32,
        truncated: bool,
    },
}

/// Separator used when a ContinueCapture appends to the stored transcript.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ContinueSep {
    /// ", " — appends as a new list item. Use for MakeList continuation.
    Comma,
    /// " " — appends as a sentence continuation. Use for financial intents
    /// where a missing slot is being filled ("transfer 500 to Rahul" +
    /// "from savings").
    Space,
}
