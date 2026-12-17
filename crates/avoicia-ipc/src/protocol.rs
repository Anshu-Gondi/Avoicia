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
    },
    IntentResult {
        kind: String,
        decision: String,
        confidence: f32,
        requires_approval: bool,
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
}
