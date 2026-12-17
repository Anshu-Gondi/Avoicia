//! IPC transport layer for Avoicia.
//!
//! Two backends, chosen at compile time:
//!
//! - `fipc` (FastIPC shared-memory streams) on supported desktop targets:
//!   Linux x86-64/ARM64 (glibc 2.34+, AVX2 on x86-64), Windows x64
//!   (Windows 11 / Server 2022+), macOS 14.4+ on Apple Silicon. fipc
//!   reports peer death immediately with no heartbeat or timeout.
//!
//! - Unix domain sockets (`std::os::unix::net::UnixStream`) on Android, iOS,
//!   and any desktop configuration where fipc is unavailable. Pure Rust
//!   standard library; no Java or Swift bridging.
//!
//! Messages are encoded with `postcard`, a compact Serde format using varint
//! encoding. The channel name is fixed to `"avoicia_ipc"`.
//!
//! Callers use the re-exported `Conn` and `Listener` types directly. There is
//! no trait: exactly one backend is compiled per target, so runtime
//! polymorphism would add indirection with no benefit.

pub mod codec;

use std::time::Duration;

/// Fixed IPC channel name shared between `avoicia-ui` and `avoicia-kernel`.
pub const CHANNEL_NAME: &str = "avoicia_ipc";

/// Ring capacity for fipc, one ring per direction: 64 KiB.
/// Our IPC carries structured messages (commands, transcripts, intent
/// results), not raw audio, so 64 KiB is ample.
pub const RING_CAPACITY: usize = 1 << 16;

/// Startup timeout: how long the UI waits for the kernel to connect.
pub const STARTUP_TIMEOUT: Duration = Duration::from_secs(5);

/// Maximum accepted frame size. Frames larger than this are rejected.
/// Structured messages should never approach this; the cap prevents
/// accidental oversized payloads from exhausting memory.
pub const MAX_FRAME_SIZE: usize = 64 * 1024;

/// Errors returned by IPC operations.
#[derive(Debug, thiserror::Error)]
pub enum IpcError {
    #[error("IPC operation timed out")]
    Timeout,

    #[error("peer disconnected")]
    Disconnected,

    #[error("frame exceeds maximum size of {MAX_FRAME_SIZE} bytes")]
    FrameTooLarge,

    #[error("codec error: {0}")]
    Codec(#[from] postcard::Error),

    #[error("transport error: {0}")]
    Transport(String),
}

/// Result alias for IPC operations.
pub type Result<T> = std::result::Result<T, IpcError>;

// ───────────────────────────── Backend selection ─────────────────────────────

// FastIPC supports exactly these four target combinations:
//   x86_64 Linux, aarch64 Linux, x86_64 Windows, aarch64 macOS.
// Anything else (Android, iOS, Intel macOS, 32-bit, musl, non-AVX2 x86-64,
// Windows on ARM) falls back to Unix domain sockets.
//
// The fipc crate's build script refuses other targets, so the condition must
// match the dependency declaration in Cargo.toml exactly. Otherwise Cargo
// resolves fipc for an unsupported target and the build script fails before
// our code is compiled.
#[cfg(any(
    all(target_os = "linux", target_arch = "x86_64"),
    all(target_os = "linux", target_arch = "aarch64"),
    all(target_os = "windows", target_arch = "x86_64"),
    all(target_os = "macos", target_arch = "aarch64")
))]
mod fipc_impl;

#[cfg(not(any(
    all(target_os = "linux", target_arch = "x86_64"),
    all(target_os = "linux", target_arch = "aarch64"),
    all(target_os = "windows", target_arch = "x86_64"),
    all(target_os = "macos", target_arch = "aarch64")
)))]
mod uds_impl;

#[cfg(any(
    all(target_os = "linux", target_arch = "x86_64"),
    all(target_os = "linux", target_arch = "aarch64"),
    all(target_os = "windows", target_arch = "x86_64"),
    all(target_os = "macos", target_arch = "aarch64")
))]
pub use fipc_impl::{BackendKind, Conn, Listener};

#[cfg(not(any(
    all(target_os = "linux", target_arch = "x86_64"),
    all(target_os = "linux", target_arch = "aarch64"),
    all(target_os = "windows", target_arch = "x86_64"),
    all(target_os = "macos", target_arch = "aarch64")
)))]
pub use uds_impl::{BackendKind, Conn, Listener};

pub mod protocol;
