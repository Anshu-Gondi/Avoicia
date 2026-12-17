//! Desktop backend using FastIPC shared-memory streams.
//!
//! Only compiled on x86-64 / ARM64 Linux, Windows, and Apple Silicon macOS.
//! The server side (`avoicia-kernel`) creates the channel and accepts one
//! client. The client side (`avoicia-ui`) connects with a timeout. Each
//! connection has one ring per direction. Peer death is reported immediately
//! as `fipc::Error::Disconnected`.

use std::sync::Mutex;
use std::time::Duration;

use crate::{CHANNEL_NAME, IpcError, MAX_FRAME_SIZE, RING_CAPACITY, Result};

/// Backend identifier for diagnostics and telemetry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendKind {
    Fipc,
}

impl BackendKind {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Fipc => "fipc",
        }
    }
}

/// Server-side listener. Created by the kernel process.
pub struct Listener {
    inner: fipc::Listener,
}

impl Listener {
    /// Create the named channel with the configured ring capacity.
    pub fn create() -> Result<Self> {
        let inner = fipc::stream::create(CHANNEL_NAME, RING_CAPACITY)
            .map_err(|e| IpcError::Transport(format!("fipc create: {e}")))?;
        Ok(Self { inner })
    }

    /// Wait for the UI to connect, up to `timeout`.
    pub fn accept(&mut self, timeout: Duration) -> Result<Conn> {
        let inner = self.inner.accept(Some(timeout)).map_err(map_fipc)?;
        Ok(Conn {
            inner: Mutex::new(inner),
        })
    }
}

/// Client-side connection. Created by the UI process.
pub struct Conn {
    inner: Mutex<fipc::Connection>,
}

impl Conn {
    /// Connect to the named channel, waiting at most `timeout`.
    pub fn connect(timeout: Duration) -> Result<Self> {
        let inner = fipc::stream::connect(CHANNEL_NAME, timeout).map_err(map_fipc)?;
        Ok(Self {
            inner: Mutex::new(inner),
        })
    }

    /// Backend identifier for this connection.
    pub const fn kind(&self) -> BackendKind {
        BackendKind::Fipc
    }

    /// Send one frame. Rejects frames larger than `MAX_FRAME_SIZE`.
    pub fn send(&self, frame: &[u8]) -> Result<()> {
        if frame.len() > MAX_FRAME_SIZE {
            return Err(IpcError::FrameTooLarge);
        }
        let mut inner = self.inner.lock().map_err(|_| IpcError::Disconnected)?;
        inner.send(frame, None).map_err(map_fipc)
    }

    /// Receive one frame, waiting at most `timeout`.
    pub fn recv_timeout(&self, timeout: Duration) -> Result<Vec<u8>> {
        let mut inner = self.inner.lock().map_err(|_| IpcError::Disconnected)?;
        inner.receive(Some(timeout)).map_err(map_fipc)
    }

    /// Non-blocking receive. Returns `Ok(None)` when no frame is ready.
    pub fn try_recv(&self) -> Result<Option<Vec<u8>>> {
        let mut inner = self.inner.lock().map_err(|_| IpcError::Disconnected)?;
        match inner.receive(Some(Duration::ZERO)) {
            Ok(frame) => Ok(Some(frame)),
            Err(fipc::Error::Timeout) => Ok(None),
            Err(fipc::Error::Disconnected) => Err(IpcError::Disconnected),
            Err(other) => Err(IpcError::Transport(format!("fipc try_recv: {other}"))),
        }
    }
}

fn map_fipc(e: fipc::Error) -> IpcError {
    match e {
        fipc::Error::Timeout => IpcError::Timeout,
        fipc::Error::Disconnected => IpcError::Disconnected,
        other => IpcError::Transport(format!("fipc: {other}")),
    }
}
