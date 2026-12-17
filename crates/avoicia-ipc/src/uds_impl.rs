//! Unix domain socket backend for Android, iOS, and fipc-unsupported desktop
//! configurations.
//!
//! Uses `std::os::unix::net::UnixStream`, available on all Unix-like targets
//! including Android and iOS. Pure Rust standard library; no Java or Swift
//! bridging. Frames are length-prefixed with a 4-byte little-endian header so
//! the byte stream preserves message boundaries.

use std::io::{Read, Write};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::PathBuf;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use crate::{CHANNEL_NAME, IpcError, MAX_FRAME_SIZE, Result};

/// Backend identifier for diagnostics and telemetry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendKind {
    UnixDomainSocket,
}

impl BackendKind {
    pub const fn label(self) -> &'static str {
        match self {
            Self::UnixDomainSocket => "unix-domain-socket",
        }
    }
}

/// Socket path. On Android and iOS the app container is the only writable
/// location; `std::env::temp_dir()` resolves there.
fn socket_path() -> PathBuf {
    std::env::temp_dir().join(format!("{CHANNEL_NAME}.sock"))
}

/// Server-side listener. Created by the kernel process.
pub struct Listener {
    listener: UnixListener,
    path: PathBuf,
}

impl Listener {
    /// Bind the socket and start listening. Removes a stale socket from a
    /// previous crash if present.
    pub fn create() -> Result<Self> {
        let path = socket_path();
        let _ = std::fs::remove_file(&path);
        let listener =
            UnixListener::bind(&path).map_err(|e| IpcError::Transport(format!("uds bind: {e}")))?;
        Ok(Self { listener, path })
    }

    /// Wait for the UI to connect, up to `timeout`.
    pub fn accept(&mut self, timeout: Duration) -> Result<Conn> {
        self.listener
            .set_nonblocking(true)
            .map_err(|e| IpcError::Transport(format!("uds nonblocking: {e}")))?;
        let deadline = Instant::now() + timeout;
        loop {
            match self.listener.accept() {
                Ok((stream, _)) => {
                    stream
                        .set_nonblocking(false)
                        .map_err(|e| IpcError::Transport(format!("uds blocking: {e}")))?;
                    return Ok(Conn {
                        stream: Mutex::new(stream),
                    });
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    if Instant::now() >= deadline {
                        return Err(IpcError::Timeout);
                    }
                    std::thread::sleep(Duration::from_millis(10));
                }
                Err(e) => return Err(IpcError::Transport(format!("uds accept: {e}"))),
            }
        }
    }
}

impl Drop for Listener {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

/// Client-side connection. Created by the UI process.
pub struct Conn {
    stream: Mutex<UnixStream>,
}

impl Conn {
    /// Connect to the socket, waiting at most `timeout`.
    pub fn connect(timeout: Duration) -> Result<Self> {
        let path = socket_path();
        let deadline = Instant::now() + timeout;
        loop {
            match UnixStream::connect(&path) {
                Ok(stream) => {
                    return Ok(Self {
                        stream: Mutex::new(stream),
                    });
                }
                Err(e)
                    if matches!(
                        e.kind(),
                        std::io::ErrorKind::NotFound | std::io::ErrorKind::ConnectionRefused
                    ) =>
                {
                    if Instant::now() >= deadline {
                        return Err(IpcError::Timeout);
                    }
                    std::thread::sleep(Duration::from_millis(10));
                }
                Err(e) => return Err(IpcError::Transport(format!("uds connect: {e}"))),
            }
        }
    }

    /// Backend identifier for this connection.
    pub const fn kind(&self) -> BackendKind {
        BackendKind::UnixDomainSocket
    }

    /// Send one frame as a 4-byte little-endian length followed by the payload.
    pub fn send(&self, frame: &[u8]) -> Result<()> {
        if frame.len() > MAX_FRAME_SIZE {
            return Err(IpcError::FrameTooLarge);
        }
        let mut stream = self.stream.lock().map_err(|_| IpcError::Disconnected)?;
        let len = (frame.len() as u32).to_le_bytes();
        stream
            .write_all(&len)
            .map_err(|e| IpcError::Transport(format!("uds len: {e}")))?;
        stream
            .write_all(frame)
            .map_err(|e| IpcError::Transport(format!("uds body: {e}")))?;
        stream
            .flush()
            .map_err(|e| IpcError::Transport(format!("uds flush: {e}")))?;
        Ok(())
    }

    /// Receive one frame, waiting at most `timeout`.
    pub fn recv_timeout(&self, timeout: Duration) -> Result<Vec<u8>> {
        let mut stream = self.stream.lock().map_err(|_| IpcError::Disconnected)?;
        stream
            .set_read_timeout(Some(timeout))
            .map_err(|e| IpcError::Transport(format!("uds timeout: {e}")))?;

        let mut len_buf = [0u8; 4];
        match stream.read_exact(&mut len_buf) {
            Ok(()) => {}
            Err(e)
                if matches!(
                    e.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                ) =>
            {
                return Err(IpcError::Timeout);
            }
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => {
                return Err(IpcError::Disconnected);
            }
            Err(e) => return Err(IpcError::Transport(format!("uds read len: {e}"))),
        }
        let len = u32::from_le_bytes(len_buf) as usize;
        if len > MAX_FRAME_SIZE {
            return Err(IpcError::FrameTooLarge);
        }
        let mut buf = vec![0u8; len];
        stream
            .read_exact(&mut buf)
            .map_err(|e| IpcError::Transport(format!("uds read body: {e}")))?;
        Ok(buf)
    }

    /// Non-blocking receive. Returns `Ok(None)` when no frame is ready.
    pub fn try_recv(&self) -> Result<Option<Vec<u8>>> {
        use std::io::ErrorKind;
        let mut stream = self.stream.lock().map_err(|_| IpcError::Disconnected)?;
        // Peek the 4-byte length header without consuming it.
        let mut len_buf = [0u8; 4];
        stream
            .set_nonblocking(true)
            .map_err(|e| IpcError::Transport(format!("uds set_nonblocking: {e}")))?;
        let read_result = stream.read(&mut len_buf[..1]);
        // Restore blocking mode before returning.
        stream
            .set_nonblocking(false)
            .map_err(|e| IpcError::Transport(format!("uds set_blocking: {e}")))?;

        match read_result {
            Ok(0) => return Err(IpcError::Disconnected),
            Ok(1) => {
                // We consumed the first byte of the length prefix; read the
                // remaining 3 bytes (blocking is fine, the rest is in flight).
                stream
                    .read_exact(&mut len_buf[1..])
                    .map_err(|e| IpcError::Transport(format!("uds read len tail: {e}")))?;
            }
            Err(e) if e.kind() == ErrorKind::WouldBlock => return Ok(None),
            Err(e) if e.kind() == ErrorKind::UnexpectedEof => return Err(IpcError::Disconnected),
            Err(e) => return Err(IpcError::Transport(format!("uds try_recv len: {e}"))),
        }

        let len = u32::from_le_bytes(len_buf) as usize;
        if len > MAX_FRAME_SIZE {
            return Err(IpcError::FrameTooLarge);
        }
        let mut buf = vec![0u8; len];
        stream
            .read_exact(&mut buf)
            .map_err(|e| IpcError::Transport(format!("uds try_recv body: {e}")))?;
        Ok(Some(buf))
    }
}
