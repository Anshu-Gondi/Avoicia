//! IPC client for the Avoicia kernel.
//!
//! The UI spawns `avoicia-kernel` at startup and connects to it over
//! `avoicia-ipc` (fipc on supported desktop targets, Unix domain sockets
//! elsewhere). Commands are `UiCommand` frames; events are `EngineEvent`
//! frames. Both types come from `avoicia_ipc::protocol`.
//!
//! This module no longer captures audio, runs DSP/VQ, runs ASR, or runs the
//! intent chain -- all of that lives in the kernel process.

use avoicia_ipc::codec;
use avoicia_ipc::protocol::{EngineEvent, TransportKind, UiCommand};
use avoicia_ipc::{Conn, IpcError, STARTUP_TIMEOUT};
use crossbeam_channel::{Receiver, Sender};
use std::process::{Child, Command};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

/// How often the receive thread polls the IPC connection for an event when
/// no command is pending. 200 microseconds keeps `send_command` latency well
/// under the 200-300 microsecond budget.
const POLL_INTERVAL: Duration = Duration::from_micros(200);

/// Thin client around an IPC connection to `avoicia-kernel`.
pub struct TransportClient {
    pub active_kind: TransportKind,
    event_tx: Sender<EngineEvent>,
    event_rx: Mutex<Option<Receiver<EngineEvent>>>,
    cmd_tx: Sender<UiCommand>,
    connected: Arc<AtomicBool>,
    child: Mutex<Option<Child>>,
}

impl TransportClient {
    /// Spawn `avoicia-kernel`, connect over IPC, and start the receive thread.
    ///
    /// On timeout or connect failure, `connected` stays false; the UI shows
    /// an error and waits for user action (no auto-restart).
    pub fn connect_and_spawn() -> Self {
        let (event_tx, event_rx) = crossbeam_channel::unbounded();
        let (cmd_tx, cmd_rx) = crossbeam_channel::unbounded();
        let connected = Arc::new(AtomicBool::new(false));

        // Spawn the kernel binary. It creates the listener and waits for us.
        let child = match Command::new("avoicia-kernel").spawn() {
            Ok(c) => Some(c),
            Err(e) => {
                eprintln!("[ui] failed to spawn avoicia-kernel: {e}");
                None
            }
        };

        // Connect with the startup timeout.
        let conn = match Conn::connect(STARTUP_TIMEOUT) {
            Ok(c) => {
                connected.store(true, Ordering::Release);
                Some(c)
            }
            Err(IpcError::Timeout) => {
                eprintln!(
                    "[ui] kernel did not connect within {STARTUP_TIMEOUT:?}; \
                     showing error and waiting for user action"
                );
                None
            }
            Err(e) => {
                eprintln!("[ui] IPC connect failed: {e}");
                None
            }
        };

        // Receive thread: owns `Conn`. Drains pending commands and sends them,
        // then polls for an incoming event. Non-blocking, so a queued command
        // is sent within one POLL_INTERVAL.
        if let Some(conn) = conn {
            let event_tx = event_tx.clone();
            thread::Builder::new()
                .name("avoicia-ui-ipc".into())
                .spawn(move || {
                    loop {
                        // 1. Drain any pending commands and send them.
                        while let Ok(cmd) = cmd_rx.try_recv() {
                            match codec::encode(&cmd)
                                .and_then(|frame| conn.send(&frame).map_err(IpcError::from))
                            {
                                Ok(()) => {}
                                Err(IpcError::Disconnected) => return,
                                Err(e) => eprintln!("[ui] send_command failed: {e}"),
                            }
                        }

                        // 2. Poll for an incoming event (non-blocking).
                        match conn.try_recv() {
                            Ok(Some(frame)) => match codec::decode::<EngineEvent>(&frame) {
                                Ok(ev) => {
                                    if event_tx.send(ev).is_err() {
                                        return; // UI dropped receiver
                                    }
                                }
                                Err(e) => eprintln!("[ui] bad event frame: {e}"),
                            },
                            Ok(None) => thread::sleep(POLL_INTERVAL),
                            Err(IpcError::Disconnected) => {
                                eprintln!("[ui] kernel disconnected");
                                return;
                            }
                            Err(e) => {
                                eprintln!("[ui] IPC recv failed: {e}");
                                return;
                            }
                        }
                    }
                })
                .ok();
        }

        Self {
            active_kind: TransportKind::IpcKernel,
            event_tx,
            event_rx: Mutex::new(Some(event_rx)),
            cmd_tx,
            connected,
            child: Mutex::new(child),
        }
    }

    /// Take the event receiver. Called once by `run_app` to start the batcher.
    pub fn take_event_receiver(&self) -> Option<Receiver<EngineEvent>> {
        self.event_rx.lock().ok().and_then(|mut g| g.take())
    }

    /// Whether the kernel connection was established at startup.
    pub fn is_connected(&self) -> bool {
        self.connected.load(Ordering::Acquire)
    }

    /// Send a command to the kernel. Pushes onto the command channel; the
    /// receive thread sends it on the connection. Returns immediately.
    pub fn send_command(&self, cmd: &UiCommand) -> Result<(), String> {
        self.cmd_tx
            .send(cmd.clone())
            .map_err(|_| "kernel connection closed".to_string())
    }

    /// Clone of the event sender. Used by the model-download worker to emit
    /// `EngineEvent::ModelProgress` through the same batcher as kernel events.
    pub fn event_sender(&self) -> Sender<EngineEvent> {
        self.event_tx.clone()
    }

    /// Reap the kernel child on shutdown.
    pub fn shutdown(&self) {
        if let Ok(mut g) = self.child.lock() {
            if let Some(mut child) = g.take() {
                let _ = child.kill();
                let _ = child.wait();
            }
        }
    }
}

impl Drop for TransportClient {
    fn drop(&mut self) {
        if let Ok(mut g) = self.child.lock() {
            if let Some(mut child) = g.take() {
                let _ = child.kill();
                let _ = child.wait();
            }
        }
    }
}
