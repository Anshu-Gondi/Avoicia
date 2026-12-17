//! Telemetry I/O thread.
//!
//! Emits `EngineEvent::Telemetry` every 2 seconds with process RSS and HWM on
//! Linux (reading `/proc/self/status`). On other targets the loop sleeps and
//! emits nothing.

use crate::messages::EventSender;
use avoicia_ipc::protocol::EngineEvent;
use std::thread;
use std::time::Duration;

pub fn io2_thread_main(ev_tx: EventSender) {
    loop {
        thread::sleep(Duration::from_secs(2));
        #[cfg(target_os = "linux")]
        if let Some((rss_kb, hwm_kb)) = read_proc_memory_kb() {
            let _ = ev_tx.send(EngineEvent::Telemetry {
                rss_mib: rss_kb as f64 / 1024.0,
                hwm_mib: hwm_kb as f64 / 1024.0,
            });
        }
        let _ = &ev_tx;
    }
}

#[cfg(target_os = "linux")]
fn read_proc_memory_kb() -> Option<(u64, u64)> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let mut rss = 0u64;
    let mut hwm = 0u64;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            rss = rest.split_whitespace().next()?.parse().ok()?;
        } else if let Some(rest) = line.strip_prefix("VmHWM:") {
            hwm = rest.split_whitespace().next()?.parse().ok()?;
        }
    }
    Some((rss, hwm))
}
