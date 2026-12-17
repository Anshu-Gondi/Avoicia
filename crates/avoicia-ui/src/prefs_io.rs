//! Debounced, off-UI-thread prefs persistence.
//!
//! The UI thread only flips `prefs_dirty`. A background thread wakes every
//! `DEBOUNCE_MS`, and if dirty, snapshots prefs and writes atomically.

use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::thread;
use std::time::Duration;

use crate::shared::{PersistedPrefs, UiShared};

const DEBOUNCE_MS: u64 = 250;

pub fn prefs_file_path() -> PathBuf {
    let base = std::env::var_os("XDG_DATA_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local/share")))
        .or_else(|| std::env::var_os("LOCALAPPDATA").map(PathBuf::from))
        .unwrap_or_else(|| PathBuf::from("."));
    base.join("avoicia").join("prefs.json")
}

pub fn load_prefs() -> PersistedPrefs {
    let path = prefs_file_path();
    fs::read_to_string(&path)
        .ok()
        .and_then(|raw| serde_json::from_str::<PersistedPrefs>(&raw).ok())
        .unwrap_or_default()
}

fn save_prefs_atomic(prefs: &PersistedPrefs) {
    let path = prefs_file_path();
    let Some(parent) = path.parent() else { return };
    let _ = fs::create_dir_all(parent);
    let tmp = parent.join(".prefs.json.tmp");
    if let Ok(json) = serde_json::to_string_pretty(prefs) {
        if fs::write(&tmp, json).is_ok() {
            let _ = fs::rename(&tmp, &path);
        }
    }
}

/// Spawn the debounced writer. Call once from `run_app`.
pub fn spawn_prefs_writer(shared: Arc<UiShared>) {
    thread::Builder::new()
        .name("avoicia-prefs".into())
        .spawn(move || {
            loop {
                thread::sleep(Duration::from_millis(DEBOUNCE_MS));
                if shared.prefs_dirty.swap(false, Ordering::AcqRel) {
                    let snapshot = shared.prefs.load();
                    save_prefs_atomic(&snapshot);
                }
            }
        })
        .ok();
}
