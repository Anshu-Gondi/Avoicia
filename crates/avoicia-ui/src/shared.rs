//! Lock-free shared state for the Avoicia UI.
//!
//! All hot-path reads go through `ArcSwap::load()` (a few atomics, no lock).
//! Writes build a new immutable value and `store()` it. No `Rc`/`RefCell`/`Mutex`
//! on the usage path. `UiShared` is `Send + Sync` and shared as `Arc<UiShared>`.

use arc_swap::ArcSwap;
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::models::ModelCatalog;

// ───────────────────────────── Prefs ─────────────────────────────

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct PersistedPrefs {
    #[serde(default)]
    pub selected_lang: Option<String>,
    #[serde(default)]
    pub terms_accepted: bool,
    /// Ordered `(model_id, enabled)` pairs; `true` = Active, `false` = Inactive.
    #[serde(default)]
    pub model_enabled: Vec<(String, bool)>,
}

impl PersistedPrefs {
    #[inline]
    pub fn get_model_enabled(&self, id: &str) -> bool {
        self.model_enabled
            .iter()
            .find(|(k, _)| k == id)
            .map(|(_, v)| *v)
            .unwrap_or(false) // fail-closed: unknown model is NOT enabled
    }

    pub fn set_model_enabled(&mut self, id: &str, enabled: bool) {
        if let Some((_, slot)) = self.model_enabled.iter_mut().find(|(k, _)| k == id) {
            *slot = enabled;
        } else {
            self.model_enabled.push((id.to_string(), enabled));
        }
    }
}

// ───────────────────────────── License ─────────────────────────────

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LicenseGateState {
    Licensed {
        tier: u8,
        max_devices: u8,
        expires_unix: u64,
    },
    NeedsActivation(String),
    NeedsRecovery(String),
    Unconfigured(String),
}

impl LicenseGateState {
    #[inline]
    pub fn is_licensed(&self) -> bool {
        matches!(self, Self::Licensed { .. })
    }

    pub fn summary(&self) -> String {
        match self {
            Self::Licensed {
                tier,
                max_devices,
                expires_unix,
            } => {
                format!("Licensed (tier={tier}, max_devices={max_devices}, expires={expires_unix})")
            }
            Self::NeedsActivation(msg) | Self::NeedsRecovery(msg) | Self::Unconfigured(msg) => {
                msg.clone()
            }
        }
    }
}

// ───────────────────────────── Catalog snapshot ─────────────────────────────

/// Immutable snapshot of the catalog; swapped atomically on change.
pub type CatalogSnapshot = ModelCatalog;

// ───────────────────────────── Metrics ─────────────────────────────

#[derive(Debug, Default)]
pub struct Metrics {
    pub events_received: AtomicU64,
    pub events_dropped: AtomicU64,
    pub ui_drains: AtomicU64,
    pub commands_sent: AtomicU64,
    pub commands_failed: AtomicU64,
    /// Last observed UI-drain latency in nanoseconds (max over the drain).
    pub last_drain_ns: AtomicU64,
    /// Max observed UI-drain latency in nanoseconds.
    pub max_drain_ns: AtomicU64,
}

impl Metrics {
    #[inline]
    pub fn incr(counter: &AtomicU64) {
        counter.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    pub fn record_drain_ns(&self, ns: u64) {
        self.last_drain_ns.store(ns, Ordering::Relaxed);
        self.max_drain_ns.fetch_max(ns, Ordering::Relaxed);
    }

    pub fn snapshot(&self) -> MetricsSnapshot {
        MetricsSnapshot {
            events_received: self.events_received.load(Ordering::Relaxed),
            events_dropped: self.events_dropped.load(Ordering::Relaxed),
            ui_drains: self.ui_drains.load(Ordering::Relaxed),
            commands_sent: self.commands_sent.load(Ordering::Relaxed),
            commands_failed: self.commands_failed.load(Ordering::Relaxed),
            last_drain_ns: self.last_drain_ns.load(Ordering::Relaxed),
            max_drain_ns: self.max_drain_ns.load(Ordering::Relaxed),
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct MetricsSnapshot {
    pub events_received: u64,
    pub events_dropped: u64,
    pub ui_drains: u64,
    pub commands_sent: u64,
    pub commands_failed: u64,
    pub last_drain_ns: u64,
    pub max_drain_ns: u64,
}

// ───────────────────────────── Shared root ─────────────────────────────

/// The single `Arc`-shared root for UI state. Cheap to clone (one `Arc` bump).
pub struct UiShared {
    pub prefs: ArcSwap<PersistedPrefs>,
    pub license: ArcSwap<LicenseGateState>,
    /// Fast-path mirror of `license.is_licensed()`; avoids `ArcSwap::load()` on the toggle path.
    pub licensed: AtomicBool,
    pub catalog: ArcSwap<CatalogSnapshot>,
    pub metrics: Metrics,
    /// Debounced prefs writer flag (see `prefs_io.rs`).
    pub prefs_dirty: AtomicBool,
    /// Event batching: how many events the last drain consumed.
    pub last_batch_len: AtomicU64,
}

impl UiShared {
    pub fn new(
        prefs: PersistedPrefs,
        license: LicenseGateState,
        catalog: CatalogSnapshot,
    ) -> Arc<Self> {
        let licensed = license.is_licensed();
        Arc::new(Self {
            prefs: ArcSwap::from_pointee(prefs),
            license: ArcSwap::from_pointee(license),
            licensed: AtomicBool::new(licensed),
            catalog: ArcSwap::from_pointee(catalog),
            metrics: Metrics::default(),
            prefs_dirty: AtomicBool::new(false),
            last_batch_len: AtomicU64::new(0),
        })
    }

    /// Replace prefs with a mutated copy and mark dirty for the debounced writer.
    pub fn update_prefs<F: FnOnce(&mut PersistedPrefs)>(&self, f: F) {
        let current = self.prefs.load();
        let mut next = (**current).clone();
        f(&mut next);
        self.prefs.store(Arc::new(next));
        self.prefs_dirty.store(true, Ordering::Release);
    }

    /// Replace license state and keep the fast-path mirror in sync.
    pub fn set_license(&self, state: LicenseGateState) {
        let licensed = state.is_licensed();
        self.license.store(Arc::new(state));
        self.licensed.store(licensed, Ordering::Release);
    }

    #[inline]
    pub fn is_licensed(&self) -> bool {
        self.licensed.load(Ordering::Acquire)
    }

    /// Replace the catalog snapshot (called from the event thread or downloader).
    pub fn store_catalog(&self, next: Arc<CatalogSnapshot>) {
        self.catalog.store(next);
    }

    pub fn catalog_load(&self) -> arc_swap::Guard<Arc<CatalogSnapshot>> {
        self.catalog.load()
    }

    #[inline]
    pub fn incr(counter: &AtomicU64) {
        Metrics::incr(counter);
    }
}
