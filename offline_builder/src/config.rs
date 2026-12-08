#[cfg(feature = "cuda")]
use std::collections::HashSet;
#[cfg(feature = "cuda")]
use std::ffi::{CString, OsString};
#[cfg(feature = "cuda")]
use std::path::PathBuf;

#[cfg(feature = "cuda")]
const CUDA_LIB_DIRS: [&str; 3] = [
    "/usr/lib/wsl/lib",
    "/usr/lib/x86_64-linux-gnu",
    "/usr/local/cuda/lib64",
];

#[cfg(feature = "cuda")]
const WSL_LIBCUDA_PATH: &str = "/usr/lib/wsl/lib/libcuda.so.1";

#[cfg(feature = "cuda")]
fn preload_wsl_cuda_driver() {
    #[cfg(unix)]
    {
        let driver_path = PathBuf::from(WSL_LIBCUDA_PATH);
        if !driver_path.is_file() {
            return;
        }
        if let Ok(c_path) = CString::new(WSL_LIBCUDA_PATH) {
            // SAFETY: Called once at single-threaded startup in main() before
            // CUDA or Rayon threads are initialized; RTLD_GLOBAL makes symbols
            // available to subsequent CUDA driver lookups in this process.
            unsafe {
                let _ = libc::dlopen(c_path.as_ptr(), libc::RTLD_NOW | libc::RTLD_GLOBAL);
            }
        }
    }
}

#[cfg(feature = "cuda")]
pub fn ensure_cuda_library_paths() {
    let mut existing_dirs: Vec<PathBuf> = Vec::new();
    for raw_dir in CUDA_LIB_DIRS {
        let dir = PathBuf::from(raw_dir);
        if dir.is_dir() {
            existing_dirs.push(dir);
        }
    }

    if existing_dirs.is_empty() {
        return;
    }

    let current_ld = std::env::var_os("LD_LIBRARY_PATH").unwrap_or_default();
    let mut merged_dirs: Vec<PathBuf> = Vec::new();
    let mut seen: HashSet<PathBuf> = HashSet::new();

    for dir in &existing_dirs {
        if seen.insert(dir.clone()) {
            merged_dirs.push(dir.clone());
        }
    }

    for entry in std::env::split_paths(&current_ld) {
        if !entry.as_os_str().is_empty() && seen.insert(entry.clone()) {
            merged_dirs.push(entry);
        }
    }

    if let Ok(joined) = std::env::join_paths(&merged_dirs) {
        // SAFETY: Called at the very start of main() before spawning Rayon/CUDA threads.
        unsafe { std::env::set_var("LD_LIBRARY_PATH", joined) };
    }

    let wsl_lib = PathBuf::from("/usr/lib/wsl/lib");
    if wsl_lib.is_dir() {
        let current_path: OsString = std::env::var_os("PATH").unwrap_or_default();
        let mut path_entries: Vec<PathBuf> = std::env::split_paths(&current_path).collect();
        if !path_entries.iter().any(|p| p == &wsl_lib) {
            path_entries.insert(0, wsl_lib);
            if let Ok(joined_path) = std::env::join_paths(path_entries) {
                // SAFETY: Single-threaded startup in main() prior to worker pool initialization.
                unsafe { std::env::set_var("PATH", joined_path) };
            }
        }
    }

    preload_wsl_cuda_driver();
}
