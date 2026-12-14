use std::env;
use std::path::PathBuf;

fn main() {
    println!("cargo::rustc-check-cfg=cfg(has_embedded_license)");
    println!("cargo:rerun-if-env-changed=AVOICIA_LICENSE_TOKEN_PATH");

    if let Ok(raw_path) = env::var("AVOICIA_LICENSE_TOKEN_PATH") {
        let trimmed = raw_path.trim();
        if !trimmed.is_empty() {
            let path = PathBuf::from(trimmed);
            println!("cargo:rerun-if-changed={}", path.display());
            if path.is_file() {
                println!("cargo:rustc-cfg=has_embedded_license");
                println!(
                    "cargo:rustc-env=AVOICIA_RESOLVED_LICENSE_TOKEN_PATH={}",
                    path.display()
                );
            } else {
                println!(
                    "cargo:warning=AVOICIA_LICENSE_TOKEN_PATH points to missing file '{}'; building with empty embedded license",
                    path.display()
                );
            }
        }
    }
}
