fn main() {
    println!("cargo:rerun-if-changed=ui/main.slint");
    println!("cargo:rerun-if-changed=ui/theme.slint");
    slint_build::compile("ui/main.slint").expect("failed to compile Slint UI");

    // Bake the binary's own directory into the dynamic loader search path so
        // `libfastipc.so` (next to the binary) is found without LD_LIBRARY_PATH.
        // Linux uses `$ORIGIN`; macOS uses `@loader_path`. Windows finds DLLs
        // next to the .exe automatically and needs no flag.
        let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
        match target_os.as_str() {
            "linux" => println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN"),
            "macos" => println!("cargo:rustc-link-arg=-Wl,-rpath,@loader_path"),
            _ => {}
        }
}
