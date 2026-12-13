fn main() {
    println!("cargo:rerun-if-changed=ui/main.slint");
    println!("cargo:rerun-if-changed=ui/theme.slint");
    slint_build::compile("ui/main.slint").expect("failed to compile Slint UI");
}
