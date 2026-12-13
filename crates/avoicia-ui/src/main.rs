fn main() {
    if let Err(err) = avoicia_ui::run_app() {
        eprintln!("avoicia-tree UI error: {err}");
        std::process::exit(1);
    }
}
