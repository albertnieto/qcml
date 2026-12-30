fn main() {
    // On macOS the functions of Python are found when the module is loaded.
    pyo3_build_config::add_extension_module_link_args();
}
