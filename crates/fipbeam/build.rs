fn main() {
    println!("cargo:rerun-if-env-changed=FIPBEAM_MIMALLOC_LIB");
    if std::env::var("CARGO_FEATURE_FORK").is_ok() {
        let dir = std::env::var("FIPBEAM_MIMALLOC_LIB").expect(
            "set FIPBEAM_MIMALLOC_LIB to the directory holding libmimalloc.a of the mimalloc fork",
        );
        println!("cargo:rustc-link-search=native={dir}");
        println!("cargo:rustc-link-lib=static=mimalloc");
    }
}
