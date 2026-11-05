//! The binary must start inside the default 1 MiB Windows main-thread stack in
//! the unoptimised test profile; a oversized `main` future used to overflow it
//! before any argument was parsed.

use std::process::Command;

#[test]
fn help_and_header_errors_run_without_overflowing_the_stack() {
    let exe = env!("CARGO_BIN_EXE_twarok");
    let help = Command::new(exe).arg("--help").output().unwrap();
    assert!(help.status.success(), "{:?}", help.status);

    let missing = Command::new(exe)
        .args(["inspect", "does-not-exist.gguf"])
        .output()
        .unwrap();
    assert_eq!(missing.status.code(), Some(1), "{:?}", missing.status);
}
