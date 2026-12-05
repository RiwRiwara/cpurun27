//! Calibration text for `-m calib` (importance matrix for 4-bit weights). A mix of what the model
//! will see: chat turns, English and Thai prose, code, lists and numbers. It is deliberately
//! different from the golden-test prompt so the test is not tuned to its own data.

/// The documents (stored in eval/data/calib_docs.txt, separated by a `----8<----` line).
pub fn docs() -> Vec<&'static str> {
    include_str!("../eval/data/calib_docs.txt").split("\n----8<----\n").collect()
}
