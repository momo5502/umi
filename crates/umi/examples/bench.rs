#[cfg(windows)]
include!("bench/windows.rs");

#[cfg(not(windows))]
fn main() {
    eprintln!("the real-code benchmark requires a Windows host");
}
