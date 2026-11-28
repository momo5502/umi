//! P0 platform spikes (PLAN.md). Run one with `cargo run -p umi-spikes --release -- <spike>`.

mod rt;
mod s0_caps;
mod s1_dispatch;
mod s2_veh;
mod s2b_state;
mod s3_compat;
mod s4_context;
mod s5_ibl;
mod s6_memory;
mod s8_mixed;

fn main() {
    let arg = std::env::args().nth(1).unwrap_or_default();
    type Spike = (&'static str, fn() -> bool);
    const ALL: [Spike; 9] = [
        ("s0", s0_caps::run),
        ("s1", s1_dispatch::run),
        ("s2", s2_veh::run),
        ("s2b", s2b_state::run),
        ("s3", s3_compat::run),
        ("s4", s4_context::run),
        ("s5", s5_ibl::run),
        ("s6", s6_memory::run),
        ("s8", s8_mixed::run),
    ];
    if arg == "all" {
        let mut failed = Vec::new();
        for (name, f) in ALL {
            println!("== {name}");
            if !f() {
                failed.push(name);
            }
        }
        println!("== {}", if failed.is_empty() { "all spikes passed".to_string() } else { format!("FAILED: {failed:?}") });
        std::process::exit(if failed.is_empty() { 0 } else { 1 });
    }
    let ok = match arg.as_str() {
        "s0" => s0_caps::run(),
        "s1" => s1_dispatch::run(),
        "s2" => s2_veh::run(),
        "s2b" => s2b_state::run(),
        "s3" => s3_compat::run(),
        "s4" => s4_context::run(),
        "s5" => s5_ibl::run(),
        "s6" => s6_memory::run(),
        "s8" => s8_mixed::run(),
        _ => {
            eprintln!("usage: umi-spikes <all|s0|s1|s2|s2b|s3|s4|s5|s6|s8>");
            std::process::exit(2);
        }
    };
    std::process::exit(if ok { 0 } else { 1 });
}
