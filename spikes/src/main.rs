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

fn main() {
    let arg = std::env::args().nth(1).unwrap_or_default();
    let ok = match arg.as_str() {
        "s0" => s0_caps::run(),
        "s1" => s1_dispatch::run(),
        "s2" => s2_veh::run(),
        "s2b" => s2b_state::run(),
        "s3" => s3_compat::run(),
        "s4" => s4_context::run(),
        "s5" => s5_ibl::run(),
        "s6" => s6_memory::run(),
        _ => {
            eprintln!("usage: umi-spikes <s0|s1|s2|s2b|s3|s4|s5|s6>");
            std::process::exit(2);
        }
    };
    std::process::exit(if ok { 0 } else { 1 });
}
