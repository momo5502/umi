//! S0: host capability probe.

pub fn run() -> bool {
    let c = umi::host::detect();
    println!("vendor            {}", c.vendor_str());
    println!("fsgsbase cpu/os   {} / {}", c.cpu_fsgsbase, c.os_fsgsbase);
    println!("osxsave           {}", c.osxsave);
    println!("xcr0              {:#x}", c.xcr0);
    println!("xsave size        {} bytes", c.xsave_size);
    println!("xsaveopt/xsavec   {} / {}", c.xsaveopt, c.xsavec);
    println!("avx usable        {}", c.avx_usable());
    println!("avx2 usable       {}", c.avx2_usable());
    println!("avx512 usable     {}", c.avx512_usable());
    println!("user shadow stack {:?}", c.user_shadow_stack);
    // Gate for the P0 spikes that follow: we need at least OS-enabled XSAVE.
    c.osxsave && c.xsave_size > 0
}
