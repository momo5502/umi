use std::collections::BTreeMap;
use std::sync::Arc;
use umi::{reg, CoverageMode, Engine, Exit, Prot, Vcpu};

fn guest(base: u64, mode: CoverageMode) -> (Arc<Engine>, Vcpu) {
    let engine = Engine::new().unwrap();
    engine.map(base, 0x2000, Prot::RX).unwrap();
    engine.map(base + 0x20000, 0x10000, Prot::RW).unwrap();
    engine.write(base, &[0xB8, 1, 0, 0, 0, 0x0F, 0x05]).unwrap();
    engine.write(base + 0x1000, &[0xB8, 2, 0, 0, 0, 0x0F, 0x05]).unwrap();
    let mut cpu = Vcpu::new(&engine).unwrap();
    cpu.state_mut().gpr[reg::RSP] = base + 0x2FF00;
    cpu.set_coverage_mode(mode);
    cpu.set_coverage_ranges(&[(base, base + 0x2000)]);
    (engine, cpu)
}

fn run(cpu: &mut Vcpu, pc: u64) {
    cpu.state_mut().rip = pc;
    assert_eq!(cpu.run(), Exit::Syscall { pc: pc + 5, next: pc + 7 });
}

#[test]
fn clearing_coverage_discards_prior_execution_and_caller_buffer_drain_rearms() {
    for (mode, base) in [(CoverageMode::Block, 0x34000000), (CoverageMode::Edge, 0x34100000)] {
        let (_engine, mut cpu) = guest(base, mode);
        run(&mut cpu, base + 0x1000);
        let expected = cpu.take_coverage_hits();
        run(&mut cpu, base);
        cpu.clear_coverage_hits();
        run(&mut cpu, base + 0x1000);
        let mut output = vec![u64::MAX; cpu.coverage_slot_count() + 1];
        let count = cpu.take_coverage_hits_into(&mut output);
        assert_eq!(&output[..count], expected);
        assert!(output[count..].iter().all(|&value| value == u64::MAX));
        assert!(cpu.take_coverage_hits().is_empty());
        run(&mut cpu, base + 0x1000);
        assert_eq!(cpu.take_coverage_hits(), expected);
    }
}

#[test]
fn block_buffer_drain_sorts_reverse_discovery_and_rearms_every_hit() {
    let base = 0x34300000;
    let (_engine, mut cpu) = guest(base, CoverageMode::Block);
    run(&mut cpu, base + 0x1000);
    run(&mut cpu, base);
    let mut output = [u64::MAX; 4];
    assert_eq!(cpu.take_coverage_hits_into(&mut output), 2);
    assert_eq!(output, [base, base + 0x1000, u64::MAX, u64::MAX]);
    assert_eq!(cpu.take_coverage_hits_into(&mut output), 0);
    assert_eq!(output, [base, base + 0x1000, u64::MAX, u64::MAX]);
    run(&mut cpu, base);
    assert_eq!(cpu.take_coverage_hits_into(&mut output), 1);
    assert_eq!(output, [base, base + 0x1000, u64::MAX, u64::MAX]);
}


#[test]
fn resetting_edge_history_preserves_pending_hits_without_linking_contexts() {
    let base = 0x34200000;
    let (_engine, mut cpu) = guest(base, CoverageMode::Edge);
    let mut edge_counts = BTreeMap::<u64, u8>::new();
    for pc in [base, base + 0x1000] {
        run(&mut cpu, pc);
        for feature in cpu.take_coverage_hits() {
            assert_eq!(feature & 7, 0);
            *edge_counts.entry(feature >> 3).or_default() += 1;
        }
    }
    let expected: Vec<_> = edge_counts.into_iter().map(|(index, count)| (index << 3) | u64::from(count - 1)).collect();
    run(&mut cpu, base);
    cpu.reset_coverage_prev_loc();
    run(&mut cpu, base + 0x1000);
    let mut output = vec![0; cpu.coverage_slot_count()];
    let count = cpu.take_coverage_hits_into(&mut output);
    assert_eq!(&output[..count], expected);
}
