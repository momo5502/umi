/* Umi: same-ISA x86/x86-64 dynamic binary translator. C API.
 *
 * Build: `cargo build -p umi-capi --release` produces umi.dll (+ umi.dll.lib) and umi.lib (static).
 * Functions return umi_status (UMI_OK = 0). Handles are owned by the caller and released with the
 * matching *_free. A umi_vcpu is single-threaded; umi_stop() may be called from any thread.
 * See docs/ARCHITECTURE.md for semantics (identity memory, exits, precise faults, contracts).
 */
#ifndef UMI_H
#define UMI_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef int32_t umi_status;
#define UMI_OK 0
#define UMI_ERR_OCCUPIED 1          /* range overlaps guest or host memory */
#define UMI_ERR_NOT_MAPPED 2
#define UMI_ERR_HOST 3
#define UMI_ERR_UNSUPPORTED_HOST 4  /* host lacks XSAVE/XSAVEOPT, or user shadow stacks are on */
#define UMI_ERR_INVALID_ARGUMENT 5

/* Guest page protection bits. */
#define UMI_PROT_R 1u
#define UMI_PROT_W 2u
#define UMI_PROT_X 4u

#define UMI_MODE_X64 0u
#define UMI_MODE_X86 1u

/* GPR indices into umi_cpu_state.gpr (hardware encoding order). */
enum {
    UMI_RAX, UMI_RCX, UMI_RDX, UMI_RBX, UMI_RSP, UMI_RBP, UMI_RSI, UMI_RDI,
    UMI_R8, UMI_R9, UMI_R10, UMI_R11, UMI_R12, UMI_R13, UMI_R14, UMI_R15
};

typedef struct umi_cpu_state {
    uint64_t gpr[16];
    uint64_t rip;
    uint64_t rflags;
    uint64_t fs_base;
    uint64_t gs_base;
} umi_cpu_state;

#define UMI_EXIT_SYSCALL 1          /* syscall (x64) / sysenter (x86); rip = next */
#define UMI_EXIT_INTERRUPT 2        /* int n / int3 / int1; detail = vector; rip = next */
#define UMI_EXIT_FAULT 3            /* detail = UMI_FAULT_*; rip = pc (rerun retries) */
#define UMI_EXIT_UNSUPPORTED 4      /* reason set; state as before the instruction */
#define UMI_EXIT_HOOK 5             /* before pc; the next run executes it without re-firing */
#define UMI_EXIT_TRAP 6             /* detail = UMI_TRAP_*; emulate it; rip = next */
#define UMI_EXIT_BUDGET_EXHAUSTED 7
#define UMI_EXIT_STOPPED 8

#define UMI_FAULT_ACCESS 1          /* fault_addr, access */
#define UMI_FAULT_DIVIDE_ERROR 2
#define UMI_FAULT_OVERFLOW 3
#define UMI_FAULT_INVALID_OPCODE 4
#define UMI_FAULT_PRIVILEGED 5
#define UMI_FAULT_GENERAL_PROTECTION 6
#define UMI_FAULT_X87 7
#define UMI_FAULT_SIMD 8
#define UMI_FAULT_ALIGNMENT 9
#define UMI_FAULT_OTHER 10          /* fault_addr = host exception code */

#define UMI_ACCESS_READ 1u
#define UMI_ACCESS_WRITE 2u
#define UMI_ACCESS_EXECUTE 4u

#define UMI_TRAP_CPUID 0u
#define UMI_TRAP_RDTSC 1u
#define UMI_TRAP_RDTSCP 2u
#define UMI_TRAP_XGETBV 3u

typedef struct umi_exit {
    uint32_t kind;
    uint32_t detail;
    uint64_t pc;
    uint64_t next;
    uint64_t fault_addr;
    uint32_t access;
    const char* reason;
} umi_exit;

typedef struct umi_engine umi_engine;
typedef struct umi_vcpu umi_vcpu;
typedef struct umi_stop_handle umi_stop_handle;

/* Engine: guest memory at identity addresses. */
umi_status umi_engine_new(umi_engine** out);
void umi_engine_free(umi_engine* engine);
umi_status umi_engine_map(umi_engine* engine, uint64_t addr, uint64_t size, uint32_t prot);
umi_status umi_engine_protect(umi_engine* engine, uint64_t addr, uint32_t prot);
umi_status umi_engine_unmap(umi_engine* engine, uint64_t addr);
umi_status umi_engine_write(umi_engine* engine, uint64_t addr, const uint8_t* data, size_t len);
umi_status umi_engine_read(umi_engine* engine, uint64_t addr, uint8_t* out, size_t len);
void umi_engine_set_host_code(umi_engine* engine, bool on);

/* vCPU */
umi_status umi_vcpu_new(umi_engine* engine, umi_vcpu** out);
void umi_vcpu_free(umi_vcpu* vcpu);
umi_cpu_state* umi_vcpu_state(umi_vcpu* vcpu);
uint32_t umi_vcpu_mode(umi_vcpu* vcpu);
void umi_vcpu_set_mode(umi_vcpu* vcpu, uint32_t mode);
void umi_vcpu_set_code_selectors(umi_vcpu* vcpu, uint16_t x86, uint16_t x64);
uint8_t* umi_vcpu_xsave_area(umi_vcpu* vcpu, size_t* size);
void umi_vcpu_set_guest_stack(umi_vcpu* vcpu, uint64_t base, uint64_t limit, uint64_t reserve);
void umi_vcpu_set_budget(umi_vcpu* vcpu, uint64_t budget); /* UINT64_MAX = unlimited */
uint64_t umi_vcpu_budget_left(umi_vcpu* vcpu);             /* UINT64_MAX = unlimited */
void umi_vcpu_set_stoppable(umi_vcpu* vcpu, bool on);
umi_stop_handle* umi_vcpu_stop_handle(umi_vcpu* vcpu);
void umi_stop(const umi_stop_handle* handle);
void umi_stop_handle_free(umi_stop_handle* handle);
uint64_t umi_vcpu_add_exec_hook(umi_vcpu* vcpu, uint64_t start, uint64_t end);
void umi_vcpu_remove_exec_hook(umi_vcpu* vcpu, uint64_t id);
void umi_vcpu_set_global_exec_hook(umi_vcpu* vcpu, bool on);
umi_status umi_vcpu_set_trap(umi_vcpu* vcpu, uint32_t insn, bool on);
void umi_vcpu_flush(umi_vcpu* vcpu);
umi_status umi_vcpu_run(umi_vcpu* vcpu, umi_exit* exit);

#ifdef __cplusplus
}
#endif

#endif /* UMI_H */
