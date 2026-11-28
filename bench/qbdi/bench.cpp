// Runs the S5 kernels natively and under QBDI (no instrumentation callbacks) and reports TSC
// cycles per iteration. Build: build.bat (needs QBDI_DIR pointing at an extracted QBDI SDK).
#include <QBDI.h>
#include <intrin.h>
#include <cstdio>
#include <cstdint>
#include <vector>

extern "C" uint64_t native_call(uint64_t n);
extern "C" uint64_t native_jt(uint64_t n);

static double native_cycles(uint64_t (*f)(uint64_t), uint64_t n, uint64_t* result) {
    f(1000);
    double best = 1e30;
    for (int i = 0; i < 5; i++) {
        uint64_t t0 = __rdtsc();
        *result = f(n);
        best = std::min(best, double(__rdtsc() - t0) / double(n));
    }
    return best;
}

// Returns a negative value if any QBDI setup or execution step fails, so a failure can never be
// reported as a timing sample.
static double qbdi_cycles(uint64_t (*f)(uint64_t), uint64_t n, uint64_t* result) {
    QBDI::VM vm;
    uint8_t* stack = nullptr;
    if (!QBDI::allocateVirtualStack(vm.getGPRState(), 1 << 20, &stack)) return -1;
    if (!vm.addInstrumentedModuleFromAddr(reinterpret_cast<QBDI::rword>(f))) return -2;
    QBDI::rword ret = 0;
    // Warm the block cache.
    if (!vm.call(&ret, reinterpret_cast<QBDI::rword>(f), {QBDI::rword(1000)}) || ret != f(1000)) return -3;
    double best = 1e30;
    for (int i = 0; i < 5; i++) {
        uint64_t t0 = __rdtsc();
        bool ok = vm.call(&ret, reinterpret_cast<QBDI::rword>(f), {QBDI::rword(n)});
        uint64_t t1 = __rdtsc();
        if (!ok) return -4;
        best = std::min(best, double(t1 - t0) / double(n));
    }
    *result = ret;
    QBDI::alignedFree(stack);
    return best;
}

int main() {
    const uint64_t N = 20'000'000;
    struct { const char* name; uint64_t (*f)(uint64_t); } kernels[] = {
        {"call/ret loop", native_call},
        {"indirect jmp table", native_jt},
    };
    printf("QBDI %s\n", QBDI::getVersion(nullptr));
    bool ok = true;
    for (auto& k : kernels) {
        uint64_t rn = 0, rq = 0;
        double n = native_cycles(k.f, N, &rn);
        double q = qbdi_cycles(k.f, N, &rq);
        if (q < 0) {
            printf("  %-20s QBDI setup/execution failed (step %d)
", k.name, int(-q));
            ok = false;
            continue;
        }
        ok &= rn == rq;
        printf("  %-20s native %6.2f  qbdi %7.2f  TSC cycles/iter  (%.2fx)  results %s\n", k.name, n, q, q / n,
               rn == rq ? "match" : "DIFFER");
    }
    return ok ? 0 : 1;
}
