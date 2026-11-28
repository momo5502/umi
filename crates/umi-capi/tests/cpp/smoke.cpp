// C++ smoke test for the C ABI: builds against include/umi.hpp and umi.dll.
#include <umi.hpp>

#include <cstdio>
#include <vector>

int main()
{
    try
    {
        umi::engine e;
        constexpr uint64_t code = 0x0C00'0000, stack = 0x0C10'0000;
        e.map(code, 0x1000, UMI_PROT_R | UMI_PROT_X);
        e.map(stack, 0x10000, UMI_PROT_R | UMI_PROT_W);
        // mov eax, 41 ; inc eax ; int3 ; syscall
        const std::vector<uint8_t> bytes{0xB8, 41, 0, 0, 0, 0xFF, 0xC0, 0xCC, 0x0F, 0x05};
        e.write(code, bytes);

        umi::vcpu cpu(e);
        cpu.state().rip = code;
        cpu.state().gpr[UMI_RSP] = stack + 0xFF00;

        auto x = cpu.run();
        if (x.kind != UMI_EXIT_INTERRUPT || x.detail != 3 || x.pc != code + 7)
        {
            std::printf("FAIL: expected int3, got kind %u\n", x.kind);
            return 1;
        }
        x = cpu.run();
        if (x.kind != UMI_EXIT_SYSCALL || cpu.state().gpr[UMI_RAX] != 42)
        {
            std::printf("FAIL: expected syscall with rax=42, got kind %u rax=%llu\n", x.kind,
                        static_cast<unsigned long long>(cpu.state().gpr[UMI_RAX]));
            return 1;
        }
        cpu.state().rip = 0x10; // unmapped
        x = cpu.run();
        if (x.kind != UMI_EXIT_FAULT || x.detail != UMI_FAULT_ACCESS || x.access != UMI_ACCESS_EXECUTE)
        {
            std::printf("FAIL: expected execute fault, got kind %u\n", x.kind);
            return 1;
        }
        try
        {
            e.map(code, 0x1000, UMI_PROT_R);
            std::printf("FAIL: overlapping map succeeded\n");
            return 1;
        }
        catch (const umi::error& err)
        {
            if (err.status != UMI_ERR_OCCUPIED)
                return 1;
        }
        std::printf("C++ smoke test passed\n");
        return 0;
    }
    catch (const std::exception& ex)
    {
        std::printf("FAIL: %s\n", ex.what());
        return 1;
    }
}
