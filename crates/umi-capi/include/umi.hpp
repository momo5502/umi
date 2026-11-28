// Umi C++ wrapper: RAII handles and exceptions over umi.h.
#pragma once

#include "umi.h"

#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>

namespace umi
{
    struct error : std::runtime_error
    {
        umi_status status;
        error(const char* what, umi_status s)
            : std::runtime_error(std::string(what) + " failed with umi_status " + std::to_string(s)),
              status(s)
        {
        }
    };

    inline void check(umi_status s, const char* what)
    {
        if (s != UMI_OK)
        {
            throw error(what, s);
        }
    }

    class engine
    {
      public:
        engine()
        {
            check(umi_engine_new(&handle_), "umi_engine_new");
        }
        ~engine()
        {
            umi_engine_free(handle_);
        }
        engine(const engine&) = delete;
        engine& operator=(const engine&) = delete;
        engine(engine&& o) noexcept : handle_(std::exchange(o.handle_, nullptr))
        {
        }

        void map(uint64_t addr, uint64_t size, uint32_t prot)
        {
            check(umi_engine_map(handle_, addr, size, prot), "umi_engine_map");
        }
        void protect(uint64_t addr, uint32_t prot)
        {
            check(umi_engine_protect(handle_, addr, prot), "umi_engine_protect");
        }
        void unmap(uint64_t addr)
        {
            check(umi_engine_unmap(handle_, addr), "umi_engine_unmap");
        }
        void write(uint64_t addr, std::span<const uint8_t> data)
        {
            check(umi_engine_write(handle_, addr, data.data(), data.size()), "umi_engine_write");
        }
        void read(uint64_t addr, std::span<uint8_t> out)
        {
            check(umi_engine_read(handle_, addr, out.data(), out.size()), "umi_engine_read");
        }
        void set_host_code(bool on)
        {
            umi_engine_set_host_code(handle_, on);
        }
        umi_engine* get() const
        {
            return handle_;
        }

      private:
        umi_engine* handle_{};
    };

    class stop_handle
    {
      public:
        explicit stop_handle(umi_stop_handle* h) : handle_(h)
        {
        }
        ~stop_handle()
        {
            umi_stop_handle_free(handle_);
        }
        stop_handle(const stop_handle&) = delete;
        stop_handle& operator=(const stop_handle&) = delete;
        stop_handle(stop_handle&& o) noexcept : handle_(std::exchange(o.handle_, nullptr))
        {
        }
        void stop() const
        {
            umi_stop(handle_);
        }

      private:
        umi_stop_handle* handle_{};
    };

    class vcpu
    {
      public:
        explicit vcpu(engine& e)
        {
            check(umi_vcpu_new(e.get(), &handle_), "umi_vcpu_new");
        }
        ~vcpu()
        {
            umi_vcpu_free(handle_);
        }
        vcpu(const vcpu&) = delete;
        vcpu& operator=(const vcpu&) = delete;
        vcpu(vcpu&& o) noexcept : handle_(std::exchange(o.handle_, nullptr))
        {
        }

        umi_cpu_state& state()
        {
            return *umi_vcpu_state(handle_);
        }
        uint32_t mode()
        {
            return umi_vcpu_mode(handle_);
        }
        void set_mode(uint32_t m)
        {
            umi_vcpu_set_mode(handle_, m);
        }
        void set_code_selectors(uint16_t x86, uint16_t x64)
        {
            umi_vcpu_set_code_selectors(handle_, x86, x64);
        }
        std::span<uint8_t> xsave_area()
        {
            size_t n = 0;
            uint8_t* p = umi_vcpu_xsave_area(handle_, &n);
            return {p, n};
        }
        void set_guest_stack(uint64_t base, uint64_t limit, uint64_t reserve)
        {
            umi_vcpu_set_guest_stack(handle_, base, limit, reserve);
        }
        void set_budget(uint64_t n)
        {
            umi_vcpu_set_budget(handle_, n);
        }
        uint64_t budget_left()
        {
            return umi_vcpu_budget_left(handle_);
        }
        void set_stoppable(bool on)
        {
            umi_vcpu_set_stoppable(handle_, on);
        }
        stop_handle get_stop_handle()
        {
            return stop_handle(umi_vcpu_stop_handle(handle_));
        }
        uint64_t add_exec_hook(uint64_t start, uint64_t end)
        {
            return umi_vcpu_add_exec_hook(handle_, start, end);
        }
        void remove_exec_hook(uint64_t id)
        {
            umi_vcpu_remove_exec_hook(handle_, id);
        }
        void set_global_exec_hook(bool on)
        {
            umi_vcpu_set_global_exec_hook(handle_, on);
        }
        void set_trap(uint32_t insn, bool on)
        {
            check(umi_vcpu_set_trap(handle_, insn, on), "umi_vcpu_set_trap");
        }
        void flush()
        {
            umi_vcpu_flush(handle_);
        }
        umi_exit run()
        {
            umi_exit e{};
            check(umi_vcpu_run(handle_, &e), "umi_vcpu_run");
            return e;
        }

      private:
        umi_vcpu* handle_{};
    };
}
