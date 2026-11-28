; Same kernels as spikes/src/s5_ibl.rs (native variants), for running under QBDI.
; Win64 ABI: rcx = iteration count, returns rax.
.code

callee PROC
    add rax, 1
    ret
callee ENDP

native_call PROC
    xor eax, eax
    mov r8, rcx
top:
    call callee
    sub r8, 1
    jnz top
    ret
native_call ENDP

native_jt PROC
    xor eax, eax
    mov r8, rcx
    jmp nxt
t0:: add rax, 1
    jmp nxt
t1:: add rax, 2
    jmp nxt
t2:: add rax, 3
    jmp nxt
t3:: add rax, 4
    jmp nxt
nxt:
    sub r8, 1
    js done
    mov rdx, r8
    and edx, 3
    lea r9, jt
    mov rdx, [r9 + rdx*8]
    jmp rdx
done:
    ret
native_jt ENDP

.data
jt dq t0, t1, t2, t3

END
