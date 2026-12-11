; ============================================================================
; kernels/gfx1151/qwen4-dflash2/test_q4_0_b16_wmma.asm
; Standalone hardware test for q4_kernels/k_gemv_q4_0_b16_wmma (INT8 WMMA bridge).
;   Y[16, M] = X_q8_1[16, K] @ W_q4_0[M, K]^T      (M = 128, K = 512)
; Reads build_wmma_test/test_inputs.bin, writes build_wmma_test/test_outputs.bin;
; test_q4_0_b16_wmma.py generates the inputs and checks the outputs.
; ============================================================================
bits 64
default rel

%include "../kfd_consts.inc"

%define O_WRONLY_CREAT_TRUNC    (1 | 0o100 | 0o1000)

%define TM          128
%define TK          512
%define W_BYTES     (TM * (TK / 32) * 18)      ; 36864
%define X_BYTES     (16 * (TK / 32) * 40)      ; 10240
%define Y_BYTES     (16 * TM * 4)              ; 8192
%define IN_SIZE     (W_BYTES + X_BYTES)

; arena: kernel at 0, kernarg at 0x1000, inputs at 0x10000, output at 0x30000
%define OFF_K       0x00000
%define OFF_KARG    0x01000
%define OFF_IN      0x10000
%define OFF_OUT     0x30000

extern kfd_init
extern kfd_alloc
extern kfd_dispatch
extern kfd_fini
extern kfd_print_str
extern kfd_print_hex64

section .rodata
p_in:   db 'build_wmma_test/test_inputs.bin',0
p_out:  db 'build_wmma_test/test_outputs.bin',0
m_init: db 'TEST-WMMA-Q4_0-B16: running k_gemv_q4_0_b16_wmma (M=128, K=512) via /dev/kfd...',10,0
m_done: db 'TEST-WMMA-Q4_0-B16: kernel completed, outputs written',10,0
m_fail: db 'TEST-WMMA-Q4_0-B16 FAIL stage=',0
m_nl:   db 10,0

align 64
blob_k:
    incbin "build_wmma_test/k_gemv_q4_0_b16_wmma.bin"
blob_k_end:
%define BLOB_SZ (blob_k_end - blob_k)

section .text
global _start

fail:
    push rdi
    lea rdi,[m_fail]
    call kfd_print_str
    pop rdi
    call kfd_print_hex64
    lea rdi,[m_nl]
    call kfd_print_str
    mov edi,1
    mov eax,SYS_exit
    syscall

_start:
    lea rdi,[m_init]
    call kfd_print_str
    call kfd_init
    test rax,rax
    js .e1
    mov rdi,0x40000
    mov rsi,KFD_ALLOC_GTT_EXEC
    call kfd_alloc
    test rax,rax
    jz .e2
    mov rbx,rax

    lea rdi,[rbx+OFF_K]
    lea rsi,[blob_k]
    mov ecx,BLOB_SZ
    rep movsb

    ; read inputs
    mov edi,AT_FDCWD
    lea rsi,[p_in]
    mov edx,O_RDONLY
    xor r10d,r10d
    mov eax,SYS_openat
    syscall
    test rax,rax
    js .e3
    mov r12,rax
    lea r13,[rbx+OFF_IN]
    mov r14,IN_SIZE
.rd:
    test r14,r14
    jz .rd_done
    mov edi,r12d
    mov rsi,r13
    mov rdx,r14
    mov eax,SYS_read
    syscall
    test rax,rax
    jle .e4
    add r13,rax
    sub r14,rax
    jmp .rd
.rd_done:
    mov edi,r12d
    mov eax,SYS_close
    syscall

    ; poison the output so an unwritten element cannot pass
    lea rdi,[rbx+OFF_OUT]
    mov ecx,Y_BYTES
    mov al,0xFF
    rep stosb

    ; kernarg (48 B): y, W, X, M, K, y_stride, x_stride
    lea r15,[rbx+OFF_KARG]
    lea rax,[rbx+OFF_OUT]
    mov [r15+0x00],rax
    lea rax,[rbx+OFF_IN]
    mov [r15+0x08],rax
    lea rax,[rbx+OFF_IN+W_BYTES]
    mov [r15+0x10],rax
    mov dword [r15+0x18],TM
    mov dword [r15+0x1C],TK
    mov dword [r15+0x20],TM*4
    mov dword [r15+0x24],(TK/32)*40

    lea rdi,[rbx+OFF_K]
    mov rsi,r15
    mov edx,(TM/64)*128             ; grid_x
    mov ecx,128                     ; block_x
    mov r8d,2560                    ; lds bytes
    call kfd_dispatch
    test rax,rax
    js .e11

    ; write outputs
    mov edi,AT_FDCWD
    lea rsi,[p_out]
    mov edx,O_WRONLY_CREAT_TRUNC
    mov r10d,0o644
    mov eax,SYS_openat
    syscall
    test rax,rax
    js .e5
    mov r12,rax
    mov edi,r12d
    lea rsi,[rbx+OFF_OUT]
    mov rdx,Y_BYTES
    mov eax,SYS_write
    syscall
    cmp rax,Y_BYTES
    jne .e6
    mov edi,r12d
    mov eax,SYS_close
    syscall

    lea rdi,[m_done]
    call kfd_print_str
    call kfd_fini
    xor edi,edi
    mov eax,SYS_exit
    syscall

.e1:  mov edi,1
      jmp fail
.e2:  mov edi,2
      jmp fail
.e3:  mov edi,3
      jmp fail
.e4:  mov edi,4
      jmp fail
.e5:  mov edi,5
      jmp fail
.e6:  mov edi,6
      jmp fail
.e11: mov edi,11
      jmp fail
