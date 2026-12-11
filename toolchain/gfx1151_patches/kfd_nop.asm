; kfd_nop.asm - gfx1151 bring-up bisect: init queue, then submit ONLY a fence (no kernel dispatch).
;   build:  nasm -f elf64 kfd_nop.asm -o build/kfd_nop.o && \
;           ld -static -nostdlib -z noexecstack -o build/kfd_nop build/kfd_nop.o build/kfd.o
bits 64
default rel
%include "kfd_consts.inc"

extern kfd_init
extern kfd_sync
extern kfd_fini
extern kfd_print_str
extern kfd_print_hex64

section .rodata
m_start: db 'NOP-TEST: kfd_init...',10,0
m_init:  db 'NOP-TEST: init OK, submitting fence only...',10,0
m_pass:  db 'NOP-TEST PASS: queue + doorbell + RELEASE_MEM work',10,0
m_fail:  db 'NOP-TEST FAIL (fence timeout) - queue/doorbell/CP level',10,0
m_ierr:  db 'NOP-TEST init failed, code=',0
m_nl:    db 10,0

section .text
global _start
_start:
    lea rdi,[m_start]
    call kfd_print_str
    call kfd_init
    test rax,rax
    js .ierr
    lea rdi,[m_init]
    call kfd_print_str
    call kfd_sync
    test rax,rax
    js .fail
    lea rdi,[m_pass]
    call kfd_print_str
    call kfd_fini
    xor edi,edi
    mov eax,SYS_exit
    syscall
.fail:
    lea rdi,[m_nl]
    call kfd_print_str
    lea rdi,[m_fail]
    call kfd_print_str
    mov edi,2
    mov eax,SYS_exit
    syscall
.ierr:
    push rax
    lea rdi,[m_ierr]
    call kfd_print_str
    pop rdi
    call kfd_print_hex64
    lea rdi,[m_nl]
    call kfd_print_str
    mov edi,1
    mov eax,SYS_exit
    syscall
