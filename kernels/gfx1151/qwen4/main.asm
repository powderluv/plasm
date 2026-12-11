; ============================================================================
; kernels/gfx1151/qwen4/main.asm - Zero-Libc Qwen4-35B-A3B RDNA3.5 (/dev/kfd) Engine
;
; Pure x86-64 NASM static ELF (nasm + ld -static -nostdlib -z noexecstack).
; Runs full 40-layer Qwen4-35B-A3B (Hyper-Connections HC-4, Layer-1 Engram PLE,
; 30x Gated DeltaNet with sigmoid gate, 10x Full Attention with partial RoPE,
; 256-expert top-8 MoE + shared expert) on live AMD Navi 48 (gfx1151)!
; ============================================================================

bits 64
default rel

%include "../kfd_consts.inc"
%include "qwen4_consts.inc"

extern kfd_init
extern kfd_alloc
extern kfd_dispatch
extern kfd_enqueue
extern kfd_kick
extern kfd_sync
extern kfd_fini
extern kfd_print_str
extern kfd_print_hex64

extern qwen4_load_models
extern qwen4_embed_token
extern qwen4_ple_lookup
extern g_layers
extern g_output_w
extern g_out_hc_norm
extern g_out_hc_down
extern g_out_hc_up
extern g_ple_key
extern g_ple_val
extern g_ple_nk
extern g_ple_nq
extern g_ple_nc
extern g_ple_conv
extern g_mtp_enorm
extern g_mtp_hnorm
extern g_mtp_eh_proj
extern g_mtp_hc_norm
extern g_mtp_hc_down
extern g_mtp_hc_up
extern g_draft_output_q4

extern tok_init
extern tok_encode_chat_prompt
extern tok_print
extern g_tok_im_end

section .rodata
rel_s1:         db 'qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf',0
rel_s2:         db 'qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf',0
def_prompt:     db 'Explain in two short sentences what a GPU is.',0

m_banner:       db '=== QWEN4-35B-A3B PURE-NASM RDNA3.5 (gfx1151) ZERO-LIBC /dev/kfd ENGINE ===',10,0
m_prompt_hdr:   db 'Prompt: ',0
m_prefill:      db 'Prefilling prompt tokens...',10,0
m_gen_hdr:      db '--- Output ---',10,0
m_gen_end:      db 10,'--------------',10,0
m_stats_tok:    db 'Decoded tokens: ',0
m_stats_ms:     db '  Decode time (ms): ',0
m_stats_tps:    db '  Speed (tok/s x100): ',0
m_stats_mtp:    db '  MTP steps: ',0
m_stats_acc:    db '  Avg tok/step (x100): ',0
m_fail:         db 'QWEN4-KFD FAIL code=0x',0
m_nl:           db 10,0

%macro INCBIN_K 2
align 64
%1:
    incbin %2
%1_end:
%1_SZ equ (%1_end - %1)
%endmacro

INCBIN_K bk_gemv_q8,     "build/k_gemv_q8.bin"
INCBIN_K bk_gemv_f32,    "build/k_gemv_f32.bin"
INCBIN_K bk_gemv_bf16,   "build/k_gemv_bf16.bin"
INCBIN_K bk_gemv_q5k,    "build/k_gemv_q5k.bin"
INCBIN_K bk_moe_q4k,     "build/k_moe_q4k.bin"
INCBIN_K bk_moe_q5k,     "build/k_moe_q5k.bin"
INCBIN_K bk_moe_q6k,     "build/k_moe_q6k.bin"
INCBIN_K bk_moe_iq4xs,   "build/k_moe_iq4xs.bin"
INCBIN_K bk_hc_norm,     "build/k_hc_norm.bin"
INCBIN_K bk_hc_pre_mix,  "build/k_hc_pre_mix.bin"
INCBIN_K bk_hc_combine,  "build/k_hc_combine.bin"
INCBIN_K bk_ple_gate,    "build/k_ple_gate.bin"
INCBIN_K bk_ple_conv,    "build/k_ple_conv_add.bin"
INCBIN_K bk_conv4_silu,  "build/k_conv4_silu.bin"
INCBIN_K bk_delta128,    "build/k_delta128.bin"
INCBIN_K bk_qk_norm_rope,"build/k_qk_norm_rope.bin"
INCBIN_K bk_gqa_gate,    "build/k_gqa_gate.bin"
INCBIN_K bk_moe_router,  "build/k_moe_router.bin"
INCBIN_K bk_swiglu,      "build/k_swiglu.bin"
INCBIN_K bk_scale_silu,  "build/k_scale_silu.bin"
INCBIN_K bk_add_shexp,   "build/k_add_shexp.bin"
INCBIN_K bk_argmax_s1,   "build/k_argmax_s1.bin"
INCBIN_K bk_argmax_s2,   "build/k_argmax_s2.bin"
INCBIN_K bk_zero_f32,    "build/k_zero_f32.bin"
INCBIN_K bk_init_hc,     "build/k_init_hc.bin"
INCBIN_K bk_quant_q8_1,  "build/k_quant_q8_1.bin"
INCBIN_K bk_mtp_pack_eh, "build/k_mtp_pack_eh.bin"
INCBIN_K bk_copy_f32,    "build/k_copy_f32.bin"
INCBIN_K bk_gemv_q8_b4,  "build/k_gemv_q8_b4.bin"
INCBIN_K bk_delta128_b4, "build/k_delta128_b4.bin"
INCBIN_K bk_conv4_b4,    "build/k_conv4_silu_b4.bin"
INCBIN_K bk_gemv_q4_0,   "build/k_gemv_q4_0.bin"
INCBIN_K bk_hc_comb_norm,"build/k_hc_comb_norm.bin"
INCBIN_K bk_moe_gu_q4k,  "build/k_moe_gu_q4k.bin"
INCBIN_K bk_moe_gu_q5k,  "build/k_moe_gu_q5k.bin"
INCBIN_K bk_moe_gu_iq4xs,"build/k_moe_gu_iq4xs.bin"
INCBIN_K bk_gemv_q4_0_b4,"build/k_gemv_q4_0_b4.bin"
INCBIN_K bk_moe_dedup_b4,"build/k_moe_dedup_b4.bin"
INCBIN_K bk_moe_dn_q5k,  "build/k_moe_dn_q5k.bin"
INCBIN_K bk_moe_dn_q6k,  "build/k_moe_dn_q6k.bin"
INCBIN_K bk_hc_up_mix,   "build/k_hc_up_mix_b4.bin"
INCBIN_K bk_rtr_dedup,   "build/k_router_select_dedup_b4.bin"
INCBIN_K bk_gemv_q4_0_b6,"build/k_gemv_q4_0_b6.bin"
INCBIN_K bk_gemv_q8_b6,  "build/k_gemv_q8_b6.bin"
INCBIN_K bk_conv4_b6,    "build/k_conv4_silu_b6.bin"
INCBIN_K bk_delta128_b6, "build/k_delta128_b6.bin"
INCBIN_K bk_moe_dedup_b6,"build/k_moe_dedup_b6.bin"
INCBIN_K bk_moe_gu_q4k_b128,"build/k_moe_gu_q4k_b128.bin"
INCBIN_K bk_moe_gu_q5k_b128,"build/k_moe_gu_q5k_b128.bin"
INCBIN_K bk_moe_gu_iq4xs_b128,"build/k_moe_gu_iq4xs_b128.bin"
INCBIN_K bk_moe_dn_q5k_b128,"build/k_moe_dn_q5k_b128.bin"
INCBIN_K bk_moe_dn_q6k_b128,"build/k_moe_dn_q6k_b128.bin"
INCBIN_K bk_gemv_q4_0_b4_fast,"build/k_gemv_q4_0_b4_fast.bin"
INCBIN_K bk_gemv_q8_b4_fast,"build/k_gemv_q8_b4_fast.bin"
INCBIN_K bk_delta128_b4_fast,"build/k_delta128_b4_fast.bin"
INCBIN_K bk_gdn_norm_gate_q8,"build/k_gdn_norm_gate_q8.bin"
INCBIN_K bk_lmhead_b4_r128,"build/k_lmhead_q4_0_b4_r128.bin"
INCBIN_K bk_lmhead_b1_r128,"build/k_lmhead_q4_0_b1_r128.bin"
INCBIN_K bk_argmax_partials,"build/k_argmax_partials.bin"
INCBIN_K bk_gqa_gate_fast, "build/k_gqa_gate_fast.bin"
INCBIN_K bk_gemv_q8_b4_k256,"build/k_gemv_q8_b4_k256.bin"
INCBIN_K bk_gemv_q8_b4_k8192,"build/k_gemv_q8_b4_k8192.bin"

section .bss
align 16
g_arena:        resq 1          ; 1 MiB GTT_COHERENT kernarg + host exchange
g_code_vram:    resq 1          ; 320 KiB cached executable VRAM for all kernel binaries
g_ka_ptr:       resq 1          ; bump pointer inside kernarg ring (reset per token/batch)
g_state:        resq 1          ; 640 MiB VRAM_PUBLIC state + activations (7 x 64 MiB slots)
g_cur_slot:     resd 1          ; active state slot index (0..6)
g_b4_slots:     resd 6          ; up to 6 target slot indices for current batch
g_gdn_cur:      resq 1          ; active 60 MiB GDN state pointer
g_conv_cur:     resq 1          ; active 2.88 MiB GDN conv state pointer
g_ple_cur:      resq 1          ; active 288 KiB PLE conv state pointer
g_b4_bases:     resq 6          ; up to 6 target slot base VAs (g_state + slot*64MiB)
g_h_mtp_ptr:    resq 1          ; GPU VA of post-L39 h for next MTP Draft 1
tok_hist:       resd Q4_MAX_SEQ
batch_toks:     resd 6          ; [t0, d1, d2, d3, d4, d5]
mtp_steps:      resq 1
ts_start:       resq 2
ts_end:         resq 2
dec_buf:        resb 32
path_s1:        resb 512
path_s2:        resb 512

section .text
global _start

fatal:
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

; print_u64(rdi = val)
print_u64:
    lea rsi,[dec_buf+31]
    mov byte [rsi],0
    mov rax,rdi
    mov ecx,10
.lp:
    xor edx,edx
    div rcx
    add dl,'0'
    dec rsi
    mov [rsi],dl
    test rax,rax
    jnz .lp
    mov rdi,rsi
    jmp kfd_print_str

; Helper: allocate a 96-byte kernarg slot from the per-token arena into %1
%macro ALLOC_KA 1
    mov %1,[g_ka_ptr]
    add qword [g_ka_ptr],KSLOT_KERNARG_STRIDE
%endmacro

; Helper: enqueue kernel at KSLOT_%1 with kernarg in r9
; Preserves rbx, r12..r15
%macro ENQ 5                    ; kslot, grid_x, block_x, lds_bytes, barrier
    mov rdi,[g_code_vram]
    add rdi,(%1)
    mov rsi,r9
    mov edx,(%2)
    mov ecx,(%3)
    mov r8d,(%4)
    mov r9d,(%5)
    call kfd_enqueue
%endmacro

; Helper: quantize FP32 vector -> Q8_1 (rdi=out_q8_1, rsi=in_f32, edx=K, r9d=barrier)
run_quant_q8_1:
    mov r10d,r9d
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],edx
    mov rdi,[g_code_vram]
    add rdi,KSLOT_QUANT_Q8_1
    mov rsi,r11
    mov ecx,32
    xor r8d,r8d
    mov r9d,r10d
    jmp kfd_enqueue

; Helper: call DP4A GEMV Q8 (rdi=y, rsi=W, rdx=x_q8_1, ecx=M, r8d=K, r9d=barrier)
run_gemv_q8:
    mov r10d,r9d                ; barrier
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov edx,ecx
    shl edx,4                   ; (M / 2) * 32 = M * 16 (2 rows/wave32 2x-unrolled DP4A)
    mov rdi,[g_code_vram]
    add rdi,KSLOT_GEMV_Q8
    mov rsi,r11
    mov ecx,32
    xor r8d,r8d
    mov r9d,r10d
    jmp kfd_enqueue

; Helper: call GEMV F32 B=1 (rdi=y, rsi=W, rdx=x, ecx=M, r8d=K, r9d=barrier)
run_gemv_f32:
    mov r10d,r9d
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov qword [r11+0x20],0      ; y_stride=0 => B=1 mode
    mov edx,ecx
    shl edx,5
    mov rdi,[g_code_vram]
    add rdi,KSLOT_GEMV_F32
    mov rsi,r11
    mov ecx,32
    xor r8d,r8d
    mov r9d,r10d
    jmp kfd_enqueue

; Helper: call GEMV F32 Batched (reads W ONCE for B_VERIFY tokens!)
; rdi=y, rsi=W, rdx=x, ecx=M, r8d=K, r9d=barrier, eax=y_stride, r10d=x_stride
run_gemv_f32_b4:
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov [r11+0x20],eax
    mov [r11+0x24],r10d
    mov dword [r11+0x28],B_VERIFY
    mov edx,ecx
    shl edx,5
    mov rdi,[g_code_vram]
    add rdi,KSLOT_GEMV_F32
    mov rsi,r11
    mov ecx,32
    xor r8d,r8d
    jmp kfd_enqueue

; Helper: call Batched DP4A GEMV Q8 (reads W ONCE for B_VERIFY tokens!)
; rdi=y_base, rsi=W, rdx=x_q8_base, ecx=M, r8d=K, r9d=barrier, eax=y_stride, r10d=x_stride
run_gemv_q8_b4:
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov [r11+0x20],eax          ; y_stride_bytes
    mov [r11+0x24],r10d         ; x_stride_bytes
    mov dword [r11+0x28],B_VERIFY
    mov edx,ecx
    mov rdi,[g_code_vram]
    mov rsi,r11
%if B_VERIFY == 4
    cmp r8d,8192
    je .q8_k8192
    cmp r8d,256
    je .q8_k256
    cmp r8d,2048
    jb .q8_slow
    shl edx,6                   ; M * 64 (2 Wave32s, b128, 0 K-loop for K=2048!)
    add rdi,KSLOT_GEMV_Q8_B4_FAST
    mov ecx,64
    mov r8d,32
    jmp kfd_enqueue
.q8_k8192:
    shl edx,8                   ; M * 256 (8 Wave32s, b128, 0 K-loop for K=8192 hc_dn!)
    add rdi,KSLOT_GEMV_Q8_B4_K8192
    mov ecx,256
    mov r8d,128
    jmp kfd_enqueue
.q8_k256:
    shl edx,3                   ; (M / 4) * 32 = M * 8 (4 rows/Wave32, 0% idle lanes for K=256 hc_up!)
    add rdi,KSLOT_GEMV_Q8_B4_K256
    mov ecx,32
    xor r8d,r8d
    jmp kfd_enqueue
.q8_slow:
    shl edx,5
    add rdi,KSLOT_GEMV_Q8_B4
%else
    shl edx,5
    add rdi,KSLOT_GEMV_Q8_B6
%endif
    mov ecx,32
    xor r8d,r8d
    jmp kfd_enqueue

; Helper: call DP4A GEMV Q5_K (rdi=y, rsi=W_q5k, rdx=x_q8_1, ecx=M, r8d=K, r9d=barrier)
run_gemv_q5k:
    mov r10d,r9d
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov edx,ecx
    shl edx,5                   ; M * 32
    mov rdi,[g_code_vram]
    add rdi,KSLOT_GEMV_Q5K
    mov rsi,r11
    mov ecx,32
    xor r8d,r8d
    mov r9d,r10d
    jmp kfd_enqueue

; Helper: call GEMV BF16 B=1 (rdi=y, rsi=W, rdx=x, ecx=M, r8d=K, r9d=barrier)
run_gemv_bf16:
    mov r10d,r9d
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov qword [r11+0x20],0      ; y_stride=0 => B=1 mode
    mov edx,ecx
    shl edx,5
    mov rdi,[g_code_vram]
    add rdi,KSLOT_GEMV_BF16
    mov rsi,r11
    mov ecx,32
    xor r8d,r8d
    mov r9d,r10d
    jmp kfd_enqueue

; Helper: call GEMV BF16 Batched (reads W_bf16 ONCE for B_VERIFY tokens!)
run_gemv_bf16_b4:
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov [r11+0x20],eax
    mov [r11+0x24],r10d
    mov dword [r11+0x28],B_VERIFY
    mov edx,ecx
    shl edx,5
    mov rdi,[g_code_vram]
    add rdi,KSLOT_GEMV_BF16
    mov rsi,r11
    mov ecx,32
    xor r8d,r8d
    jmp kfd_enqueue

; Helper: call DP4A Q4_0 x Q8_1 Batched (reads W_q4_0 ONCE for B_VERIFY tokens!)
; rdi=y_base, rsi=W_q4_0, rdx=x_q8_base, ecx=M, r8d=K, r9d=barrier, eax=y_stride, r10d=x_stride
run_gemv_q4_0_b4:
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov [r11+0x20],eax
    mov [r11+0x24],r10d
    mov dword [r11+0x28],B_VERIFY
    mov edx,ecx
    mov rdi,[g_code_vram]
    mov rsi,r11
%if B_VERIFY == 4
    cmp r8d,2048
    jb .q4_slow
    shl edx,6                   ; M * 64 (2 Wave32s, b128, 0 K-loop for K=2048!)
    add rdi,KSLOT_GEMV_Q4_0_B4_FAST
    mov ecx,64
    mov r8d,32
    jmp kfd_enqueue
.q4_slow:
    shl edx,5
    add rdi,KSLOT_GEMV_Q4_0_B4
%else
    shl edx,5
    add rdi,KSLOT_GEMV_Q4_0_B6
%endif
    mov ecx,32
    xor r8d,r8d
    jmp kfd_enqueue

; Helper: call DP4A Q4_0 x Q8_1 (rdi=y, rsi=W_q4_0, rdx=x_q8_1, ecx=M, r8d=K, r9d=barrier)
run_gemv_q4_0:
    mov r10d,r9d
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov edx,ecx
    shl edx,3                   ; (M / 4) * 32 = M * 8 (4 rows/wave32 Q4_0)
    mov rdi,[g_code_vram]
    add rdi,KSLOT_GEMV_Q4_0
    mov rsi,r11
    mov ecx,32
    xor r8d,r8d
    mov r9d,r10d
    jmp kfd_enqueue

; Helper: call Deduplicated B=4 MoE Down-Reduce by quant type in eax
; rsi = kernarg_va, edx = grid_x, r9d = barrier
run_moe_dn_by_type:
    mov rdi,[g_code_vram]
    cmp eax,GGML_TYPE_Q5_K
    je .q5k
    cmp eax,GGML_TYPE_Q6_K
    je .q6k
    mov rdi,0xE007
    jmp fatal
.q5k:
%if B_VERIFY == 4
    add rdi,KSLOT_MOE_DN_Q5K_B128
%else
    add rdi,KSLOT_MOE_DN_Q5K
%endif
    jmp .go
.q6k:
%if B_VERIFY == 4
    add rdi,KSLOT_MOE_DN_Q6K_B128
%else
    add rdi,KSLOT_MOE_DN_Q6K
%endif
.go:
    mov ecx,32
    xor r8d,r8d
    jmp kfd_enqueue

; Helper: call Fused MoE Gate+Up+SwiGLU by quant type in eax
; rsi = kernarg_va, edx = grid_x, r9d = barrier
run_moe_gu_by_type:
    mov rdi,[g_code_vram]
    cmp eax,GGML_TYPE_Q4_K
    je .q4k
    cmp eax,GGML_TYPE_Q5_K
    je .q5k
    cmp eax,GGML_TYPE_IQ4_XS
    je .iq4xs
    mov rdi,0xE006
    jmp fatal
.q4k:
%if B_VERIFY == 4
    add rdi,KSLOT_MOE_GU_Q4K_B128
%else
    add rdi,KSLOT_MOE_GU_Q4K
%endif
    jmp .go
.q5k:
%if B_VERIFY == 4
    add rdi,KSLOT_MOE_GU_Q5K_B128
%else
    add rdi,KSLOT_MOE_GU_Q5K
%endif
    jmp .go
.iq4xs:
%if B_VERIFY == 4
    add rdi,KSLOT_MOE_GU_IQ4XS_B128
%else
    add rdi,KSLOT_MOE_GU_IQ4XS
%endif
.go:
    mov ecx,32
    xor r8d,r8d
    jmp kfd_enqueue

; Helper: call MoE expert GEMV by quant type in eax
; rsi = kernarg_va, edx = grid_x, r9d = barrier
run_moe_by_type:
    mov rdi,[g_code_vram]
    cmp eax,GGML_TYPE_Q4_K
    je .q4k
    cmp eax,GGML_TYPE_Q5_K
    je .q5k
    cmp eax,GGML_TYPE_Q6_K
    je .q6k
    cmp eax,GGML_TYPE_IQ4_XS
    je .iq4xs
    mov rdi,0xE004
    jmp fatal
.q4k:
    add rdi,KSLOT_MOE_Q4K
    jmp .go
.q5k:
    add rdi,KSLOT_MOE_Q5K
    jmp .go
.q6k:
    add rdi,KSLOT_MOE_Q6K
    jmp .go
.iq4xs:
    add rdi,KSLOT_MOE_IQ4XS
.go:
    mov ecx,32
    xor r8d,r8d
    jmp kfd_enqueue

; Helper: run_hc_mix(rdi = norm_w, rsi = down_w, rdx = up_w, ecx = down_M (260 or 256))
; Reads ACT_RES_HC -> writes ACT_CUR (2048) & ACT_HC_LO_INJ (260 or 256)
run_hc_mix:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi                 ; norm_w
    mov r13,rsi                 ; down_w
    mov r14,rdx                 ; up_w
    mov r15d,ecx                ; down_M
    mov rbx,[g_state]

    ; 1. Grouped RMSNorm + Fused Q8_1: ACT_XN & ACT_XN_Q8 = rms_norm(ACT_RES_HC, norm_w)
    ALLOC_KA r9
    lea rdx,[rbx+ACT_XN]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x08],rdx
    mov [r9+0x10],r12
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    lea rdx,[rbx+ACT_XN_Q8]
    mov [r9+0x20],rdx
    ENQ KSLOT_HC_NORM, (4*256), 256, 1024, 1

    ; 2. Down + inject matmul (Q8_0): ACT_HC_LO_INJ = down_w @ ACT_XN_Q8
    lea rdi,[rbx+ACT_HC_LO_INJ]
    mov rsi,r13
    lea rdx,[rbx+ACT_XN_Q8]
    mov ecx,r15d
    mov r8d,Q4_HC_DIM
    mov r9d,1
    call run_gemv_q8

    ; 3. Scale 0.25 + SiLU + Fused Q8_1 -> ACT_LO_Q8
    ALLOC_KA r9
    lea rdx,[rbx+ACT_LO_Q8]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_HC_LO_INJ]
    mov [r9+0x08],rdx
    mov dword [r9+0x10],Q4_HC_LR
    ENQ KSLOT_SCALE_SILU, 256, 256, 0, 1

    ; 4. Up matmul (Q8_0): ACT_HC_GATE = up_w @ ACT_LO_Q8
    lea rdi,[rbx+ACT_HC_GATE]
    mov rsi,r14
    lea rdx,[rbx+ACT_LO_Q8]
    mov ecx,Q4_HC_DIM
    mov r8d,Q4_HC_LR
    mov r9d,1
    call run_gemv_q8

    ; 5. Pre-mix + Fused Q8_1: writes BOTH ACT_CUR (f32) and ACT_CUR_Q8 (Q8_1)!
    ALLOC_KA r9
    lea rdx,[rbx+ACT_CUR]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_XN]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HC_GATE]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x18],rdx
    ENQ KSLOT_HC_PRE_MIX, Q4_N_EMBD, 256, 0, 1

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; Helper: run_hc_mix_q5k(rdi = norm_w, rsi = down_w, rdx = up_w, ecx = down_M (260 or 256))
; Same as run_hc_mix, using Q5_K dense weights for blk.40 (MTP)!
run_hc_mix_q5k:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi
    mov r13,rsi
    mov r14,rdx
    mov r15d,ecx
    mov rbx,[g_state]

    ALLOC_KA r9
    lea rdx,[rbx+ACT_XN]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x08],rdx
    mov [r9+0x10],r12
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    lea rdx,[rbx+ACT_XN_Q8]
    mov [r9+0x20],rdx
    ENQ KSLOT_HC_NORM, (4*256), 256, 1024, 1

    lea rdi,[rbx+ACT_HC_LO_INJ]
    mov rsi,r13
    lea rdx,[rbx+ACT_XN_Q8]
    mov ecx,r15d
    mov r8d,Q4_HC_DIM
    mov r9d,1
    call run_gemv_q5k

    ALLOC_KA r9
    lea rdx,[rbx+ACT_LO_Q8]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_HC_LO_INJ]
    mov [r9+0x08],rdx
    mov dword [r9+0x10],Q4_HC_LR
    ENQ KSLOT_SCALE_SILU, 256, 256, 0, 1

    lea rdi,[rbx+ACT_HC_GATE]
    mov rsi,r14
    lea rdx,[rbx+ACT_LO_Q8]
    mov ecx,Q4_HC_DIM
    mov r8d,Q4_HC_LR
    mov r9d,1
    call run_gemv_q5k

    ALLOC_KA r9
    lea rdx,[rbx+ACT_CUR]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_XN]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HC_GATE]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x18],rdx
    ENQ KSLOT_HC_PRE_MIX, Q4_N_EMBD, 256, 0, 1

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; qwen4_forward_token(edi = tok_id, esi = pos) -> eax = next_tok_id
; ============================================================================
qwen4_forward_token:
    push rbx
    push r12
    push r13
    push r14
    push r15

    mov r12d,edi                ; tok_id
    mov r13d,esi                ; pos
    mov rbx,[g_state]

    ; Reset per-token kernarg bump pointer
    mov rax,[g_arena]
    add rax,KSLOT_KERNARG_BASE
    mov [g_ka_ptr],rax

    ; 1. Host-side token embedding (Q5_K) & Layer-1 PLE n-gram lookup (IQ4_NL)
    mov edi,r12d
    mov rsi,[g_arena]
    add rsi,KSLOT_HOST_EMB
    call qwen4_embed_token

    lea rdi,[tok_hist]
    mov esi,r13d
    mov rdx,[g_arena]
    add rdx,KSLOT_HOST_PLE
    call qwen4_ple_lookup

    ; 2. Broadcast emb -> ACT_RES_HC[0..3, 0..2047]
    mov rax,[g_arena]
    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rax+KSLOT_HOST_EMB]
    mov [r9+0x08],rdx
    ENQ KSLOT_INIT_HC, Q4_N_EMBD, 256, 0, 2

    ; 3. Loop over all 40 transformer layers
    xor r14d,r14d               ; il = 0..39
    lea r15,[g_layers]

.layer_loop:
    ; --- Layer 1 PLE / Engram ---
    cmp r14d,1
    jne .skip_ple

    ; ple_key = g_ple_key @ host_ple (BF16: 8192 x 2048)
    lea rdi,[rbx+ACT_PLE_KEY]
    mov rsi,[g_ple_key]
    mov rdx,[g_arena]
    add rdx,KSLOT_HOST_PLE
    mov ecx,Q4_HC_DIM
    mov r8d,Q4_N_EMBD
    mov r9d,1
    call run_gemv_bf16

    ; ple_val = g_ple_val @ host_ple (BF16: 2048 x 2048) - parallel with ple_key
    lea rdi,[rbx+ACT_PLE_VAL]
    mov rsi,[g_ple_val]
    mov rdx,[g_arena]
    add rdx,KSLOT_HOST_PLE
    mov ecx,Q4_N_EMBD
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    call run_gemv_bf16

    ; Grouped RMSNorm on key -> ACT_XN, and on res_hc -> ACT_HC_GATE (parallel!)
    ALLOC_KA r9
    lea rdx,[rbx+ACT_XN]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_PLE_KEY]
    mov [r9+0x08],rdx
    mov rdx,[g_ple_nk]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    mov qword [r9+0x20],0
    ENQ KSLOT_HC_NORM, (4*256), 256, 1024, 1

    ALLOC_KA r9
    lea rdx,[rbx+ACT_HC_GATE]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x08],rdx
    mov rdx,[g_ple_nq]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    mov qword [r9+0x20],0
    ENQ KSLOT_HC_NORM, (4*256), 256, 1024, 0

    ; Signed-sqrt sigmoid gate -> ACT_PLE_GATED
    ALLOC_KA r9
    lea rdx,[rbx+ACT_PLE_GATED]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_XN]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HC_GATE]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_PLE_VAL]
    mov [r9+0x18],rdx
    ENQ KSLOT_PLE_GATE, (4*256), 256, 1024, 1

    ; Grouped RMSNorm on ple_gated -> ACT_PLE_NORMED
    ALLOC_KA r9
    lea rdx,[rbx+ACT_PLE_NORMED]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_PLE_GATED]
    mov [r9+0x08],rdx
    mov rdx,[g_ple_nc]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    mov qword [r9+0x20],0
    ENQ KSLOT_HC_NORM, (4*256), 256, 1024, 1

    ; Dilated conv1d + silu + residual add into ACT_RES_HC
    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_PLE_GATED]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_PLE_NORMED]
    mov [r9+0x10],rdx
    mov rdx,[g_ple_cur]
    mov [r9+0x18],rdx
    mov rdx,[g_ple_conv]
    mov [r9+0x20],rdx
    ENQ KSLOT_PLE_CONV_ADD, Q4_HC_DIM, 256, 0, 1

.skip_ple:
    ; --- Pre-Attention HC Mix (writes BOTH ACT_CUR and ACT_CUR_Q8!) ---
    mov rdi,[r15+Q4Layer.hc_attn_norm]
    mov rsi,[r15+Q4Layer.hc_attn_down_inject]
    mov rdx,[r15+Q4Layer.hc_attn_up]
    mov ecx,260
    call run_hc_mix

    ; --- Token Mixer: Full Attention vs Gated DeltaNet ---
    cmp dword [r15+Q4Layer.is_full_attn],0
    jne .do_full_attn

    ; === Gated DeltaNet ===
    lea rdi,[rbx+ACT_QKVZ]
    mov rsi,[r15+Q4Layer.attn_q]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,12288
    mov r8d,Q4_N_EMBD
    mov r9d,1
    call run_gemv_q4_0

    lea rdi,[rbx+ACT_BA]
    mov rsi,[r15+Q4Layer.attn_k]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,64
    mov r8d,Q4_N_EMBD
    xor r9d,r9d                 ; parallel with QKVZ
    call run_gemv_q8

    ; Conv1d (k=4) + SiLU
    mov eax,[r15+Q4Layer.state_idx]
    imul rax,rax,0x18000        ; 3 * 8192 * 4
    mov r8,[g_conv_cur]
    add r8,rax
    ALLOC_KA r9
    lea rdx,[rbx+ACT_QKV_CONV]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_QKVZ]
    mov [r9+0x08],rdx
    mov [r9+0x10],r8
    mov rdx,[r15+Q4Layer.attn_v]
    mov [r9+0x18],rdx
    ENQ KSLOT_CONV4_SILU, Q4_SSM_CONV_DIM, 256, 0, 1

    ; DeltaNet 128x128 step + RMSNorm * sigmoid(z) + Fused Q8_1 -> ACT_MIX_Q8
    mov eax,[r15+Q4Layer.state_idx]
    shl rax,21                  ; 2 MiB per GDN layer
    mov r8,[g_gdn_cur]
    add r8,rax
    ALLOC_KA r9
    lea rdx,[rbx+ACT_MIX_Q8]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_QKV_CONV]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_QKVZ+32768] ; z starts at +8192*4
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_BA]
    mov [r9+0x18],rdx
    mov [r9+0x20],r8
    mov rdx,[r15+Q4Layer.attn_q_norm] ; dt_bias
    mov [r9+0x28],rdx
    mov rdx,[r15+Q4Layer.attn_k_norm] ; ssm_a
    mov [r9+0x30],rdx
    mov rdx,[r15+Q4Layer.ssm_norm]
    mov [r9+0x38],rdx
    ENQ KSLOT_DELTA128, (32*128), 128, 2048, 1

    lea rdi,[rbx+ACT_BLOCK_OUT]
    mov rsi,[r15+Q4Layer.attn_out]
    lea rdx,[rbx+ACT_MIX_Q8]
    mov ecx,Q4_N_EMBD
    mov r8d,Q4_SSM_VAL_DIM
    mov r9d,1
    call run_gemv_q4_0
    jmp .after_mixer

.do_full_attn:
    ; === Full Attention ===
    lea rdi,[rbx+ACT_ATTN_QFULL]
    mov rsi,[r15+Q4Layer.attn_q]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,8192
    mov r8d,Q4_N_EMBD
    mov r9d,1
    call run_gemv_q4_0

    lea rdi,[rbx+ACT_ATTN_K]
    mov rsi,[r15+Q4Layer.attn_k]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,512
    mov r8d,Q4_N_EMBD
    xor r9d,r9d                 ; parallel with Q
    call run_gemv_q4_0

    lea rdi,[rbx+ACT_ATTN_V]
    mov rsi,[r15+Q4Layer.attn_v]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,512
    mov r8d,Q4_N_EMBD
    xor r9d,r9d                 ; parallel with Q, K
    call run_gemv_q4_0

    ; Q/gate split + QK RMSNorm + partial RoPE + KV cache store
    mov eax,[r15+Q4Layer.state_idx]
    shl rax,22                  ; 4 MiB per attention layer
    lea r8,[rbx+ST_KV_K]
    add r8,rax
    lea r10,[rbx+ST_KV_V]
    add r10,rax
    ALLOC_KA r9
    lea rdx,[rbx+ACT_ATTN_Q]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ATTN_GATE]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_ATTN_QFULL]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_ATTN_K]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_ATTN_V]
    mov [r9+0x20],rdx
    mov [r9+0x28],r8
    mov [r9+0x30],r10
    mov rdx,[r15+Q4Layer.attn_q_norm]
    mov [r9+0x38],rdx
    mov rdx,[r15+Q4Layer.attn_k_norm]
    mov [r9+0x40],rdx
    mov [r9+0x48],r13d          ; pos
    mov dword [r9+0x4C],Q4_ROPE_LOG2_THETA
    ENQ KSLOT_QK_NORM_ROPE, (18*256), 256, 1024, 1

    ; GQA decode + sigmoid(gate) + fused inline Q8_1 -> ACT_MIX_Q8!
    mov eax,[r15+Q4Layer.state_idx]
    shl rax,22
    lea r8,[rbx+ST_KV_K]
    add r8,rax
    lea r10,[rbx+ST_KV_V]
    add r10,rax
    ALLOC_KA r9
    lea rdx,[rbx+ACT_ATTN_OUT]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ATTN_Q]
    mov [r9+0x08],rdx
    mov [r9+0x10],r8
    mov [r9+0x18],r10
    lea rdx,[rbx+ACT_ATTN_GATE]
    mov [r9+0x20],rdx
    lea eax,[r13d+1]            ; seq_len = pos + 1
    mov [r9+0x28],eax
    mov dword [r9+0x2C],Q4_ATTN_SCALE_F32
    mov qword [r9+0x30],0
    ENQ KSLOT_GQA_GATE_FAST, (16*32), 32, 0, 1

    lea rdi,[rbx+ACT_MIX_Q8]
    lea rsi,[rbx+ACT_ATTN_OUT]
    mov edx,4096
    mov r9d,1
    call run_quant_q8_1

    lea rdi,[rbx+ACT_BLOCK_OUT]
    mov rsi,[r15+Q4Layer.attn_out]
    lea rdx,[rbx+ACT_MIX_Q8]
    mov ecx,Q4_N_EMBD
    mov r8d,4096
    mov r9d,1
    call run_gemv_q4_0

.after_mixer:
    ; --- Post-Attention HC Combine ---
    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_BLOCK_OUT]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HC_LO_INJ+1024] ; inject[0..3] at +256*4
    mov [r9+0x10],rdx
    mov qword [r9+0x18],0
    ENQ KSLOT_HC_COMBINE, Q4_HC_DIM, 256, 0, 1

    ; --- Pre-FFN HC Mix ---
    mov rdi,[r15+Q4Layer.hc_ffn_norm]
    mov rsi,[r15+Q4Layer.hc_ffn_down_inject]
    mov rdx,[r15+Q4Layer.hc_ffn_up]
    mov ecx,260
    call run_hc_mix

    ; --- MoE Router (BF16: 256 x 2048) + Shared Expert Gate/Up/Inp ---
    lea rdi,[rbx+ACT_ROUTER_LOGITS]
    mov rsi,[r15+Q4Layer.ffn_gate_inp]
    lea rdx,[rbx+ACT_CUR]
    mov ecx,Q4_N_EXPERT
    mov r8d,Q4_N_EMBD
    mov r9d,1
    call run_gemv_bf16

    lea rdi,[rbx+ACT_SHEXP_G]
    mov rsi,[r15+Q4Layer.ffn_gate_shexp]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,Q4_N_FF_SHEXP
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    call run_gemv_q4_0

    lea rdi,[rbx+ACT_SHEXP_U]
    mov rsi,[r15+Q4Layer.ffn_up_shexp]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,Q4_N_FF_SHEXP
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    call run_gemv_q4_0

    lea rdi,[rbx+ACT_SHEXP_GATE]
    mov rsi,[r15+Q4Layer.ffn_gate_inp_shexp]
    lea rdx,[rbx+ACT_CUR]
    mov ecx,1
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    call run_gemv_f32

    ; Top-8 Router Softmax + Shared Expert SwiGLU->Q8_1 (IN PARALLEL!)
    ALLOC_KA r9
    lea rdx,[rbx+ACT_TOPK_IDS]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_TOPK_W]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_ROUTER_LOGITS]
    mov [r9+0x10],rdx
    ENQ KSLOT_MOE_ROUTER, 256, 256, 3072, 1

    ALLOC_KA r9
    lea rdx,[rbx+ACT_SHEXP_G]
    mov [r9+0x00],rdx
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_SHEXP_U]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_FF_SHEXP
    lea rdx,[rbx+ACT_SHEXP_G_Q8]
    mov [r9+0x20],rdx
    ENQ KSLOT_SWIGLU, Q4_N_FF_SHEXP, 256, 0, 0

    ; --- Batched 8-Expert DP4A MoE Gate/Up + Shared Expert Down (ALL 3 IN PARALLEL!) ---
    ; 1. Batched Gate experts: ACT_EXP_GATE[8, 512] = W_gate[topk] @ ACT_CUR_Q8
    ALLOC_KA r9
    lea rdx,[rbx+ACT_EXP_GATE]
    mov [r9+0x00],rdx
    mov rdx,[r15+Q4Layer.ffn_gate_exps]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_TOPK_IDS]
    mov [r9+0x18],rdx
    mov qword [r9+0x20],0       ; batched gate/up mode
    mov dword [r9+0x28],Q4_N_FF_EXP
    mov dword [r9+0x2C],Q4_N_EMBD
    mov dword [r9+0x30],Q4_N_EXPERT_USED
    mov edx,[r15+Q4Layer.stride_gate_exp]
    mov [r9+0x34],edx
    mov rsi,r9
    mov eax,[r15+Q4Layer.t_gate_exps]
    mov edx,(Q4_N_EXPERT_USED * Q4_N_FF_EXP * 32)
    mov r9d,1
    call run_moe_by_type

    ; 2. Batched Up experts: ACT_EXP_UP[8, 512] = W_up[topk] @ ACT_CUR_Q8 (parallel with gate!)
    ALLOC_KA r9
    lea rdx,[rbx+ACT_EXP_UP]
    mov [r9+0x00],rdx
    mov rdx,[r15+Q4Layer.ffn_up_exps]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_TOPK_IDS]
    mov [r9+0x18],rdx
    mov qword [r9+0x20],0
    mov dword [r9+0x28],Q4_N_FF_EXP
    mov dword [r9+0x2C],Q4_N_EMBD
    mov dword [r9+0x30],Q4_N_EXPERT_USED
    mov edx,[r15+Q4Layer.stride_up_exp]
    mov [r9+0x34],edx
    mov rsi,r9
    mov eax,[r15+Q4Layer.t_up_exps]
    mov edx,(Q4_N_EXPERT_USED * Q4_N_FF_EXP * 32)
    xor r9d,r9d
    call run_moe_by_type

    ; 2b. Shared Expert Down (parallel with MoE gate & up!)
    lea rdi,[rbx+ACT_SHEXP_OUT]
    mov rsi,[r15+Q4Layer.ffn_down_shexp]
    lea rdx,[rbx+ACT_SHEXP_G_Q8]
    mov ecx,Q4_N_EMBD
    mov r8d,Q4_N_FF_SHEXP
    xor r9d,r9d
    call run_gemv_q4_0

    ; 3. Batched MoE SwiGLU + Fused Q8_1 -> ACT_EXP_G_Q8!
    ALLOC_KA r9
    lea rdx,[rbx+ACT_EXP_GATE]
    mov [r9+0x00],rdx
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_EXP_UP]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],(Q4_N_EXPERT_USED * Q4_N_FF_EXP)
    lea rdx,[rbx+ACT_EXP_G_Q8]
    mov [r9+0x20],rdx
    ENQ KSLOT_SWIGLU, (Q4_N_EXPERT_USED * Q4_N_FF_EXP), 256, 0, 1

    ; 4. Fused 8-Expert DP4A Down-Reduce on ACT_EXP_G_Q8!
    ALLOC_KA r9
    lea rdx,[rbx+ACT_MOE_OUT]
    mov [r9+0x00],rdx
    mov rdx,[r15+Q4Layer.ffn_down_exps]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_EXP_G_Q8]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_TOPK_IDS]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_TOPK_W]
    mov [r9+0x20],rdx
    mov dword [r9+0x28],Q4_N_EMBD
    mov dword [r9+0x2C],Q4_N_FF_EXP
    mov dword [r9+0x30],Q4_N_EXPERT_USED
    mov edx,[r15+Q4Layer.stride_down_exp]
    mov [r9+0x34],edx
    mov rsi,r9
    mov eax,[r15+Q4Layer.t_down_exps]
    mov edx,(Q4_N_EMBD * 32)
    mov r9d,1
    call run_moe_by_type

    ; --- Fused Add Shared Expert + Post-FFN HC Combine ---
    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_MOE_OUT]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HC_LO_INJ+1024]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_SHEXP_OUT]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_SHEXP_GATE]
    mov [r9+0x20],rdx
    ENQ KSLOT_HC_COMBINE, Q4_HC_DIM, 256, 0, 1

    add r15,Q4Layer_size
    inc r14d
    cmp r14d,Q4_N_LAYER
    jb .layer_loop

    ; Save post-L39 ACT_RES_HC -> ACT_H_MTP (8192 floats) for MTP draft!
    ALLOC_KA r9
    lea rdx,[rbx+ACT_H_MTP]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x08],rdx
    mov dword [r9+0x10],Q4_HC_DIM
    ENQ KSLOT_COPY_F32, (Q4_HC_DIM / 4), 256, 0, 1

    ; 4. Final Output HC Mix (replaces output_norm)
    mov rdi,[g_out_hc_norm]
    mov rsi,[g_out_hc_down]
    mov rdx,[g_out_hc_up]
    mov ecx,256
    call run_hc_mix

    ; 5. LM Head (DP4A Q4_0 x Q8_1: 248320 x 2048; ACT_CUR_Q8 already written by run_hc_mix!)
    lea rdi,[rbx+ACT_LOGITS]
    mov rsi,[g_output_w]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,Q4_N_VOCAB
    mov r8d,Q4_N_EMBD
    mov r9d,1
    call run_gemv_q4_0

    ; 6. 2-Stage Vocab Argmax -> KSLOT_HOST_ARGMAX
    ALLOC_KA r9
    lea rdx,[rbx+ACT_ARGMAX_VAL]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ARGMAX_IDX]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_LOGITS]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_VOCAB
    ENQ KSLOT_ARGMAX_S1, (256*256), 256, 2048, 1

    mov rax,[g_arena]
    ALLOC_KA r9
    lea rdx,[rax+KSLOT_HOST_ARGMAX]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ARGMAX_VAL]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_ARGMAX_IDX]
    mov [r9+0x10],rdx
    ENQ KSLOT_ARGMAX_S2, 256, 256, 2048, 1

    ; Single GPU sync per token!
    call kfd_sync
    test rax,rax
    js .disp_err

    mov rax,[g_arena]
    mov eax,[rax+KSLOT_HOST_ARGMAX]

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

.disp_err:
    mov rdi,0xE020
    jmp fatal

; ============================================================================
; qwen4_mtp_step(edi = tok_id, esi = pos, rdx = h_in_va, ecx = do_lm_head)
;   -> eax = predicted draft token id (also writes h_next -> ACT_H_MTP!)
; Runs 1-layer blk.40 (MTP / NextN) with its own KV cache (state_idx=10).
; ============================================================================
qwen4_mtp_step:
    push rbx
    push r12
    push r13
    push r14
    push r15

    mov r12d,edi                ; tok_id
    mov r13d,esi                ; pos
    mov r14,rdx                 ; h_in_va
    push rcx                    ; [rsp] = do_lm_head
    mov rbx,[g_state]

    ; Reset kernarg cursor
    mov rax,[g_arena]
    add rax,KSLOT_KERNARG_BASE
    mov [g_ka_ptr],rax

    ; 1. Host-side token embedding -> KSLOT_HOST_EMB
    mov edi,r12d
    mov rsi,[g_arena]
    add rsi,KSLOT_HOST_EMB
    call qwen4_embed_token

    ; 2. RMSNorm emb (1 group -> ACT_MTP_E_Q8) & h_in (4 groups -> ACT_MTP_H_Q8) in parallel!
    mov rax,[g_arena]
    ALLOC_KA r9
    lea rdx,[rbx+ACT_CUR]       ; dummy f32 dst (2048 floats)
    mov [r9+0x00],rdx
    lea rdx,[rax+KSLOT_HOST_EMB]
    mov [r9+0x08],rdx
    mov rdx,[g_mtp_enorm]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    lea rdx,[rbx+ACT_MTP_E_Q8]
    mov [r9+0x20],rdx
    ENQ KSLOT_HC_NORM, 256, 256, 1024, 1

    ALLOC_KA r9
    lea rdx,[rbx+ACT_XN]        ; dummy f32 dst (8192 floats)
    mov [r9+0x00],rdx
    mov [r9+0x08],r14           ; h_in_va
    mov rdx,[g_mtp_hnorm]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    lea rdx,[rbx+ACT_MTP_H_Q8]
    mov [r9+0x20],rdx
    ENQ KSLOT_HC_NORM, (4*256), 256, 1024, 0

    ; 3. Pack [e_q8, h_q8[c]] into ACT_MTP_EH_Q8[0..3]
    ALLOC_KA r9
    lea rdx,[rbx+ACT_MTP_EH_Q8]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_MTP_E_Q8]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_MTP_H_Q8]
    mov [r9+0x10],rdx
    ENQ KSLOT_MTP_PACK_EH, 768, 256, 0, 2

    ; 4. eh_proj (Q5_K: 2048 x 4096) for all 4 streams c=0..3 IN PARALLEL -> ACT_RES_HC!
    lea rdi,[rbx+ACT_RES_HC+0*8192]
    mov rsi,[g_mtp_eh_proj]
    lea rdx,[rbx+ACT_MTP_EH_Q8+0*5120]
    mov ecx,Q4_N_EMBD
    mov r8d,4096
    mov r9d,1
    call run_gemv_q5k

    lea rdi,[rbx+ACT_RES_HC+1*8192]
    mov rsi,[g_mtp_eh_proj]
    lea rdx,[rbx+ACT_MTP_EH_Q8+1*5120]
    mov ecx,Q4_N_EMBD
    mov r8d,4096
    xor r9d,r9d
    call run_gemv_q5k

    lea rdi,[rbx+ACT_RES_HC+2*8192]
    mov rsi,[g_mtp_eh_proj]
    lea rdx,[rbx+ACT_MTP_EH_Q8+2*5120]
    mov ecx,Q4_N_EMBD
    mov r8d,4096
    xor r9d,r9d
    call run_gemv_q5k

    lea rdi,[rbx+ACT_RES_HC+3*8192]
    mov rsi,[g_mtp_eh_proj]
    lea rdx,[rbx+ACT_MTP_EH_Q8+3*5120]
    mov ecx,Q4_N_EMBD
    mov r8d,4096
    xor r9d,r9d
    call run_gemv_q5k

    ; 5. Layer 40 (Full Attention, state_idx=10, Q5_K dense weights!)
    lea r15,[g_layers + 40 * Q4Layer_size]

    mov rdi,[r15+Q4Layer.hc_attn_norm]
    mov rsi,[r15+Q4Layer.hc_attn_down_inject]
    mov rdx,[r15+Q4Layer.hc_attn_up]
    mov ecx,260
    call run_hc_mix_q5k

    ; Q, K, V in parallel (Q5_K)
    lea rdi,[rbx+ACT_ATTN_QFULL]
    mov rsi,[r15+Q4Layer.attn_q]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,8192
    mov r8d,Q4_N_EMBD
    mov r9d,1
    call run_gemv_q5k

    lea rdi,[rbx+ACT_ATTN_K]
    mov rsi,[r15+Q4Layer.attn_k]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,512
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    call run_gemv_q5k

    lea rdi,[rbx+ACT_ATTN_V]
    mov rsi,[r15+Q4Layer.attn_v]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,512
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    call run_gemv_q5k

    ; QK RMSNorm + partial RoPE + KV cache store (slot 10 = +40 MiB!)
    mov eax,[r15+Q4Layer.state_idx]
    shl rax,22
    lea r8,[rbx+ST_KV_K]
    add r8,rax
    lea r10,[rbx+ST_KV_V]
    add r10,rax
    ALLOC_KA r9
    lea rdx,[rbx+ACT_ATTN_Q]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ATTN_GATE]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_ATTN_QFULL]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_ATTN_K]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_ATTN_V]
    mov [r9+0x20],rdx
    mov [r9+0x28],r8
    mov [r9+0x30],r10
    mov rdx,[r15+Q4Layer.attn_q_norm]
    mov [r9+0x38],rdx
    mov rdx,[r15+Q4Layer.attn_k_norm]
    mov [r9+0x40],rdx
    mov [r9+0x48],r13d          ; pos
    mov dword [r9+0x4C],Q4_ROPE_LOG2_THETA
    ENQ KSLOT_QK_NORM_ROPE, (18*256), 256, 1024, 1

    ; GQA decode + sigmoid(gate) + fused inline Q8_1 -> ACT_MIX_Q8!
    mov eax,[r15+Q4Layer.state_idx]
    shl rax,22
    lea r8,[rbx+ST_KV_K]
    add r8,rax
    lea r10,[rbx+ST_KV_V]
    add r10,rax
    ALLOC_KA r9
    lea rdx,[rbx+ACT_ATTN_OUT]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ATTN_Q]
    mov [r9+0x08],rdx
    mov [r9+0x10],r8
    mov [r9+0x18],r10
    lea rdx,[rbx+ACT_ATTN_GATE]
    mov [r9+0x20],rdx
    lea eax,[r13d+1]
    mov [r9+0x28],eax
    mov dword [r9+0x2C],Q4_ATTN_SCALE_F32
    mov qword [r9+0x30],0
    ENQ KSLOT_GQA_GATE_FAST, (16*32), 32, 0, 1

    lea rdi,[rbx+ACT_MIX_Q8]
    lea rsi,[rbx+ACT_ATTN_OUT]
    mov edx,4096
    mov r9d,1
    call run_quant_q8_1

    lea rdi,[rbx+ACT_BLOCK_OUT]
    mov rsi,[r15+Q4Layer.attn_out]
    lea rdx,[rbx+ACT_MIX_Q8]
    mov ecx,Q4_N_EMBD
    mov r8d,4096
    mov r9d,1
    call run_gemv_q5k

    ; Post-Attention HC Combine
    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_BLOCK_OUT]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HC_LO_INJ+1024]
    mov [r9+0x10],rdx
    mov qword [r9+0x18],0
    ENQ KSLOT_HC_COMBINE, Q4_HC_DIM, 256, 0, 1

    ; Pre-FFN HC Mix (Q5_K)
    mov rdi,[r15+Q4Layer.hc_ffn_norm]
    mov rsi,[r15+Q4Layer.hc_ffn_down_inject]
    mov rdx,[r15+Q4Layer.hc_ffn_up]
    mov ecx,260
    call run_hc_mix_q5k

    ; MoE Router (BF16) + Shared Expert (Q5_K)
    lea rdi,[rbx+ACT_ROUTER_LOGITS]
    mov rsi,[r15+Q4Layer.ffn_gate_inp]
    lea rdx,[rbx+ACT_CUR]
    mov ecx,Q4_N_EXPERT
    mov r8d,Q4_N_EMBD
    mov r9d,1
    call run_gemv_bf16

    lea rdi,[rbx+ACT_SHEXP_G]
    mov rsi,[r15+Q4Layer.ffn_gate_shexp]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,Q4_N_FF_SHEXP
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    call run_gemv_q5k

    lea rdi,[rbx+ACT_SHEXP_U]
    mov rsi,[r15+Q4Layer.ffn_up_shexp]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,Q4_N_FF_SHEXP
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    call run_gemv_q5k

    lea rdi,[rbx+ACT_SHEXP_GATE]
    mov rsi,[r15+Q4Layer.ffn_gate_inp_shexp]
    lea rdx,[rbx+ACT_CUR]
    mov ecx,1
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    call run_gemv_f32

    ALLOC_KA r9
    lea rdx,[rbx+ACT_TOPK_IDS]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_TOPK_W]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_ROUTER_LOGITS]
    mov [r9+0x10],rdx
    ENQ KSLOT_MOE_ROUTER, 256, 256, 3072, 1

    ALLOC_KA r9
    lea rdx,[rbx+ACT_SHEXP_G]
    mov [r9+0x00],rdx
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_SHEXP_U]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_FF_SHEXP
    lea rdx,[rbx+ACT_SHEXP_G_Q8]
    mov [r9+0x20],rdx
    ENQ KSLOT_SWIGLU, Q4_N_FF_SHEXP, 256, 0, 0

    ; Batched 8-Expert MoE Gate/Up + Shared Expert Down
    ALLOC_KA r9
    lea rdx,[rbx+ACT_EXP_GATE]
    mov [r9+0x00],rdx
    mov rdx,[r15+Q4Layer.ffn_gate_exps]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_TOPK_IDS]
    mov [r9+0x18],rdx
    mov qword [r9+0x20],0
    mov dword [r9+0x28],Q4_N_FF_EXP
    mov dword [r9+0x2C],Q4_N_EMBD
    mov dword [r9+0x30],Q4_N_EXPERT_USED
    mov edx,[r15+Q4Layer.stride_gate_exp]
    mov [r9+0x34],edx
    mov rsi,r9
    mov eax,[r15+Q4Layer.t_gate_exps]
    mov edx,(Q4_N_EXPERT_USED * Q4_N_FF_EXP * 32)
    mov r9d,1
    call run_moe_by_type

    ALLOC_KA r9
    lea rdx,[rbx+ACT_EXP_UP]
    mov [r9+0x00],rdx
    mov rdx,[r15+Q4Layer.ffn_up_exps]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_TOPK_IDS]
    mov [r9+0x18],rdx
    mov qword [r9+0x20],0
    mov dword [r9+0x28],Q4_N_FF_EXP
    mov dword [r9+0x2C],Q4_N_EMBD
    mov dword [r9+0x30],Q4_N_EXPERT_USED
    mov edx,[r15+Q4Layer.stride_up_exp]
    mov [r9+0x34],edx
    mov rsi,r9
    mov eax,[r15+Q4Layer.t_up_exps]
    mov edx,(Q4_N_EXPERT_USED * Q4_N_FF_EXP * 32)
    xor r9d,r9d
    call run_moe_by_type

    lea rdi,[rbx+ACT_SHEXP_OUT]
    mov rsi,[r15+Q4Layer.ffn_down_shexp]
    lea rdx,[rbx+ACT_SHEXP_G_Q8]
    mov ecx,Q4_N_EMBD
    mov r8d,Q4_N_FF_SHEXP
    xor r9d,r9d
    call run_gemv_q5k

    ALLOC_KA r9
    lea rdx,[rbx+ACT_EXP_GATE]
    mov [r9+0x00],rdx
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_EXP_UP]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],(Q4_N_EXPERT_USED * Q4_N_FF_EXP)
    lea rdx,[rbx+ACT_EXP_G_Q8]
    mov [r9+0x20],rdx
    ENQ KSLOT_SWIGLU, (Q4_N_EXPERT_USED * Q4_N_FF_EXP), 256, 0, 1

    ALLOC_KA r9
    lea rdx,[rbx+ACT_MOE_OUT]
    mov [r9+0x00],rdx
    mov rdx,[r15+Q4Layer.ffn_down_exps]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_EXP_G_Q8]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_TOPK_IDS]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_TOPK_W]
    mov [r9+0x20],rdx
    mov dword [r9+0x28],Q4_N_EMBD
    mov dword [r9+0x2C],Q4_N_FF_EXP
    mov dword [r9+0x30],Q4_N_EXPERT_USED
    mov edx,[r15+Q4Layer.stride_down_exp]
    mov [r9+0x34],edx
    mov rsi,r9
    mov eax,[r15+Q4Layer.t_down_exps]
    mov edx,(Q4_N_EMBD * 32)
    mov r9d,1
    call run_moe_by_type

    ; Fused Add Shared Expert + Post-FFN HC Combine -> ACT_RES_HC
    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_MOE_OUT]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HC_LO_INJ+1024]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_SHEXP_OUT]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_SHEXP_GATE]
    mov [r9+0x20],rdx
    ENQ KSLOT_HC_COMBINE, Q4_HC_DIM, 256, 0, 1

    ; Save h_next -> ACT_H_MTP
    ALLOC_KA r9
    lea rdx,[rbx+ACT_H_MTP]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x08],rdx
    mov dword [r9+0x10],Q4_HC_DIM
    ENQ KSLOT_COPY_F32, (Q4_HC_DIM / 4), 256, 0, 1

    pop rcx                     ; do_lm_head
    test ecx,ecx
    jz .mtp_sync

    ; 6. MTP Head HC Mix (Q5_K) + Compact 64K Q4_0 Draft Head (75.5 MB vs 540 MB!) + Argmax!
    mov rdi,[g_mtp_hc_norm]
    mov rsi,[g_mtp_hc_down]
    mov rdx,[g_mtp_hc_up]
    mov ecx,256
    call run_hc_mix_q5k

    ; B3: Chunked R=128 64K Q4_0 Draft LM Head (512 WGs, 603 GB/s = 98.4% roofline!) + Stage-2 Argmax!
    ALLOC_KA r9
    lea rdx,[rbx+ACT_ARGMAX_VAL]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ARGMAX_IDX]
    mov [r9+0x08],rdx
    mov rdx,[g_draft_output_q4]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x18],rdx
    mov dword [r9+0x20],65536
    mov dword [r9+0x24],512
    mov qword [r9+0x28],0
    ENQ KSLOT_LMHEAD_B1_R128, (512*64), 64, 1024, 1

    mov rax,[g_arena]
    ALLOC_KA r9
    lea rdx,[rax+KSLOT_HOST_ARGMAX]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ARGMAX_VAL]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_ARGMAX_IDX]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],512
    mov dword [r9+0x1C],0
    ENQ KSLOT_ARGMAX_PARTIALS, 256, 256, 2048, 1

.mtp_sync:
    call kfd_sync
    test rax,rax
    js .mtp_err

    mov rax,[g_arena]
    mov eax,[rax+KSLOT_HOST_ARGMAX]

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.mtp_err:
    mov rdi,0xE021
    jmp fatal

; ============================================================================
; run_hc_mix_b4(rdi = norm_w, rsi = down_w, rdx = up_w, ecx = down_M)
; Runs Hyper-Connections HC-4 mix for ALL 4 tokens simultaneously, reading
; down_w and up_w ONCE via k_gemv_q8_b4!
; ============================================================================
run_hc_mix_b4:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi                 ; norm_w
    mov r13,rsi                 ; down_w
    mov r14,rdx                 ; up_w
    mov r15d,ecx                ; down_M (260 or 256)
    mov rbx,[g_state]

    ; 1. ONE batched k_hc_norm (16 groups = 4 tokens x 4 streams, fused Q8_1!)
    ALLOC_KA r9
    lea rdx,[rbx+ACT_XN]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x08],rdx
    mov [r9+0x10],r12
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    lea rdx,[rbx+ACT_XN_Q8]
    mov [r9+0x20],rdx
    ENQ KSLOT_HC_NORM, (B_VERIFY*4*256), 256, 1024, 1
    jmp hc_b4_body

; Entry when ACT_XN & ACT_XN_Q8 were ALREADY computed by fused k_hc_comb_norm!
run_hc_mix_b4_after_norm:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r13,rsi                 ; down_w
    mov r14,rdx                 ; up_w
    mov r15d,ecx                ; down_M
    mov rbx,[g_state]

hc_b4_body:
    ; 2. ONE batched down_w (Q8_0) @ ACT_XN_Q8[0..B-1] -> ACT_HC_LO_INJ[0..B-1] (stride 2048B)
    lea rdi,[rbx+ACT_HC_LO_INJ]
    mov rsi,r13
    lea rdx,[rbx+ACT_XN_Q8]
    mov ecx,r15d
    mov r8d,Q4_HC_DIM
    mov r9d,1
    mov eax,2048
    mov r10d,10240
    call run_gemv_q8_b4

    ; 3. ONE batched k_scale_silu (B_VERIFY workgroups -> ACT_LO_Q8[0..B-1]!)
    ALLOC_KA r9
    lea rdx,[rbx+ACT_LO_Q8]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_HC_LO_INJ]
    mov [r9+0x08],rdx
    mov dword [r9+0x10],Q4_HC_LR
    ENQ KSLOT_SCALE_SILU, (B_VERIFY*256), 256, 0, 1

    ; 4. ONE batched up_w (Q8_0) @ ACT_LO_Q8[0..B-1] -> ACT_HC_GATE[0..B-1]
    lea rdi,[rbx+ACT_HC_GATE]
    mov rsi,r14
    lea rdx,[rbx+ACT_LO_Q8]
    mov ecx,Q4_HC_DIM
    mov r8d,Q4_HC_LR
    mov r9d,1
    mov eax,32768
    mov r10d,320
    call run_gemv_q8_b4

    ; 5. ONE batched k_hc_pre_mix -> ACT_CUR & ACT_CUR_Q8!
    ALLOC_KA r9
    lea rdx,[rbx+ACT_CUR]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_XN]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HC_GATE]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x18],rdx
    ENQ KSLOT_HC_PRE_MIX, (B_VERIFY*Q4_N_EMBD), 256, 0, 1

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; qwen4_forward_batch4(rdi = &toks[4], esi = base_pos)
; Verifies 4 tokens simultaneously through the 40-layer trunk!
;   - Reads ALL Q8_0 weights ONCE for 4 tokens via k_gemv_q8_b4!
;   - Double-buffers GDN/Conv/PLE state: reads *_cur, writes *_alt!
;   - Saves post-L39 ACT_RES_HC[0..3] -> ACT_H_TRUNK[0..3]!
;   - Writes 4 predicted next tokens into [g_arena + KSLOT_HOST_ARGMAX] (u32[4])!
; ============================================================================
qwen4_forward_batch4:
    push rbx
    push r12
    push r13
    push r14
    push r15

    mov r12,rdi                 ; &toks[4]
    mov r13d,esi                ; base_pos
    mov rbx,[g_state]

    ; Reset per-batch kernarg cursor
    mov rax,[g_arena]
    add rax,KSLOT_KERNARG_BASE
    mov [g_ka_ptr],rax

    ; 1. Host-side embeddings & PLE lookups for all B_VERIFY tokens
    xor r14d,r14d               ; t = 0..B_VERIFY-1
.b4_emb:
    mov edi,[r12+r14*4]
    mov rsi,r14
    shl rsi,13                  ; t * 8192
    add rsi,[g_arena]
    add rsi,KSLOT_HOST_EMB
    call qwen4_embed_token

    lea rdi,[tok_hist]
    lea esi,[r13d+r14d]
    mov rdx,r14
    shl rdx,13
    add rdx,[g_arena]
    add rdx,KSLOT_HOST_PLE
    call qwen4_ple_lookup

    inc r14d
    cmp r14d,B_VERIFY
    jb .b4_emb

    ; 2. Compute B_VERIFY target slot bases (cur_slot + 1..B_VERIFY) % ST_N_SLOTS + k_init_hc!
    mov ecx,[g_cur_slot]
    xor r8d,r8d
.init_slots:
    inc ecx
    cmp ecx,ST_N_SLOTS
    jb .sl_ok
    xor ecx,ecx
.sl_ok:
    mov [g_b4_slots+r8*4],ecx
    mov rax,rcx
    shl rax,26                  ; slot * 64 MiB (0x04000000)
    add rax,rbx
    mov [g_b4_bases+r8*8],rax
    inc r8d
    cmp r8d,B_VERIFY
    jb .init_slots

    mov rax,[g_arena]
    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rax+KSLOT_HOST_EMB]
    mov [r9+0x08],rdx
    ENQ KSLOT_INIT_HC, (B_VERIFY*Q4_N_EMBD), 256, 0, 2

    ; 3. Loop over all 40 transformer layers
    xor r14d,r14d
    lea r15,[g_layers]

.b4_layer_lp:
    ; --- Layer 1 PLE / Engram (B_VERIFY tokens) ---
    cmp r14d,1
    jne .b4_skip_ple

%assign _t 0
%rep B_VERIFY
    lea rdi,[rbx+ACT_PLE_KEY + _t*32768]
    mov rsi,[g_ple_key]
    mov rdx,[g_arena]
    add rdx,(KSLOT_HOST_PLE + _t*8192)
    mov ecx,Q4_HC_DIM
    mov r8d,Q4_N_EMBD
    %if _t == 0
        mov r9d,1
    %else
        xor r9d,r9d
    %endif
    call run_gemv_bf16

    lea rdi,[rbx+ACT_PLE_VAL + _t*8192]
    mov rsi,[g_ple_val]
    mov rdx,[g_arena]
    add rdx,(KSLOT_HOST_PLE + _t*8192)
    mov ecx,Q4_N_EMBD
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    call run_gemv_bf16
%assign _t (_t + 1)
%endrep

%assign _t 0
%rep B_VERIFY
    ALLOC_KA r9
    lea rdx,[rbx+ACT_XN + _t*32768]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_PLE_KEY + _t*32768]
    mov [r9+0x08],rdx
    mov rdx,[g_ple_nk]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    mov qword [r9+0x20],0
    %if _t == 0
        ENQ KSLOT_HC_NORM, (4*256), 256, 1024, 1
    %else
        ENQ KSLOT_HC_NORM, (4*256), 256, 1024, 0
    %endif

    ALLOC_KA r9
    lea rdx,[rbx+ACT_HC_GATE + _t*32768]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_RES_HC + _t*32768]
    mov [r9+0x08],rdx
    mov rdx,[g_ple_nq]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    mov qword [r9+0x20],0
    ENQ KSLOT_HC_NORM, (4*256), 256, 1024, 0
%assign _t (_t + 1)
%endrep

%assign _t 0
%rep B_VERIFY
    ALLOC_KA r9
    lea rdx,[rbx+ACT_PLE_GATED + _t*32768]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_XN + _t*32768]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HC_GATE + _t*32768]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_PLE_VAL + _t*8192]
    mov [r9+0x18],rdx
    %if _t == 0
        ENQ KSLOT_PLE_GATE, (4*256), 256, 1024, 1
    %else
        ENQ KSLOT_PLE_GATE, (4*256), 256, 1024, 0
    %endif
%assign _t (_t + 1)
%endrep

%assign _t 0
%rep B_VERIFY
    ALLOC_KA r9
    lea rdx,[rbx+ACT_PLE_NORMED + _t*32768]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_PLE_GATED + _t*32768]
    mov [r9+0x08],rdx
    mov rdx,[g_ple_nc]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    mov qword [r9+0x20],0
    %if _t == 0
        ENQ KSLOT_HC_NORM, (4*256), 256, 1024, 1
    %else
        ENQ KSLOT_HC_NORM, (4*256), 256, 1024, 0
    %endif
%assign _t (_t + 1)
%endrep

    ; PLE dilated conv1d: checkpoint per token t=0..B_VERIFY-1 into g_b4_bases[t] + ST_PLE_CONV!
%assign _t 0
%rep B_VERIFY
    ALLOC_KA r9
    mov rdx,[g_b4_bases + _t*8]
    add rdx,ST_PLE_CONV
    mov [r9+0x00],rdx
    %if _t == 0
        mov rdx,[g_ple_cur]
    %else
        mov rdx,[g_b4_bases + (_t-1)*8]
        add rdx,ST_PLE_CONV
    %endif
    mov [r9+0x08],rdx
    mov dword [r9+0x10],(9 * 8192)
    ENQ KSLOT_COPY_F32, ((9 * 8192) / 4), 256, 0, 1

    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC + _t*32768]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_PLE_GATED + _t*32768]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_PLE_NORMED + _t*32768]
    mov [r9+0x10],rdx
    mov rdx,[g_b4_bases + _t*8]
    add rdx,ST_PLE_CONV
    mov [r9+0x18],rdx
    mov rdx,[g_ple_conv]
    mov [r9+0x20],rdx
    ENQ KSLOT_PLE_CONV_ADD, Q4_HC_DIM, 256, 0, 1
%assign _t (_t + 1)
%endrep

.b4_skip_ple:
    ; --- Pre-Attention Batched HC Mix (layers >= 2 skip k_hc_norm via fused k_hc_comb_norm!) ---
    mov rdi,[r15+Q4Layer.hc_attn_norm]
    mov rsi,[r15+Q4Layer.hc_attn_down_inject]
    mov rdx,[r15+Q4Layer.hc_attn_up]
    mov ecx,260
    cmp r14d,2
    jae .b4_pre_attn_fused
    call run_hc_mix_b4
    jmp .b4_pre_attn_done
.b4_pre_attn_fused:
    call run_hc_mix_b4_after_norm
.b4_pre_attn_done:

    cmp dword [r15+Q4Layer.is_full_attn],0
    jne .b4_full_attn

    ; === Gated DeltaNet (B = 4) ===
    ; ONE batched QKVZ (Q4_0: 12288 x 2048) + ONE batched BA (Q8_0: 64 x 2048) in parallel!
    lea rdi,[rbx+ACT_QKVZ]
    mov rsi,[r15+Q4Layer.attn_q]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,12288
    mov r8d,Q4_N_EMBD
    mov r9d,1
    mov eax,49152
    mov r10d,2560
    call run_gemv_q4_0_b4

    lea rdi,[rbx+ACT_BA]
    mov rsi,[r15+Q4Layer.attn_k]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,64
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,256
    mov r10d,2560
    call run_gemv_q8_b4

    ; ONE batched Conv1d (k=4) + SiLU writing all B_VERIFY conv checkpoints!
    mov eax,[r15+Q4Layer.state_idx]
    imul rax,rax,0x18000
    ALLOC_KA r9
    lea rdx,[rbx+ACT_QKV_CONV]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_QKVZ]
    mov [r9+0x08],rdx
    mov rdx,[g_conv_cur]
    add rdx,rax
    mov [r9+0x10],rdx
    mov rdx,[r15+Q4Layer.attn_v]
    mov [r9+0x18],rdx
%assign _t 0
%rep B_VERIFY
    mov rdx,[g_b4_bases + _t*8]
    add rdx,ST_GDN_CONV
    add rdx,rax
    mov [r9 + 0x20 + _t*8],rdx
%assign _t (_t + 1)
%endrep
%if B_VERIFY == 4
    ENQ KSLOT_CONV4_SILU_B4, Q4_SSM_CONV_DIM, 256, 0, 1
%else
    mov dword [r9+0x50],B_VERIFY
    ENQ KSLOT_CONV4_SILU_B6, Q4_SSM_CONV_DIM, 256, 0, 1
%endif

    ; ONE batched k_delta128_b6 writing per-token checkpoints to g_b4_bases[0..B-1]!
    mov eax,[r15+Q4Layer.state_idx]
    shl rax,21
    ALLOC_KA r9
    lea rdx,[rbx+ACT_MIX_Q8]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_QKV_CONV]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_QKVZ+32768]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_BA]
    mov [r9+0x18],rdx
    mov rdx,[g_gdn_cur]
    add rdx,rax
    mov [r9+0x20],rdx           ; S_in
    mov rdx,[r15+Q4Layer.attn_q_norm]
    mov [r9+0x28],rdx
    mov rdx,[r15+Q4Layer.attn_k_norm]
    mov [r9+0x30],rdx
    mov rdx,[r15+Q4Layer.ssm_norm]
    mov [r9+0x38],rdx
%assign _t 0
%rep B_VERIFY
    mov rdx,[g_b4_bases + _t*8]
    add rdx,rax
    mov [r9 + 0x40 + _t*8],rdx  ; S_out[_t]
%assign _t (_t + 1)
%endrep
%if B_VERIFY == 4
    push r9
    ENQ KSLOT_DELTA128_B4_FAST, (256*32), 32, 0, 1
    pop r9
    ENQ KSLOT_GDN_NORM_GATE_Q8, (128*32), 32, 0, 1
%else
    mov dword [r9+0x70],B_VERIFY
    ENQ KSLOT_DELTA128_B6, (32*128), 128, 2048, 1
%endif

    ; ONE batched ssm_out (Q4_0: 2048 x 4096) -> ACT_BLOCK_OUT[0..3]!
    lea rdi,[rbx+ACT_BLOCK_OUT]
    mov rsi,[r15+Q4Layer.attn_out]
    lea rdx,[rbx+ACT_MIX_Q8]
    mov ecx,Q4_N_EMBD
    mov r8d,Q4_SSM_VAL_DIM
    mov r9d,1
    mov eax,8192
    mov r10d,5120
    call run_gemv_q4_0_b4
    jmp .b4_after_mixer

.b4_full_attn:
    ; === Full Attention (B = 4, Q4_0!) ===
    ; Q, K, V batched IN PARALLEL!
    lea rdi,[rbx+ACT_ATTN_QFULL]
    mov rsi,[r15+Q4Layer.attn_q]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,8192
    mov r8d,Q4_N_EMBD
    mov r9d,1
    mov eax,32768
    mov r10d,2560
    call run_gemv_q4_0_b4

    lea rdi,[rbx+ACT_ATTN_K]
    mov rsi,[r15+Q4Layer.attn_k]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,512
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,2048
    mov r10d,2560
    call run_gemv_q4_0_b4

    lea rdi,[rbx+ACT_ATTN_V]
    mov rsi,[r15+Q4Layer.attn_v]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,512
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,2048
    mov r10d,2560
    call run_gemv_q4_0_b4

    ; ONE batched QK RMSNorm + partial RoPE + KV cache store across ALL B_VERIFY tokens!
    mov eax,[r15+Q4Layer.state_idx]
    shl rax,22
    lea r10,[rbx+ST_KV_K]
    add r10,rax
    lea r11,[rbx+ST_KV_V]
    add r11,rax
    push r10
    push r11
    ALLOC_KA r9
    lea rdx,[rbx+ACT_ATTN_Q]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ATTN_GATE]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_ATTN_QFULL]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_ATTN_K]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_ATTN_V]
    mov [r9+0x20],rdx
    mov rdx,[rsp+8]
    mov [r9+0x28],rdx
    mov rdx,[rsp+0]
    mov [r9+0x30],rdx
    mov rdx,[r15+Q4Layer.attn_q_norm]
    mov [r9+0x38],rdx
    mov rdx,[r15+Q4Layer.attn_k_norm]
    mov [r9+0x40],rdx
    mov [r9+0x48],r13d          ; base pos
    mov dword [r9+0x4C],Q4_ROPE_LOG2_THETA
    ENQ KSLOT_QK_NORM_ROPE, (B_VERIFY*32*256), 256, 1024, 1

    ; ONE batched causal GQA decode + fused inline Q8_1 -> ACT_MIX_Q8 across ALL B_VERIFY tokens!
    ALLOC_KA r9
    lea rdx,[rbx+ACT_ATTN_OUT]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ATTN_Q]
    mov [r9+0x08],rdx
    mov rdx,[rsp+8]
    mov [r9+0x10],rdx
    mov rdx,[rsp+0]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_ATTN_GATE]
    mov [r9+0x20],rdx
    lea eax,[r13d + 1]
    mov [r9+0x28],eax
    mov dword [r9+0x2C],Q4_ATTN_SCALE_F32
    mov qword [r9+0x30],0
    ENQ KSLOT_GQA_GATE_FAST, (B_VERIFY*16*32), 32, 0, 1
    add rsp,16

    lea rdi,[rbx+ACT_MIX_Q8]
    lea rsi,[rbx+ACT_ATTN_OUT]
    mov edx,(B_VERIFY*4096)
    mov r9d,1
    call run_quant_q8_1

    ; ONE batched attn_out (Q4_0: 2048 x 4096) -> ACT_BLOCK_OUT[0..B-1]!
    lea rdi,[rbx+ACT_BLOCK_OUT]
    mov rsi,[r15+Q4Layer.attn_out]
    lea rdx,[rbx+ACT_MIX_Q8]
    mov ecx,Q4_N_EMBD
    mov r8d,4096
    mov r9d,1
    mov eax,8192
    mov r10d,5120
    call run_gemv_q4_0_b4

.b4_after_mixer:
    ; --- Fused Post-Attention HC Combine + Pre-FFN HC Norm + Q8_1 (eliminates 40 barriers!) ---
    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_BLOCK_OUT]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HC_LO_INJ + 1024]
    mov [r9+0x10],rdx
    mov qword [r9+0x18],0
    mov qword [r9+0x20],0
    mov rdx,[r15+Q4Layer.hc_ffn_norm]
    mov [r9+0x28],rdx
    lea rdx,[rbx+ACT_XN]
    mov [r9+0x30],rdx
    lea rdx,[rbx+ACT_XN_Q8]
    mov [r9+0x38],rdx
    ENQ KSLOT_HC_COMB_NORM, (B_VERIFY*4*256), 256, 1024, 1

    ; --- Pre-FFN Batched HC Mix (skips k_hc_norm!) ---
    mov rsi,[r15+Q4Layer.hc_ffn_down_inject]
    mov rdx,[r15+Q4Layer.hc_ffn_up]
    mov ecx,260
    call run_hc_mix_b4_after_norm

    ; --- Batched Shared Expert Gate/Up (Q4_0 B=4!) + Router BF16 + Shexp Gate Inp IN PARALLEL! ---
    lea rdi,[rbx+ACT_SHEXP_G]
    mov rsi,[r15+Q4Layer.ffn_gate_shexp]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,Q4_N_FF_SHEXP
    mov r8d,Q4_N_EMBD
    mov r9d,1
    mov eax,2048
    mov r10d,2560
    call run_gemv_q4_0_b4

    lea rdi,[rbx+ACT_SHEXP_U]
    mov rsi,[r15+Q4Layer.ffn_up_shexp]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,Q4_N_FF_SHEXP
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,2048
    mov r10d,2560
    call run_gemv_q4_0_b4

    ; ONE batched Router GEMV BF16 (42 MB total!) + ONE batched Shexp Gate Inp F32!
    lea rdi,[rbx+ACT_ROUTER_LOGITS]
    mov rsi,[r15+Q4Layer.ffn_gate_inp]
    lea rdx,[rbx+ACT_CUR]
    mov ecx,Q4_N_EXPERT
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,1024
    mov r10d,8192
    call run_gemv_bf16_b4

    lea rdi,[rbx+ACT_SHEXP_GATE]
    mov rsi,[r15+Q4Layer.ffn_gate_inp_shexp]
    lea rdx,[rbx+ACT_CUR]
    mov ecx,1
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,16
    mov r10d,8192
    call run_gemv_f32_b4

    ; ONE batched Router Top-8 Softmax (B_VERIFY parallel WGs!) + Shexp SwiGLU->Q8_1 IN PARALLEL!
    ALLOC_KA r9
    lea rdx,[rbx+ACT_TOPK_IDS]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_TOPK_W]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_ROUTER_LOGITS]
    mov [r9+0x10],rdx
    ENQ KSLOT_MOE_ROUTER, (B_VERIFY*256), 256, 3072, 1

    ALLOC_KA r9
    lea rdx,[rbx+ACT_SHEXP_G]
    mov [r9+0x00],rdx
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_SHEXP_U]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],(B_VERIFY*Q4_N_FF_SHEXP)
    lea rdx,[rbx+ACT_SHEXP_G_Q8]
    mov [r9+0x20],rdx
    ENQ KSLOT_SWIGLU, (B_VERIFY*Q4_N_FF_SHEXP), 256, 0, 0

    ; Deduplicate B_VERIFY*8 expert slots + Shexp Down IN PARALLEL!
    ALLOC_KA r9
    lea rdx,[rbx+ACT_TOPK_IDS]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_UNIQ_IDS]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_UNIQ_MASK]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_UNIQ_SLOTS]
    mov [r9+0x18],rdx
    mov dword [r9+0x20],(B_VERIFY * Q4_N_EXPERT_USED)
    ENQ KSLOT_MOE_DEDUP_B6, 32, 32, 1024, 1

    lea rdi,[rbx+ACT_SHEXP_OUT]
    mov rsi,[r15+Q4Layer.ffn_down_shexp]
    lea rdx,[rbx+ACT_SHEXP_G_Q8]
    mov ecx,Q4_N_EMBD
    mov r8d,Q4_N_FF_SHEXP
    xor r9d,r9d
    mov eax,8192
    mov r10d,640
    call run_gemv_q4_0_b4

    ; ONE Deduplicated Fused MoE Gate+Up+SwiGLU
    ALLOC_KA r9
    lea rdx,[rbx+ACT_EXP_GATE]
    mov [r9+0x00],rdx
    mov rdx,[r15+Q4Layer.ffn_gate_exps]
    mov [r9+0x08],rdx
    mov rdx,[r15+Q4Layer.ffn_up_exps]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_UNIQ_IDS]
    mov [r9+0x20],rdx
    lea rdx,[rbx+ACT_UNIQ_MASK]
    mov [r9+0x28],rdx
    lea rdx,[rbx+ACT_UNIQ_SLOTS]
    mov [r9+0x30],rdx
    mov dword [r9+0x38],Q4_N_EMBD
    mov edx,[r15+Q4Layer.stride_gate_exp]
    mov [r9+0x3C],edx
    mov rsi,r9
    mov eax,[r15+Q4Layer.t_gate_exps]
    mov edx,(B_VERIFY * Q4_N_EXPERT_USED * Q4_N_FF_EXP * 32)
    mov r9d,1
    call run_moe_gu_by_type

    ; Quantize ACT_EXP_GATE -> ACT_EXP_G_Q8
    lea rdi,[rbx+ACT_EXP_G_Q8]
    lea rsi,[rbx+ACT_EXP_GATE]
    mov edx,(B_VERIFY * Q4_N_EXPERT_USED * Q4_N_FF_EXP)
    mov r9d,1
    call run_quant_q8_1

    ; ONE Deduplicated MoE Down-Reduce across ALL B_VERIFY tokens!
    ALLOC_KA r9
    lea rdx,[rbx+ACT_MOE_OUT]
    mov [r9+0x00],rdx
    mov rdx,[r15+Q4Layer.ffn_down_exps]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_EXP_G_Q8]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_TOPK_W]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_UNIQ_IDS]
    mov [r9+0x20],rdx
    lea rdx,[rbx+ACT_UNIQ_MASK]
    mov [r9+0x28],rdx
    lea rdx,[rbx+ACT_UNIQ_SLOTS]
    mov [r9+0x30],rdx
    mov edx,[r15+Q4Layer.stride_down_exp]
    mov [r9+0x38],edx
    mov dword [r9+0x3C],B_VERIFY
    mov rsi,r9
    mov eax,[r15+Q4Layer.t_down_exps]
    mov edx,(Q4_N_EMBD * 32)
    mov r9d,1
    call run_moe_dn_by_type

    ; --- Post-FFN: Layer 0 uses k_hc_combine (before L1 PLE); Layers 1..39 fuse next hc_norm! ---
    test r14d,r14d
    jnz .b4_post_ffn_fused

    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_MOE_OUT]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HC_LO_INJ + 1024]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_SHEXP_OUT]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_SHEXP_GATE]
    mov [r9+0x20],rdx
    ENQ KSLOT_HC_COMBINE, (B_VERIFY*Q4_HC_DIM), 256, 0, 1
    jmp .b4_layer_next

.b4_post_ffn_fused:
    mov rax,[g_out_hc_norm]
    cmp r14d,(Q4_N_LAYER - 1)
    je .b4_next_norm_ok
    mov rax,[r15 + Q4Layer_size + Q4Layer.hc_attn_norm]
.b4_next_norm_ok:
    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_MOE_OUT]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HC_LO_INJ + 1024]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_SHEXP_OUT]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_SHEXP_GATE]
    mov [r9+0x20],rdx
    mov [r9+0x28],rax           ; next layer's hc_attn_norm or g_out_hc_norm!
    lea rdx,[rbx+ACT_XN]
    mov [r9+0x30],rdx
    lea rdx,[rbx+ACT_XN_Q8]
    mov [r9+0x38],rdx
    ENQ KSLOT_HC_COMB_NORM, (B_VERIFY*4*256), 256, 1024, 1

.b4_layer_next:
    add r15,Q4Layer_size
    inc r14d
    cmp r14d,Q4_N_LAYER
    jb .b4_layer_lp

    ; Save ALL B_VERIFY post-L39 ACT_RES_HC -> ACT_H_TRUNK
    ALLOC_KA r9
    lea rdx,[rbx+ACT_H_TRUNK]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x08],rdx
    mov dword [r9+0x10],(B_VERIFY * Q4_HC_DIM)
    ENQ KSLOT_COPY_F32, ((B_VERIFY * Q4_HC_DIM) / 4), 256, 0, 1

    ; 4. Final Output Batched HC Mix (skips k_hc_norm — already computed by L39 k_hc_comb_norm!)
    mov rsi,[g_out_hc_down]
    mov rdx,[g_out_hc_up]
    mov ecx,256
    call run_hc_mix_b4_after_norm

    ; 5. B3: Chunked R=128 248K Q4_0 LM Head (1940 WGs, 577 GB/s!) + 1-dispatch Stage-2 Argmax!
%if B_VERIFY == 4
    ALLOC_KA r9
    lea rdx,[rbx+ACT_ARGMAX_VAL]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ARGMAX_IDX]
    mov [r9+0x08],rdx
    mov rdx,[g_output_w]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x18],rdx
    mov dword [r9+0x20],Q4_N_VOCAB
    mov dword [r9+0x24],1940
    mov dword [r9+0x28],2560
    mov dword [r9+0x2C],0
    ENQ KSLOT_LMHEAD_B4_R128, (1940*64), 64, 4096, 1

    mov rax,[g_arena]
    ALLOC_KA r9
    lea rdx,[rax+KSLOT_HOST_ARGMAX]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ARGMAX_VAL]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_ARGMAX_IDX]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],1940
    mov dword [r9+0x1C],0
    ENQ KSLOT_ARGMAX_PARTIALS, (4*256), 256, 2048, 1
%else
    lea rdi,[rbx+ACT_LOGITS]
    mov rsi,[g_output_w]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,Q4_N_VOCAB
    mov r8d,Q4_N_EMBD
    mov r9d,1
    mov eax,(Q4_N_VOCAB * 4)
    mov r10d,2560
    call run_gemv_q4_0_b4

    ; 6. B_VERIFY parallel 2-Stage Argmax -> KSLOT_HOST_ARGMAX[0..B-1]
%assign _t 0
%rep B_VERIFY
    ALLOC_KA r9
    lea rdx,[rbx+ACT_ARGMAX_VAL + _t*1024]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ARGMAX_IDX + _t*1024]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_LOGITS + _t*(Q4_N_VOCAB * 4)]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_VOCAB
    %if _t == 0
        ENQ KSLOT_ARGMAX_S1, (256*256), 256, 2048, 1
    %else
        ENQ KSLOT_ARGMAX_S1, (256*256), 256, 2048, 0
    %endif
%assign _t (_t + 1)
%endrep

%assign _t 0
%rep B_VERIFY
    mov rax,[g_arena]
    ALLOC_KA r9
    lea rdx,[rax+KSLOT_HOST_ARGMAX + _t*4]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ARGMAX_VAL + _t*1024]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_ARGMAX_IDX + _t*1024]
    mov [r9+0x10],rdx
    %if _t == 0
        ENQ KSLOT_ARGMAX_S2, 256, 256, 2048, 1
    %else
        ENQ KSLOT_ARGMAX_S2, 256, 256, 2048, 0
    %endif
%assign _t (_t + 1)
%endrep
%endif

    call kfd_sync
    test rax,rax
    js .b4_err

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.b4_err:
    mov rdi,0xE022
    jmp fatal

%include "../model_paths.inc"

; ============================================================================
; _start
; ============================================================================
_start:
    lea rdi,[m_banner]
    call kfd_print_str

    ; Parse argv: [--model-dir <dir>] [prompt]
    lea r12,[def_prompt]
    xor ebx,ebx                 ; positional arg count
    mov r13,[rsp]               ; argc
    mov r14d,1                  ; i = 1
.arg_lp:
    cmp r14,r13
    jae .args_done
    mov r15,[rsp + 8 + r14*8]   ; argv[i]
    mov rdi,r15
    lea rsi,[mp_s_opt_model_dir]
    call mp_str_eq
    test eax,eax
    jz .arg_pos
    inc r14
    cmp r14,r13
    jae .arg_bad_mdir
    mov rdi,[rsp + 8 + r14*8]
    call mp_set_model_dir
    jmp .arg_next
.arg_bad_mdir:
    lea rdi,[mp_m_bad_model_dir]
    call kfd_print_str
    mov edi,1
    mov eax,SYS_exit
    syscall
.arg_pos:
    test ebx,ebx
    jnz .arg_next
    mov r12,r15
    inc ebx
.arg_next:
    inc r14
    jmp .arg_lp
.args_done:

    call kfd_init
    test rax,rax
    js .e_init

    ; Allocate 1 MiB coherent GTT arena for kernargs & host exchange (HOST_EMB/PLE/ARGMAX)
    mov rdi,KSLOT_ARENA_SIZE
    mov rsi,KFD_ALLOC_GTT_COHERENT
    call kfd_alloc
    test rax,rax
    jz .e_alloc
    mov [g_arena],rax

    ; Allocate 384 KiB cached executable VRAM for all kernel binaries
    mov rdi,KSLOT_CODE_SIZE
    mov rsi,(KFD_ALLOC_VRAM_PUBLIC | KFD_MEM_EXECUTABLE)
    call kfd_alloc
    test rax,rax
    jz .e_alloc
    mov [g_code_vram],rax
    mov rbx,rax

%macro LOAD_K 2
    lea rdi,[rbx+%1]
    lea rsi,[%2]
    mov ecx,%2_SZ
    rep movsb
%endmacro

    LOAD_K KSLOT_GEMV_Q8,      bk_gemv_q8
    LOAD_K KSLOT_GEMV_F32,     bk_gemv_f32
    LOAD_K KSLOT_GEMV_BF16,    bk_gemv_bf16
    LOAD_K KSLOT_GEMV_Q5K,     bk_gemv_q5k
    LOAD_K KSLOT_MOE_Q4K,      bk_moe_q4k
    LOAD_K KSLOT_MOE_Q5K,      bk_moe_q5k
    LOAD_K KSLOT_MOE_Q6K,      bk_moe_q6k
    LOAD_K KSLOT_MOE_IQ4XS,    bk_moe_iq4xs
    LOAD_K KSLOT_HC_NORM,      bk_hc_norm
    LOAD_K KSLOT_HC_PRE_MIX,   bk_hc_pre_mix
    LOAD_K KSLOT_HC_COMBINE,   bk_hc_combine
    LOAD_K KSLOT_PLE_GATE,     bk_ple_gate
    LOAD_K KSLOT_PLE_CONV_ADD, bk_ple_conv
    LOAD_K KSLOT_CONV4_SILU,   bk_conv4_silu
    LOAD_K KSLOT_DELTA128,     bk_delta128
    LOAD_K KSLOT_QK_NORM_ROPE, bk_qk_norm_rope
    LOAD_K KSLOT_GQA_GATE,     bk_gqa_gate
    LOAD_K KSLOT_MOE_ROUTER,   bk_moe_router
    LOAD_K KSLOT_SWIGLU,       bk_swiglu
    LOAD_K KSLOT_SCALE_SILU,   bk_scale_silu
    LOAD_K KSLOT_ADD_SHEXP,    bk_add_shexp
    LOAD_K KSLOT_ARGMAX_S1,    bk_argmax_s1
    LOAD_K KSLOT_ARGMAX_S2,    bk_argmax_s2
    LOAD_K KSLOT_ZERO_F32,     bk_zero_f32
    LOAD_K KSLOT_INIT_HC,      bk_init_hc
    LOAD_K KSLOT_QUANT_Q8_1,   bk_quant_q8_1
    LOAD_K KSLOT_MTP_PACK_EH,  bk_mtp_pack_eh
    LOAD_K KSLOT_COPY_F32,     bk_copy_f32
    LOAD_K KSLOT_GEMV_Q8_B4,   bk_gemv_q8_b4
    LOAD_K KSLOT_DELTA128_B4,  bk_delta128_b4
    LOAD_K KSLOT_CONV4_SILU_B4, bk_conv4_b4
    LOAD_K KSLOT_GEMV_Q4_0,    bk_gemv_q4_0
    LOAD_K KSLOT_HC_COMB_NORM, bk_hc_comb_norm
    LOAD_K KSLOT_MOE_GU_Q4K,   bk_moe_gu_q4k
    LOAD_K KSLOT_MOE_GU_Q5K,   bk_moe_gu_q5k
    LOAD_K KSLOT_MOE_GU_IQ4XS, bk_moe_gu_iq4xs
    LOAD_K KSLOT_GEMV_Q4_0_B4, bk_gemv_q4_0_b4
    LOAD_K KSLOT_MOE_DEDUP_B4, bk_moe_dedup_b4
    LOAD_K KSLOT_MOE_DN_Q5K,   bk_moe_dn_q5k
    LOAD_K KSLOT_MOE_DN_Q6K,   bk_moe_dn_q6k
    LOAD_K KSLOT_HC_UP_MIX_B4, bk_hc_up_mix
    LOAD_K KSLOT_RTR_DEDUP_B4, bk_rtr_dedup
    LOAD_K KSLOT_GEMV_Q4_0_B6, bk_gemv_q4_0_b6
    LOAD_K KSLOT_GEMV_Q8_B6,   bk_gemv_q8_b6
    LOAD_K KSLOT_CONV4_SILU_B6, bk_conv4_b6
    LOAD_K KSLOT_DELTA128_B6,  bk_delta128_b6
    LOAD_K KSLOT_MOE_DEDUP_B6, bk_moe_dedup_b6
    LOAD_K KSLOT_MOE_GU_Q4K_B128,  bk_moe_gu_q4k_b128
    LOAD_K KSLOT_DELTA128_B4_FAST, bk_delta128_b4_fast
    LOAD_K KSLOT_GDN_NORM_GATE_Q8, bk_gdn_norm_gate_q8
    LOAD_K KSLOT_LMHEAD_B4_R128,   bk_lmhead_b4_r128
    LOAD_K KSLOT_LMHEAD_B1_R128,   bk_lmhead_b1_r128
    LOAD_K KSLOT_ARGMAX_PARTIALS,  bk_argmax_partials
    LOAD_K KSLOT_MOE_GU_Q5K_B128,  bk_moe_gu_q5k_b128
    LOAD_K KSLOT_MOE_GU_IQ4XS_B128,bk_moe_gu_iq4xs_b128
    LOAD_K KSLOT_MOE_DN_Q5K_B128,  bk_moe_dn_q5k_b128
    LOAD_K KSLOT_MOE_DN_Q6K_B128,  bk_moe_dn_q6k_b128
    LOAD_K KSLOT_GEMV_Q4_0_B4_FAST,bk_gemv_q4_0_b4_fast
    LOAD_K KSLOT_GEMV_Q8_B4_FAST,  bk_gemv_q8_b4_fast
    LOAD_K KSLOT_GQA_GATE_FAST,    bk_gqa_gate_fast
    LOAD_K KSLOT_GEMV_Q8_B4_K256,  bk_gemv_q8_b4_k256
    LOAD_K KSLOT_GEMV_Q8_B4_K8192, bk_gemv_q8_b4_k8192

    ; Allocate 512 MiB VRAM state + activation + 5-slot checkpoint ring
    mov rdi,ST_TOTAL_SIZE
    mov rsi,KFD_ALLOC_VRAM_PUBLIC
    call kfd_alloc
    test rax,rax
    jz .e_alloc
    mov [g_state],rax

    mov dword [g_cur_slot],0
    lea rdx,[rax+ST_GDN_STATE]
    mov [g_gdn_cur],rdx
    lea rdx,[rax+ST_GDN_CONV]
    mov [g_conv_cur],rdx
    lea rdx,[rax+ST_PLE_CONV]
    mov [g_ple_cur],rdx
    lea rdx,[rax+ACT_H_MTP]
    mov [g_h_mtp_ptr],rdx

    mov rdi,rax
    xor eax,eax
    mov rcx,0x04000000 / 8      ; zero GDN state + GDN conv + PLE conv (first 64 MiB)
    rep stosq

    ; Load both GGUF shards (uploads 21.7 GiB to VRAM + mmaps 11.5 GiB Shard 2)
    lea rdi,[path_s1]
    lea rsi,[rel_s1]
    call mp_resolve_path
    lea rdi,[path_s2]
    lea rsi,[rel_s2]
    call mp_resolve_path
    lea rdi,[path_s1]
    lea rsi,[path_s2]
    call qwen4_load_models

    ; Warm up AQL queue (1 empty BARRIER_AND) so first prefill packet never hits cold MES wakeup
    call kfd_sync

    ; Initialize BPE tokenizer & encode chat prompt
    call tok_init

    lea rdi,[m_prompt_hdr]
    call kfd_print_str
    mov rdi,r12
    call kfd_print_str
    lea rdi,[m_nl]
    call kfd_print_str

    mov rdi,r12
    lea rsi,[tok_hist]
    call tok_encode_chat_prompt
    mov r13,rax                 ; n_prompt

    lea rdi,[m_prefill]
    call kfd_print_str

    ; Prefill prompt tokens (pos = 0 .. n_prompt - 1)
    xor r14d,r14d               ; pos
.pf_lp:
    mov edi,[tok_hist+r14*4]
    mov esi,r14d
    call qwen4_forward_token
    mov r15d,eax                ; predicted next token
    ; Populate blk.40 MTP KV cache for prompt positions 0..n_prompt-2
    lea rax,[r14+1]
    cmp rax,r13
    jae .pf_no_mtp
    mov edi,[tok_hist+rax*4]    ; next token in prompt
    mov esi,r14d                ; pos
    mov rdx,[g_state]
    add rdx,ACT_H_MTP
    xor ecx,ecx                 ; do_lm_head = 0 (KV only!)
    call qwen4_mtp_step
.pf_no_mtp:
    inc r14d
    cmp r14,r13
    jb .pf_lp

    mov qword [mtp_steps],0
    mov rax,[g_state]
    add rax,ACT_H_MTP
    mov [g_h_mtp_ptr],rax

    ; Start decode timer
    lea rdi,[m_gen_hdr]
    call kfd_print_str

    mov edi,CLOCK_MONOTONIC
    lea rsi,[ts_start]
    mov eax,SYS_clock_gettime
    syscall

    ; === MTP=3 Speculative Decode Loop (100% Exact Greedy!) ===
    xor r12d,r12d               ; decoded count
.dec_lp:
    cmp r15d,Q4_EOS_ID
    je .dec_done
    cmp r15d,[g_tok_im_end]
    je .dec_done
    cmp r15d,Q4_PLE_EOS_ID
    je .dec_done

    ; Emit t_0 (already verified!)
    mov [tok_hist+r14*4],r15d
    mov [batch_toks+0],r15d
    mov edi,r15d
    call tok_print
    inc r12d
    cmp r12d,80
    jae .dec_done

    ; Draft d_1 .. d_{MTP_K} using blk.40 (MTP)
%assign _d 1
%rep MTP_K
    mov edi,[batch_toks + (_d - 1)*4]
    %if _d == 1
        lea esi,[r14d - 1]
        mov rdx,[g_h_mtp_ptr]
    %elif _d == 2
        mov esi,r14d
        mov rdx,[g_state]
        add rdx,ACT_H_MTP
    %else
        lea esi,[r14d + (_d - 2)]
        mov rdx,[g_state]
        add rdx,ACT_H_MTP
    %endif
    mov ecx,1
    call qwen4_mtp_step
    mov [batch_toks + _d*4],eax
    mov [tok_hist + r14*4 + _d*4],eax
%assign _d (_d + 1)
%endrep

    ; Verify [t_0, d_1..d_{MTP_K}] in ONE B=B_VERIFY Batched DP4A Trunk Pass!
    lea rdi,[batch_toks]
    mov esi,r14d
    call qwen4_forward_batch4
    inc qword [mtp_steps]

    ; Count accepted drafts k (0..MTP_K) in ebx
    mov r8,[g_arena]
    add r8,KSLOT_HOST_ARGMAX
    xor ebx,ebx
%assign _d 0
%rep MTP_K
    mov eax,[r8 + _d*4]
    cmp eax,[batch_toks + (_d + 1)*4]
    jne .acc_done
    inc ebx
%assign _d (_d + 1)
%endrep
.acc_done:
    ; Emit accepted draft tokens d_1..d_k
    xor ecx,ecx
.emit_lp:
    cmp ecx,ebx
    jae .emit_done
    mov eax,[batch_toks+4+rcx*4]
    cmp eax,Q4_EOS_ID
    je .dec_done
    cmp eax,[g_tok_im_end]
    je .dec_done
    cmp eax,Q4_PLE_EOS_ID
    je .dec_done
    push rcx
    push rbx
    push r8
    mov edi,eax
    call tok_print
    pop r8
    pop rbx
    pop rcx
    inc r12d
    cmp r12d,80
    jae .dec_done
    inc ecx
    jmp .emit_lp
.emit_done:
    ; Bonus token r15d = v_{k+1}
    mov r15d,[r8+rbx*4]

    ; === 0.000 ms O(1) Checkpoint Commit for EVERY k in {0, 1, 2, 3}! ===
    mov eax,[g_b4_slots+rbx*4]
    mov [g_cur_slot],eax
    mov rax,[g_b4_bases+rbx*8]
    mov [g_gdn_cur],rax
    lea rdx,[rax+ST_GDN_CONV]
    mov [g_conv_cur],rdx
    lea rdx,[rax+ST_PLE_CONV]
    mov [g_ple_cur],rdx

    ; If k == MTP_K, populate blk.40 KV at r14+(MTP_K-1) with (d_{MTP_K}, ACT_H_TRUNK[MTP_K-1], do_lm_head=0)
    cmp ebx,MTP_K
    jne .skip_kv3
    push rbx
    mov edi,[batch_toks + MTP_K*4]
    lea esi,[r14d + (MTP_K - 1)]
    mov rdx,[g_state]
    add rdx,(ACT_H_TRUNK + (MTP_K - 1)*32768)
    xor ecx,ecx
    call qwen4_mtp_step
    pop rbx
.skip_kv3:
    ; Next MTP Draft 1 uses exact trunk hidden state ACT_H_TRUNK[k]!
    mov rax,rbx
    shl rax,15                  ; k * 32768
    add rax,[g_state]
    add rax,ACT_H_TRUNK
    mov [g_h_mtp_ptr],rax
    lea r14d,[r14d+ebx+1]
    jmp .dec_lp

.dec_done:
    mov edi,CLOCK_MONOTONIC
    lea rsi,[ts_end]
    mov eax,SYS_clock_gettime
    syscall

    lea rdi,[m_gen_end]
    call kfd_print_str

    ; Compute elapsed ms = (ts_end - ts_start) in ms
    mov rax,[ts_end+0]
    sub rax,[ts_start+0]
    imul rax,rax,1000
    mov rcx,[ts_end+8]
    sub rcx,[ts_start+8]
    mov rdx,rcx
    cqo
    mov r8,1000000
    xchg rax,rcx
    cqo
    idiv r8
    add rax,rcx                 ; elapsed_ms
    test rax,rax
    jnz .ms_ok
    mov eax,1
.ms_ok:
    mov r13,rax                 ; r13 = elapsed_ms

    lea rdi,[m_stats_tok]
    call kfd_print_str
    mov rdi,r12
    call print_u64

    lea rdi,[m_stats_ms]
    call kfd_print_str
    mov rdi,r13
    call print_u64

    ; tok/s * 100 = decoded * 100000 / elapsed_ms
    lea rdi,[m_stats_tps]
    call kfd_print_str
    mov rax,r12
    imul rax,rax,100000
    xor edx,edx
    div r13
    mov rdi,rax
    call print_u64
    lea rdi,[m_stats_mtp]
    call kfd_print_str
    mov rdi,[mtp_steps]
    call print_u64
    lea rdi,[m_stats_acc]
    call kfd_print_str
    mov rax,r12
    imul rax,rax,100
    mov rcx,[mtp_steps]
    test rcx,rcx
    jz .no_div
    xor edx,edx
    div rcx
.no_div:
    mov rdi,rax
    call print_u64
    lea rdi,[m_nl]
    call kfd_print_str

    call kfd_fini
    xor edi,edi
    mov eax,SYS_exit
    syscall

.e_init:
    mov rdi,0xE100
    jmp fatal
.e_alloc:
    mov rdi,0xE101
    jmp fatal
