; ============================================================================
; toolchain/rdna35_gfx1151.inc - Pure NASM AMD RDNA3.5 (gfx1151, Strix Halo) ISA
;
; gfx1151 counterpart of rdna4_gfx12.inc.  The macro NAMES are intentionally
; unchanged (R4_*, RDNA4_KERNEL_DESC) so a kernel in kernels/gfx1151 differs
; from its kernels/gfx1201 twin only where the ISA really differs; `diff -r`
; between the two trees is the porting delta.
;
; Verified by toolchain/test_rdna35_macros.py: every macro is assembled with
; both include files and the llvm-objdump disassembly of the gfx1151 build
; must equal the (mechanically translated) gfx1201 disassembly.
;
; Differences from GFX12 handled here
;   * wait counters   s_wait_{load,ds,km}cnt  -> s_waitcnt vmcnt/lgkmcnt
;                     s_wait_storecnt         -> s_waitcnt_vscnt null
;   * barrier         s_barrier_signal/wait   -> s_barrier
;   * SMEM            new 64-bit encoding, 21-bit signed offset, no s_load_b96
;   * global_*        64-bit FLAT-global encoding, 13-bit signed offset
;                     (offsets outside +-4K are rebased through s[100:101])
;   * v_min/max_num_f32 -> v_min/max_f32
;   * workgroup id    GFX12: architected in ttmp9.  GFX11.5: system SGPR
;                     placed after the 2 user SGPRs, i.e. s2 (TGID_X_EN).
;                     S_TTMP9 is therefore 2 here and `s_mov sN, S_TTMP9`
;                     with N==2 assembles to nothing.
;   * kernel descriptor: compute_pgm_rsrc1/rsrc3 for gfx11.5
; ============================================================================
; --- Register operand encodings (GFX12 9-bit src / 8-bit vdst / 7-bit sdst) ---
; SGPRs: s0..s105 = 0..105 (ttmp0..15 = 108..123 on GFX11, not used here); vcc_lo = 106, vcc_hi = 107, null = 124, m0 = 125, exec_lo = 126
; Inline integer constants: 0..64 = 128..192; -1..-16 = 193..208
; Inline float constants: 0.5=240, -0.5=241, 1.0=242, -1.0=243, 2.0=244, -2.0=245,
;                         4.0=246, -4.0=247, 1/(2*pi)=248
; Literal 32-bit constant: 255
; VGPRs (in 9-bit VOP3/VOP2/VOP1/VOPC src0): 256 + vN

%define S_VCC_LO        106
%define S_VCC_HI        107
%define S_TTMP9         2               ; GFX11.5: workgroup_id_x arrives in s2 (user SGPR count = 2)
%define S_NULL          124
%define S_M0            125
%define S_EXEC_LO       126
%define S_LIT32         255
%define R35_SCR_SADDR   100             ; s[100:101]: scratch base for out-of-range global offsets

%define R_IMM(n)        (128 + (n))     ; inline int constant 0..64
%define R_NEG(n)        (192 + (n))     ; inline neg int constant -1..-16 (pass 1..16)
%define R_F05           240             ; 0.5f
%define R_FN05          241             ; -0.5f
%define R_F1            242             ; 1.0f
%define R_FN1           243             ; -1.0f
%define R_F2            244             ; 2.0f
%define R_FN2           245             ; -2.0f
%define R_F4            246             ; 4.0f
%define R_FN4           247             ; -4.0f
%define R_INV2PI        248             ; 1.0 / (2*pi) = 0.15915494f
%define R_VSRC(v)       (256 + (v))     ; VGPR as 9-bit VOP src operand

; --- 64-byte HSA kernel_descriptor_t (gfx1151 / Wave32) ---
; RDNA4_KERNEL_DESC entry_off, kernarg_sz, lds_bytes, vgprs, sgprs, rsrc2_extra
;   (same argument list as the gfx1201 macro)
;   rsrc1 = 0xE0AF0000 | granule: FWD_PROGRESS|MEM_ORDERED|WGP_MODE | DX10_CLAMP|IEEE_MODE
;           | FP denorm modes 3/3 (this is what `llc -mcpu=gfx1151` emits, plus FWD_PROGRESS)
;   rsrc2 = 0x4 | rsrc2_extra : USER_SGPR_COUNT=2, 0x80 = TGID_X_EN (workgroup id -> s2)
;   rsrc3 = 0 (gfx12 sets INST_PREF_SIZE; llc leaves it 0 on gfx11.5)
%macro RDNA4_KERNEL_DESC 6
    dd (%3)                                 ; +0x00: group_segment_fixed_size (LDS)
    dd 0                                    ; +0x04: private_segment_fixed_size
    dd (%2)                                 ; +0x08: kernarg_size
    dd 0                                    ; +0x0C: reserved
    dq (%1)                                 ; +0x10: kernel_code_entry_byte_offset
    times 20 db 0                           ; +0x18..+0x2B: reserved
    dd 0x00000000                           ; +0x2C: compute_pgm_rsrc3
%assign R35_VN (%4)                     ; first scratch VGPR (WMMA bridge, see below)
%ifdef R35_WMMA
    dd (0xE0AF0000 | (((%4) + 16 - 1) / 8)) ; +0x30: compute_pgm_rsrc1 (+16 scratch VGPRs)
%else
    dd (0xE0AF0000 | (((%4) - 1) / 8))      ; +0x30: compute_pgm_rsrc1
%endif
    dd (0x00000004 | (%6))                  ; +0x34: compute_pgm_rsrc2
    dw 0x0408                               ; +0x38: kernel_code_properties (kernarg+wave32)
    times 6 db 0                            ; +0x3A..+0x3F: reserved
%endmacro

; ============================================================================
; SOPP — Scalar Operations & Relative Branches (32-bit, prefix 0xBF800000)
; ============================================================================
%macro R4_S_NOP 1
    dd (0xBF800000 | ((%1) & 0xFFFF))
%endmacro

%macro R4_S_ENDPGM 0
    dd 0xBFB00000
%endmacro

; GFX11: vmcnt = bits[15:10]; lgkmcnt = bits[9:4]; expcnt = bits[2:0] (7 = do not wait)
%macro R4_S_WAIT_LOADCNT 1
    dd (0xBF890000 | (((%1) & 0x3F) << 10) | (0x3F << 4) | 7)      ; s_waitcnt vmcnt(n)
%endmacro

%macro R4_S_WAIT_STORECNT 1
    dd (0xBC7C0000 | ((%1) & 0x3F))                                ; s_waitcnt_vscnt null, n
%endmacro

%macro R4_S_WAIT_DSCNT 1
    dd (0xBF890000 | (0x3F << 10) | (((%1) & 0x3F) << 4) | 7)      ; s_waitcnt lgkmcnt(n)
%endmacro

; GFX11: SMEM shares lgkmcnt with LDS and its returns may complete OUT OF ORDER, so a partial
; wait (kmcnt(4) = "the oldest of 8 s_loads is done") is not expressible: always lgkmcnt(0).
; Build with -DR35_UNSAFE_KMCNT (make NASMDEFS=-DR35_UNSAFE_KMCNT) to keep the gfx12 partial
; counts: ONLY an upper-bound performance experiment, it can race (see README).
%macro R4_S_WAIT_KMCNT 1
%ifdef R35_UNSAFE_KMCNT
    dd (0xBF890000 | (0x3F << 10) | (((%1) & 0x3F) << 4) | 7)      ; s_waitcnt lgkmcnt(n)  (UNSAFE)
%else
    dd (0xBF890000 | (0x3F << 10) | (0 << 4) | 7)                  ; s_waitcnt lgkmcnt(0)
%endif
%endmacro

%macro R4_S_WAIT_LOADCNT_DSCNT 1
    dd (0xBF890000 | (((%1) & 0x3F) << 10) | (((%1) & 0x3F) << 4) | 7)  ; s_waitcnt vmcnt(n) lgkmcnt(n)
%endmacro

; Workgroup barrier on GFX11: single s_barrier
%macro R4_S_BARRIER 0
    dd 0xBFBD0000                           ; s_barrier
%endmacro

; Relative branches to NASM labels: offset = (target - ($ + 4)) >> 2
%macro R4_S_BRANCH 1
    dd (0xBFA00000 | ((((%1) - ($ + 4)) >> 2) & 0xFFFF))
%endmacro

%macro R4_S_CBRANCH_SCC0 1
    dd (0xBFA10000 | ((((%1) - ($ + 4)) >> 2) & 0xFFFF))
%endmacro

%macro R4_S_CBRANCH_SCC1 1
    dd (0xBFA20000 | ((((%1) - ($ + 4)) >> 2) & 0xFFFF))
%endmacro

%macro R4_S_CBRANCH_VCCZ 1
    dd (0xBFA30000 | ((((%1) - ($ + 4)) >> 2) & 0xFFFF))
%endmacro

%macro R4_S_CBRANCH_VCCNZ 1
    dd (0xBFA40000 | ((((%1) - ($ + 4)) >> 2) & 0xFFFF))
%endmacro

%macro R4_S_CBRANCH_EXECZ 1
    dd (0xBFA50000 | ((((%1) - ($ + 4)) >> 2) & 0xFFFF))
%endmacro

%macro R4_S_CBRANCH_EXECNZ 1
    dd (0xBFA60000 | ((((%1) - ($ + 4)) >> 2) & 0xFFFF))
%endmacro

%macro R4_S_MOV_B32 2               ; sdst, ssrc0   (s_mov_b32 sN, sN assembles to nothing: `mov s2, S_TTMP9`)
  %if (%1) != (%2)
    dd (0xBE800000 | (((%1) & 0x7F) << 16) | ((%2) & 0xFF))
  %endif
%endmacro

%macro R4_S_MOV_B32_LIT 2           ; sdst, imm32
    dd (0xBE8000FF | (((%1) & 0x7F) << 16))
    dd (%2)
%endmacro

%macro R4_S_AND_SAVEEXEC_B32 2      ; sdst, ssrc0
    dd (0xBE802000 | (((%1) & 0x7F) << 16) | ((%2) & 0xFF))
%endmacro

; ============================================================================
; SOP2 — Scalar 2-Operand (32-bit, [31:30]=10, [29:23]=op, [22:16]=sdst, [15:8]=ssrc1, [7:0]=ssrc0)
; ============================================================================
%macro R4_S_ADD_CO_U32 3            ; sdst, ssrc0, ssrc1 (op=0x00)
    dd (0x80000000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro R4_S_SUB_CO_U32 3            ; sdst, ssrc0, ssrc1 (op=0x01)
    dd (0x80800000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro R4_S_ADD_CO_CI_U32 3         ; sdst, ssrc0, ssrc1 (op=0x04)
    dd (0x82000000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro R4_S_LSHL_B32 3              ; sdst, ssrc0, ssrc1 (op=0x08)
    dd (0x84000000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro R4_S_LSHR_B32 3              ; sdst, ssrc0, ssrc1 (op=0x0A)
    dd (0x85000000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro R4_S_AND_B32 3               ; sdst, ssrc0, ssrc1 (op=0x16)
    dd (0x8B000000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro R4_S_OR_B32 3                ; sdst, ssrc0, ssrc1 (op=0x18)
    dd (0x8C000000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro R4_S_XOR_B32 3               ; sdst, ssrc0, ssrc1 (op=0x1A)
    dd (0x8D000000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro R4_S_AND_NOT1_B32 3          ; sdst, ssrc0, ssrc1 (op=0x22)
    dd (0x91000000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro R4_S_MUL_I32 3               ; sdst, ssrc0, ssrc1 (op=0x2C)
    dd (0x96000000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro

; ============================================================================
; SOPC — Scalar Compare (32-bit, prefix 0xBF000000, [22:16]=op, [15:8]=ssrc1, [7:0]=ssrc0)
; ============================================================================
%macro R4_S_CMP_EQ_U32 2            ; ssrc0, ssrc1 (op=0x06)
    dd (0xBF060000 | (((%2) & 0xFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro R4_S_CMP_GE_U32 2            ; ssrc0, ssrc1 (op=0x09)
    dd (0xBF090000 | (((%2) & 0xFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro R4_S_CMP_LT_U32 2            ; ssrc0, ssrc1 (op=0x0A)
    dd (0xBF0A0000 | (((%2) & 0xFF) << 8) | ((%1) & 0xFF))
%endmacro

; ============================================================================
; SMEM — Scalar Memory Loads (64-bit, GFX11 encoding)
;   dw0: [31:26]=0x30 (0xF4..), [25:18]=op, [12:6]=sdata, [5:0]=sbase/2
;   dw1: [31:25]=soffset (0x7C=S_NULL), [20:0]=offset (signed 21-bit)
;   GFX11 has no s_load_b96: R4_S_LOAD_B96 is emitted as b64 + b32.
; ============================================================================
%macro R4_S_LOAD_B32 3              ; sdata, sbase (even), ioffset
    dd (0xF4000000 | (((%1) & 0x7F) << 6) | (((%2) >> 1) & 0x3F))
    dd ((S_NULL << 25) | ((%3) & 0x001FFFFF))
%endmacro

%macro R4_S_LOAD_B64 3              ; sdata, sbase (even), ioffset
    dd (0xF4040000 | (((%1) & 0x7F) << 6) | (((%2) >> 1) & 0x3F))
    dd ((S_NULL << 25) | ((%3) & 0x001FFFFF))
%endmacro

%macro R4_S_LOAD_B96 3              ; sdata (even), sbase (even), ioffset  -> b64 + b32
    dd (0xF4040000 | (((%1) & 0x7F) << 6) | (((%2) >> 1) & 0x3F))
    dd ((S_NULL << 25) | ((%3) & 0x001FFFFF))
    dd (0xF4000000 | ((((%1) + 2) & 0x7F) << 6) | (((%2) >> 1) & 0x3F))
    dd ((S_NULL << 25) | (((%3) + 8) & 0x001FFFFF))
%endmacro

%macro R4_S_LOAD_B128 3             ; sdata, sbase (even), ioffset
    dd (0xF4080000 | (((%1) & 0x7F) << 6) | (((%2) >> 1) & 0x3F))
    dd ((S_NULL << 25) | ((%3) & 0x001FFFFF))
%endmacro

%macro R4_S_LOAD_B256 3             ; sdata, sbase (even), ioffset
    dd (0xF40C0000 | (((%1) & 0x7F) << 6) | (((%2) >> 1) & 0x3F))
    dd ((S_NULL << 25) | ((%3) & 0x001FFFFF))
%endmacro

; ============================================================================
; VOP1 — 32-bit Vector 1-Operand ([31:25]=0x3F (0x7E), [24:17]=vdst, [16:9]=op, [8:0]=src0)
; ============================================================================
%macro R4_V_MOV_B32_E32 2           ; vdst, src0 (9-bit)
    dd (0x7E000200 | (((%1) & 0xFF) << 17) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_MOV_B32_LIT 2           ; vdst, imm32
    dd (0x7E0002FF | (((%1) & 0xFF) << 17))
    dd (%2)
%endmacro

%macro R4_V_READFIRSTLANE_B32 2     ; sdst (7-bit), vsrc0 (8-bit VGPR)
    dd (0x7E000500 | (((%1) & 0x7F) << 17) | ((%2) & 0xFF))
%endmacro

%macro R4_V_CVT_F32_I32_E32 2       ; vdst, src0 (op=0x05)
    dd (0x7E000A00 | (((%1) & 0xFF) << 17) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_CVT_F32_U32_E32 2       ; vdst, src0 (op=0x06)
    dd (0x7E000C00 | (((%1) & 0xFF) << 17) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_CVT_F32_F16_E32 2       ; vdst, src0 (op=0x0B)
    dd (0x7E001600 | (((%1) & 0xFF) << 17) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_EXP_F32_E32 2           ; vdst, src0 (op=0x25, computes 2^x)
    dd (0x7E004A00 | (((%1) & 0xFF) << 17) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_LOG_F32_E32 2           ; vdst, src0 (op=0x27, computes log2(x))
    dd (0x7E004E00 | (((%1) & 0xFF) << 17) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_RCP_F32_E32 2           ; vdst, src0 (op=0x2A)
    dd (0x7E005400 | (((%1) & 0xFF) << 17) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_RSQ_F32_E32 2           ; vdst, src0 (op=0x2E)
    dd (0x7E005C00 | (((%1) & 0xFF) << 17) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_SIN_F32_E32 2           ; vdst, src0 in TURNS = rad/(2*pi) (op=0x35)
    dd (0x7E006A00 | (((%1) & 0xFF) << 17) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_COS_F32_E32 2           ; vdst, src0 in TURNS = rad/(2*pi) (op=0x36)
    dd (0x7E006C00 | (((%1) & 0xFF) << 17) | ((%2) & 0x1FF))
%endmacro

; ============================================================================
; VOP2 — 32-bit Vector 2-Operand ([31]=0, [30:25]=op, [24:17]=vdst, [16:9]=vsrc1, [8:0]=src0)
; ============================================================================
%macro R4_V_CNDMASK_B32_E32 3       ; vdst, src0 (false), vsrc1 (true), implicit vcc_lo (op=0x01)
    dd ((0x01 << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_ADD_F32_E32 3           ; vdst, src0, vsrc1 (op=0x03)
    dd ((0x03 << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_ADD_F32_LIT 3           ; vdst, imm32, vsrc1
    dd ((0x03 << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | 0xFF)
    dd (%2)
%endmacro

%macro R4_V_SUB_F32_E32 3           ; vdst, src0, vsrc1 -> src0 - vsrc1 (op=0x04)
    dd ((0x04 << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_SUBREV_F32_E32 3        ; vdst, src0, vsrc1 -> vsrc1 - src0 (op=0x05)
    dd ((0x05 << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_MUL_F32_E32 3           ; vdst, src0, vsrc1 (op=0x08)
    dd ((0x08 << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_MUL_F32_LIT 3           ; vdst, imm32, vsrc1
    dd ((0x08 << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | 0xFF)
    dd (%2)
%endmacro

%macro R4_V_MIN_NUM_F32_E32 3       ; vdst, src0, vsrc1 (gfx11 v_min_f32, op=0x0F)
    dd ((0x0F << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_MAX_NUM_F32_E32 3       ; vdst, src0, vsrc1 (gfx11 v_max_f32, op=0x10)
    dd ((0x10 << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_LSHLREV_B32_E32 3       ; vdst, src0 (shift), vsrc1 (op=0x18)
    dd ((0x18 << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_LSHRREV_B32_E32 3       ; vdst, src0 (shift), vsrc1 (op=0x19)
    dd ((0x19 << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_ASHRREV_I32_E32 3       ; vdst, src0 (shift), vsrc1 (op=0x1A)
    dd ((0x1A << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_AND_B32_E32 3           ; vdst, src0, vsrc1 (op=0x1B)
    dd ((0x1B << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_OR_B32_E32 3            ; vdst, src0, vsrc1 (op=0x1C)
    dd ((0x1C << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_XOR_B32_E32 3           ; vdst, src0, vsrc1 (op=0x1D)
    dd ((0x1D << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_ADD_NC_U32_E32 3        ; vdst, src0, vsrc1 (op=0x25)
    dd ((0x25 << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_SUB_NC_U32_E32 3        ; vdst, src0, vsrc1 (op=0x26)
    dd ((0x26 << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_FMAC_F32_E32 3          ; vdst += src0 * vsrc1 (op=0x2B)
    dd ((0x2B << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
%endmacro

; ============================================================================
; VOPC — 32-bit Vector Compare -> vcc_lo ([31:25]=0x3E (0x7C), [24:17]=op, [16:9]=vsrc1, [8:0]=src0)
;   NOTE: src0 is 9-bit (SGPR/imm/VGPR), vsrc1 is 8-bit VGPR!
; ============================================================================
%macro R4_V_CMP_LT_F32_E32 2        ; src0, vsrc1 -> vcc_lo = (src0 < vsrc1)
    dd (0x7C220000 | (((%2) & 0xFF) << 9) | ((%1) & 0x1FF))
%endmacro

%macro R4_V_CMP_GT_F32_E32 2        ; src0, vsrc1 -> vcc_lo = (src0 > vsrc1)
    dd (0x7C280000 | (((%2) & 0xFF) << 9) | ((%1) & 0x1FF))
%endmacro

%macro R4_V_CMP_LT_U32_E32 2        ; src0, vsrc1 -> vcc_lo = (src0 < vsrc1)
    dd (0x7C920000 | (((%2) & 0xFF) << 9) | ((%1) & 0x1FF))
%endmacro

%macro R4_V_CMP_EQ_U32_E32 2        ; src0, vsrc1 -> vcc_lo = (src0 == vsrc1)
    dd (0x7C940000 | (((%2) & 0xFF) << 9) | ((%1) & 0x1FF))
%endmacro

%macro R4_V_CMP_LE_U32_E32 2        ; src0, vsrc1 -> vcc_lo = (src0 <= vsrc1)
    dd (0x7C960000 | (((%2) & 0xFF) << 9) | ((%1) & 0x1FF))
%endmacro

%macro R4_V_CMP_GT_U32_E32 2        ; src0, vsrc1 -> vcc_lo = (src0 > vsrc1)
    dd (0x7C980000 | (((%2) & 0xFF) << 9) | ((%1) & 0x1FF))
%endmacro

%macro R4_V_CMP_NE_U32_E32 2        ; src0, vsrc1 -> vcc_lo = (src0 != vsrc1)
    dd (0x7C9A0000 | (((%2) & 0xFF) << 9) | ((%1) & 0x1FF))
%endmacro

%macro R4_V_CMP_GE_U32_E32 2        ; src0, vsrc1 -> vcc_lo = (src0 >= vsrc1)
    dd (0x7C9C0000 | (((%2) & 0xFF) << 9) | ((%1) & 0x1FF))
%endmacro

; ============================================================================
; VOP3 — 64-bit Vector 3-Operand
;   dw0: [31:26]=0x35 (0xD4..0xD7), [25:16]=op, [7:0]=vdst
;   dw1: [26:18]=src2, [17:9]=src1, [8:0]=src0
; ============================================================================
%macro R4_V_MAD_U32_U24 4           ; vdst, src0, src1, src2 (op=0x20B)
    dd (0xD60B0000 | ((%1) & 0xFF))
    dd ((((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_BFE_U32 4               ; vdst, src0, offset, width (op=0x210)
    dd (0xD6100000 | ((%1) & 0xFF))
    dd ((((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_BFE_I32 4               ; vdst, src0, offset, width (op=0x211)
    dd (0xD6110000 | ((%1) & 0xFF))
    dd ((((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_FMA_F32 4               ; vdst, src0, src1, src2 (op=0x213)
    dd (0xD6130000 | ((%1) & 0xFF))
    dd ((((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_MUL_LO_U32 3            ; vdst, src0, src1 (op=0x32C)
    dd (0xD72C0000 | ((%1) & 0xFF))
    dd ((((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

; ============================================================================
; DS — 64-bit Local Data Share (LDS) & Cross-Lane Permute
; ============================================================================
%macro R4_DS_STORE_B32 3            ; vaddr, vdata, offset16
    dd (0xD8340000 | ((%3) & 0xFFFF))
    dd ((((%2) & 0xFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro R4_DS_LOAD_B32 3             ; vdst, vaddr, offset16
    dd (0xD8D80000 | ((%3) & 0xFFFF))
    dd ((((%1) & 0xFF) << 24) | ((%2) & 0xFF))
%endmacro

%macro R4_DS_BPERMUTE_B32 3         ; vdst, vaddr (lane*4), vdata
    dd 0xDACC0000
    dd ((((%1) & 0xFF) << 24) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro

; ============================================================================
; VOP3P DP4A & Packing (GFX12 / RDNA4 — verified via llvm-mc --mcpu=gfx1201)
; ============================================================================
%macro R4_V_DOT4_I32_I8 4           ; vdst, src0(i8x4), src1(i8x4), src2(i32)
    dd (0xCC164000 | ((%1) & 0xFF))
    dd (0x78000000 | (((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_DOT4_I32_IU8 4          ; vdst, src0(i8x4), src1(u8x4), src2(i32)
    dd (0xCC164000 | ((%1) & 0xFF))
    dd (0x18000000 | (((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_CVT_I32_F32_E32 2       ; vdst, src0
    dd (0x7E001100 | (((%1) & 0xFF) << 17) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_RNDNE_F32_E32 2         ; vdst, src0
    dd (0x7E004700 | (((%1) & 0xFF) << 17) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_PERM_B32 4              ; vdst, src0, src1, src2
    dd (0xD6440000 | ((%1) & 0xFF))
    dd ((((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

; ============================================================================
; VOP2 DPP — Zero-LDS Wave32 Cross-Lane Reductions (verified via llvm-mc gfx1201)
; ============================================================================
%macro R4_V_ADD_F32_DPP 4           ; vdst, vsrc0, vsrc1, dpp_ctrl16
    dd (0x060000FA | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9))
    dd (0xFF000000 | (((%4) & 0xFFFF) << 8) | ((%2) & 0xFF))
%endmacro

; R4_WAVE32_SUM_F32 vdst, vtmp — reduces vdst across all 32 lanes into lane 0!
; Uses 4 single-cycle DPP ops (xor 1, 2, 4, 8) + 1 bpermute from lane 16 (1 wait!).
%macro R4_WAVE32_SUM_F32 2          ; vdst, vtmp
    R4_V_ADD_F32_DPP     %1, %1, %1, 0x00B1         ; quad_perm:[1,0,3,2] (xor 1)
    R4_V_ADD_F32_DPP     %1, %1, %1, 0x004E         ; quad_perm:[2,3,0,1] (xor 2)
    R4_V_ADD_F32_DPP     %1, %1, %1, 0x0164         ; row_xmask:4         (xor 4)
    R4_V_ADD_F32_DPP     %1, %1, %1, 0x0168         ; row_xmask:8         (xor 8)
    R4_V_MOV_B32_E32     %2, R_IMM(64)              ; lane 16 * 4 = 64
    R4_DS_BPERMUTE_B32   %2, %2, %1                 ; lane 0 reads lane 16
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     %1, R_VSRC(%1), %2
%endmacro

; ============================================================================
; GLOBAL — 64-bit GFX11 FLAT-global instructions (2 dwords)
;   dw0: 0xDC000000 | (op<<18 | seg(2)<<16) | (offset & 0x1FFF)   offset: signed 13-bit
;   dw1: [7:0]=vaddr  [15:8]=vdata  [22:16]=saddr  [31:24]=vdst
; Offsets outside [-4096, 4095] (GFX12 allows 24 bit) are folded into the scalar
; base:  s_add_u32 s100, saddr, off ; s_addc_u32 s101, saddr+1, 0 ; use s[100:101].
; NOTE: that sequence writes SCC; toolchain/check_scc_gfx1151.py verifies SCC is
; never live across such an access.  saddr must be an SGPR pair (not null/off).
; ============================================================================
%macro R35_REBASE 2                 ; saddr (even pair), offset
  %if (%1) >= 124
    %error "R35_REBASE: out-of-range global offset needs an SGPR base (saddr), not null/off"
  %endif
    dd (0x80000000 | (R35_SCR_SADDR << 16) | (S_LIT32 << 8) | ((%1) & 0xFF))   ; s_add_u32  s100, saddr_lo, literal
    dd ((%2) & 0xFFFFFFFF)
    dd (0x82000000 | ((R35_SCR_SADDR + 1) << 16) | (128 << 8) | (((%1) + 1) & 0xFF))  ; s_addc_u32 s101, saddr_hi, 0
%endmacro

%macro R35_FLAT_LOAD 5              ; op, vdst, vaddr, saddr, offset
  %if ((%5) > 4095) || ((%5) < -4096)
    R35_REBASE (%4), (%5)
    dd (0xDC020000 | ((%1) << 18))
    dd ((((%2) & 0xFF) << 24) | (R35_SCR_SADDR << 16) | ((%3) & 0xFF))
  %else
    dd (0xDC020000 | ((%1) << 18) | ((%5) & 0x1FFF))
    dd ((((%2) & 0xFF) << 24) | (((%4) & 0x7F) << 16) | ((%3) & 0xFF))
  %endif
%endmacro

%macro R35_FLAT_STORE 5             ; op, vaddr, vdata, saddr, offset
  %if ((%5) > 4095) || ((%5) < -4096)
    R35_REBASE (%4), (%5)
    dd (0xDC020000 | ((%1) << 18))
    dd ((((%3) & 0xFF) << 8) | (R35_SCR_SADDR << 16) | ((%2) & 0xFF))
  %else
    dd (0xDC020000 | ((%1) << 18) | ((%5) & 0x1FFF))
    dd ((((%3) & 0xFF) << 8) | (((%4) & 0x7F) << 16) | ((%2) & 0xFF))
  %endif
%endmacro

%macro R4_GLOBAL_LOAD_U8 4          ; vdst, vaddr, saddr, offset
    R35_FLAT_LOAD 0x10, %1, %2, %3, %4
%endmacro
%macro R4_GLOBAL_LOAD_I8 4
    R35_FLAT_LOAD 0x11, %1, %2, %3, %4
%endmacro
%macro R4_GLOBAL_LOAD_U16 4
    R35_FLAT_LOAD 0x12, %1, %2, %3, %4
%endmacro
%macro R4_GLOBAL_LOAD_B32 4
    R35_FLAT_LOAD 0x14, %1, %2, %3, %4
%endmacro
%macro R4_GLOBAL_LOAD_B64 4         ; vdst (2 regs)
    R35_FLAT_LOAD 0x15, %1, %2, %3, %4
%endmacro
%macro R4_GLOBAL_LOAD_B128 4        ; vdst (4 regs)
    R35_FLAT_LOAD 0x17, %1, %2, %3, %4
%endmacro
%macro R4_GLOBAL_STORE_B32 4        ; vaddr, vdata, saddr, offset
    R35_FLAT_STORE 0x1A, %1, %2, %3, %4
%endmacro

; ============================================================================
; WMMA bridge (gfx12 v_wmma_i32_16x16x16_iu8  ->  gfx11 / RDNA3.5)
;
; GFX12 : A/B operands are 2 VGPRs per lane (lane l holds row/col l%16, k = 8*(l/16)..+7)
;         D  VGPR i, lane l = C[i + 8*(l/16)][l%16]
; GFX11 : A/B operands are 4 VGPRs holding the whole 16-k row/col of lane l%16 (lanes 16..31
;         duplicate lanes 0..15);  D VGPR i, lane l = C[2*i + (l/16)][l%16]
;
; The gfx12 kernels are kept as they are.  Three pieces make them gfx11-correct:
;   R35_A_BASE     the LDS/global A-fragment address uses row m(r) = (r>>1) + 8*(r&1),
;                  r = lane&15, 16 contiguous bytes per lane.  Row m(r) sits in gfx11 row r,
;                  so the gfx11 D layout becomes *identical* to the gfx12 one (epilogues
;                  and accumulator chaining unchanged).
;   R35_DS_LOAD_A / R35_GLOBAL_LOAD_A
;                  load the A fragment as b128 into scratch VGPRs (slot 0/1) above the
;                  kernel's own VGPRs (the descriptor reserves 16 extra when R35_WMMA is set).
;   R35_WMMA_I8    B = [R, X] (lanes 0..15) / [X, R] (lanes 16..31), X = v_permlanex16(R),
;                  then v_wmma_i32_16x16x16_iu8.
; Scratch SGPRs s102..s104 are reserved (set by R35_WMMA_INIT).
; Proven on a lane-level emulation: toolchain/test_wmma_gfx11_layout.py
; ============================================================================
%define R35_SA(slot)    (R35_VN + 4 * (slot))
%define R35_SB          (R35_VN + 8)
%define R35_SX          (R35_VN + 12)

%macro R35_WMMA_INIT 0
    R4_S_MOV_B32_LIT     102, 0x76543210        ; permlanex16 lane select (lanes 0..7)
    R4_S_MOV_B32_LIT     103, 0xFEDCBA98        ; permlanex16 lane select (lanes 8..15)
    R4_S_MOV_B32_LIT     104, 0xFFFF0000        ; upper-half lane mask
%endmacro

; v_permlanex16_b32 vdst, vsrc, s_sel_lo, s_sel_hi  (VOP3, op 0x25C on gfx11)
%macro R35_V_PERMLANEX16 4              ; vdst, vsrc, ssel_lo, ssel_hi
    dd (0xD65C0000 | ((%1) & 0xFF))
    dd ((((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | (256 + ((%2) & 0xFF)))
%endmacro

; v_cndmask_b32_e64 vdst, vsrc_false, vsrc_true, smask
%macro R35_V_CNDMASK 4                  ; vdst, vfalse, vtrue, smask
    dd (0xD5010000 | ((%1) & 0xFF))
    dd ((((%4) & 0x1FF) << 18) | ((256 + ((%3) & 0xFF)) << 9) | (256 + ((%2) & 0xFF)))
%endmacro

; vdst = ((vlane & 15) >> 1) + 8*(vlane & 1), & rowmask, * 16     (clobbers R35_SX, R35_SX+1)
%macro R35_A_BASE 3                     ; vdst, vlane, rowmask (15 or 7)
    R4_V_AND_B32_E32     R35_SX,     R_IMM(15), %2
    R4_V_AND_B32_E32     R35_SX + 1, R_IMM(1),  R35_SX
    R4_V_LSHLREV_B32_E32 R35_SX + 1, R_IMM(3),  R35_SX + 1
    R4_V_LSHRREV_B32_E32 R35_SX,     R_IMM(1),  R35_SX
    R4_V_ADD_NC_U32_E32  R35_SX,     R_VSRC(R35_SX + 1), R35_SX
    R4_V_AND_B32_E32     R35_SX,     R_IMM(%3), R35_SX
    R4_V_LSHLREV_B32_E32 %1,         R_IMM(4),  R35_SX
%endmacro

%macro R35_DS_LOAD_A 3                  ; slot, vaddr, offset16
    R4_DS_LOAD_B128      R35_SA(%1), %2, %3
%endmacro

%macro R35_GLOBAL_LOAD_A 4              ; slot, vaddr, saddr, offset
    R4_GLOBAL_LOAD_B128  R35_SA(%1), %2, %3, %4
%endmacro

; vdst (8 acc VGPRs), A slot, B = 2 VGPRs R_VSRC(n), src2 (R_VSRC(acc) or R_IMM(0))
%macro R35_WMMA_I8 4
%ifdef R35_WMMA_NOCONV
    ; EXPERIMENT ONLY (-DR35_WMMA_NOCONV): skip the B conversion to measure its cost. Results are WRONG.
    dd (0xCC444000 | ((%1) & 0xFF))
    dd (0x78000000 | (((%4) & 0x1FF) << 18) | ((%3) << 9) | (256 + R35_SA(%2)))
%else
    R35_V_PERMLANEX16    R35_SX,     (%3) - 256,       102, 103
    R35_V_PERMLANEX16    R35_SX + 1, (%3) - 256 + 1,   102, 103
    R35_V_CNDMASK        R35_SB,     (%3) - 256,       R35_SX,     104
    R35_V_CNDMASK        R35_SB + 1, (%3) - 256 + 1,   R35_SX + 1, 104
    R35_V_CNDMASK        R35_SB + 2, R35_SX,           (%3) - 256, 104
    R35_V_CNDMASK        R35_SB + 3, R35_SX + 1,       (%3) - 256 + 1, 104
    dd (0xCC444000 | ((%1) & 0xFF))
    dd (0x78000000 | (((%4) & 0x1FF) << 18) | ((256 + R35_SB) << 9) | (256 + R35_SA(%2)))
%endif
%endmacro
