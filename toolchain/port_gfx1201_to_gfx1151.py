#!/usr/bin/env python3
"""port_gfx1201_to_gfx1151.py - regenerate kernels/gfx1151 from kernels/gfx1201.

    python3 toolchain/port_gfx1201_to_gfx1151.py            # (re)generate
    python3 toolchain/port_gfx1201_to_gfx1151.py --check    # fail if the tree would change

What it does (mechanical, idempotent):
  1. copies every file of kernels/gfx1201 except dflash-fp4/ (HIP/OpenCL FP8-WMMA
     benchmarks, gfx12-only) to kernels/gfx1151;
  2. rdna4_gfx12.inc -> rdna35_gfx1151.inc, gfx1201 -> gfx1151, RDNA4 -> RDNA3.5 in
     includes, Makefiles, scripts and comments (macro names such as R4_* and
     RDNA4_KERNEL_DESC are kept on purpose);
  3. replaces the per-file helper macros whose *encoding* differs on gfx11
     (see MACRO_OVERRIDES);
  4. applies the hand-written patches in toolchain/gfx1151_patches/ (kernels that
     need real work, e.g. WMMA) on top.
Everything that is not listed here is byte-for-byte the gfx1201 source with the
include swapped, so `diff -r kernels/gfx1201 kernels/gfx1151` is the port.
"""
import argparse
import filecmp
import os
import re
import shutil
import sys

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
SRC = os.path.join(ROOT, "kernels", "gfx1201")
DST = os.path.join(ROOT, "kernels", "gfx1151")
PATCHES = os.path.join(ROOT, "toolchain", "gfx1151_patches")
EXCLUDE_DIRS = {"dflash-fp4", "build", "__pycache__"}
# FP8 WMMA (v_wmma_f32_16x16x16_fp8_fp8, v_cvt_pk_fp8_f32) does not exist on gfx11 and the dflash2
# engine does not reference this kernel; leave it (and its packer) out of the gfx1151 tree.
EXCLUDE_FILES = {"qwen4-dflash2/kernels/k_df_wmma_fp4_b8.asm", "qwen4-dflash2/kernels/pack_dflash2_fp4.py"}

# --------------------------------------------------------------------------
# Helper macros that are (re)defined inside kernel sources / exl3_isa.inc.
# Value: the complete replacement text of the macro (without leading comment).
# --------------------------------------------------------------------------
MACRO_OVERRIDES = {
    "R4_GLOBAL_STORE_B64": """%macro R4_GLOBAL_STORE_B64 4         ; vaddr, vdata(2 regs), saddr, offset
    R35_FLAT_STORE 0x1B, %1, %2, %3, %4
%endmacro""",
    "R4_GLOBAL_STORE_B128": """%macro R4_GLOBAL_STORE_B128 4        ; vaddr, vdata(4 regs), saddr, offset
    R35_FLAT_STORE 0x1D, %1, %2, %3, %4
%endmacro""",
    # VOP2 DPP: v_max_f32 is op 0x10 on gfx11 (gfx12 v_max_num_f32 is 0x16)
    "R4_V_MAX_NUM_F32_DPP": """%macro R4_V_MAX_NUM_F32_DPP 4       ; vdst, vsrc0, vsrc1, dpp_ctrl16 (v_max_f32_dpp, op=0x10)
    dd (0x200000FA | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9))
    dd (0xFF000000 | (((%4) & 0xFFFF) << 8) | ((%2) & 0xFF))
%endmacro""",
    # VOPD: LLVM rejects the register-bank pairing used by the gfx1201 kernels on gfx11
    # as well; serialize into two VOP2.  The pair is only legal to serialize when Y does
    # not read X's destination (VOPD reads both sources before either write).
    "R4_V_DUAL_FMAC_F32": """%macro R4_V_DUAL_FMAC_F32 6         ; vdstX, srcX0, vsrcX1, vdstY, srcY0, vsrcY1
  %if ((%5) == (256 + (%1))) || ((%6) == (%1))
    %error "VOPD pair reads the first destination: cannot be serialized"
  %endif
    R4_V_FMAC_F32_E32    %1, %2, %3
    R4_V_FMAC_F32_E32    %4, %5, %6
%endmacro""",
    "R4_V_DUAL_MUL_F32": """%macro R4_V_DUAL_MUL_F32 6          ; vdstX, srcX0, vsrcX1, vdstY, srcY0, vsrcY1
  %if ((%5) == (256 + (%1))) || ((%6) == (%1))
    %error "VOPD pair reads the first destination: cannot be serialized"
  %endif
    R4_V_MUL_F32_E32     %1, %2, %3
    R4_V_MUL_F32_E32     %4, %5, %6
%endmacro""",
}

MACRO_RE = re.compile(r"^%macro (R4_\w+|\w+) (\d+)[^\n]*\n.*?^%endmacro[ \t]*\n", re.S | re.M)


def rewrite_text(s: str) -> str:
    s = s.replace("rdna4_gfx12.inc", "rdna35_gfx1151.inc")
    s = s.replace("gfx1201", "gfx1151")
    s = s.replace("toolchain/rdna.py --skip-desc", "toolchain/rdna.py --arch gfx1151 --skip-desc")
    s = re.sub(r"\bnasm (?=-Wall)", "nasm $(NASMDEFS) ", s)   # make NASMDEFS=-DR35_UNSAFE_KMCNT (experiment)
    s = re.sub(r"RDNA4(?!_KERNEL)", "RDNA3.5", s)
    return s


WGID_RE = re.compile(r"^([ \t]*R4_S_LSHR_B32[ \t]+2, S_TTMP9, R_IMM\(\d+\)[^\n]*\n)([ \t]*R4_S_AND_B32[ \t]+3, S_TTMP9, R_IMM\(\d+\)[^\n]*\n)", re.M)


def fix_wgid_order(s: str) -> str:
    """gfx1151: S_TTMP9 is s2 itself, so `s2 = wg>>k` must come after `s3 = wg&m` reads it."""
    return WGID_RE.sub(lambda m: m.group(2) + m.group(1), s)


# --------------------------------------------------------------------------
# WMMA bridge: v_wmma_i32_16x16x16_iu8 (gfx12 2-VGPR operands) -> gfx11 (4-VGPR operands).
# See the R35_WMMA_I8 block in rdna35_gfx1151.inc and test_wmma_gfx11_layout.py.
# --------------------------------------------------------------------------
WMMA_CALL_RE = re.compile(r"^([ \t]*)R4_V_WMMA_I32_16X16X16_I8([ \t]+)(\d+),[ \t]*R_VSRC\((\d+)\),[ \t]*R_VSRC\((\d+)\),[ \t]*(R_VSRC\(\d+\)|R_IMM\(0\))", re.M)
# (base vgpr, lane-id vgpr) that the kernel family uses to build the A-fragment address
WMMA_BASE_REGS = {"k_head_screen": (3, 45), "k_gemv_q4_0": (2, 55)}
WMMA_BASE_DEFAULT = (5, 1)       # exl3 kernels: v5 = A base, v1 = lane id


def port_wmma(s: str, name: str) -> str:
    calls = list(WMMA_CALL_RE.finditer(s))
    if not calls:
        return s
    a_regs = []
    for m in calls:
        a = int(m.group(4))
        if a not in a_regs:
            a_regs.append(a)
    if len(a_regs) > 2:
        raise SystemExit(f"{name}: {len(a_regs)} distinct WMMA A registers (max 2 supported)")
    slot = {a: i for i, a in enumerate(a_regs)}
    # 1. WMMA calls
    s = WMMA_CALL_RE.sub(lambda m: f"{m.group(1)}R35_WMMA_I8{m.group(2)}{m.group(3)}, {slot[int(m.group(4))]}, R_VSRC({m.group(5)}), {m.group(6)}", s)
    # 2. A loads (LDS b64 -> b128 scratch; preq kernels: global b64 through v5)
    n_loads = 0
    for a, sl in slot.items():
        s, n1 = re.subn(rf"^([ \t]*)R4_DS_LOAD_B64([ \t]+){a},", rf"\g<1>R35_DS_LOAD_A\g<2>{sl},", s, flags=re.M)
        s, n2 = re.subn(rf"^([ \t]*)R4_GLOBAL_LOAD_B64([ \t]+){a},([ \t]*)5,", rf"\g<1>R35_GLOBAL_LOAD_A\g<2>{sl},\g<3>5,", s, flags=re.M)
        n_loads += n1 + n2
    if n_loads == 0:
        raise SystemExit(f"{name}: no A-fragment loads found")
    # 3. A base address: row m(r) instead of r, whole 16-byte row per lane
    fam = next((k for k in WMMA_BASE_REGS if name.startswith(k)), None)
    base, lane = WMMA_BASE_REGS[fam] if fam else WMMA_BASE_DEFAULT
    cm = re.search(r"\(lane & (\d+)\) \* 16", s)
    mask = int(cm.group(1)) if cm else 15
    if fam == "k_gemv_q4_0":
        mask = 15
    if mask not in (7, 15):
        raise SystemExit(f"{name}: unexpected A row mask {mask}")
    add_re = re.compile(rf"^([ \t]*R4_V_ADD_NC_U32_E32[ \t]+{base},[ \t]*R_VSRC\({base}\),[ \t]*\d+[^\n]*\n)", re.M)
    anchor = re.search(r"^[ \t]*;[^\n]*(?:WMMA A|v_lds_ld_a)[^\n]*\n", s, re.M)
    if not anchor:
        raise SystemExit(f"{name}: A-base comment not found")
    am = add_re.search(s, anchor.end())
    if not am:
        raise SystemExit(f"{name}: A-base add not found")
    ins = (f"    ; gfx1151 WMMA bridge: row m(r) = (r>>1) + 8*(r&1), 16 bytes per lane\n"
           f"    R35_A_BASE           {base}, {lane}, {mask}\n"
           f"    R35_WMMA_INIT\n")
    s = s[:am.end()] + ins + s[am.end():]
    # 4. descriptor: reserve the scratch VGPRs
    s = re.sub(r"^(%include \"[^\"]*rdna4_gfx12\.inc\")", r"%define R35_WMMA 1\n\1", s, count=1, flags=re.M)
    if "%define R35_WMMA 1" not in s:
        raise SystemExit(f"{name}: toolchain include line not found")
    return s


def override_macros(s: str) -> str:
    def sub(m):
        name = m.group(1)
        if name in MACRO_OVERRIDES:
            return MACRO_OVERRIDES[name] + "\n"
        return m.group(0)
    return MACRO_RE.sub(sub, s)



# --------------------------------------------------------------------------
# Host layer (kfd.asm / kfd_consts.inc): exact-match patches.  Every `old` must occur
# exactly once in the gfx1201 source (after the generic rewrite) or generation fails.
# --------------------------------------------------------------------------
HOST_PATCHES = {
    "kfd.asm": [
        # --- constants -------------------------------------------------------------------------
        ("""%define KFD_CWSR_ALLOC_SZ   0x1d57000
%define KFD_CWSR_SIZE       0x1d47000
%define KFD_CTL_STACK_SZ    0x7000
""",
         """; gfx1151: CWSR / control-stack sizes come from the KFD node properties (cwsr_size,
; ctl_stack_size); the kernel rejects a queue whose ctl_stack_size differs from the node's
; and one whose ctx_save_restore_area_size is smaller than cwsr_size.
%define KFD_CWSR_DEFAULT    0x1d47000           ; only used if the properties do not list them
%define KFD_CTL_DEFAULT     0x7000
%define KFD_CWSR_MARGIN     0x00200000          ; BO slack beyond cwsr_size (debug memory etc.)
%define KFD_GFX_TARGET_VER  110501              ; gfx1151 = 11.5.1
"""),
        ("k_prop_drm_minor:   db 'drm_render_minor ',0\n",
         "k_prop_drm_minor:   db 'drm_render_minor ',0\n"
         "k_prop_cwsr:        db 'cwsr_size ',0\n"
         "k_prop_ctl:         db 'ctl_stack_size ',0\n"
         "k_prop_simd_count:  db 'simd_count ',0\n"
         "k_prop_simd_per_cu: db 'simd_per_cu ',0\n"
         "k_env_force_gtt:    db 'PLASM_FORCE_GTT=',0\n"
         "k_env_qmem:         db 'PLASM_QMEM=',0\n"
         "k_env_va:           db 'PLASM_VA=',0\n"
         "k_env_rocr:         db 'PLASM_ROCR=',0\n"),
        ("_pad0:          resd 1\n",
         "_pad0:          resd 1\n"
         "q_cwsr_size:    resd 1          ; selected node: cwsr_size\n"
         "q_ctl_size:     resd 1          ; selected node: ctl_stack_size\n"
         "tmp_cwsr:       resd 1          ; topology scan scratch\n"
         "tmp_ctl:        resd 1\n"
         "fb_cwsr_size:   resd 1          ; fallback node values\n"
         "fb_ctl_size:    resd 1\n"
         "force_gtt:      resb 1          ; PLASM_FORCE_GTT set: never ask for dedicated VRAM\n"
         "                resb 11\n"
         "q_mem_flags:    resd 1          ; alloc flags for ring / wptr-rptr page / fence page\n"
         "                resd 3\n"
         "rocr_mode:      resb 1          ; PLASM_ROCR=1: also issue ROCr's setup ioctls\n"
         "va_mode:        resb 1          ; PLASM_VA=0..3: queue-buffer VA base\n"
         "                resb 14\n"
         "tmp_alloc:      resd 1          ; CWSR BO size = ALIGN(cwsr_size + debug_memory_size, 4096)\n"
         "q_cwsr_alloc:   resd 1\n"
         "fb_cwsr_alloc:  resd 1\n"),
        # --- PLASM_FORCE_GTT -------------------------------------------------------------------
        (".env_ok:\n    mov [rsp+0],rax\n",
         ".env_ok:\n    mov [rsp+0],rax\n"
         "    lea rdi,[env_buf]\n"
         "    mov rsi,[rsp+0]\n"
         "    lea rdx,[k_env_force_gtt]\n"
         "    call kfd_find_env\n"
         "    test rax,rax\n"
         "    setnz al\n"
         "    mov [force_gtt],al\n"
         "    ; PLASM_QMEM=0..3 selects alloc flags for ring / wptr-rptr page / fence page (bring-up knob)\n"
         "    mov dword [q_mem_flags],KFD_ALLOC_GTT_EXEC\n"
         "    lea rdi,[env_buf]\n    mov rsi,[rsp+0]\n    lea rdx,[k_env_qmem]\n    call kfd_find_env\n"
         "    test rax,rax\n    jz .qm_done\n    movzx eax,byte [rax]\n    sub eax,'0'\n"
         "    cmp eax,1\n    jne .qm2\n    mov dword [q_mem_flags],KFD_MEM_GTT|KFD_MEM_WRITABLE|KFD_MEM_PUBLIC\n    jmp .qm_done\n"
         ".qm2:\n    cmp eax,2\n    jne .qm3\n    mov dword [q_mem_flags],KFD_MEM_GTT|KFD_MEM_WRITABLE|KFD_MEM_PUBLIC|KFD_MEM_COHERENT|KFD_MEM_UNCACHED\n    jmp .qm_done\n"
         ".qm3:\n    cmp eax,3\n    jne .qm_done\n    mov dword [q_mem_flags],KFD_MEM_VRAM|KFD_MEM_WRITABLE|KFD_MEM_PUBLIC\n"
         ".qm_done:\n"
         "    mov byte [rocr_mode],1\n    mov byte [va_mode],0\n"
         "    lea rdi,[env_buf]\n    mov rsi,[rsp+0]\n    lea rdx,[k_env_rocr]\n    call kfd_find_env\n"
         "    test rax,rax\n    jz .rocr_done\n    movzx eax,byte [rax]\n    sub eax,'0'\n    mov [rocr_mode],al\n"
         ".rocr_done:\n"
         "    lea rdi,[env_buf]\n    mov rsi,[rsp+0]\n    lea rdx,[k_env_va]\n    call kfd_find_env\n"
         "    test rax,rax\n    jz .vamode_done\n    movzx eax,byte [rax]\n    sub eax,'0'\n    mov [va_mode],al\n"
         ".vamode_done:\n"),
        # --- topology scan ---------------------------------------------------------------------
        ("    mov r14d,eax                ; cur_minor\n",
         "    mov r14d,eax                ; cur_minor\n"
         "\n"
         "    ; gfx1151: this node's CWSR / control-stack sizes (validated exactly by KFD)\n"
         "    lea rdi,[props_buf]\n"
         "    lea rsi,[k_prop_cwsr]\n"
         "    call kfd_parse_prop_u32\n"
         "    test rax,rax\n"
         "    jg .have_cwsr\n"
         "    mov eax,KFD_CWSR_DEFAULT\n"
         ".have_cwsr:\n"
         "    mov [tmp_cwsr],eax\n"
         "    lea rdi,[props_buf]\n"
         "    lea rsi,[k_prop_ctl]\n"
         "    call kfd_parse_prop_u32\n"
         "    test rax,rax\n"
         "    jg .have_ctl\n"
         "    mov eax,KFD_CTL_DEFAULT\n"
         ".have_ctl:\n"
         "    mov [tmp_ctl],eax\n"
         "    ; KFD maps the CWSR BO and requires it to be EXACTLY ALIGN(cwsr_size + debug_memory_size, 4K);\n"
         "    ; gfx11: debug_memory_size = cu_num * 32 waves * 32 B, cu_num = simd_count / simd_per_cu\n"
         "    xor r8d,r8d\n"
         "    lea rdi,[props_buf]\n    lea rsi,[k_prop_simd_count]\n    call kfd_parse_prop_u32\n"
         "    test rax,rax\n    jle .dbg_done\n    mov [tmp_alloc],eax\n"
         "    lea rdi,[props_buf]\n    lea rsi,[k_prop_simd_per_cu]\n    call kfd_parse_prop_u32\n"
         "    test rax,rax\n    jle .dbg_done\n    mov ecx,eax\n    mov eax,[tmp_alloc]\n    xor edx,edx\n    div ecx\n"
         "    shl eax,10\n    mov r8d,eax\n"
         ".dbg_done:\n"
         "    mov eax,[tmp_cwsr]\n    add eax,r8d\n    add eax,4095\n    and eax,0xFFFFF000\n    mov [tmp_alloc],eax\n"),
        ("    cmp rax,120001\n    jne .save_fallback\n    mov [rsp+12],r13d           ; found_gpu_id\n"
         "    mov [rsp+16],r14d           ; found_minor\n    jmp .node_done\n",
         "    cmp rax,KFD_GFX_TARGET_VER\n    jne .save_fallback\n    mov [rsp+12],r13d           ; found_gpu_id\n"
         "    mov [rsp+16],r14d           ; found_minor\n"
         "    mov eax,[tmp_alloc]\n    mov [q_cwsr_alloc],eax\n    mov eax,[tmp_cwsr]\n    mov [q_cwsr_size],eax\n    mov eax,[tmp_ctl]\n    mov [q_ctl_size],eax\n"
         "    jmp .node_done\n"),
        ("    mov [rsp+20],r13d           ; fallback_gpu_id\n    mov [rsp+24],r14d           ; fallback_minor\n",
         "    mov [rsp+20],r13d           ; fallback_gpu_id\n    mov [rsp+24],r14d           ; fallback_minor\n"
         "    mov eax,[tmp_alloc]\n    mov [fb_cwsr_alloc],eax\n    mov eax,[tmp_cwsr]\n    mov [fb_cwsr_size],eax\n    mov eax,[tmp_ctl]\n    mov [fb_ctl_size],eax\n"),
        ("    mov eax,[rsp+20]\n    mov r14d,[rsp+24]\n    test eax,eax\n    jz .e1\n",
         "    mov eax,[rsp+20]\n    mov r14d,[rsp+24]\n"
         "    mov ecx,[fb_cwsr_alloc]\n    mov [q_cwsr_alloc],ecx\n    mov ecx,[fb_cwsr_size]\n    mov [q_cwsr_size],ecx\n    mov ecx,[fb_ctl_size]\n    mov [q_ctl_size],ecx\n"
         "    test eax,eax\n    jz .e1\n"),
        # --- VRAM -> GTT (APU: dedicated VRAM is just the BIOS UMA carve-out) -------------------
        ("    mov edi,[fd_kfd]\n    mov esi,AMDKFD_IOC_ALLOC_MEMORY_OF_GPU\n    mov eax,SYS_ioctl\n    syscall\n"
         "    test rax,rax\n    js .err\n",
         "    ; gfx1151 (APU): VRAM is only the BIOS UMA carve-out.  Ask for GTT instead when\n"
         "    ; PLASM_FORCE_GTT is set, and retry in GTT whenever a VRAM request fails.\n"
         "    cmp byte [force_gtt],0\n    je .try_alloc\n    test r14d,KFD_MEM_VRAM\n    jz .try_alloc\n"
         "    call kfd_vram_to_gtt\n"
         ".try_alloc:\n"
         "    mov edi,[fd_kfd]\n    mov esi,AMDKFD_IOC_ALLOC_MEMORY_OF_GPU\n    mov eax,SYS_ioctl\n    syscall\n"
         "    test rax,rax\n    jns .alloc_ok\n    test r14d,KFD_MEM_VRAM\n    jz .err\n"
         "    call kfd_vram_to_gtt\n    jmp .try_alloc\n.alloc_ok:\n"),
        ("; ----------------------------------------------------------------------------\n"
         "; Internal: kfd_alloc_at(rdi=va, rsi=size, edx=flags, rcx=&handle, r8d=do_mmap)\n",
         "; ----------------------------------------------------------------------------\n"
         "; Internal: r14d = flags -> VRAM request turned into a cached, CPU-visible GTT request\n"
         ";           (GTT|WRITABLE|PUBLIC[|EXECUTABLE]); also rewrites ioc_buf.flags\n"
         "kfd_vram_to_gtt:\n    and r14d,~(KFD_MEM_VRAM | KFD_MEM_NO_SUBSTITUTE)\n    or r14d,KFD_MEM_GTT\n"
         "    mov [ioc_buf+36],r14d\n    ret\n\n"
         "; ----------------------------------------------------------------------------\n"
         "; Internal: kfd_alloc_at(rdi=va, rsi=size, edx=flags, rcx=&handle, r8d=do_mmap)\n"),
        # --- CWSR buffer -----------------------------------------------------------------------
        ("    mov rdi,[va_cwsr]\n    mov rsi,KFD_CWSR_ALLOC_SZ\n",
         "    mov rdi,[va_cwsr]\n    mov esi,[q_cwsr_alloc]\n"),
        ("    mov [va_cwsr],rax           ; +0x00400000 : CWSR buffer (~30 MiB)\n    add rax,0x02000000\n"
         "    mov [va_cursor],rax         ; +0x02400000 : user bump allocator base\n",
         "    mov [va_cwsr],rax           ; +0x00400000 : CWSR buffer (cwsr_size from topology)\n    add rax,0x06000000\n"
         "    mov [va_cursor],rax         ; +0x06400000 : user bump allocator base\n"),
        ("    mov dword [rdx+80],KFD_CWSR_SIZE\n    mov dword [rdx+84],KFD_CTL_STACK_SZ\n",
         "    mov eax,[q_cwsr_size]\n    mov [rdx+80],eax\n    mov eax,[q_ctl_size]\n    mov [rdx+84],eax\n"),
        # --- PLASM_ROCR=1: replicate ROCr's setup ioctls (results ignored) -----------------------
        ("    ; 4. AMDKFD_IOC_ACQUIRE_VM\n",
         "    cmp byte [rocr_mode],0\n    je .no_aper\n"
         "    lea rdi,[ioc_buf]\n    xor eax,eax\n    mov ecx,16\n    rep stosq\n"
         "    lea rax,[ioc_buf+16]\n    mov [ioc_buf+0],rax\n    mov dword [ioc_buf+8],1\n"
         "    mov edi,[fd_kfd]\n    mov esi,AMDKFD_IOC_GET_PROCESS_APERTURES\n    lea rdx,[ioc_buf]\n    mov eax,SYS_ioctl\n    syscall\n"
         ".no_aper:\n"
         "    ; 4. AMDKFD_IOC_ACQUIRE_VM\n"),
        ("    test rax,rax\n    js .e4\n",
         "    test rax,rax\n    js .e4\n"
         "    cmp byte [rocr_mode],0\n    je .no_rocr\n"
         "    lea rdi,[ioc_buf]\n    xor eax,eax\n    mov ecx,16\n    rep stosq\n"
         "    mov eax,[gpu_id]\n    mov [ioc_buf+16],eax\n"
         "    mov edi,[fd_kfd]\n    mov esi,0x40204b04\n    lea rdx,[ioc_buf]\n    mov eax,SYS_ioctl\n    syscall   ; SET_MEMORY_POLICY (coherent/coherent)\n"
         "    lea rdi,[ioc_buf]\n    xor eax,eax\n    mov ecx,16\n    rep stosq\n"
         "    mov dword [ioc_buf+8],1\n"
         "    mov edi,[fd_kfd]\n    mov esi,0xc0104b25\n    lea rdx,[ioc_buf]\n    mov eax,SYS_ioctl\n    syscall   ; RUNTIME_ENABLE (ignore result)\n"
         ".no_rocr:\n"),
        # --- PLASM_VA: alternative VA bases for all queue buffers ---------------------------------
        ("    mov rax,0x0000001000000000\n    mov [gpuvm_base],rax\n",
         "    mov rax,0x0000001000000000\n    movzx ecx,byte [va_mode]\n"
         "    cmp ecx,1\n    jne .va2\n    mov rax,0x100000000000\n    jmp .va_set\n"
         ".va2:\n    cmp ecx,2\n    jne .va3\n    mov rax,0x600000000000\n    jmp .va_set\n"
         ".va3:\n    cmp ecx,3\n    jne .va_set\n    mov rax,0x7a0000000000\n"
         ".va_set:\n    mov [gpuvm_base],rax\n"),
        # --- queue memory flags (ring, wptr/rptr page, fence page) via PLASM_QMEM -----------------
        ("    mov rsi,KFD_RING_SIZE\n    mov edx,KFD_ALLOC_GTT_EXEC\n", "    mov rsi,KFD_RING_SIZE\n    mov edx,[q_mem_flags]\n"),
        ("    mov rdi,[va_ptrs]\n    mov rsi,4096\n    mov edx,KFD_ALLOC_GTT_EXEC\n", "    mov rdi,[va_ptrs]\n    mov rsi,4096\n    mov edx,[q_mem_flags]\n"),
        ("    mov rdi,[va_sig]\n    mov rsi,4096\n    mov edx,KFD_ALLOC_GTT_EXEC\n", "    mov rdi,[va_sig]\n    mov rsi,4096\n    mov edx,[q_mem_flags]\n"),
        # --- invariant SH registers -------------------------------------------------------------
        ("    mov dword [rbx+ 1*4], SH_COMPUTE_PGM_RSRC3\n    mov dword [rbx+ 2*4], 0x00000010\n",
         "    mov dword [rbx+ 1*4], SH_COMPUTE_PGM_RSRC3\n    mov dword [rbx+ 2*4], 0x00000000    ; gfx11.5: no inst prefetch hint\n"),
    ],
    "kfd_consts.inc": [
        ("%define PM4_CS_PARTIAL_FLUSH_OFFLD  0x80000407",
         "%define PM4_CS_PARTIAL_FLUSH_OFFLD  0x00000407  ; EVENT_TYPE(7) | EVENT_INDEX(4) as in Linux gfx_v11_0 / Mesa"),
        ("%define PM4_RELEASE_MEM_DW1         0x06600514  ; EOP_TS + GL2_WB|GL2_INV",
         "%define PM4_RELEASE_MEM_DW1         0x06603514  ; EOP_TS(0x14|idx5) | GLM_WB|GLM_INV | GL2_WB | SEQ | CACHE_POLICY(3) (gfx_v11_0_ring_emit_fence)"),
    ],
}


def apply_host_patches(relname: str, s: str) -> str:
    for old, new in HOST_PATCHES.get(os.path.basename(relname), []):
        n = s.count(old)
        if n != 1:
            sys.exit(f"host patch for {relname} matched {n} times (expected 1):\n{old[:200]}")
        s = s.replace(old, new)
    return s


TEXT_EXT = {".asm", ".inc", ".py", ".md", ".c", ".h", ".cl", ".hip", ".cpp", ""}


def convert_file(src, dst):
    ext = os.path.splitext(src)[1]
    base = os.path.basename(src)
    is_text = ext in TEXT_EXT or base.startswith("Makefile")
    if not is_text:
        shutil.copy2(src, dst)
        return
    try:
        s = open(src, encoding="utf-8").read()
    except UnicodeDecodeError:
        shutil.copy2(src, dst)
        return
    if ext in (".asm", ".inc"):
        s = override_macros(s)
        s = fix_wgid_order(s)
        if ext == ".asm" and base.startswith("k_") and "WMMA_F32" not in s:
            s = port_wmma(s, base)
    s = rewrite_text(s)
    if os.path.dirname(os.path.relpath(src, SRC)) == "":
        s = apply_host_patches(base, s)
    with open(dst, "w", encoding="utf-8") as f:
        f.write(s)
    shutil.copymode(src, dst)


def apply_patches():
    """Overlay hand-ported files: toolchain/gfx1151_patches/<path relative to kernels/gfx1151>."""
    if not os.path.isdir(PATCHES):
        return
    for dp, dn, fn in os.walk(PATCHES):
        for f in fn:
            rel = os.path.relpath(os.path.join(dp, f), PATCHES)
            out = os.path.join(DST, rel)
            os.makedirs(os.path.dirname(out), exist_ok=True)
            shutil.copy2(os.path.join(dp, f), out)


def generate(dst):
    if os.path.exists(dst):
        shutil.rmtree(dst)
    for dp, dn, fn in os.walk(SRC):
        dn[:] = [d for d in dn if d not in EXCLUDE_DIRS]
        rel = os.path.relpath(dp, SRC)
        os.makedirs(os.path.join(dst, rel), exist_ok=True)
        for f in fn:
            if os.path.normpath(os.path.join(rel, f)) in EXCLUDE_FILES:
                continue
            convert_file(os.path.join(dp, f), os.path.join(dst, rel, f))


def main():
    global DST
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if args.check:
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            real = DST
            DST = os.path.join(td, "gfx1151")
            generate(DST)
            apply_patches()
            cmp = filecmp.dircmp(real, DST)
            diff = []

            def walk(c, pre=""):
                diff.extend(pre + x for x in c.left_only + c.right_only + c.diff_files)
                for k, sub in c.subdirs.items():
                    walk(sub, pre + k + "/")
            walk(cmp)
            print("tree up to date" if not diff else "tree differs:\n  " + "\n  ".join(diff))
            sys.exit(1 if diff else 0)
    generate(DST)
    apply_patches()
    n = sum(len(f) for _, _, f in os.walk(DST))
    print(f"generated {DST} ({n} files)")


if __name__ == "__main__":
    main()
