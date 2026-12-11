#!/usr/bin/env python3
"""rdna_port.py - helpers for porting/verifying gfx1201 (RDNA4) code on gfx1151 (RDNA3.5).

* disasm(): wrap raw code bytes in a minimal AMDGPU ELF and run llvm-objdump.
* xlate_1201_to_1151(): textual translation of the gfx12-only instruction
  spellings the repo uses into the gfx11 spelling (used as an *oracle*: the
  disassembly of a gfx1151 build must equal the translated gfx1201 disassembly).
* normalize(): canonical form for comparing two instruction streams.

Environment: LLVM tools are looked up in $LLVM_BIN, then /opt/rocm/llvm/bin, then $PATH.
"""
import os
import re
import shutil
import struct
import subprocess
import tempfile

EF_MACH = {"gfx1201": 0x4E, "gfx1151": 0x4A}


def llvm_tool(name: str) -> str:
    for d in (os.environ.get("LLVM_BIN"), "/opt/rocm/llvm/bin"):
        if d and os.path.exists(os.path.join(d, name)):
            return os.path.join(d, name)
    p = shutil.which(name)
    if p:
        return p
    raise SystemExit(f"{name} not found (set LLVM_BIN)")


def wrap_amdgpu_elf(code: bytes, mach: int, sym_name: str = "kernel") -> bytes:
    shstrtab = b"\x00.text\x00.shstrtab\x00.symtab\x00.strtab\x00"
    strtab = b"\x00" + sym_name.encode() + b"\x00"
    symtab = struct.pack("<IBBHQQ", 0, 0, 0, 0, 0, 0)
    symtab += struct.pack("<IBBHQQ", 1, 0x12, 0, 1, 0, len(code))
    ehdr_sz = 64
    text_off = ehdr_sz
    shstr_off = text_off + len(code)
    str_off = shstr_off + len(shstrtab)
    sym_off = (str_off + len(strtab) + 7) & ~7
    pad = b"\x00" * (sym_off - (str_off + len(strtab)))
    sh_off = sym_off + len(symtab)
    ehdr = struct.pack("<16sHHIQQQIHHHHHH", b"\x7fELF\x02\x01\x01\x40\x02" + b"\x00" * 7,
                       1, 224, 1, 0, 0, sh_off, mach, ehdr_sz, 0, 0, 64, 5, 2)
    shdrs = b"".join([
        struct.pack("<IIQQQQIIQQ", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
        struct.pack("<IIQQQQIIQQ", 1, 1, 6, 0, text_off, len(code), 0, 0, 4, 0),
        struct.pack("<IIQQQQIIQQ", 7, 3, 0, 0, shstr_off, len(shstrtab), 0, 0, 1, 0),
        struct.pack("<IIQQQQIIQQ", 17, 2, 0, 0, sym_off, len(symtab), 4, 1, 8, 24),
        struct.pack("<IIQQQQIIQQ", 25, 3, 0, 0, str_off, len(strtab), 0, 0, 1, 0),
    ])
    return ehdr + code + shstrtab + strtab + pad + symtab + shdrs


def disasm(code: bytes, arch: str):
    """Return [(byte_offset, text, size)] for every instruction."""
    with tempfile.NamedTemporaryFile(suffix=".o", delete=False) as tf:
        tf.write(wrap_amdgpu_elf(code, EF_MACH[arch]))
        tmp = tf.name
    try:
        out = subprocess.run([llvm_tool("llvm-objdump"), "-d", f"--mcpu={arch}", tmp],
                             capture_output=True, text=True, check=True).stdout
    finally:
        os.unlink(tmp)
    res = []
    for ln in out.splitlines():
        m = re.match(r"\s+(.*?)\s*//\s*([0-9A-Fa-f]+):\s*((?:[0-9A-Fa-f]{8}\s*)+)$", ln)
        if m:
            res.append((int(m.group(2), 16), m.group(1).strip(), 4 * len(m.group(3).split())))
    return res


# ---------------------------------------------------------------- translation oracle
_WAIT = re.compile(r"^s_wait_(\w+) (0x[0-9a-f]+|\d+)$")
_REN = [(r"^s_add_co_u32", "s_add_u32"), (r"^s_sub_co_u32", "s_sub_u32"),
        (r"^s_add_co_ci_u32", "s_addc_u32"), (r"^v_(max|min)_num_f32", r"v_\1_f32")]


def xlate_1201_to_1151(t: str) -> str:
    """gfx12 spelling -> gfx11 spelling.  Returns '' for instructions that fold away."""
    m = _WAIT.match(t)
    if m:
        k, n = m.group(1), int(m.group(2), 0)
        if k == "loadcnt":
            return f"s_waitcnt vmcnt({n})"
        if k == "storecnt":
            return f"s_waitcnt_vscnt null, {hex(n)}"
        if k == "kmcnt":                    # SMEM returns out of order on gfx11 -> always full wait
            return "s_waitcnt lgkmcnt(0)"
        if k == "dscnt":
            return f"s_waitcnt lgkmcnt({n})"
        if k == "loadcnt_dscnt":
            return f"s_waitcnt vmcnt({n}) lgkmcnt({n})"
    m = re.match(r"^s_load_b96 s\[(\d+):(\d+)\], (s\[\d+:\d+\]), (0x[0-9a-f]+|\d+)$", t)
    if m:   # gfx11 has no s_load_b96: b64 + b32
        a, off = int(m.group(1)), int(m.group(4), 0)
        return f"s_load_b64 s[{a}:{a+1}], {m.group(3)}, {hex(off)}\ns_load_b32 s{a+2}, {m.group(3)}, {hex(off+8)}"
    if t.startswith("v_dual_") and " :: " in t:       # VOPD pair -> two VOP2 (see R4_V_DUAL_* in kernels/gfx1151)
        halves = [h.strip() for h in t.split(" :: ")]
        out = []
        for h in halves:
            mn, _, rest = h.partition(" ")
            out.append(f"v_{mn[len('v_dual_'):]}_e32 {rest}")
        return "\n".join(out)
    m = re.match(r"^(global_(?:load|store)_\w+) (.*?), s\[(\d+):(\d+)\] offset:(-?\d+)$", t)
    if m and not (-4096 <= int(m.group(5)) <= 4095):   # rebased through s[100:101] (R35_REBASE)
        off = int(m.group(5)) & 0xFFFFFFFF
        return (f"s_add_u32 s100, s{m.group(3)}, {hex(off)}\ns_addc_u32 s101, s{m.group(4)}, 0\n"
                f"{m.group(1)} {m.group(2)}, s[100:101]")
    if re.search(r"\bttmp9\b", t):                       # workgroup id lives in s2 on gfx11.5
        t = re.sub(r"\bttmp9\b", "s2", t)
        if t == "s_mov_b32 s2, s2":
            return ""
        return t
    if t.startswith("s_barrier_signal"):
        return "s_barrier"
    if t.startswith("s_barrier_wait"):
        return ""
    for pat, rep in _REN:
        t = re.sub(pat, rep, t)
    return t


_BR = re.compile(r"^(s_branch|s_cbranch_\w+) (-?\d+|0x[0-9a-f]+)$")


def swap_wgid_decode(insns):
    """gfx1201 `s_lshr s2,ttmp9,N ; s_and s3,ttmp9,M`  ->  gfx1151 order `and ; lshr` (s2 is the workgroup id
    there, so it must be read before it is overwritten).  insns: [(off, text, size)]."""
    out = list(insns)
    for i in range(len(out) - 1):
        a, b = out[i][1], out[i + 1][1]
        if re.match(r"^s_lshr_b32 s2, ttmp9, \d+$", a) and re.match(r"^s_and_b32 s3, ttmp9, \d+$", b):
            (oa, ta, za), (ob, tb, zb) = out[i], out[i + 1]
            out[i], out[i + 1] = (oa, tb, zb), (oa + zb, ta, za)
    return out


def stream_to_text(insns, translate: bool):
    """[(off, text, size)] -> list of normalized texts with branch targets as instruction indices."""
    if translate:
        insns = swap_wgid_decode(insns)
        tmp = []
        for off, t, sz in insns:
            x = xlate_1201_to_1151(t)
            if x == "":
                continue
            for part in x.split("\n"):
                tmp.append((off, part, sz // len(x.split("\n"))))
        insns = tmp
    # gfx11 prints a zero SMEM offset as ", null" where gfx12 prints ", 0x0"
    insns = [(o, re.sub(r"^(s_load_b\d+ .*), null$", r"\1, 0x0", t), z) for o, t, z in insns]
    # branch targets: byte offset = off + 4 + 4*imm  -> instruction index
    index_of = {off: i for i, (off, _, _) in enumerate(insns)}
    out = []
    for off, t, sz in insns:
        m = _BR.match(t)
        if m:
            imm = int(m.group(2), 0)
            if imm >= 0x8000:
                imm -= 0x10000
            out.append(f"{m.group(1)} @{index_of.get(off + 4 + 4 * imm, 'X')}")
        else:
            out.append(t)
    return out
