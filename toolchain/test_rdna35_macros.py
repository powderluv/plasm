#!/usr/bin/env python3
"""test_rdna35_macros.py - check rdna35_gfx1151.inc against rdna4_gfx12.inc.

For every R4_* macro (and the exl3 / per-kernel helper macros listed in SPECS)
random operands are generated, the same invocations are assembled with the
gfx1201 include and the gfx1151 include, both are disassembled with llvm-objdump
and the gfx1151 stream must equal the translated gfx1201 stream.

    python3 toolchain/test_rdna35_macros.py [--seed N] [--n 12]
"""
import argparse
import os
import random
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rdna_port as rp  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
INC12 = os.path.join(HERE, "rdna4_gfx12.inc")
INC11 = os.path.join(HERE, "rdna35_gfx1151.inc")
EXL12 = os.path.join(HERE, "..", "kernels", "gfx1201", "qwen4-exl3", "kernels")
EXL11 = os.path.join(HERE, "..", "kernels", "gfx1151", "qwen4-exl3", "kernels")

# operand kinds ---------------------------------------------------------------
def gen(kind, r):
    if kind == "V":      return str(r.randrange(0, 120))
    if kind == "V2":     return str(r.randrange(0, 120, 2))
    if kind == "V4":     return str(r.randrange(0, 120, 4))
    if kind == "V8":     return str(r.randrange(0, 120, 8))
    if kind == "S":      return str(r.randrange(0, 96))
    if kind == "S2":     return str(r.randrange(0, 96, 2))
    if kind == "S4":     return str(r.randrange(0, 96, 4))
    if kind == "S8":     return str(r.randrange(0, 96, 8))
    if kind == "SRC":    # 9-bit source operand
        c = r.randrange(6)
        return [f"R_VSRC({r.randrange(120)})", str(r.randrange(96)), f"R_IMM({r.randrange(65)})",
                f"R_NEG({r.randrange(1, 17)})", r.choice(["R_F05", "R_F1", "R_F2", "R_FN1", "R_F4"]),
                "S_VCC_LO"][c]
    if kind == "SRCNL":  # 9-bit source without 'literal-dangerous' forms
        return f"R_VSRC({r.randrange(120)})"
    if kind == "SSRC":   # 8-bit scalar source
        return [str(r.randrange(96)), f"R_IMM({r.randrange(65)})", f"R_NEG({r.randrange(1, 17)})", "S_VCC_LO", "S_EXEC_LO"][r.randrange(5)]
    if kind == "LBL":    return ".t"
    if kind == "IMM":    return hex(r.choice([0, 1, 0xFF, 0x1000, 0x3F800000, 0xDEADBEEF, 12345678]))
    if kind == "OFF16":  return str(r.randrange(0, 65536, 4))
    if kind == "OFF24":  return str(r.randrange(0, 1 << 20, 4))
    if kind == "GOFF":   return str(r.randrange(-4096, 4096))
    if kind == "DPP":    return r.choice(["0x00B1", "0x004E", "0x0164", "0x0168", "0x0141", "0x0101", "0x0111"])
    if kind == "WAIT":   return str(r.randrange(0, 8))
    if kind == "WAIT0":  return "0"
    if kind == "NOP":    return str(r.randrange(0, 16))
    if kind == "SHIFT":  return "R_IMM(%d)" % r.randrange(1, 32)
    raise KeyError(kind)


# name -> operand kinds (macros defined in rdna4_gfx12.inc) ------------------------
COMMON = {
    "R4_S_NOP": ["NOP"], "R4_S_ENDPGM": [],
    "R4_S_WAIT_LOADCNT": ["WAIT"], "R4_S_WAIT_STORECNT": ["WAIT"], "R4_S_WAIT_DSCNT": ["WAIT"],
    "R4_S_WAIT_KMCNT": ["WAIT"], "R4_S_WAIT_LOADCNT_DSCNT": ["WAIT"], "R4_S_BARRIER": [],
    "R4_S_BRANCH": ["LBL"], "R4_S_CBRANCH_SCC0": ["LBL"], "R4_S_CBRANCH_SCC1": ["LBL"],
    "R4_S_CBRANCH_VCCZ": ["LBL"], "R4_S_CBRANCH_VCCNZ": ["LBL"], "R4_S_CBRANCH_EXECZ": ["LBL"],
    "R4_S_CBRANCH_EXECNZ": ["LBL"],
    "R4_S_MOV_B32": ["S", "SSRC"], "R4_S_MOV_B32_LIT": ["S", "IMM"], "R4_S_AND_SAVEEXEC_B32": ["S", "SSRC"],
    "R4_S_ADD_CO_U32": ["S", "SSRC", "SSRC"], "R4_S_SUB_CO_U32": ["S", "SSRC", "SSRC"],
    "R4_S_ADD_CO_CI_U32": ["S", "SSRC", "SSRC"], "R4_S_LSHL_B32": ["S", "SSRC", "SSRC"],
    "R4_S_LSHR_B32": ["S", "SSRC", "SSRC"], "R4_S_AND_B32": ["S", "SSRC", "SSRC"],
    "R4_S_OR_B32": ["S", "SSRC", "SSRC"], "R4_S_XOR_B32": ["S", "SSRC", "SSRC"],
    "R4_S_AND_NOT1_B32": ["S", "SSRC", "SSRC"], "R4_S_MUL_I32": ["S", "SSRC", "SSRC"],
    "R4_S_CMP_EQ_U32": ["SSRC", "SSRC"], "R4_S_CMP_GE_U32": ["SSRC", "SSRC"], "R4_S_CMP_LT_U32": ["SSRC", "SSRC"],
    "R4_S_LOAD_B32": ["S", "S2", "OFF24"], "R4_S_LOAD_B64": ["S2", "S2", "OFF24"],
    "R4_S_LOAD_B96": ["S4", "S2", "OFF24"], "R4_S_LOAD_B128": ["S4", "S2", "OFF24"],
    "R4_S_LOAD_B256": ["S8", "S2", "OFF24"],
    "R4_V_MOV_B32_E32": ["V", "SRC"], "R4_V_MOV_B32_LIT": ["V", "IMM"], "R4_V_READFIRSTLANE_B32": ["S", "V"],
    "R4_V_CVT_F32_I32_E32": ["V", "SRC"], "R4_V_CVT_F32_U32_E32": ["V", "SRC"], "R4_V_CVT_F32_F16_E32": ["V", "SRC"],
    "R4_V_EXP_F32_E32": ["V", "SRC"], "R4_V_LOG_F32_E32": ["V", "SRC"], "R4_V_RCP_F32_E32": ["V", "SRC"],
    "R4_V_RSQ_F32_E32": ["V", "SRC"], "R4_V_SIN_F32_E32": ["V", "SRC"], "R4_V_COS_F32_E32": ["V", "SRC"],
    "R4_V_CNDMASK_B32_E32": ["V", "SRC", "V"], "R4_V_ADD_F32_E32": ["V", "SRC", "V"],
    "R4_V_ADD_F32_LIT": ["V", "IMM", "V"], "R4_V_SUB_F32_E32": ["V", "SRC", "V"], "R4_V_SUBREV_F32_E32": ["V", "SRC", "V"],
    "R4_V_MUL_F32_E32": ["V", "SRC", "V"], "R4_V_MUL_F32_LIT": ["V", "IMM", "V"],
    "R4_V_MIN_NUM_F32_E32": ["V", "SRC", "V"], "R4_V_MAX_NUM_F32_E32": ["V", "SRC", "V"],
    "R4_V_LSHLREV_B32_E32": ["V", "SRC", "V"], "R4_V_LSHRREV_B32_E32": ["V", "SRC", "V"],
    "R4_V_ASHRREV_I32_E32": ["V", "SRC", "V"], "R4_V_AND_B32_E32": ["V", "SRC", "V"],
    "R4_V_OR_B32_E32": ["V", "SRC", "V"], "R4_V_XOR_B32_E32": ["V", "SRC", "V"],
    "R4_V_ADD_NC_U32_E32": ["V", "SRC", "V"], "R4_V_SUB_NC_U32_E32": ["V", "SRC", "V"],
    "R4_V_FMAC_F32_E32": ["V", "SRC", "V"],
    "R4_V_CMP_LT_F32_E32": ["SRC", "V"], "R4_V_CMP_GT_F32_E32": ["SRC", "V"], "R4_V_CMP_LT_U32_E32": ["SRC", "V"],
    "R4_V_CMP_EQ_U32_E32": ["SRC", "V"], "R4_V_CMP_LE_U32_E32": ["SRC", "V"], "R4_V_CMP_GT_U32_E32": ["SRC", "V"],
    "R4_V_CMP_NE_U32_E32": ["SRC", "V"], "R4_V_CMP_GE_U32_E32": ["SRC", "V"],
    "R4_V_MAD_U32_U24": ["V", "SRC", "SRC", "SRC"], "R4_V_BFE_U32": ["V", "SRC", "SRC", "SRC"],
    "R4_V_BFE_I32": ["V", "SRC", "SRC", "SRC"], "R4_V_FMA_F32": ["V", "SRC", "SRC", "SRC"],
    "R4_V_MUL_LO_U32": ["V", "SRC", "SRC"],
    "R4_DS_STORE_B32": ["V", "V", "OFF16"], "R4_DS_LOAD_B32": ["V", "V", "OFF16"], "R4_DS_BPERMUTE_B32": ["V", "V", "V"],
    "R4_V_DOT4_I32_I8": ["V", "SRC", "SRC", "SRC"], "R4_V_DOT4_I32_IU8": ["V", "SRC", "SRC", "SRC"],
    "R4_V_CVT_I32_F32_E32": ["V", "SRC"], "R4_V_RNDNE_F32_E32": ["V", "SRC"], "R4_V_PERM_B32": ["V", "SRC", "SRC", "SRC"],
    "R4_V_ADD_F32_DPP": ["V", "V", "V", "DPP"], "R4_WAVE32_SUM_F32": ["V", "V"],
    "R4_GLOBAL_LOAD_U8": ["V", "V", "S2", "GOFF"], "R4_GLOBAL_LOAD_I8": ["V", "V", "S2", "GOFF"],
    "R4_GLOBAL_LOAD_U16": ["V", "V", "S2", "GOFF"], "R4_GLOBAL_LOAD_B32": ["V", "V", "S2", "GOFF"],
    "R4_GLOBAL_LOAD_B64": ["V2", "V", "S2", "GOFF"], "R4_GLOBAL_LOAD_B128": ["V4", "V", "S2", "GOFF"],
    "R4_GLOBAL_STORE_B32": ["V", "V", "S2", "GOFF"],
}
# exl3_isa.inc macros (the gfx1151 copy of exl3_isa.inc is built by tools/port_gfx1151.py)
EXL3 = {
    "R4_V_ALIGNBIT_B32": ["V", "SRC", "SRC", "SRC"], "R4_V_SAD_U8": ["V", "SRC", "SRC", "SRC"],
    "R4_V_SAD_HI_U8": ["V", "SRC", "SRC", "SRC"], "R4_V_PK_FMA_F16": ["V", "SRC", "SRC", "SRC"],
    "R4_V_DOT2_F32_F16": ["V", "SRC", "SRC", "SRC"], "R4_V_MOV_B32_DPP": ["V", "V", "DPP"],
    "R4_V_CVT_F16_F32_E32": ["V", "SRC"], "R4_V_CVT_PK_RTZ_F16_F32_E32": ["V", "SRC", "V"],
    "R4_DS_STORE_B64": ["V", "V2", "OFF16"], "R4_DS_LOAD_B64": ["V2", "V", "OFF16"],
    "R4_GLOBAL_STORE_B64": ["V", "V2", "S2", "GOFF"], "R4_GLOBAL_STORE_B128": ["V", "V4", "S2", "GOFF"],
    "R4_S_MUL_HI_U32": ["S", "SSRC", "SSRC"], "R4_S_BITCMP1_B32": ["SSRC", "SSRC"],
    "R4_S_CTZ_I32_B32": ["S", "SSRC"], "R4_V_MUL_U32_U24_E32": ["V", "SRC", "V"],
    "R4_V_LSHL_OR_B32": ["V", "SRC", "SRC", "SRC"], # R4_V_PK_ADD_F16 is unused and its gfx1201 encoding (src2 field 0x80) is rejected by LLVM on both targets

    "R4_DS_LOAD_B128": ["V4", "V", "OFF16"], "R4_V_MAX_NUM_F32_DPP": ["V", "V", "V", "DPP"],
}


def build(inc, extra_inc, lines, tmpdir, tag):
    src = os.path.join(tmpdir, f"t_{tag}.asm")
    with open(src, "w") as f:
        f.write("bits 64\n")
        f.write(f'%include "{inc}"\n')
        if extra_inc:
            f.write(f'%include "{extra_inc}"\n')
        f.write(".t:\n")
        for ln in lines:
            f.write(ln + "\n")
        f.write(".u:\n    R4_S_ENDPGM\n")
    out = os.path.join(tmpdir, f"t_{tag}.bin")
    r = subprocess.run(["nasm", "-f", "bin", "-I", os.path.dirname(inc) + "/", src, "-o", out],
                       capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stderr.strip().splitlines()[0] if r.stderr else "nasm failed")
    return open(out, "rb").read()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--n", type=int, default=12, help="random invocations per macro")
    ap.add_argument("--only", help="substring filter on macro name")
    args = ap.parse_args()
    rnd = random.Random(args.seed)
    exl12 = os.path.join(EXL12, "exl3_isa.inc")
    exl11 = os.path.join(EXL11, "exl3_isa.inc")
    have_exl11 = os.path.exists(exl11)
    bad = 0
    total = 0
    with tempfile.TemporaryDirectory() as td:
        groups = [("core", COMMON, None, None)]
        if have_exl11:
            groups.append(("exl3", EXL3, exl12, exl11))
        for gname, specs, e12, e11 in groups:
            for name, kinds in specs.items():
                if args.only and args.only not in name:
                    continue
                lines = []
                for _ in range(args.n):
                    a = ", ".join(gen(k, rnd) for k in kinds)
                    lines.append(f"    {name} {a}" if kinds else f"    {name}")
                total += 1
                try:
                    b12 = build(INC12, e12, lines, td, "12")
                    b11 = build(INC11, e11, lines, td, "11")
                except RuntimeError as e:
                    print(f"FAIL {name}: nasm: {e}")
                    bad += 1
                    continue
                d12 = rp.stream_to_text(rp.disasm(b12, "gfx1201"), True)
                d11 = rp.stream_to_text(rp.disasm(b11, "gfx1151"), False)
                if d12 != d11:
                    bad += 1
                    print(f"FAIL {name}")
                    for i, (x, y) in enumerate(zip(d12, d11)):
                        if x != y:
                            print(f"   [{i}] from-gfx1201: {x}\n       gfx1151 build: {y}\n       src: {lines[min(i, len(lines)-1)].strip()}")
                            break
                    else:
                        print(f"   length {len(d12)} vs {len(d11)}")
    print(f"{total - bad}/{total} macros match")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
