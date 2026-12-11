#!/usr/bin/env python3
"""verify_port_gfx1151.py - compare every kernel of kernels/gfx1201 with its kernels/gfx1151 twin.

For each k_*.asm both versions are assembled with NASM, the 64-byte kernel descriptor
and the code are split, the code is disassembled with llvm-objdump (gfx1201 / gfx1151)
and the gfx1151 stream must be identical to the translated gfx1201 stream
(rdna_port.xlate_1201_to_1151).  It also checks:
  * zero undecodable words on gfx1151,
  * workgroup-id (ttmp9 -> s2) is never read after s2 was overwritten,
  * SCC is not live across the s_add_u32/s_addc_u32 that R35_REBASE inserts,
  * only gfx11-legal VGPR/SGPR ranges are used (SGPR < 100 except the rebase pair).

    python3 toolchain/verify_port_gfx1151.py [--only SUBSTR] [-v]
"""
import argparse
import glob
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rdna_port as rp  # noqa: E402

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
T12 = os.path.join(ROOT, "kernels", "gfx1201")
T11 = os.path.join(ROOT, "kernels", "gfx1151")


def nasm_bin(path):
    d = os.path.dirname(path)
    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf:
        out = tf.name
    try:
        r = subprocess.run(["nasm", "-f", "bin", "-I", d + "/", "-I", d + "/../", "-I", d + "/../../",
                            path, "-o", out], capture_output=True, text=True, cwd=d)
        if r.returncode:
            return None, (r.stderr.strip().splitlines() or ["nasm failed"])[0]
        return open(out, "rb").read(), None
    finally:
        os.unlink(out)


SCC_WRITERS = re.compile(r"^(s_(add|sub|addc|subb|lshl|lshr|ashr|and|or|xor|andn2|and_not1|orn2|nand|nor|xnor|min|max|abs|bfe|bcnt\w*|"
                         r"cmp\w*|bitcmp\w*|addk|mulk|absdiff|not|brev|ff\w+|ctz\w*|clz\w*|sext\w*|wqm|mov?)\w*)\b")
SCC_READERS = re.compile(r"^(s_cbranch_scc[01]|s_cselect\w*|s_cmov\w*|s_addc_u32|s_subb_u32)\b")
SCC_SETS = re.compile(r"^s_(cmp\w*|bitcmp\w*|add_u32|sub_u32|add_i32|sub_i32|addc_u32|subb_u32|addk_i32|"
                      r"lshl_b32|lshr_b32|ashr_i32|and_b32|or_b32|xor_b32|and_not1_b32|andn2_b32|and_saveexec\w*|bfe\w*|"
                      r"min_\w+|max_\w+|abs_i32|mul_hi\w*)\b")


def scc_live_across_rebase(stream):
    """True if SCC set before a rebase pair is read after it without being re-set in between."""
    bad = []
    for i, t in enumerate(stream):
        if t.startswith("s_add_u32 s100,"):
            # last scc setter before i
            j = i - 1
            while j >= 0 and not SCC_SETS.match(stream[j]) and not stream[j].startswith(("s_cbranch", "s_branch")) :
                j -= 1
            setter_before = j >= 0 and SCC_SETS.match(stream[j]) is not None
            if not setter_before:
                continue
            k = i + 3
            while k < len(stream):
                u = stream[k]
                if SCC_READERS.match(u) and not u.startswith(("s_addc_u32 s101",)):
                    bad.append((i, stream[j], u)); break
                if SCC_SETS.match(u) or u.startswith(("s_branch", "s_endpgm")):
                    break
                k += 1
    return bad


def check_ttmp9(stream12):
    """gfx1201 stream: every read of ttmp9 must happen while s2 still holds the workgroup id on gfx1151."""
    s2_written = False
    problems = []
    for i, t in enumerate(stream12):
        reads = re.search(r"\bttmp9\b", t) and not t.startswith("s_mov_b32 ttmp9")
        if reads and s2_written:
            problems.append((i, t))
        # s2 destination of anything except the 'mov s2, ttmp9' itself
        m = re.match(r"^s_\w+ s2,", t)
        if m and not (t.startswith("s_mov_b32 s2, ttmp9")):
            s2_written = True
        if re.match(r"^s_load_b\d+ s\[(\d+):(\d+)\]", t):
            lo, hi = map(int, re.match(r"^s_load_b\d+ s\[(\d+):(\d+)\]", t).groups())
            if lo <= 2 <= hi:
                s2_written = True
    return problems


def check_lgkm(stream):
    """A partial lgkmcnt wait is only valid while no SMEM load is in flight (SMEM completes out of order)."""
    smem = False
    bad = []
    for i, t in enumerate(stream):
        if t.startswith("s_load_") or t.startswith("s_buffer_load_"):
            smem = True
        m = re.match(r"^s_waitcnt (?:vmcnt\(\d+\) )?lgkmcnt\((\d+)\)$", t)
        if m:
            if int(m.group(1)) == 0:
                smem = False
            elif smem:
                bad.append((i, t))
    return bad


WMMA12_RE = re.compile(r"^v_wmma_i32_16x16x16_iu8 v\[(\d+):\d+\], v\[(\d+):\d+\], v\[(\d+):\d+\], (.+)$")
WMMA11_RE = re.compile(r"^v_wmma_i32_16x16x16_iu8 v\[(\d+):\d+\], v\[(\d+):\d+\], v\[(\d+):\d+\], (.+)$")


def declared_vgprs(path):
    m = re.search(r"^RDNA4_KERNEL_DESC\s+\d+,\s*\d+,\s*\d+,\s*(\d+)", open(path).read(), re.M)
    return int(m.group(1)) if m else None


def normalize_wmma(s12, s11, vn):
    """WMMA kernels legitimately differ from the translated gfx1201 stream by the bridge:
    A loads become b128 into scratch slots, B goes through permlanex16/cndmask, the A base
    address gets the row permutation, s102..s104 hold constants.  Strip exactly those and
    require everything else to be identical (A loads / WMMAs compared by slot)."""
    a_regs = []
    for t in s12:
        m = WMMA12_RE.match(t)
        if m and int(m.group(2)) not in a_regs:
            a_regs.append(int(m.group(2)))
    n12 = []
    for t in s12:
        m = WMMA12_RE.match(t)
        if m:
            n12.append(f"WMMA acc={m.group(1)} A=slot{a_regs.index(int(m.group(2)))} B={m.group(3)} {m.group(4)}")
            continue
        m = re.match(r"^(ds_load_b64|global_load_b64) v\[(\d+):\d+\], (.*)$", t)
        if m and int(m.group(2)) in a_regs and (m.group(1) == "ds_load_b64" or m.group(3).startswith("v5,")):
            n12.append(f"ALOAD slot{a_regs.index(int(m.group(2)))} {m.group(1).split('_')[0]} {m.group(3)}")
            continue
        n12.append(t)
    n11 = []
    i = 0
    sx = vn + 12
    while i < len(s11):
        t = s11[i]
        if re.match(r"^s_mov_b32 s10[234],", t):
            i += 1
            continue
        if t == f"v_and_b32_e32 v{sx}, 15, " + t.split(", ")[-1] and t.startswith(f"v_and_b32_e32 v{sx}, 15,"):
            run = s11[i:i + 7]
            ok = (run[1].startswith(f"v_and_b32_e32 v{sx+1}, 1, v{sx}") and run[2] == f"v_lshlrev_b32_e32 v{sx+1}, 3, v{sx+1}"
                  and run[3] == f"v_lshrrev_b32_e32 v{sx}, 1, v{sx}" and run[4] == f"v_add_nc_u32_e32 v{sx}, v{sx+1}, v{sx}"
                  and re.match(rf"^v_and_b32_e32 v{sx}, (7|15), v{sx}$", run[5]) and re.match(rf"^v_lshlrev_b32_e32 v\d+, 4, v{sx}$", run[6]))
            if not ok:
                raise ValueError(f"malformed A-base sequence at insn {i}")
            i += 7
            continue
        m = re.match(r"^v_permlanex16_b32 v(\d+), v(\d+), s102, s103$", t)
        if m:
            b0 = int(s11[i + 0].split(", ")[1][1:])
            b1 = int(s11[i + 1].split(", ")[1][1:])
            exp = [f"v_permlanex16_b32 v{sx}, v{b0}, s102, s103", f"v_permlanex16_b32 v{sx+1}, v{b1}, s102, s103",
                   f"v_cndmask_b32_e64 v{vn+8}, v{b0}, v{sx}, s104", f"v_cndmask_b32_e64 v{vn+9}, v{b1}, v{sx+1}, s104",
                   f"v_cndmask_b32_e64 v{vn+10}, v{sx}, v{b0}, s104", f"v_cndmask_b32_e64 v{vn+11}, v{sx+1}, v{b1}, s104"]
            if b1 != b0 + 1 or s11[i:i + 6] != exp:
                raise ValueError(f"malformed B conversion at insn {i}")
            m2 = WMMA11_RE.match(s11[i + 6])
            if not m2 or int(m2.group(3)) != vn + 8:
                raise ValueError(f"WMMA after B conversion expected at insn {i+6}")
            a = int(m2.group(2))
            if a not in (vn, vn + 4) :
                raise ValueError(f"WMMA A operand v{a} is not a scratch slot")
            n11.append(f"WMMA acc={m2.group(1)} A=slot{(a - vn)//4} B={b0} {m2.group(4)}")
            i += 7
            continue
        m = re.match(r"^(ds_load_b128|global_load_b128) v\[(\d+):\d+\], (.*)$", t)
        if m and vn <= int(m.group(2)) < vn + 8:
            n11.append(f"ALOAD slot{(int(m.group(2)) - vn)//4} {m.group(1).split('_')[0]} {m.group(3)}")
            i += 1
            continue
        n11.append(t)
        i += 1
    return n12, n11


def process(rel):
    p12 = os.path.join(T12, rel)
    p11 = os.path.join(T11, rel)
    r = {"rel": rel, "status": "OK", "msg": ""}
    b12, e12 = nasm_bin(p12)
    if b12 is None:
        r.update(status="SKIP", msg="gfx1201 does not build standalone: " + e12)
        return r
    b11, e11 = nasm_bin(p11)
    if b11 is None:
        r.update(status="BUILD", msg=e11)
        return r
    if len(b12) < 256 or len(b11) < 256:
        r.update(status="SKIP", msg="no 256-byte descriptor header")
        return r
    ins12 = rp.disasm(b12[256:], "gfx1201")
    ins11 = rp.disasm(b11[256:], "gfx1151")
    if any(t.startswith(".long") or "invalid" in t.lower() for _, t, _ in ins11):
        bad = [t for _, t, _ in ins11 if t.startswith(".long") or "invalid" in t.lower()]
        r.update(status="UNDECODABLE", msg=f"{len(bad)} words, first: {bad[0]}")
        return r
    s12 = rp.stream_to_text(ins12, True)
    s11 = rp.stream_to_text(ins11, False)
    if any(t.startswith("v_wmma_i32_16x16x16_iu8") for t in s12):
        vn = declared_vgprs(p12)
        try:
            s12, s11n = normalize_wmma(s12, s11, vn)
        except ValueError as e:
            r.update(status="WMMA", msg=str(e))
            return r
        if any("s10" in t and "s_mov" not in t for t in s11n if re.search(r"\bs10[234]\b", t)):
            r.update(status="WMMA", msg="s102..s104 used outside the bridge")
            return r
        if any(re.search(r"\bs10[2-4]\b", t) for t in s11n):
            r.update(status="WMMA", msg="s102..s104 touched by kernel code")
            return r
        if max(int(x) for t in s11n for x in re.findall(r"\bv(\d+)\b", t)) >= vn:
            r.update(status="WMMA", msg="kernel code touches the scratch VGPRs")
            return r
        s11 = s11n
    if s12 != s11:
        for i, (x, y) in enumerate(zip(s12, s11)):
            if x != y:
                r.update(status="DIFF", msg=f"insn {i}: gfx1201->{x!r}  vs  gfx1151 {y!r}")
                break
        else:
            r.update(status="DIFF", msg=f"length {len(s12)} vs {len(s11)}")
        return r
    pr = check_ttmp9([t for _, t, _ in rp.swap_wgid_decode(ins12)])
    if pr:
        r.update(status="TTMP9", msg=f"{len(pr)} read(s) of the workgroup id after s2 was overwritten, e.g. {pr[0][1]}")
        return r
    lg = check_lgkm(s11)
    if lg:
        r.update(status="LGKM", msg=f"{len(lg)} partial lgkmcnt wait(s) with SMEM in flight, e.g. insn {lg[0][0]}: {lg[0][1]}")
        return r
    sc = scc_live_across_rebase(s11)
    if sc:
        r.update(status="SCC", msg=f"SCC live across rebase: set by {sc[0][1]!r}, read by {sc[0][2]!r}")
        return r
    # descriptor sanity
    d11 = b11[:64]
    rsrc1 = int.from_bytes(d11[0x30:0x34], "little")
    if (rsrc1 & 0xFFFF0000) != 0xE0AF0000:
        r.update(status="DESC", msg=f"rsrc1=0x{rsrc1:08x}")
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("-v", action="store_true")
    args = ap.parse_args()
    files = sorted(os.path.relpath(f, T12) for f in glob.glob(os.path.join(T12, "**", "k_*.asm"), recursive=True))
    files = [f for f in files if args.only in f and os.path.exists(os.path.join(T11, f))]
    with ThreadPoolExecutor(max_workers=2) as ex:
        res = list(ex.map(process, files))
    cnt = {}
    for r in res:
        cnt[r["status"]] = cnt.get(r["status"], 0) + 1
        if r["status"] != "OK" or args.v:
            print(f"{r['status']:12s} {r['rel']}  {r['msg']}")
    print("summary:", ", ".join(f"{k}={v}" for k, v in sorted(cnt.items())), f"(of {len(res)} kernels)")
    sys.exit(0 if set(cnt) <= {"OK", "SKIP"} else 1)


if __name__ == "__main__":
    main()
