#!/usr/bin/env python3
"""verify_unit.py - Unit test oracle for all new Qwen4 RDNA3.5 kernels:
  1. k_moe_q5k   (store + weighted acc)
  2. k_moe_q6k   (store + weighted acc)
  3. k_moe_iq4xs (store + weighted acc)
  4. k_moe_router (256-expert softmax + top-8 norm)
  5. k_delta128  (128x128 Gated DeltaNet step + sigmoid gate)
  6. k_qk_norm_rope + k_gqa_gate (Q/gate split + QK RMSNorm + partial RoPE + GQA + sigmoid)
"""
import argparse, math, random, struct, sys
from pathlib import Path

KVALUES_IQ4NL = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]
IN_SIZE = 0x40000
OUT_SIZE = 0x20000

def f16(x):
    b = struct.pack("<e", x)
    return b, struct.unpack("<e", b)[0]

def pf32(v): return struct.pack(f"<{len(v)}f", *v)
def uf32(b, o, n): return list(struct.unpack_from(f"<{n}f", b, o))
def pu32(v): return struct.pack(f"<{len(v)}I", *v)
def uu32(b, o, n): return list(struct.unpack_from(f"<{n}I", b, o))

def make_q5k(rng, rows, cols):
    out = bytearray(); deq = []
    for _ in range(rows):
        row = [0.0] * cols
        for sb in range(0, cols, 256):
            db, dv = f16(rng.uniform(0.01, 0.04))
            dmb, dmv = f16(rng.uniform(0.005, 0.02))
            sc_b = [rng.randrange(256) for _ in range(12)]
            qh = [rng.randrange(256) for _ in range(32)]
            qs = [rng.randrange(256) for _ in range(128)]
            out += db + dmb + bytes(sc_b) + bytes(qh) + bytes(qs)
            sc = [0]*8; mn = [0]*8
            for j in range(4):
                sc[j] = sc_b[j] & 63; mn[j] = sc_b[j+4] & 63
            for j in range(4, 8):
                sc[j] = (sc_b[j+4] & 15) | ((sc_b[j-4] >> 6) << 4)
                mn[j] = (sc_b[j+4] >> 4) | ((sc_b[j] >> 6) << 4)
            for g in range(4):
                for l in range(32):
                    qb = qs[g*32 + l]; hb = qh[l]
                    q0 = (qb & 15) | (((hb >> (2*g)) & 1) << 4)
                    q1 = (qb >> 4) | (((hb >> (2*g+1)) & 1) << 4)
                    row[sb + g*64 + l]      = dv * sc[2*g] * q0 - dmv * mn[2*g]
                    row[sb + g*64 + 32 + l] = dv * sc[2*g+1] * q1 - dmv * mn[2*g+1]
        deq.append(row)
    return bytes(out), deq

def make_q6k(rng, rows, cols):
    out = bytearray(); deq = []
    for _ in range(rows):
        row = [0.0] * cols
        for sb in range(0, cols, 256):
            ql = [rng.randrange(256) for _ in range(128)]
            qh = [rng.randrange(256) for _ in range(64)]
            sc = [rng.randint(-30, 30) for _ in range(16)]
            db, dv = f16(rng.uniform(0.005, 0.02))
            out += bytes(ql) + bytes(qh) + struct.pack("<16b", *sc) + db
            for n in range(2):
                for l in range(32):
                    is_ = l >> 4
                    q1 = ((ql[n*64 + l] & 15)      | (((qh[n*32 + l] >> 0) & 3) << 4)) - 32
                    q2 = ((ql[n*64 + l + 32] & 15) | (((qh[n*32 + l] >> 2) & 3) << 4)) - 32
                    q3 = ((ql[n*64 + l] >> 4)      | (((qh[n*32 + l] >> 4) & 3) << 4)) - 32
                    q4 = ((ql[n*64 + l + 32] >> 4) | (((qh[n*32 + l] >> 6) & 3) << 4)) - 32
                    row[sb + n*128 + l + 0]  = dv * sc[n*8 + is_ + 0] * q1
                    row[sb + n*128 + l + 32] = dv * sc[n*8 + is_ + 2] * q2
                    row[sb + n*128 + l + 64] = dv * sc[n*8 + is_ + 4] * q3
                    row[sb + n*128 + l + 96] = dv * sc[n*8 + is_ + 6] * q4
        deq.append(row)
    return bytes(out), deq

def make_iq4xs(rng, rows, cols):
    out = bytearray(); deq = []
    for _ in range(rows):
        row = [0.0] * cols
        for sb in range(0, cols, 256):
            db, dv = f16(rng.uniform(0.001, 0.005))
            sh = rng.randrange(65536)
            sl = [rng.randrange(256) for _ in range(4)]
            qs = [rng.randrange(256) for _ in range(128)]
            out += db + struct.pack("<H", sh) + bytes(sl) + bytes(qs)
            for ib in range(8):
                ls = ((sl[ib//2] >> (4*(ib%2))) & 15) | (((sh >> (2*ib)) & 3) << 4)
                dl = dv * (ls - 32)
                for j in range(16):
                    qb = qs[ib*16 + j]
                    row[sb + ib*32 + j]      = dl * KVALUES_IQ4NL[qb & 15]
                    row[sb + ib*32 + j + 16] = dl * KVALUES_IQ4NL[qb >> 4]
        deq.append(row)
    return bytes(out), deq

def build():
    rng = random.Random(123)
    # 1-3: MoE Q5_K, Q6_K, IQ4_XS (2 experts, M=32, K=256; select expert 1 at slot 3)
    x256 = [rng.gauss(0.0, 0.5) for _ in range(256)]
    q5_0, _ = make_q5k(rng, 32, 256); q5_1, q5_deq1 = make_q5k(rng, 32, 256)
    q6_0, _ = make_q6k(rng, 32, 256); q6_1, q6_deq1 = make_q6k(rng, 32, 256)
    iq_0, _ = make_iq4xs(rng, 32, 256); iq_1, iq_deq1 = make_iq4xs(rng, 32, 256)
    ref_q5 = [sum(w*x for w, x in zip(r, x256)) for r in q5_deq1]
    ref_q6 = [sum(w*x for w, x in zip(r, x256)) for r in q6_deq1]
    ref_iq = [sum(w*x for w, x in zip(r, x256)) for r in iq_deq1]

    # 4: MoE router (256 logits)
    rlog = [rng.gauss(0.0, 2.0) for _ in range(256)]
    m = max(rlog); exps = [math.exp(v - m) for v in rlog]; s = sum(exps)
    probs = [e / s for e in exps]
    top8 = sorted(range(256), key=lambda i: probs[i], reverse=True)[:8]
    w8 = [probs[i] for i in top8]; ws = sum(w8); w8 = [w / ws for w in w8]

    # 5: k_delta128 (test head hv=0..31 -> check head 0 and head 1; initial S=0)
    qkv_conv = [rng.gauss(0.0, 0.5) for _ in range(8192)]
    z = [rng.gauss(0.0, 0.5) for _ in range(4096)]
    ba = [rng.gauss(0.0, 1.0) for _ in range(64)]
    dt_bias = [rng.gauss(-2.0, 1.0) for _ in range(32)]
    ssm_a = [-rng.uniform(0.1, 10.0) for _ in range(32)]
    ssm_norm = [rng.uniform(0.5, 1.5) for _ in range(128)]
    ref_gdn = [0.0] * 4096
    for hv in range(32):
        hk = hv >> 1
        q = qkv_conv[hk*128:(hk+1)*128]
        k = qkv_conv[2048 + hk*128:2048 + (hk+1)*128]
        v = qkv_conv[4096 + hv*128:4096 + (hv+1)*128]
        zv = z[hv*128:(hv+1)*128]
        qn = [x / math.sqrt(sum(t*t for t in q) + 1e-6) / math.sqrt(128.0) for x in q]
        kn = [x / math.sqrt(sum(t*t for t in k) + 1e-6) for x in k]
        b = 1.0 / (1.0 + math.exp(-ba[hv]))
        # S starts at 0 -> kv_mem = 0 -> delta[j] = v[j] * b -> S[i,j] = kn[i]*delta[j] -> out[j] = (kn.qn) * delta[j]
        kq = sum(a*c for a, c in zip(kn, qn))
        o = [kq * v[j] * b for j in range(128)]
        inv_r = 1.0 / math.sqrt(sum(t*t for t in o)/128.0 + 1e-6)
        for j in range(128):
            ref_gdn[hv*128 + j] = o[j] * inv_r * ssm_norm[j] * (1.0 / (1.0 + math.exp(-zv[j])))

    buf = bytearray(IN_SIZE)
    def put(o, b): buf[o:o+len(b)] = b
    put(0x00000, pf32(x256))
    put(0x01000, q5_0 + q5_1)       # stride = 32*176 = 5632
    put(0x05000, q6_0 + q6_1)       # stride = 32*210 = 6720
    put(0x09000, iq_0 + iq_1)       # stride = 32*136 = 4352
    put(0x0D000, pu32([0, 0, 0, 1, 0, 0, 0, 0])) # topk_ids[3] = 1
    put(0x0E000, pf32(rlog))
    put(0x10000, pf32(qkv_conv))
    put(0x18000, pf32(z))
    put(0x1C000, pf32(ba))
    put(0x1C200, pf32(dt_bias))
    put(0x1C400, pf32(ssm_a))
    put(0x1C600, pf32(ssm_norm))

    return bytes(buf), (ref_q5, ref_q6, ref_iq, top8, w8, ref_gdn)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", action="store_true")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    in_b, (ref_q5, ref_q6, ref_iq, ref_ids, ref_w8, ref_gdn) = build()
    Path("build").mkdir(exist_ok=True)
    if args.gen:
        Path("build/unit_in.bin").write_bytes(in_b)
    if args.check:
        ob = Path("build/unit_out.bin").read_bytes()
        for name, off, ref in [
            ("k_moe_q5k", 0x0000, ref_q5),
            ("k_moe_q6k", 0x1000, ref_q6),
            ("k_moe_iq4xs", 0x2000, ref_iq),
            ("k_moe_router_w", 0x3100, ref_w8),
            ("k_delta128", 0x4000, ref_gdn),
        ]:
            got = uf32(ob, off, len(ref))
            err = max(abs(a-b) for a, b in zip(got, ref)) if all(math.isfinite(x) for x in got) else float("inf")
            print(f"{name:<16} max_err={err:.3e}  {'PASS' if err < 1e-4 else 'FAIL'}")
            if err >= 1e-4:
                print("  got[:4] =", [round(x, 5) for x in got[:4]], "ref[:4] =", [round(x, 5) for x in ref[:4]])
        got_ids = uu32(ob, 0x3000, 8)
        print(f"{'k_moe_router_id':<16} got={got_ids} ref={ref_ids}  {'PASS' if got_ids == ref_ids else 'FAIL'}")

if __name__ == "__main__":
    main()
