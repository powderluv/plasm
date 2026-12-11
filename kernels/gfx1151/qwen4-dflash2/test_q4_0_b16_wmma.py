#!/usr/bin/env python3
"""test_q4_0_b16_wmma.py - generator + checker for the k_gemv_q4_0_b16_wmma hardware test.

  --gen    writes build_wmma_test/test_inputs.bin (Q4_0 weights [M,K] then Q8_1 activations [16,K])
  --check  compares build_wmma_test/test_outputs.bin with a float64 reference

Formats (as the kernel reads them):
  Q4_0 block (18 B): fp16 d_w, qs[16]; element i = low nibble of qs[i] (i<16), element i+16 = high nibble
  Q8_1 block (40 B): f32 d_x, f32 s_x (= d_x * sum(xq)), int8 xq[32]
  Y[t, m] = sum_blocks d_w * ( d_x * sum_i xq_i * q_i  -  8 * s_x )
"""
import argparse, math, os, random, struct, sys

M, K, T = 128, 512, 16
D = "build_wmma_test"


def gen(seed=7):
    rng = random.Random(seed)
    W, Wref = bytearray(), []
    for m in range(M):
        row = []
        for _ in range(K // 32):
            dw = struct.unpack("<e", struct.pack("<e", rng.uniform(0.01, 0.05)))[0]
            q = [rng.randrange(16) for _ in range(32)]
            qs = bytes((q[i] & 15) | ((q[i + 16] & 15) << 4) for i in range(16))
            W += struct.pack("<e", dw) + qs
            row.append((dw, q))
        Wref.append(row)
    X, Xref = bytearray(), []
    for t in range(T):
        row = []
        for _ in range(K // 32):
            xq = [rng.randrange(-127, 128) for _ in range(32)]
            dx = rng.uniform(0.005, 0.02)
            sx = dx * sum(xq)
            X += struct.pack("<ff", dx, sx) + struct.pack("<32b", *xq)
            row.append((dx, xq))
        Xref.append(row)
    os.makedirs(D, exist_ok=True)
    open(f"{D}/test_inputs.bin", "wb").write(bytes(W) + bytes(X))
    print(f"generated {D}/test_inputs.bin ({len(W) + len(X)} bytes)")
    return Wref, Xref


def ref(Wref, Xref):
    Y = [[0.0] * M for _ in range(T)]
    for t in range(T):
        for m in range(M):
            acc = 0.0
            for kb in range(K // 32):
                dw, q = Wref[m][kb]
                dx, xq = Xref[t][kb]
                dot = sum(a * b for a, b in zip(xq, q))
                acc += dw * (dx * dot - 8.0 * dx * sum(xq))
            Y[t][m] = acc
    return Y


def check():
    # regenerate the same data (deterministic) for the reference
    Wref, Xref = gen_data()
    Y = ref(Wref, Xref)
    raw = open(f"{D}/test_outputs.bin", "rb").read()
    got = struct.unpack(f"<{T * M}f", raw)
    worst, bad, nan = 0.0, 0, 0
    scale = max(abs(v) for r in Y for v in r)
    for t in range(T):
        for m in range(M):
            g, r = got[t * M + m], Y[t][m]
            if math.isnan(g):
                nan += 1
                continue
            err = abs(g - r) / (scale + 1e-30)
            worst = max(worst, err)
            if err > 1e-4:
                bad += 1
    print(f"max rel err (vs peak |Y|={scale:.4f}): {worst:.3e}   bad={bad}   unwritten/NaN={nan}")
    if bad or nan:
        # diagnostics: which tokens / rows are wrong
        badtok = sorted({t for t in range(T) for m in range(M)
                         if not math.isnan(got[t * M + m]) and abs(got[t * M + m] - Y[t][m]) / (scale + 1e-30) > 1e-4} |
                        {t for t in range(T) for m in range(M) if math.isnan(got[t * M + m])})
        print("wrong tokens:", badtok)
        for t in badtok[:3]:
            print(f"  t={t} first values got/ref:", [(round(got[t * M + m], 4), round(Y[t][m], 4)) for m in range(4)])
        print("*** FAIL ***")
        sys.exit(1)
    print("*** k_gemv_q4_0_b16_wmma VERIFIED PASS (16 tokens x 128 rows, K=512) ***")


def gen_data(seed=7):
    # same RNG stream as gen() without writing
    rng = random.Random(seed)
    Wref = []
    for m in range(M):
        row = []
        for _ in range(K // 32):
            dw = struct.unpack("<e", struct.pack("<e", rng.uniform(0.01, 0.05)))[0]
            q = [rng.randrange(16) for _ in range(32)]
            row.append((dw, q))
        Wref.append(row)
    Xref = []
    for t in range(T):
        row = []
        for _ in range(K // 32):
            xq = [rng.randrange(-127, 128) for _ in range(32)]
            dx = rng.uniform(0.005, 0.02)
            row.append((dx, xq))
        Xref.append(row)
    return Wref, Xref


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", action="store_true")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.gen:
        gen()
    if a.check:
        check()
