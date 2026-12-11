#!/usr/bin/env python3
"""test_wmma_gfx11_layout.py - proves the gfx12 -> gfx11 v_wmma_i32_16x16x16_iu8 operand mapping
used by kernels/gfx1151 (R35_WMMA_I8 / R35_DS_LOAD_A / R35_A_BASE) on a lane-level emulation.

gfx12 (wave32):  A lane l: bytes A[l%16, 8*(l//16)+j] (2 VGPRs); B lane l: B[8*(l//16)+j, l%16];
                 D VGPR i lane l = C[i + 8*(l//16), l%16]
gfx11 (wave32):  A,B: 4 VGPRs, lane l holds the full 16-k row/column of lane l%16 (lanes 16..31
                 duplicate 0..15);  D VGPR i lane l = C[2*i + (l//16), l%16]
Scheme: A is loaded as 16 contiguous bytes from row m(r) = (r>>1) + 8*(r&1)  (r = lane&15), so the
gfx11 D layout equals the gfx12 D layout; B = [R,X] (lower lanes) / [X,R] (upper lanes) with
X = v_permlanex16(R) (swap rows of 16 lanes) and v_cndmask selecting by lane>=16.
"""
import numpy as np

rng = np.random.default_rng(1)


def m_of(r):
    return (r >> 1) + 8 * (r & 1)


def gfx12_wmma(A, B, C=None):
    """returns D[i][l] for i in 0..7, l in 0..31 plus regs layout independent reference"""
    Cm = A.astype(np.int64) @ B.astype(np.int64)
    if C is not None:
        Cm = Cm + C
    D = np.zeros((8, 32), dtype=np.int64)
    for i in range(8):
        for l in range(32):
            D[i][l] = Cm[i + 8 * (l // 16), l % 16]
    return D


def gfx11_wmma_regs(Alane, Blane, Dc=None):
    """Alane[l] / Blane[l]: 16 int8 k-values each (lanes 16..31 duplicate 0..15)."""
    for l in range(16, 32):
        assert (Alane[l] == Alane[l - 16]).all() and (Blane[l] == Blane[l - 16]).all()
    Cp = np.zeros((16, 16), dtype=np.int64)  # Cp[row, col]
    for r in range(16):
        for c in range(16):
            Cp[r, c] = int((Alane[r].astype(np.int64) * Blane[c].astype(np.int64)).sum())
    D = np.zeros((8, 32), dtype=np.int64)
    for i in range(8):
        for l in range(32):
            D[i][l] = Cp[2 * i + (l // 16), l % 16] + (0 if Dc is None else Dc[i][l])
    return D


def permlanex16(v):
    out = np.empty_like(v)
    for l in range(32):
        out[l] = v[(l + 16) % 32] if True else None   # lane i of the other row, same lane index
    return out


def run(mask_rows=16):
    A = rng.integers(-128, 128, (16, 16))
    if mask_rows == 8:
        A[8:] = A[:8]                    # b8 kernels: rows >= 8 duplicate rows 0..7
    B = rng.integers(-128, 128, (16, 16))
    C0 = rng.integers(-1000, 1000, (16, 16))
    Dref0 = gfx12_wmma(A, B)
    Dref1 = gfx12_wmma(A, B, C0)
    # ---- gfx11 operands -------------------------------------------------------------------
    # A: each lane loads 16 contiguous bytes of row m(lane&15) (& mask)
    Alane = np.array([A[m_of(l & 15) & (mask_rows - 1)] for l in range(32)])
    # B as the gfx12 kernel builds it: R[l] = B[8*(l//16) + j, l%16] (8 bytes)
    R = np.array([[B[8 * (l // 16) + j, l % 16] for j in range(8)] for l in range(32)])
    X = permlanex16(R)
    up = np.arange(32) >= 16
    T = np.zeros((32, 16), dtype=np.int64)
    for l in range(32):
        T[l, 0:8] = X[l] if up[l] else R[l]       # T0,T1
        T[l, 8:16] = R[l] if up[l] else X[l]      # T2,T3
    D0 = gfx11_wmma_regs(Alane, T)
    assert (D0 == Dref0).all(), "D mismatch (zero accumulator)"
    Dc = np.array([[C0[i + 8 * (l // 16), l % 16] for l in range(32)] for i in range(8)])
    D1 = gfx11_wmma_regs(Alane, T, Dc)
    assert (D1 == Dref1).all(), "D mismatch (accumulate)"


for _ in range(200):
    run(16)
    run(8)
print("gfx11 WMMA conversion: 400/400 random trials match the gfx12 result (16-row and 8-row A)")
