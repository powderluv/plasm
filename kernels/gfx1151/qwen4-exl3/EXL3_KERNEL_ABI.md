# EXL3 Pure-NASM `gfx1151` Kernel ABI Contract (`qwen4-exl3`)

All kernels are pure hand-assembled `gfx1151` RDNA3.5 NASM, 256-byte HSA descriptor header, `0 invalid instructions` via `rdna.py --skip-desc 256`.

## 1. `k_exl3_had128_suh.asm` (Pre-rotation: `x_h[t, k] = fp16(H_128(x[t] * suh)[k])`)
- **Kernarg (32B):**
  - `+0x00`: `u64 x_h_fp16` (`fp16[B, K]`, contiguous stride `K*2` bytes)
  - `+0x08`: `u64 x_f32` (`f32[B, K]`, stride `x_stride_bytes`)
  - `+0x10`: `u64 suh_fp16` (`fp16[K]`, signs `±1.0` in FP16)
  - `+0x18`: `u32 K` (multiple of 128)
  - `+0x1C`: `u32 x_stride_bytes` (e.g. `K*4`, or `0` for `B=1`)
- **Launch:** `block_x = 128`, `grid_x = B * (K / 128) * 128`, `lds_bytes = 0` (`tgid = t * (K/128) + blk`).

## 2. `k_exl3_k8_b8.asm` & `k_exl3_k4_b8.asm` (Dense EXL3 `K=8` / `K=4` Matvec, `B = 1..8`)
- **Kernarg (64B):**
  - `+0x00`: `u64 y_f32` (`f32[B, N]`, stride `y_stride_bytes`)
  - `+0x08`: `u64 trellis` (`u16[K/16, N/16, 16*bits]`, EXL3 tile layout)
  - `+0x10`: `u64 x_h_fp16` (`fp16[B, K]`, stride `K*2` bytes, already `H_128(x * suh)`!)
  - `+0x18`: `u64 svh_fp16` (`fp16[N]`, output sign vector)
  - `+0x20`: `u32 N` (output cols, multiple of 128)
  - `+0x24`: `u32 K` (input rows, multiple of 128)
  - `+0x28`: `u32 y_stride_bytes` (e.g. `N*4`)
  - `+0x2C`: `u32 n_tok` (`1..8`)
- **Launch:** `block_x = 256`, `grid_x = (N / 128) * 256`, `lds_bytes = 4096` (each WG computes 128 output cols with fused `FWHT128` + `kHadScale * svh`).

## 3. `k_exl3_moe_gu_k4_b8.asm` & `k_exl3_moe_gu_k5_b8.asm` (Single-Read Deduplicated MoE Gate+Up+SwiGLU)
- **Kernarg (96B):**
  - `+0x00`: `u64 out_f32` (`f32[B, 8, 512]`, stride `8*512*4 = 16384` per tok, `512*4 = 2048` per slot)
  - `+0x08`: `u64 gate_trellis_base` (expert `e` at `+ e * stride_trellis`)
  - `+0x10`: `u64 up_trellis_base` (expert `e` at `+ e * stride_trellis`)
  - `+0x18`: `u64 gate_suh_base` (`fp16[256, K]`, expert `e` at `+ e * K * 2`)
  - `+0x20`: `u64 gate_svh_base` (`fp16[256, 512]`, expert `e` at `+ e * 512 * 2`)
  - `+0x28`: `u64 up_suh_base` (`fp16[256, K]`)
  - `+0x30`: `u64 up_svh_base` (`fp16[256, 512]`)
  - `+0x38`: `u64 x_f32_base` (`f32[B, K]`, unrotated `ACT_CUR`, stride `K*4`)
  - `+0x40`: `u64 uniq_ids` (`u32[64]`, `0xFFFFFFFF` unused)
  - `+0x48`: `u64 uniq_mask` (`u32[64]`, 8-bit active token mask)
  - `+0x50`: `u64 uniq_slots` (`u32[64]`, 8× 4-bit nibbles)
  - `+0x58`: `u32 stride_trellis` (bytes per expert trellis)
  - `+0x5C`: `u32 K` (`2048`)
- **Launch:** `block_x = 256`, `grid_x = (64 * 4) * 256` (`64` unique slots × `4` 128-col chunks = `512` cols), `lds_bytes = 4096`. Early-exits if `uniq_ids[u] == 0xFFFFFFFF`. Applies `H_128(x * suh)` on-the-fly for active tokens!

## 4. `k_exl3_moe_dn_k4_b8.asm` & `k_exl3_moe_dn_k5_b8.asm` (Single-Read Deduplicated MoE Down-Reduce)
- **Kernarg (96B):**
  - `+0x00`: `u64 out_f32` (`f32[B, 2048]`, stride `8192`)
  - `+0x08`: `u64 dn_trellis_base` (expert `e` at `+ e * stride_trellis`)
  - `+0x10`: `u64 dn_suh_base` (`fp16[256, 512]`)
  - `+0x18`: `u64 dn_svh_base` (`fp16[256, 2048]`)
  - `+0x20`: `u64 exp_in_f32` (`f32[B, 8, 512]`, `ACT_EXP_GATE`)
  - `+0x28`: `u64 topk_w` (`f32[B, 8]`)
  - `+0x30`: `u64 uniq_ids` (`u32[64]`)
  - `+0x38`: `u64 uniq_mask` (`u32[64]`)
  - `+0x40`: `u64 uniq_slots` (`u32[64]`)
  - `+0x48`: `u32 stride_trellis`
  - `+0x4C`: `u32 n_tok` (`1..8`)
- **Launch:** `block_x = 256`, `grid_x = (2048 / 128) * 256` (`16` WGs × 128 cols), `lds_bytes = 4096`. Loops `u = 0..63`, early-breaks on `0xFFFFFFFF`, accumulates weighted `topk_w * FWHT128(dot) * svh` into `out_f32[t, col]`.

## 5. 2-Bit `head_screen` + Exact EXL3 `K=8` Candidate-Row Verify
- `k_head_screen_2bit_b8.asm` + `k_head_pick_top4x64.asm` (already built & verified at 100% parity!)
- **`k_head_verify_exl3_k8_b8.asm`** (exact EXL3 `K=8` scoring on the `K_cand <= 256` candidate rows per token -> writes `out_argmax_u32[B]`!):
  - `+0x00`: `u64 out_argmax_u32` (`u32[B]`)
  - `+0x08`: `u64 cand_rows_u32` (`u32[B, 256]` from `k_head_pick_top4x64`)
  - `+0x10`: `u64 lm_trellis` (`EXL3 K=8` `[2048/16, 248320/16, 128]`)
  - `+0x18`: `u64 x_h_fp16` (`fp16[B, 2048]`, `H_128(x * lm_suh)`)
  - `+0x20`: `u64 lm_svh_fp16` (`fp16[248320]`)
  - `+0x28`: `u32 n_cand` (`256`)
  - `+0x2C`: `u32 n_tok` (`1..8`)
- **Launch:** `block_x = 256`, `grid_x = n_tok * 256`, `lds_bytes = 4096` (evaluates the exact 128-col EXL3 block containing each candidate row, or packs the unique 128-col blocks of the 256 candidates!).
