# kernels/gfx1151 — Plasm for RDNA 3.5 (Strix Halo, gfx1151)

Generated from `kernels/gfx1201` by `toolchain/port_gfx1201_to_gfx1151.py`
(do not hand-edit; put hand-written overrides in `toolchain/gfx1151_patches/`).
`kernels/gfx1201` is untouched.

## STATUS — read this first

Hardware-verified on a Strix Halo (kernel 7.2, gfx1151) by the repo owner:
`kfd_smoke` PASS, `dense` test (8 kernels) PASS, and the `qwen4` engine decodes
Qwen4-35B-A3B UD-Q4_K_M correctly (MTP=3, ~82 tok/s on that machine, untuned).
`qwen4-exl3` (INT8, B=8 and B=16, GPU and CPU drafter) and `qwen4-dflash2` also generate correct text on the same machine (see the WMMA section below).

Statically verified:

* every `k_*.asm` assembles, and its machine code decodes cleanly with
  `llvm-objdump --mcpu=gfx1151`;
* each kernel's gfx1151 instruction stream equals an independent LLVM-based
  translation of its gfx1201 stream (`toolchain/verify_port_gfx1151.py`);
* every ISA macro is checked against its gfx1201 counterpart
  (`toolchain/test_rdna35_macros.py`);
* all engines link with nasm + ld.

NOT verified: anything that actually runs on the GPU. Expect first-run bugs.

| Engine | Status |
|---|---|
| `kfd_smoke` | ported, **hardware PASS** |
| `dense` | ported, no WMMA, **hardware PASS (8/8 kernels)** |
| `qwen4` | ported, no WMMA, **hardware PASS (end-to-end generation)** |
| `qwen4-dflash2` | **hardware PASS** (end-to-end generation). `q4_kernels/k_gemv_q4_0_b16_wmma` has the INT8 WMMA bridge but no engine builds or calls it, but its standalone test passes on hardware (16 tokens x 128 rows, K=512, max rel err 1.5e-7); the FP8 kernel `k_df_wmma_fp4_b8` is left out (FP8 WMMA does not exist on gfx11) |
| `qwen4-exl3` | builds; all 13 `k_exl3_i8_*` / `k_head_screen_*_wmma` kernels use the INT8 WMMA bridge (**hardware PASS, B=8 and B=16**) |
| `dflash-fp4` | not copied (HIP/OpenCL FP8 benchmarks, no gfx11 equivalent) |

## WMMA (INT8) bridge

gfx11 `v_wmma_i32_16x16x16_iu8` takes 4-VGPR A/B operands (the whole 16-k row/column of
lane l%16, duplicated in lanes 16..31) and returns D as `C[2i + l/16][l%16]`; gfx12 takes
2-VGPR operands (k-half per lane half) and returns `C[i + 8*(l/16)][l%16]`. The gfx12
kernels are kept as they are and bridged by the `R35_*` macros at the end of
`toolchain/rdna35_gfx1151.inc` (applied by `port_gfx1201_to_gfx1151.py`):

* the A fragment (LDS or pre-quantized global) is read as 16 contiguous bytes per lane from
  row `m(r) = (r>>1) + 8*(r&1)`, `r = lane&15`. That row permutation makes the gfx11 D layout
  *identical* to the gfx12 one, so accumulators, chaining and epilogues are unchanged;
* B = `[R, X]` (lanes 0..15) / `[X, R]` (lanes 16..31) with `X = v_permlanex16(R)` and
  `v_cndmask` on the upper-lane mask;
* scratch: 16 extra VGPRs above the kernel's own (the descriptor grows when `R35_WMMA` is
  defined) and SGPRs `s102..s104`.

`toolchain/test_wmma_gfx11_layout.py` proves the mapping on a lane-level emulation (400 random
trials, 16- and 8-row A), `toolchain/verify_port_gfx1151.py` checks that, after removing exactly the
bridge instructions, every WMMA kernel equals the translated gfx1201 stream.

Cost: 2 `v_permlanex16` + 4 `v_cndmask` per WMMA, plus a wider b128 A load. Correct first,
tune later.

Hardware (Strix Halo, kernel 7.2): `qwen4_exl3_int8_kfd` (B=8) 67.7 tok/s, 2.2 tokens/step, verify 29 ms/step;
`qwen4_exl3_int8_b16_kfd` (B=16) 44.4 tok/s, verify 43 ms/step; both produce correct text. B=8 is the
better choice on this machine. With the CPU drafter (`--draft cpu`) B=8 reaches 70.3 tok/s;
`qwen4_dflash2_kfd` (GGUF target + DFlash2) 64.2 tok/s.

## What differs from gfx1201

* waits: `s_wait_loadcnt/storecnt/dscnt/kmcnt` -> `s_waitcnt vmcnt/lgkmcnt`, `s_waitcnt_vscnt`.
  SMEM waits are always `lgkmcnt(0)` (SMEM returns out of order on gfx11) — correct but
  costs some overlap in the MoE Q4_K kernels.
* `s_barrier_signal/wait` -> `s_barrier`; new SMEM and FLAT/GLOBAL encodings;
  large global offsets are rebased through scratch `s[100:101]` (clobbers SCC).
* `v_min/max_num_f32` -> `v_min/max_f32`; VOPD `v_dual_*` serialized.
* workgroup id comes in `s2` (rsrc2 TGID_X_EN) instead of architected `ttmp9`.
* kernel descriptor: rsrc1 `0xE0AF0000|…`, rsrc3 = 0.
* host (`kfd.asm`): selects `gfx_target_version` 110501; reads `cwsr_size` /
  `ctl_stack_size` from the KFD node (the kernel requires exact/≥ values);
  `RELEASE_MEM` adds GLM_WB|GLM_INV; `CS_PARTIAL_FLUSH` = 0x407;
  VRAM requests retry as GTT when the BIOS carve-out is too small.

## Testing `k_gemv_q4_0_b16_wmma` on its own

No engine builds this kernel, so it has its own hardware test (16 tokens x 128 rows, K=512, against a
float64 reference; a wrong token/row layout prints which tokens are off; **hardware PASS**, max rel err 1.5e-7):

    cd kernels/gfx1151/qwen4-dflash2 && make -f Makefile_wmma_test test

## Experiment: what does the WMMA B conversion cost?

`-DR35_WMMA_NOCONV` skips the `v_permlanex16` / `v_cndmask` B conversion (results are WRONG, timing only).
Compare the `verify=` microseconds per step of the normal and the experiment build:

    cd kernels/gfx1151/qwen4-exl3
    make -f Makefile_exl3 clean && make -f Makefile_exl3 int8 NASMDEFS=-DR35_WMMA_NOCONV
    ./build_exl3/qwen4_exl3_int8_kfd --model-dir ../../../models "Explain in two sentences what a GPU does." 64
    make -f Makefile_exl3 clean && make -f Makefile_exl3 int8         # back to the correct build

## Performance notes / experiment: SMEM waits

gfx12 kernels use `s_wait_kmcnt(n)` with n > 0 to overlap scalar loads. SMEM returns out of order
on gfx11, so the port always waits `lgkmcnt(0)`. Only two kernels in the tree have n > 0 sites:
`k_moe_gu_q4k_r4` (7 sites, in `qwen4/kernels` and `qwen4-dflash2/q4_kernels`) is not built or used
by any engine, and `qwen4-exl3/kernels/k_head_screen_2bit_b8.asm` (3 sites) is the only one that runs:
the head screen is ~0.5 ms of a ~29 ms verify step, so there is nothing material to gain.
An opt-in experiment is still available (UNSAFE: may race, results must not be trusted):

    make clean && make NASMDEFS=-DR35_UNSAFE_KMCNT      # experiment only
    make clean && make                                  # back to the safe build

If the unsafe build is not measurably faster, nothing is left to gain there; if it is, those
loops should be restructured (issue the next group after the wait) instead of relaxing the wait.

## Bring-up notes (what had to be learned on real hardware)

* KFD requires the CWSR buffer to be mapped at exactly
  `ALIGN(cwsr_size + debug_memory_size, 4K)`; gfx11 debug_memory_size = cu_num * 1024
  (cu_num = simd_count / simd_per_cu). `kfd.asm` reads these from the node properties.
* The CP faulted on our queue buffers (page fault, PERMISSION_FAULTS 0x3 = PTE not valid)
  until ROCr's setup ioctls were issued: `GET_PROCESS_APERTURES_NEW`,
  `SET_MEMORY_POLICY`, `RUNTIME_ENABLE`. They are now on by default
  (`PLASM_ROCR=0` disables). Which one matters has not been isolated.
* Bring-up knobs: `PLASM_QMEM=0..3` (alloc flags for ring/ptr/fence pages),
  `PLASM_VA=0..3` (queue VA base), `PLASM_FORCE_GTT=1`, `PLASM_KFD_NODE`, `PLASM_RENDER_NODE`.
* `kfd_nop.asm` is a fence-only test used to bisect queue problems:
  `nasm -Wall -Werror -w-reloc-rel -w-reloc-abs -f elf64 kfd_nop.asm -o build/kfd_nop.o &&
  ld -static -nostdlib -z noexecstack -o build/kfd_nop build/kfd_nop.o build/kfd.o`.

## Running

    cd kernels/gfx1151 && make verify && make run          # smoke test
    PLASM_FORCE_GTT=1 ./build/kfd_smoke                      # force system memory

On an APU most memory is GTT. Raise the limit if big allocations fail
(`amd-ttm`, or `ttm.pages_limit` / `amdgpu.gttsize` kernel params).
For profiling with rocprof counters: `sudo amd-smi set --perf-level STABLE_STD`.
`PLASM_KFD_NODE` / `PLASM_RENDER_NODE` still select the node.
`make` needs a nasm that knows `-w-reloc-rel -w-reloc-abs` (the original Makefiles' flags).

## Regenerating / checking

    python3 toolchain/port_gfx1201_to_gfx1151.py          # regenerate kernels/gfx1151
    python3 toolchain/port_gfx1201_to_gfx1151.py --check  # is the tree up to date?
    python3 toolchain/test_rdna35_macros.py
    python3 toolchain/verify_port_gfx1151.py              # needs llvm-mc/objdump >= 17
