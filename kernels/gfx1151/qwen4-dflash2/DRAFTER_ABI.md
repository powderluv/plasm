# DFlash2 Runtime Drafter Backend ABI (`--draft gpu` vs `--draft cpu`)

`qwen4_dflash2_kfd` supports switching between the built-in RDNA3.5 (`gfx1151`) GPU DFlash2 drafter and an external CPU DFlash2 drafter at runtime via CLI flags:

```bash
./build_e2e/qwen4_dflash2_kfd [--draft gpu|cpu] [prompt] [max_tokens]
```

- `--draft gpu` *(default)*: Runs the 5-layer DFlash2 drafter + target LM head + Top-16 on the RDNA3.5 GPU, with SSE2 CPU CandidateSelector.
- `--draft cpu`: Delegates tap absorption + 8-token block drafting to the linked `df_cpu_draft_b8` C ABI entry point.

## System V AMD64 C ABI

To link a CPU drafter object (e.g. from `cpu_drafter/`) into `qwen4_dflash2_kfd`:

```bash
make -f Makefile_e2e CPU_DRAFTER_OBJ=cpu_drafter/build/df_cpu_drafter.o
```

The linked object must export a single symbol following the System V AMD64 calling convention (zero `libc` dependency when linking with `ld -static -nostdlib`):

```c
int df_cpu_draft_b8(
    const float *taps_f32,   // rdi: [n_acc, 10240] FP32 target taps (layers 20,24,28,32,36 x 2048)
    int          n_acc,      // esi: number of newly accepted tokens to absorb (0..8)
    int          pos0,       // edx: starting sequence position of those n_acc tokens
    int          anchor_tok, // ecx: verified anchor token ID (t_0) at position pos0 + n_acc
    int         *draft_out_7 // r8 : output array of 7 drafted token IDs (d_0 .. d_6)
);
```

### Semantics
1. **Prefill & per-step tap absorption**:
   - During prompt prefill, `qwen4_dflash2_kfd` calls `df_cpu_draft_b8(taps_f32, n_toks, pos0, -1, NULL)` for each chunk of up to 8 prompt tokens (`anchor_tok == -1` and `draft_out_7 == NULL` indicates **absorb-only** mode; no drafting required).
   - During decode, after each single-read `B=8` verify step accepts `n_acc = m + 1` tokens (`1..8`) starting at `pos0`, `qwen4_dflash2_kfd` calls `df_cpu_draft_b8(taps_f32, n_acc, pos0, next_anchor_tok, draft_out_7)` once per step (or with `n_acc = 0` on the very first decode step immediately after prefill).
2. **Buffer layout of `taps_f32`**:
   - Contiguous row-major `float[n_acc][10240]`, row stride `40960` bytes.
   - Each row concatenates `ACT_CUR` (2048 floats) from Qwen4 trunk layers `20, 24, 28, 32, 36`.
   - Backed by CPU-readable memory (`KFD_ALLOC_VRAM_PUBLIC` BAR aperture).
3. **Return value**:
   - `0` on success (`draft_out_7[0..6]` populated whenever `draft_out_7 != NULL`).
   - Non-zero (`< 0`) on error (aborts with fatal code `0xE032`).
