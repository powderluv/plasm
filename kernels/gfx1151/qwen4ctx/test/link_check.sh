#!/bin/bash
# kernels/gfx1151/qwen4ctx/test/link_check.sh - CPU-only build check (no GPU, any x86-64 Linux): assemble
# the prefill kernels, then assemble and link the gfx1151 qwen4 engine in six configurations (per-token and
# chunked prefill, serve build, PF_C 128/256/512, GEMV fallback). Plasm's translated k_*.bin blobs are
# zero-filled placeholders here (shim/isa/build_kernels.sh makes the real ones), so the binaries link but
# must not be run.
#   NASM=<nasm>  LLVM=<llvm bin dir>  W=<work dir>
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PORT="$(cd "$HERE/../../../.." && pwd)"
W="${W:-$PORT/shim/build/link-check}"
NASM="${NASM:-nasm}"
LLVM="${LLVM:-/opt/rocm/llvm/bin}"
mkdir -p "$W/placeholder-kbin"
KERNELS=$(sed -n '/^KERNELS :=/,/^KERNEL_BINS/p' "$PORT/kernels/gfx1201/qwen4/Makefile" | grep -o 'k_[a-z0-9_]*')
for k in $KERNELS; do head -c 4096 /dev/zero > "$W/placeholder-kbin/$k.bin"; done
LLVM="$LLVM" "$PORT/kernels/gfx1151/qwen4ctx/build_qsa.sh" | tail -1   # QSA kernels -> qwen4ctx/build (NOLINK=1 without ld.lld)
OUT="$W/pf-build" LLVM="$LLVM" "$PORT/kernels/gfx1151/qwen4ctx/build_prefill.sh"
LLVM="$LLVM" "$PORT/kernels/gfx1151/qwen4ctx/pf_gemm/build_pf.sh" | tail -1   # pf_gemm kernels -> pf_gemm/build/bin
for cfg in "PF=0 SERVE=0" "PF=1 SERVE=0" "PF=1 SERVE=1" "PF=1 PF_C=256" "PF=1 PF_C=128" "PF=1 PF_GEMV=1 PF_C=1024"; do
  echo "== $cfg"
  env $cfg B="$W/b" NASM="$NASM" KBIN="$W/placeholder-kbin" PF_KBIN="$W/pf-build" \
    bash "$PORT/shim/engines/build_qwen4.sh" | tail -2
  size "$W/b/qwen4/build/qwen4_kfd"
done
echo "LINK CHECK OK"
