#!/bin/bash
# kernels/gfx1151/qwen4ctx/test/build_gpu_tests.sh - build the QSA kernel GPU tests (C + the shim's kfd.asm).
# Linux x86-64. Off the Strix Halo it is a compile and link check; the binaries run on gfx1151 (run_halo_tests.sh).
# Usage: [NASM=...] [OUT=dir] build_gpu_tests.sh
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PORT="$(cd "$HERE/../../../.." && pwd)"
NASM="${NASM:-nasm}"
OUT="${OUT:-$HERE/../build/test}"
mkdir -p "$OUT"
"$NASM" -Wall -Werror -w-reloc-rel -w-reloc-abs -I "$PORT/shim/host/" -f elf64 "$PORT/shim/host/kfd.asm" -o "$OUT/kfd.o"
"$NASM" -Wall -Werror -w-reloc-rel-dword -f elf64 "$HERE/kfd_c.asm" -o "$OUT/kfd_c.o"
for c in "$HERE"/gpu_test_*.c; do
  [ -e "$c" ] || continue
  t=$(basename "$c" .c)
  gcc -O2 -Wall -Wextra -Werror -std=c11 -static -no-pie -I "$HERE" "$c" "$OUT/kfd_c.o" "$OUT/kfd.o" -lm -o "$OUT/$t"
  echo "built $OUT/$t"
done
echo GPU TESTS BUILD OK "$OUT"
