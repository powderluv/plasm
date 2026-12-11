BUILD := build
KERNELS := k_df_quant_q8_1 k_df_swiglu k_df_rmsnorm k_df_dyn_conv \
           k_df_qk_norm_rope k_df_causal_gqa k_df_gemv_q8_b8 k_df_gemv_q4_0_b8
KERNEL_BINS := $(patsubst %,$(BUILD)/%.bin,$(KERNELS))

.PHONY: all kernels verify clean

all: $(BUILD)/bench_dflash2

kernels: $(KERNEL_BINS)

$(BUILD):
	mkdir -p $@

$(BUILD)/%.bin: kernels/%.asm ../../../toolchain/rdna35_gfx1151.inc | $(BUILD)
	nasm $(NASMDEFS) -Wall -Werror -I kernels -f bin $< -o $@

$(BUILD)/kfd.o: ../kfd.asm ../kfd_consts.inc | $(BUILD)
	nasm $(NASMDEFS) -Wall -Werror -w-reloc-rel -w-reloc-abs -I.. -f elf64 $< -o $@

$(BUILD)/bench_dflash2.o: bench_dflash2.asm ../kfd_consts.inc $(KERNEL_BINS) | $(BUILD)
	nasm $(NASMDEFS) -Wall -Werror -w-unknown-warning -w-reloc-rel -w-reloc-abs -I.. -I. -f elf64 $< -o $@

$(BUILD)/bench_dflash2: $(BUILD)/bench_dflash2.o $(BUILD)/kfd.o
	ld -static -nostdlib -z noexecstack -o $@ $^

verify: $(KERNEL_BINS) $(BUILD)/bench_dflash2
	@for k in $(KERNELS); do \
		echo -n "$$k: "; \
		python3 ../../../toolchain/rdna.py --arch gfx1151 --skip-desc 256 $(BUILD)/$$k.bin | tail -n 1 || exit 1; \
	done
	! readelf -lW $(BUILD)/bench_dflash2 | grep -q INTERP
	readelf -lW $(BUILD)/bench_dflash2 | grep GNU_STACK

clean:
	rm -rf $(BUILD)
