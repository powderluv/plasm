BUILD := build
KERNELS := k_embed k_rmsnorm k_gemv_q8 k_gemv_q4k k_rope k_attn k_swiglu k_argmax
KERNEL_BINS := $(patsubst %,$(BUILD)/%.bin,$(KERNELS))

.PHONY: all verify test clean

all: $(BUILD)/test_kernels

$(BUILD):
	mkdir -p $@

$(BUILD)/%.bin: %.asm ../../../toolchain/rdna35_gfx1151.inc | $(BUILD)
	nasm $(NASMDEFS) -Wall -Werror -f bin $< -o $@

$(BUILD)/kfd.o: ../kfd.asm ../kfd_consts.inc | $(BUILD)
	nasm $(NASMDEFS) -Wall -Werror -w-reloc-rel -w-reloc-abs -I.. -f elf64 $< -o $@

$(BUILD)/test_kernels.o: test_kernels.asm ../kfd_consts.inc $(KERNEL_BINS) | $(BUILD)
	nasm $(NASMDEFS) -Wall -Werror -w-reloc-rel -w-reloc-abs -I.. -f elf64 $< -o $@

$(BUILD)/test_kernels: $(BUILD)/test_kernels.o $(BUILD)/kfd.o
	ld -static -nostdlib -z noexecstack -o $@ $^

verify: $(KERNEL_BINS) $(BUILD)/test_kernels
	@for k in $(KERNELS); do \
		python3 ../../../toolchain/rdna.py --arch gfx1151 --skip-desc 256 $(BUILD)/$$k.bin | tail -n 1 || exit 1; \
	done
	! readelf -lW $(BUILD)/test_kernels | grep -q INTERP
	readelf -lW $(BUILD)/test_kernels | grep GNU_STACK

test: all
	python3 verify_kernels.py --gen
	./$(BUILD)/test_kernels
	python3 verify_kernels.py --check

clean:
	rm -rf $(BUILD)
