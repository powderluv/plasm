BUILD := build

.PHONY: all verify run clean

all: $(BUILD)/kfd_smoke

$(BUILD):
	mkdir -p $@

$(BUILD)/k_smoke.bin: k_smoke.asm ../../toolchain/rdna35_gfx1151.inc | $(BUILD)
	nasm $(NASMDEFS) -Wall -Werror -f bin $< -o $@

$(BUILD)/kfd.o: kfd.asm kfd_consts.inc | $(BUILD)
	nasm $(NASMDEFS) -Wall -Werror -w-reloc-rel -w-reloc-abs -f elf64 $< -o $@

$(BUILD)/kfd_smoke.o: kfd_smoke.asm kfd_consts.inc $(BUILD)/k_smoke.bin | $(BUILD)
	nasm $(NASMDEFS) -Wall -Werror -w-reloc-rel -w-reloc-abs -f elf64 $< -o $@

$(BUILD)/kfd_smoke: $(BUILD)/kfd_smoke.o $(BUILD)/kfd.o
	ld -static -nostdlib -z noexecstack -o $@ $^

verify: $(BUILD)/k_smoke.bin $(BUILD)/kfd_smoke
	python3 ../../toolchain/rdna.py --arch gfx1151 --skip-desc 256 $(BUILD)/k_smoke.bin
	! readelf -lW $(BUILD)/kfd_smoke | grep -q INTERP
	readelf -lW $(BUILD)/kfd_smoke | grep GNU_STACK

run: $(BUILD)/kfd_smoke
	./$(BUILD)/kfd_smoke

clean:
	rm -rf $(BUILD)
