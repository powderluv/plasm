BUILD := build
MTP_K ?= 3
KERNELS := k_gemv_q8 k_gemv_f32 k_gemv_bf16 k_gemv_q5k k_moe_q4k k_moe_q5k k_moe_q6k k_moe_iq4xs \
           k_hc_norm k_hc_pre_mix k_hc_combine k_ple_gate k_ple_conv_add \
           k_conv4_silu k_delta128 k_qk_norm_rope k_gqa_gate \
           k_moe_router k_swiglu k_scale_silu k_add_shexp \
           k_argmax_s1 k_argmax_s2 k_zero_f32 k_init_hc k_quant_q8_1 \
           k_mtp_pack_eh k_copy_f32 k_gemv_q8_b4 k_delta128_b4 k_conv4_silu_b4 k_gemv_q4_0 k_hc_comb_norm \
           k_moe_gu_q4k k_moe_gu_q5k k_moe_gu_iq4xs k_gemv_q4_0_b4 k_moe_dedup_b4 \
           k_moe_dn_q5k k_moe_dn_q6k k_hc_up_mix_b4 k_router_select_dedup_b4 \
           k_gemv_q4_0_b6 k_gemv_q8_b6 k_conv4_silu_b6 k_delta128_b6 k_moe_dedup_b6 \
           k_moe_gu_q4k_b128 k_moe_gu_q5k_b128 k_moe_gu_iq4xs_b128 \
           k_moe_dn_q5k_b128 k_moe_dn_q6k_b128 \
           k_gemv_q4_0_b4_fast k_gemv_q8_b4_fast \
           k_delta128_b4_fast k_gdn_norm_gate_q8 \
           k_lmhead_q4_0_b4_r128 k_lmhead_q4_0_b1_r128 k_argmax_partials \
           k_gqa_gate_fast k_gemv_q8_b4_k256 k_gemv_q8_b4_k8192
KERNEL_BINS := $(patsubst %,$(BUILD)/%.bin,$(KERNELS))

.PHONY: all verify run clean

all: $(BUILD)/qwen4_kfd

$(BUILD):
	mkdir -p $@

$(BUILD)/%.bin: kernels/%.asm ../../../toolchain/rdna35_gfx1151.inc | $(BUILD)
	nasm $(NASMDEFS) -Wall -Werror -I kernels -f bin $< -o $@

$(BUILD)/kfd.o: ../kfd.asm ../kfd_consts.inc | $(BUILD)
	nasm $(NASMDEFS) -Wall -Werror -w-reloc-rel -w-reloc-abs -I.. -f elf64 $< -o $@

$(BUILD)/gguf_qwen4.o: gguf_qwen4.asm qwen4_consts.inc ../kfd_consts.inc | $(BUILD)
	nasm $(NASMDEFS) -Wall -Werror -w-unknown-warning -w-reloc-rel -w-reloc-abs -I.. -I. -f elf64 $< -o $@

$(BUILD)/tokenizer_qwen4.o: tokenizer_qwen4.asm ../kfd_consts.inc | $(BUILD)
	nasm $(NASMDEFS) -Wall -Werror -w-unknown-warning -w-reloc-rel -w-reloc-abs -I.. -I. -f elf64 $< -o $@

$(BUILD)/main.o: main.asm qwen4_consts.inc ../kfd_consts.inc ../model_paths.inc $(KERNEL_BINS) | $(BUILD)
	nasm $(NASMDEFS) -Wall -Werror -w-unknown-warning -w-reloc-rel -w-reloc-abs -DMTP_K=$(MTP_K) -I.. -I. -f elf64 $< -o $@

$(BUILD)/qwen4_kfd: $(BUILD)/main.o $(BUILD)/gguf_qwen4.o $(BUILD)/tokenizer_qwen4.o $(BUILD)/kfd.o
	ld -static -nostdlib -z noexecstack -o $@ $^

verify: $(KERNEL_BINS) $(BUILD)/qwen4_kfd
	@for k in $(KERNELS); do \
		python3 ../../../toolchain/rdna.py --arch gfx1151 --skip-desc 256 $(BUILD)/$$k.bin | tail -n 1 || exit 1; \
	done
	! readelf -lW $(BUILD)/qwen4_kfd | grep -q INTERP
	readelf -lW $(BUILD)/qwen4_kfd | grep GNU_STACK

run: $(BUILD)/qwen4_kfd
	./$(BUILD)/qwen4_kfd

clean:
	rm -rf $(BUILD)
