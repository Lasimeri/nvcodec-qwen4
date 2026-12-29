CC      = gcc
NVCC    = nvcc
ARCH   ?= sm_86
CFLAGS  = -O3 -Wall -Werror
NVFLAGS = -O3 -arch=$(ARCH) -diag-suppress 108 -Xcompiler "-Wall -Werror" -Ithird_party/nv-codec-headers/include
PROBEC  = -O3 -Wall -Werror -Ithird_party/nv-codec-headers/include

BUILD   = build
TARGET  = $(BUILD)/nvcodec-qwen4

all: $(TARGET)

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/gen_web_ui_h: src/gen_web_ui_h.c | $(BUILD)
	$(CC) $(CFLAGS) $< -o $@

src/web_ui.h: src/web_ui.html $(BUILD)/gen_web_ui_h
	$(BUILD)/gen_web_ui_h src/web_ui.html src/web_ui.h

$(BUILD)/safetensors.o: src/safetensors.c src/safetensors.h | $(BUILD)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD)/tokenizer.o: src/tokenizer.c src/tokenizer.h | $(BUILD)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD)/server.o: src/server.c src/server.h src/web_ui.h src/qwen4_engine.h src/nvcodec_compute.h src/tokenizer.h | $(BUILD)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD)/main.o: src/main.c src/qwen4_engine.h src/nvcodec_compute.h src/tokenizer.h src/server.h | $(BUILD)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD)/nvcodec_compute.o: src/nvcodec_compute.cu src/nvcodec_compute.h | $(BUILD)
	$(NVCC) $(NVFLAGS) -c $< -o $@

$(BUILD)/qwen4_engine.o: src/qwen4_engine.cu src/qwen4_engine.h src/nvcodec_compute.h src/safetensors.h | $(BUILD)
	$(NVCC) $(NVFLAGS) -c $< -o $@

$(TARGET): $(BUILD)/main.o $(BUILD)/server.o $(BUILD)/safetensors.o $(BUILD)/tokenizer.o $(BUILD)/nvcodec_compute.o $(BUILD)/qwen4_engine.o
	$(NVCC) -arch=$(ARCH) $^ -ldl -lm -lpthread -o $@

probes: $(BUILD)/probe_nvcodec_silicon $(BUILD)/probe_nvenc_dot $(BUILD)/probe_nvenc_exl3_accuracy $(BUILD)/probe_nvdec_compute $(BUILD)/probe_max_codec_perf $(BUILD)/probe_nvdec_turbo $(BUILD)/probe_entropy_nvdec $(BUILD)/probe_tiers

$(BUILD)/probe_%: src/probe_%.c | $(BUILD)
	$(CC) $(PROBEC) $< -ldl -lm -lpthread -o $@

tests: $(BUILD)/test_io $(BUILD)/test_nvcodec_compute

$(BUILD)/test_io: src/test_io.c $(BUILD)/safetensors.o $(BUILD)/tokenizer.o | $(BUILD)
	$(CC) $(CFLAGS) $^ -o $@

$(BUILD)/test_nvcodec_compute: src/test_nvcodec_compute.cu $(BUILD)/nvcodec_compute.o $(BUILD)/safetensors.o | $(BUILD)
	$(NVCC) $(NVFLAGS) $^ -ldl -lm -lpthread -o $@

clean:
	rm -rf $(BUILD) src/web_ui.h

.PHONY: all probes tests clean
