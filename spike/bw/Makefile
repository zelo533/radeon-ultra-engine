# Build in the build environment (gcc 16, glslc, Vulkan headers):  make        ->  build/bw + build/*.spv
CC      ?= gcc
CFLAGS  ?= -std=c17 -O2 -Wall -Wextra -Wno-unused-parameter -D_GNU_SOURCE
GLSLC   ?= glslc
GFLAGS  := --target-env=vulkan1.3 -O -Ishaders

SPV := build/stream_v1.spv build/stream_v2.spv build/stream_v4.spv build/stream_nt_v4.spv build/stream_coh_v4.spv \
       build/fill_words.spv build/fill_q8.spv build/fill_q4.spv build/sgprobe.spv build/coop_i8.spv build/coop_i8_u4.spv build/coop_i8_u8.spv build/mv_i8.spv \
       build/mv_f16_r1.spv build/mv_f16_r2.spv build/mv_f16_r4.spv \
       build/mv_q4_r1.spv build/mv_q4_r2.spv build/mv_q4_r4.spv build/mv_q4n_r1.spv build/mv_q4n_r2.spv build/mv_q4n_r4.spv \
       $(foreach l,0 1 2,$(foreach r,1 2 4,build/mv_q8_l$(l)_r$(r).spv)) \
      

all: build/bw $(SPV)

build/bw: src/bw.c | build
	$(CC) $(CFLAGS) -o $@ $< -lvulkan -lm

build:
	mkdir -p build

build/stream_v%.spv: shaders/stream.comp shaders/common.glsl | build
	$(GLSLC) $(GFLAGS) -DVEC=$* -o $@ $<
build/stream_nt_v%.spv: shaders/stream.comp shaders/common.glsl | build
	$(GLSLC) $(GFLAGS) -DVEC=$* -DNT=1 -o $@ $<
build/stream_coh_v%.spv: shaders/stream.comp shaders/common.glsl | build
	$(GLSLC) $(GFLAGS) -DVEC=$* -DCOH=1 -o $@ $<
build/fill_%.spv: shaders/fill_%.comp shaders/common.glsl | build
	$(GLSLC) $(GFLAGS) -o $@ $<
build/sgprobe.spv: shaders/sgprobe.comp | build
	$(GLSLC) $(GFLAGS) -o $@ $<
build/mv_f16_r%.spv: shaders/mv_f16.comp | build
	$(GLSLC) $(GFLAGS) -DRPT=$* -o $@ $<
build/mv_q4_r%.spv: shaders/mv_q4.comp | build
	$(GLSLC) $(GFLAGS) -DRPT=$* -o $@ $<
build/mv_q4n_r%.spv: shaders/mv_q4.comp | build
	$(GLSLC) $(GFLAGS) -DRPT=$* -DNOUNPACK=1 -o $@ $<
define Q8RULE
build/mv_q8_l$(1)_r$(2).spv: shaders/mv_q8.comp shaders/common.glsl | build
	$$(GLSLC) $$(GFLAGS) -DLAYOUT=$(1) -DRPT=$(2) -o $$@ $$<
endef
$(foreach l,0 1 2,$(foreach r,1 2 4,$(eval $(call Q8RULE,$(l),$(r)))))
build/coop_i8.spv: shaders/coop_i8.comp | build
	$(GLSLC) $(GFLAGS) -o $@ $<
build/coop_i8_u%.spv: shaders/coop_i8.comp | build
	$(GLSLC) $(GFLAGS) -DKU=$* -o $@ $<
build/mv_i8.spv: shaders/mv_i8.comp | build
	$(GLSLC) $(GFLAGS) -o $@ $<

clean:
	rm -rf build
.PHONY: all clean

# experiment helper for `bw mall` (see src/mall_shim.c); run with LD_PRELOAD=build/mall_shim.so
all: build/mall_shim.so
build/mall_shim.so: src/mall_shim.c | build
	$(CC) -O2 -shared -fPIC -o $@ $< -ldl
