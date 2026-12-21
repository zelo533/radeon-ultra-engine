# Build in the build environment (gcc, glslc, Vulkan headers):  make   ->  build/het + build/*.spv
CC ?= gcc
# the host probes use AVX-512 (VNNI for hostdot); the tested host is a Zen 5 part
MARCH ?= native
CFLAGS ?= -std=gnu17 -O2 -Wall -Wextra -Wno-unused-parameter -D_GNU_SOURCE
GLSLC ?= glslc
GFLAGS := --target-env=vulkan1.3 -O
all: build/het build/hostbw build/hostdot build/rd.spv build/mail.spv build/cons.spv build/m5.spv
build:
	mkdir -p build
build/het: src/het.c | build
	$(CC) $(CFLAGS) -march=$(MARCH) -o $@ $< -lvulkan -lm
build/hostbw: src/hostbw.c | build
	$(CC) -std=gnu17 -O2 -Wall -march=$(MARCH) -D_GNU_SOURCE -o $@ $< -lpthread -lm
build/hostdot: src/hostdot.c | build
	$(CC) -std=gnu17 -O2 -Wall -march=$(MARCH) -D_GNU_SOURCE -o $@ $< -lpthread -lm
build/%.spv: shaders/%.comp | build
	$(GLSLC) $(GFLAGS) -o $@ $<
clean:
	rm -rf build
.PHONY: all clean
