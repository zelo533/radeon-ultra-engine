# rue-gap build: gcc + glslc, no cmake. Run in the build environment:  make
CC      ?= gcc
CFLAGS  ?= -std=c17 -O2 -g -Wall -Wextra -Wno-unused-parameter -Wno-misleading-indentation -Wno-unused-but-set-variable -Wno-missing-field-initializers
LDLIBS  := -lvulkan -lm -lpthread -rdynamic
GLSLC   ?= glslc
SHADERS := $(patsubst shaders/%.comp,shaders/%.spv,$(wildcard shaders/*.comp))

all: gap $(SHADERS)

gap: gap.c dgc.inc mixed.inc
	$(CC) $(CFLAGS) -o $@ gap.c $(LDLIBS)

shaders/%.spv: shaders/%.comp
	$(GLSLC) --target-env=vulkan1.3 -O $< -o $@

clean:
	rm -f gap shaders/*.spv

.PHONY: all clean

gap-asan: gap.c dgc.inc mixed.inc
	$(CC) -std=c17 -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -o $@ gap.c $(LDLIBS)
