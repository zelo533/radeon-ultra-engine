# xstage build: gcc + glslc, no cmake. Run in the build environment:  make
CC      ?= gcc
CFLAGS  ?= -std=c17 -O2 -g -Wall -Wextra -Wno-unused-parameter -Wno-missing-field-initializers
LDLIBS  := -lvulkan -lm
GLSLC   ?= glslc
SHADERS := $(patsubst shaders/%.comp,shaders/%.spv,$(wildcard shaders/*.comp))

all: xstage $(SHADERS)

xstage: xstage.c
	$(CC) $(CFLAGS) -o $@ xstage.c $(LDLIBS)

shaders/%.spv: shaders/%.comp
	$(GLSLC) --target-env=vulkan1.3 -O $< -o $@

clean:
	rm -f xstage shaders/*.spv

.PHONY: all clean
