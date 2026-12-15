# rue-pf2q build: gcc + glslc, no cmake. Run in the build environment:  make
CC      ?= gcc
CFLAGS  ?= -std=c17 -O2 -g -Wall -Wextra -Wno-unused-parameter -Wno-missing-field-initializers
LDLIBS  := -lvulkan -lm
GLSLC   ?= glslc
SHADERS := $(patsubst shaders/%.comp,shaders/%.spv,$(wildcard shaders/*.comp))

all: pf2q $(SHADERS)

pf2q: pf2q.c
	$(CC) $(CFLAGS) -o $@ pf2q.c $(LDLIBS)

shaders/%.spv: shaders/%.comp
	$(GLSLC) --target-env=vulkan1.3 -O $< -o $@

clean:
	rm -f pf2q shaders/*.spv

.PHONY: all clean
