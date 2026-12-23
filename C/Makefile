CC ?= gcc
CFLAGS ?= -O2 -std=c11 -Wall -Wextra -Werror -Ilib
BUILD := build

.PHONY: all test clean
all: $(BUILD)/test_qkernels

$(BUILD):
	mkdir -p $@

$(BUILD)/test_qkernels: src/model/qkernels.c tests/test_qkernels.c lib/qkernels.h | $(BUILD)
	$(CC) $(CFLAGS) src/model/qkernels.c tests/test_qkernels.c -o $@

test: $(BUILD)/test_qkernels
	./$(BUILD)/test_qkernels

clean:
	rm -rf $(BUILD)
