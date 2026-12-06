# Cross-compiles the engine, the model and main.c for a Cortex-M4F and prints the memory use.
CC = arm-none-eabi-gcc
SIZE = arm-none-eabi-size
CFLAGS = -mcpu=cortex-m4 -mthumb -mfpu=fpv4-sp-d16 -mfloat-abi=hard -Os -std=c99 \
         -ffunction-sections -fdata-sections -Wall -Wextra -Werror -I../../c
LDFLAGS = --specs=nano.specs --specs=nosys.specs -Wl,--gc-sections -lm

build/vibfault.elf: main.c ../../c/vibfault.c ../../c/model_data.h ../../c/fft_tables.h
	mkdir -p build
	$(CC) $(CFLAGS) main.c ../../c/vibfault.c $(LDFLAGS) -o $@
	$(SIZE) $@

clean:
	rm -rf build
