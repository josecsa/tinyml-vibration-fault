/* Bare-metal example for an STM32F4 (Cortex-M4F): classify one window and time it with the
 * DWT cycle counter. Register addresses are from the Cortex-M4 TRM, so it builds without a
 * vendor HAL. Wire accel_read_window() to your accelerometer driver (SPI or I2C DMA). */
#include <stdint.h>

#include "vibfault.h"

#define DEMCR (*(volatile uint32_t *)0xE000EDFCu)
#define DWT_CTRL (*(volatile uint32_t *)0xE0001000u)
#define DWT_CYCCNT (*(volatile uint32_t *)0xE0001004u)
#define CPACR (*(volatile uint32_t *)0xE000ED88u)

static float window[VF_WINDOW];
volatile int last_class;
volatile uint32_t last_cycles;

/* Replace with the real driver: 1024 samples at 12 kHz, in g. */
__attribute__((weak)) void accel_read_window(float *buf) {
    for (unsigned i = 0; i < VF_WINDOW; i++) buf[i] = 0.0f;
}

int main(void) {
    CPACR |= (0xFu << 20);  /* enable the FPU (CP10, CP11) */
    DEMCR |= (1u << 24);    /* TRCENA */
    DWT_CYCCNT = 0;
    DWT_CTRL |= 1u;         /* CYCCNTENA */
    for (;;) {
        accel_read_window(window);
        uint32_t t0 = DWT_CYCCNT;
        last_class = vf_classify(window, 0);
        last_cycles = DWT_CYCCNT - t0;
    }
}
