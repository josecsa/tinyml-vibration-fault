/* Bearing fault classifier: log band energies + int8 MLP. No dynamic memory, no OS. */
#ifndef VIBFAULT_H
#define VIBFAULT_H

#include <stdint.h>

#define VF_WINDOW 1024
#define VF_BANDS 64

#ifdef __cplusplus
extern "C" {
#endif

/* x: VF_WINDOW samples of drive-end acceleration (g) at 12 kHz -> VF_BANDS log10 band powers. */
void vf_features(const float *x, float *bands);

/* Float features -> int8 model input. */
void vf_quantize_input(const float *bands, int8_t *q);

/* int8 input -> int8 logits (VF_CLASSES values, see model_data.h). Bit-exact with Python. */
void vf_forward(const int8_t *q_in, int8_t *logits);

/* Whole pipeline. Returns the class index; logits may be NULL. */
int vf_classify(const float *x, int8_t *logits);

#ifdef __cplusplus
}
#endif

#endif
