#include "vibfault.h"

#include <math.h>

#include "fft_tables.h"
#include "model_data.h"

#define HALF (VF_WINDOW / 2)
#define BINS_PER_BAND (HALF / VF_BANDS)

static float re[VF_WINDOW];
static float im[VF_WINDOW];

/* In-place iterative radix-2 FFT, twiddles from fft_tables.h. */
static void fft(void) {
    for (unsigned i = 1, j = 0; i < VF_WINDOW; i++) {
        unsigned bit = VF_WINDOW >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            float t = re[i]; re[i] = re[j]; re[j] = t;
            t = im[i]; im[i] = im[j]; im[j] = t;
        }
    }
    for (unsigned len = 2; len <= VF_WINDOW; len <<= 1) {
        unsigned step = VF_WINDOW / len;
        for (unsigned i = 0; i < VF_WINDOW; i += len) {
            for (unsigned k = 0; k < len / 2; k++) {
                float wr = VF_TW_COS[k * step], wi = -VF_TW_SIN[k * step];
                unsigned a = i + k, b = a + len / 2;
                float tr = re[b] * wr - im[b] * wi;
                float ti = re[b] * wi + im[b] * wr;
                re[b] = re[a] - tr; im[b] = im[a] - ti;
                re[a] += tr; im[a] += ti;
            }
        }
    }
}

void vf_features(const float *x, float *bands) {
    float mean = 0.0f;
    for (unsigned i = 0; i < VF_WINDOW; i++) mean += x[i];
    mean /= (float)VF_WINDOW;
    for (unsigned i = 0; i < VF_WINDOW; i++) {
        re[i] = (x[i] - mean) * VF_HANN[i];
        im[i] = 0.0f;
    }
    fft();
    for (unsigned b = 0; b < VF_BANDS; b++) {
        float p = 0.0f;
        for (unsigned k = 0; k < BINS_PER_BAND; k++) {
            unsigned bin = 1 + b * BINS_PER_BAND + k; /* skip DC */
            p += re[bin] * re[bin] + im[bin] * im[bin];
        }
        bands[b] = log10f(p / (float)BINS_PER_BAND + 1e-10f);
    }
}

static int8_t clamp8(int32_t v, int32_t lo) {
    return (int8_t)(v < lo ? lo : (v > 127 ? 127 : v));
}

void vf_quantize_input(const float *bands, int8_t *q) {
    for (unsigned i = 0; i < VF_BANDS; i++) {
        float v = rintf(bands[i] / VF_IN_SCALE) + (float)VF_IN_ZERO;
        q[i] = (int8_t)(v < -128.0f ? -128 : (v > 127.0f ? 127 : (int)v));
    }
}

void vf_forward(const int8_t *q_in, int8_t *logits) {
    static int8_t buf[2][VF_MAX_WIDTH];
    const int8_t *in = q_in;
    for (unsigned l = 0; l < VF_N_LAYERS; l++) {
        const vf_layer_t *L = &VF_LAYERS[l];
        int8_t *out = (l == VF_N_LAYERS - 1) ? logits : buf[l & 1];
        for (unsigned o = 0; o < L->n_out; o++) {
            const int8_t *w = L->w + o * L->n_in;
            int32_t acc = L->b[o];
            for (unsigned i = 0; i < L->n_in; i++) acc += ((int32_t)in[i] - L->in_zero) * w[i];
            int64_t r = ((int64_t)acc * L->mult[o] + ((int64_t)1 << (L->shift[o] - 1))) >> L->shift[o];
            out[o] = clamp8((int32_t)r + L->out_zero, L->relu ? L->out_zero : -128);
        }
        in = out;
    }
}

int vf_classify(const float *x, int8_t *logits) {
    float bands[VF_BANDS];
    int8_t q[VF_BANDS], out[VF_CLASSES];
    vf_features(x, bands);
    vf_quantize_input(bands, q);
    vf_forward(q, out);
    int best = 0;
    for (int c = 0; c < VF_CLASSES; c++) {
        if (logits) logits[c] = out[c];
        if (out[c] > out[best]) best = c;
    }
    return best;
}
