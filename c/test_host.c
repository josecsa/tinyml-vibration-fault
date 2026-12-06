/* Host check of the C engine against vectors written by `vibfault export`.
 *
 * vectors.bin layout (little endian):
 *   int32 n_core, int32 n_raw
 *   n_core x (int8 q_in[VF_BANDS], int8 logits[VF_CLASSES])     -> must match exactly
 *   n_raw  x (float x[VF_WINDOW], float bands[VF_BANDS], int32 label, int32 py_pred)
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "model_data.h"
#include "vibfault.h"

static void read_or_die(void *p, size_t n, FILE *f) {
    if (fread(p, 1, n, f) != n) { fprintf(stderr, "short read\n"); exit(2); }
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s vectors.bin\n", argv[0]); return 2; }
    FILE *f = fopen(argv[1], "rb");
    if (!f) { perror(argv[1]); return 2; }
    int32_t n_core, n_raw;
    read_or_die(&n_core, 4, f);
    read_or_die(&n_raw, 4, f);

    int core_mismatch = 0;
    for (int i = 0; i < n_core; i++) {
        int8_t q[VF_BANDS], want[VF_CLASSES], got[VF_CLASSES];
        read_or_die(q, sizeof q, f);
        read_or_die(want, sizeof want, f);
        vf_forward(q, got);
        if (memcmp(got, want, sizeof got)) core_mismatch++;
    }

    static float x[VF_WINDOW];
    float bands[VF_BANDS], want_bands[VF_BANDS];
    int correct = 0, agree = 0;
    double max_diff = 0.0, secs = 0.0;
    for (int i = 0; i < n_raw; i++) {
        int32_t label, py_pred;
        read_or_die(x, sizeof x, f);
        read_or_die(want_bands, sizeof want_bands, f);
        read_or_die(&label, 4, f);
        read_or_die(&py_pred, 4, f);
        vf_features(x, bands);
        for (int b = 0; b < VF_BANDS; b++) {
            double d = fabs((double)bands[b] - want_bands[b]);
            if (d > max_diff) max_diff = d;
        }
        clock_t t0 = clock();
        int pred = vf_classify(x, NULL);
        secs += (double)(clock() - t0) / CLOCKS_PER_SEC;
        correct += pred == label;
        agree += pred == py_pred;
    }
    fclose(f);
    printf("{\"core_vectors\": %d, \"core_mismatches\": %d, \"windows\": %d, "
           "\"accuracy\": %.6f, \"agreement_with_python\": %.6f, "
           "\"max_feature_diff\": %.3e, \"host_us_per_window\": %.2f}\n",
           n_core, core_mismatch, n_raw, n_raw ? (double)correct / n_raw : 0.0,
           n_raw ? (double)agree / n_raw : 0.0, max_diff, n_raw ? 1e6 * secs / n_raw : 0.0);
    return core_mismatch ? 1 : 0;
}
