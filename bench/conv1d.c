// y[i] = sum_k kernel[k] * x[i - k]
// x is padded, length n2 >= n + ks2*2
// y length = n, kernel length = ks (odd)

#include <stddef.h>
#include <immintrin.h>

void conv1d_scalar(float *y, const float *x, const float *kernel,
                   int n, int ks) {
    int ks2 = ks / 2;
    const float *x_center = x + ks2;  // align with actual signal
    for (int i = 0; i < n; i++) {
        float sum = 0.0f;
        for (int k = -ks2; k <= ks2; k++) {
            float xv = x_center[i - k];
            float kv = kernel[k + ks2];
            sum += kv * xv;
        }
        y[i] = sum;
    }
}

void conv1d_avx2(float *y, const float *x, const float *kernel,
                 int n, int ks) {
    int ks2 = ks / 2;
    const float *x_center = x + ks2;
    int i = 0;

    // assume n is multiple of 8 for first pass
    for (; i <= n - 8; i += 8) {
        __m256 sum = _mm256_setzero_ps();
        for (int k = -ks2; k <= ks2; k++) {
            __m256 xvec = _mm256_loadu_ps(&x_center[i - k]);   // x[i-k .. i-k+7]
            float kv = kernel[k + ks2];
            __m256 kvec = _mm256_broadcast_ss(&kv);
            sum = _mm256_fmadd_ps(xvec, kvec, sum);
        }
        _mm256_storeu_ps(&y[i], sum);
    }

    // handle tail (scalar or smaller vector)
    for (; i < n; i++) {
        float sum = 0.0f;
        for (int k = -ks2; k <= ks2; k++) {
            float xv = x_center[i - k];
            float kv = kernel[k + ks2];
            sum += kv * xv;
        }
        y[i] = sum;
    }
}