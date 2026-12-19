// Small float32 vector helpers for the Xeon Phi (KNC), in inline assembly: GCC does not vectorize for KNC,
// and plain C float code runs on the x87 unit there, one value at a time.
// Loads and stores are unaligned (vloadunpack / vpackstore), so any float pointer works.
#pragma once

#if defined(__k1om__)

// z[i] = x[i] + y[i]. z may be x or y.
static inline void ggml_knc_vec_add_f32(const int n, float * z, const float * x, const float * y) {
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        __asm__ __volatile__ (
            "vloadunpackld\t(%[X]),\t%%zmm0\n\t"
            "vloadunpackhd\t64(%[X]),\t%%zmm0\n\t"
            "vloadunpackld\t(%[Y]),\t%%zmm1\n\t"
            "vloadunpackhd\t64(%[Y]),\t%%zmm1\n\t"
            "vaddps\t%%zmm1,\t%%zmm0,\t%%zmm0\n\t"
            "vpackstorelps\t%%zmm0,\t(%[Z])\n\t"
            "vpackstorehps\t%%zmm0,\t64(%[Z])\n\t"
            :
            : [X] "r" (x + i), [Y] "r" (y + i), [Z] "r" (z + i)
            : "zmm0", "zmm1", "memory");
    }
    for (; i < n; ++i) {
        z[i] = x[i] + y[i];
    }
}

// The sum of x[i]*x[i], in 16 float lanes.
static inline float ggml_knc_vec_sumsq_f32(const int n, const float * x) {
    float acc[16] __attribute__((aligned(64)));
    const int     n16 = n & ~15;
    const float * p   = x;
    const float * e   = x + n16;
    __asm__ __volatile__ (
        "vpxord\t%%zmm1,\t%%zmm1,\t%%zmm1\n\t"
        "cmp\t%[E],\t%[P]\n\t"
        "jae\t2f\n\t"
        "1:\n\t"
        "vloadunpackld\t(%[P]),\t%%zmm0\n\t"
        "vloadunpackhd\t64(%[P]),\t%%zmm0\n\t"
        "add\t$64,\t%[P]\n\t"
        "cmp\t%[E],\t%[P]\n\t"
        "vfmadd231ps\t%%zmm0,\t%%zmm0,\t%%zmm1\n\t"
        "jb\t1b\n\t"
        "2:\n\t"
        "vmovaps\t%%zmm1,\t(%[A])\n\t"
        : [P] "+r" (p)
        : [E] "r" (e), [A] "r" (acc)
        : "zmm0", "zmm1", "cc", "memory");
    float sum = 0.0f;
    for (int l = 0; l < 16; ++l) {
        sum += acc[l];
    }
    for (int i = n16; i < n; ++i) {
        sum += x[i]*x[i];
    }
    return sum;
}

// y[i] = x[i] * s * w[i]. y may be x.
static inline void ggml_knc_vec_scale_mul_f32(const int n, float * y, const float * x, const float s, const float * w) {
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        __asm__ __volatile__ (
            "vbroadcastss\t%[S],\t%%zmm2\n\t"
            "vloadunpackld\t(%[X]),\t%%zmm0\n\t"
            "vloadunpackhd\t64(%[X]),\t%%zmm0\n\t"
            "vloadunpackld\t(%[W]),\t%%zmm1\n\t"
            "vloadunpackhd\t64(%[W]),\t%%zmm1\n\t"
            "vmulps\t%%zmm2,\t%%zmm0,\t%%zmm0\n\t"
            "vmulps\t%%zmm1,\t%%zmm0,\t%%zmm0\n\t"
            "vpackstorelps\t%%zmm0,\t(%[Y])\n\t"
            "vpackstorehps\t%%zmm0,\t64(%[Y])\n\t"
            :
            : [X] "r" (x + i), [W] "r" (w + i), [Y] "r" (y + i), [S] "m" (s)
            : "zmm0", "zmm1", "zmm2", "memory");
    }
    for (; i < n; ++i) {
        y[i] = x[i] * s * w[i];
    }
}

#endif
