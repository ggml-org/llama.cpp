// STREAM-like copy and triad with OpenMP, used to get the practical peak
// memory bandwidth of this machine (decode is bandwidth bound).
//
// usage: stream.exe <array_mib> <threads> <repeats>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <omp.h>

int main(int argc, char ** argv) {
    size_t mib = argc > 1 ? (size_t) atoi(argv[1]) : 256;
    int threads = argc > 2 ? atoi(argv[2]) : omp_get_max_threads();
    int repeats = argc > 3 ? atoi(argv[3]) : 10;

    size_t bytes = mib << 20;
    long long n = (long long)(bytes / sizeof(double));

    double * a = (double *) _aligned_malloc(bytes, 64);
    double * b = (double *) _aligned_malloc(bytes, 64);
    double * c = (double *) _aligned_malloc(bytes, 64);
    if (!a || !b || !c) { printf("alloc failed\n"); return 1; }

    #pragma omp parallel for
    for (long long i = 0; i < n; ++i) { a[i] = 1.0; b[i] = 2.0; c[i] = 3.0; }

    omp_set_num_threads(threads);
    omp_set_dynamic(0);

    double best_copy = 1e9, best_triad = 1e9;
    for (int r = 0; r < repeats; ++r) {
        auto t0 = std::chrono::steady_clock::now();
        #pragma omp parallel for schedule(static)
        for (long long i = 0; i < n; ++i) a[i] = b[i];
        auto t1 = std::chrono::steady_clock::now();
        #pragma omp parallel for schedule(static)
        for (long long i = 0; i < n; ++i) a[i] = b[i] + 3.0 * c[i];
        auto t2 = std::chrono::steady_clock::now();

        double copy_s = std::chrono::duration<double>(t1 - t0).count();
        double triad_s = std::chrono::duration<double>(t2 - t1).count();
        if (copy_s < best_copy) best_copy = copy_s;
        if (triad_s < best_triad) best_triad = triad_s;
    }

    double copy_gbs = 2.0 * (double) bytes / best_copy / 1e9;
    double triad_gbs = 3.0 * (double) bytes / best_triad / 1e9;
    printf("{\"array_mib\": %zu, \"threads\": %d, \"copy_gbs\": %.2f, \"triad_gbs\": %.2f}\n",
           mib, threads, copy_gbs, triad_gbs);

    _aligned_free(a); _aligned_free(b); _aligned_free(c);
    return 0;
}
