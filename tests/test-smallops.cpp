// Runs the non-matmul part of a muse-glimmer layer (q/k/v -> cache -> attention -> gate, norm -> add -> norm) on CUDA and
// prints the error against a double precision reference. SMALLOPS=0 takes the old kernels, so run it once with and once without.
// usage: test-smallops [n_kv] [rope 0|1] [tree mask 0|1] [first position] [N...]
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static void hadamard(double * x, int n) {
    for (int s = 1; s < n; s *= 2) {
        for (int i = 0; i < n; ++i) {
            if (!(i & s)) {
                const double a = x[i], b = x[i | s];
                x[i]     = a + b;
                x[i | s] = a - b;
            }
        }
    }
    for (int i = 0; i < n; ++i) {
        x[i] /= sqrt((double) n);
    }
}

static void report(const char * what, const std::vector<float> & x, const std::vector<double> & ref) {
    double err = 0, sum = 0, worst = 0;
    for (size_t i = 0; i < x.size(); ++i) {
        const double d = x[i] - ref[i];
        err += d*d;
        sum += ref[i]*ref[i];
        worst = std::max(worst, fabs(d));
    }
    printf("  %-10s rms error %.3e, max %.3e (relative to the rms value)\n", what, sqrt(err/sum), worst/sqrt(sum/x.size()));
}

static void run(ggml_backend_t backend, int n_kv, bool rope, bool tree, int pos0, int N) {
    ggml_context_ptr ctx_in{ggml_init({ggml_tensor_overhead()*64, nullptr, true})};
    ggml_context_ptr ctx   {ggml_init({ggml_tensor_overhead()*64 + ggml_graph_overhead(), nullptr, true})};
    ggml_context * ci = ctx_in.get();
    ggml_context * c  = ctx.get();
    const int E = 6656;

    auto * q  = ggml_new_tensor_3d(ci, GGML_TYPE_F32, 128, 32, N);
    auto * k  = ggml_new_tensor_3d(ci, GGML_TYPE_F32, 128, 2, N);
    auto * v  = ggml_new_tensor_3d(ci, GGML_TYPE_F32, 128, 2, N);
    auto * g  = ggml_new_tensor_2d(ci, GGML_TYPE_F32, 4096, N);
    auto * wq = ggml_new_tensor_1d(ci, GGML_TYPE_F32, 128);
    auto * wk = ggml_new_tensor_1d(ci, GGML_TYPE_F32, 128);
    auto * x  = ggml_new_tensor_2d(ci, GGML_TYPE_F32, E, N);
    auto * r  = ggml_new_tensor_2d(ci, GGML_TYPE_F32, E, N);
    auto * w1 = ggml_new_tensor_1d(ci, GGML_TYPE_F32, E);
    auto * w2 = ggml_new_tensor_1d(ci, GGML_TYPE_F32, E);
    auto * h64  = ggml_new_tensor_2d(ci, GGML_TYPE_F32, 64, 64);
    auto * h128 = ggml_new_tensor_2d(ci, GGML_TYPE_F32, 128, 128);
    auto * pos  = ggml_new_tensor_1d(ci, GGML_TYPE_I32, N);
    auto * idx  = ggml_new_tensor_1d(ci, GGML_TYPE_I64, N);
    auto * mask = ggml_new_tensor_2d(ci, GGML_TYPE_F16, n_kv, N);
    auto * ck   = ggml_new_tensor_2d(ci, GGML_TYPE_Q8_0, 256, n_kv);
    auto * cv   = ggml_new_tensor_2d(ci, GGML_TYPE_Q8_0, 256, n_kv);
    ggml_backend_buffer_ptr buf{ggml_backend_alloc_ctx_tensors(ci, backend)};

    std::mt19937 rng(42);
    std::normal_distribution<float> gauss;
    const auto fill = [&](ggml_tensor * t, float scale, float shift = 0.0f) {
        std::vector<float> d(ggml_nelements(t));
        for (float & y : d) {
            y = gauss(rng)*scale + shift;
        }
        ggml_backend_tensor_set(t, d.data(), 0, ggml_nbytes(t));
        return d;
    };
    const auto dq = fill(q, 2), dk = fill(k, 2), dv = fill(v, 1), dg = fill(g, 2), dx = fill(x, 3), dr = fill(r, 5);
    const auto dwq = fill(wq, 0.2f, 2.5f), dwk = fill(wk, 0, 1), dw1 = fill(w1, 0.3f, 1), dw2 = fill(w2, 0.3f, 1);
    for (ggml_tensor * h : { h64, h128 }) {
        const int n = h->ne[0];
        std::vector<float> d(n*n);
        for (int i = 0; i < n*n; ++i) {
            d[i] = (__builtin_popcount((i/n) & (i%n)) % 2 ? -1 : 1)/sqrtf(n);
        }
        ggml_backend_tensor_set(h, d.data(), 0, ggml_nbytes(h));
    }
    // the new rows go to scattered cells, as after pruning a tree; a tree row sees a random part of the other new rows
    const int n_new = std::max(100, N + 1);
    const int n_mix = N < 64 ? 64 : N % 7 ? N : N + 1; // not a multiple of 7
    std::vector<int32_t> dpos(N);
    std::vector<int64_t> didx(N);
    for (int i = 0; i < N; ++i) {
        dpos[i] = pos0 + (tree ? i/2 : i);
        didx[i] = n_kv - n_new + (tree ? (i*7) % n_mix : i);
    }
    ggml_backend_tensor_set(pos, dpos.data(), 0, ggml_nbytes(pos));
    ggml_backend_tensor_set(idx, didx.data(), 0, ggml_nbytes(idx));
    std::vector<ggml_fp16_t> dm((size_t) n_kv*N);
    const ggml_fp16_t ninf = ggml_fp32_to_fp16(-INFINITY);
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < n_kv; ++j) {
            dm[(size_t) i*n_kv + j] = j < n_kv - n_new && j >= n_kv/10 ? 0 : ninf;
        }
        for (int j = 0; j <= i; ++j) {
            dm[(size_t) i*n_kv + didx[j]] = !tree || j == i || rng()%2 ? 0 : ninf;
        }
    }
    ggml_backend_tensor_set(mask, dm.data(), 0, ggml_nbytes(mask));
    std::vector<uint8_t> dck(ggml_nbytes(ck)), dcv(ggml_nbytes(cv));
    for (auto * d : { &dck, &dcv }) {
        std::vector<float> f((size_t) 256*n_kv);
        for (float & y : f) {
            y = gauss(rng);
        }
        ggml_quantize_chunk(GGML_TYPE_Q8_0, f.data(), d->data(), 0, n_kv, 256, nullptr);
    }
    ggml_backend_tensor_set(ck, dck.data(), 0, dck.size());
    ggml_backend_tensor_set(cv, dcv.data(), 0, dcv.size());

    ggml_cgraph * gf = ggml_new_graph(c);
    const auto had = [&](ggml_tensor * t, ggml_tensor * h) {
        ggml_tensor * y = ggml_mul_mat(c, h, ggml_reshape_2d(c, t, h->ne[0], ggml_nelements(t)/h->ne[0]));
        ggml_mul_mat_set_hint(y, GGML_HINT_SRC0_IS_HADAMARD);
        return ggml_reshape_4d(c, y, t->ne[0], t->ne[1], t->ne[2], t->ne[3]);
    };
    const auto side = [&](ggml_tensor * t, ggml_tensor * w) {
        t = ggml_mul(c, ggml_rms_norm(c, t, 1e-5f), w);
        if (rope) {
            t = ggml_rope_ext(c, t, pos, nullptr, 128, 0, 131072, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        }
        return had(t, h128);
    };
    ggml_tensor * q1 = side(q, wq);
    ggml_tensor * k1 = side(k, wk);
    ggml_tensor * v1 = had(v, h64);
    ggml_set_output(q1);
    ggml_build_forward_expand(gf, q1);
    ggml_build_forward_expand(gf, k1);
    ggml_build_forward_expand(gf, v1);
    ggml_build_forward_expand(gf, ggml_set_rows(c, ck, ggml_view_2d(c, k1, 256, N, k1->nb[2], 0), idx));
    ggml_build_forward_expand(gf, ggml_set_rows(c, cv, ggml_view_2d(c, v1, 256, N, v1->nb[2], 0), idx));
    const auto view = [&](ggml_tensor * t) {
        return ggml_permute(c, ggml_view_4d(c, t, 128, 2, n_kv, 1, 136, 272, 272*n_kv, 0), 0, 2, 1, 3);
    };
    ggml_tensor * fa = ggml_flash_attn_ext(c, ggml_permute(c, q1, 0, 2, 1, 3), view(ck), view(cv), mask, 1/sqrtf(128), 0, 0);
    ggml_tensor * out = ggml_reshape_2d(c, fa, 4096, N);
    out = ggml_mul(c, had(out, h64), ggml_sigmoid(c, g));
    ggml_set_output(out);
    ggml_build_forward_expand(gf, out);
    ggml_tensor * sum  = ggml_add(c, ggml_mul(c, ggml_rms_norm(c, x, 1e-8f), w1), r);
    ggml_tensor * norm = ggml_mul(c, ggml_rms_norm(c, sum, 1e-5f), w2);
    ggml_set_output(norm);
    ggml_set_output(sum);
    ggml_build_forward_expand(gf, norm);

    ggml_backend_ptr cpu{ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr)};
    ggml_backend_t backends[] = { backend, cpu.get() }; // the scheduler runs graph_optimize
    ggml_backend_sched_ptr sched{ggml_backend_sched_new(backends, nullptr, 2, 256, false, true)};
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched.get(), gf));
    GGML_ASSERT(ggml_backend_sched_graph_compute(sched.get(), gf) == GGML_STATUS_SUCCESS);
    const auto get = [](ggml_tensor * t) {
        std::vector<float> d(ggml_nelements(t));
        ggml_backend_tensor_get(t, d.data(), 0, ggml_nbytes(t));
        return d;
    };
    const auto o_q = get(q1), o_attn = get(out), o_sum = get(sum), o_norm = get(norm);
    ggml_backend_tensor_get(ck, dck.data(), 0, dck.size());
    ggml_backend_tensor_get(cv, dcv.data(), 0, dcv.size());

    // reference
    const auto ref_side = [&](const float * t, const std::vector<float> & w, int row, double * y) {
        double s = 0;
        for (int i = 0; i < 128; ++i) {
            s += (double) t[i]*t[i];
        }
        s = 1/sqrt(s/128 + (double) 1e-5f);
        for (int i = 0; i < 128; ++i) {
            y[i] = s*t[i]*w[i];
        }
        for (int i = 0; rope && i < 128; i += 2) {
            const double a = dpos[row]*pow(10000.0, -i/128.0), x0 = y[i], x1 = y[i + 1];
            y[i]     = x0*cos(a) - x1*sin(a);
            y[i + 1] = x0*sin(a) + x1*cos(a);
        }
        hadamard(y, 128);
    };
    const auto row_of = [](const std::vector<uint8_t> & d, size_t cell, int head, double * y) {
        for (int b = 0; b < 4; ++b) {
            const uint8_t * p = d.data() + cell*272 + head*136 + b*34;
            ggml_fp16_t s;
            memcpy(&s, p, 2);
            for (int i = 0; i < 32; ++i) {
                y[32*b + i] = (double) ggml_fp16_to_fp32(s)*(int8_t) p[2 + i];
            }
        }
    };
    std::vector<float>  ck_new, cv_new;
    std::vector<double> ck_ref, cv_ref;
    for (int i = 0; i < N; ++i) {
        for (int h = 0; h < 2; ++h) {
            double a[128], b[128];
            row_of(dck, didx[i], h, b);
            ref_side(&dk[(i*2 + h)*128], dwk, i, a);
            ck_new.insert(ck_new.end(), b, b + 128);
            ck_ref.insert(ck_ref.end(), a, a + 128);
            row_of(dcv, didx[i], h, b);
            std::copy_n(&dv[(i*2 + h)*128], 128, a);
            hadamard(a, 64);
            hadamard(a + 64, 64);
            cv_new.insert(cv_new.end(), b, b + 128);
            cv_ref.insert(cv_ref.end(), a, a + 128);
        }
    }
    std::vector<double> r_q(o_q.size()), r_attn(o_attn.size()), r_sum(o_sum.size()), r_norm(o_norm.size());
#pragma omp parallel for collapse(2)
    for (int i = 0; i < N; ++i) {
        for (int h = 0; h < 32; ++h) {
            double y[128], t[128], o[128] = {}, top = -INFINITY, s = 0;
            ref_side(&dq[(i*32 + h)*128], dwq, i, y);
            std::copy_n(y, 128, &r_q[((size_t) i*32 + h)*128]);
            std::vector<double> l(n_kv, -INFINITY);
            for (int j = 0; j < n_kv; ++j) {
                if (dm[(size_t) i*n_kv + j] == 0) {
                    row_of(dck, j, h/16, t);
                    l[j] = 0;
                    for (int e = 0; e < 128; ++e) {
                        l[j] += y[e]*t[e]/sqrt(128.0);
                    }
                    top = std::max(top, l[j]);
                }
            }
            for (int j = 0; j < n_kv; ++j) {
                if (l[j] > -INFINITY) {
                    const double p = exp(l[j] - top);
                    row_of(dcv, j, h/16, t);
                    s += p;
                    for (int e = 0; e < 128; ++e) {
                        o[e] += p*t[e];
                    }
                }
            }
            hadamard(o, 64);
            hadamard(o + 64, 64);
            for (int e = 0; e < 128; ++e) {
                const size_t at = ((size_t) i*32 + h)*128 + e;
                r_attn[at] = o[e]/s/(1 + exp(-(double) dg[at]));
            }
        }
    }
    for (int i = 0; i < N; ++i) {
        double s = 0, t = 0;
        for (int e = 0; e < E; ++e) {
            s += (double) dx[i*E + e]*dx[i*E + e];
        }
        for (int e = 0; e < E; ++e) {
            r_sum[i*E + e] = dx[i*E + e]/sqrt(s/E + (double) 1e-8f)*dw1[e] + dr[i*E + e];
            t += r_sum[i*E + e]*r_sum[i*E + e];
        }
        for (int e = 0; e < E; ++e) {
            r_norm[i*E + e] = r_sum[i*E + e]/sqrt(t/E + (double) 1e-5f)*dw2[e];
        }
    }
    const auto hash = [](std::initializer_list<std::pair<const void *, size_t>> parts) {
        uint64_t h = 14695981039346656037ull;
        for (const auto & [data, size] : parts) {
            for (size_t i = 0; i < size; ++i) {
                h = (h ^ ((const uint8_t *) data)[i])*1099511628211ull;
            }
        }
        return (unsigned long long) h;
    };
    printf("n_kv %d, N %d, rope %d, tree %d, first position %d, hash of the cache %016llx, of the norms %016llx\n", n_kv, N, rope, tree, pos0,
        hash({ { dck.data(), dck.size() }, { dcv.data(), dcv.size() } }),
        hash({ { o_sum.data(), o_sum.size()*sizeof(float) }, { o_norm.data(), o_norm.size()*sizeof(float) } }));
    report("k cells", ck_new, ck_ref);
    report("v cells", cv_new, cv_ref);
    const char * mode = getenv("SMALLOPS");
    if (mode && (atoi(mode) & 3) != 3) { // the fused kernels keep Q in their own format
        report("q", o_q, r_q);
    }
    report("attention", o_attn, r_attn);
    report("sum", o_sum, r_sum);
    report("norm", o_norm, r_norm);
}

int main(int argc, char ** argv) {
    const auto arg = [&](int i, int def) { return argc > i ? atoi(argv[i]) : def; };
    ggml_backend_load_all();
    ggml_backend_ptr backend{ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr)};
    if (!backend) {
        printf("no GPU, skipped\n");
        return 0;
    }
    if (argc > 5) {
        for (int i = 5; i < argc; ++i) {
            run(backend.get(), arg(1, 0), arg(2, 0), arg(3, 0), arg(4, 0), atoi(argv[i]));
        }
    } else {
        for (int N : { 1, 7, 8, 16, 24 }) {
            run(backend.get(), arg(1, 2560), arg(2, 1), arg(3, 1), arg(4, 1000), N);
        }
    }
}
