#include "mtmd-audio.h"
#include "mtmd-subcontext.h"
#include "models/models.h"

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include <fstream>
#include <algorithm>
#include <functional>

// some of the code here is copied from whisper.cpp

constexpr bool DEBUG = false;

void mtmd_audio_embd_pad_rows(std::vector<float> & embd, size_t n_tokens, size_t n_embd_row, size_t n_embd_out) {
    GGML_ASSERT(n_embd_row > 0 && n_embd_out >= n_embd_row);
    GGML_ASSERT(n_embd_out % n_embd_row == 0);
    GGML_ASSERT(embd.size() == n_tokens * n_embd_row);

    if (n_tokens == 0 || n_embd_out == n_embd_row) {
        return;
    }

    embd.resize(n_tokens * n_embd_out);

    // last to first: a row's source must be read before its slot is overwritten
    for (size_t i = n_tokens; i-- > 1;) {
        auto row = embd.begin() + (i * n_embd_out);
        std::copy_backward(embd.begin() + i * n_embd_row, embd.begin() + (i + 1) * n_embd_row, row + n_embd_row);
        std::fill(row + n_embd_row, embd.begin() + (i + 1) * n_embd_out, 0.0f);
    }

    // row 0 is already in place, only its padding is zeroed
    std::fill(embd.begin() + n_embd_row, embd.begin() + n_embd_out, 0.0f);
}

void mtmd_audio_cache::fill_sin_cos_table(uint32_t n) {
    sin_vals.resize(n);
    cos_vals.resize(n);
    for (uint32_t i = 0; i < n; i++) {
        double theta = (2 * M_PI * i) / n;
        sin_vals[i]  = sinf(theta);
        cos_vals[i]  = cosf(theta);
    }
}

void mtmd_audio_cache::fill_hann_window(uint32_t length, bool periodic) {
    hann_window.resize(length);
    int offset = periodic ? 0 : -1;
    for (uint32_t i = 0; i < length; i++) {
        hann_window[i] = 0.5 * (1.0 - cosf((2.0 * M_PI * i) / (length + offset)));
    }
}

void mtmd_audio_cache::fill_mel_filterbank_matrix(int64_t n_mel,
                                                  int64_t n_fft,
                                                  int   sample_rate,
                                                  float fmin,
                                                  float fmax,
                                                  bool  slaney_area_norm,
                                                  float scale,
                                                  bool  use_htk) {
    GGML_ASSERT(n_mel > 0 && n_fft > 1);
    if (fmax <= 0.0f) {
        fmax = 0.5f * sample_rate;
    }

    std::function<double(double)> hz_to_mel;
    std::function<double(double)> mel_to_hz;

    if (use_htk) {
        hz_to_mel = [](const double f_hz) -> double {
            return 2595.0 * log10(1.0 + f_hz / 700.0);
        };
        mel_to_hz = [](const double m) -> double {
            return 700.0 * (pow(10.0, m / 2595.0) - 1.0);
        };
    } else {
        // Slaney scale (matches librosa default)
        const double min_log_hz  = 1000.0;
        const double lin_slope   = 3 / 200.;
        const double min_log_mel = min_log_hz * lin_slope;
        const double log_step    = log(6.4) / 27.0;
        hz_to_mel = [min_log_hz, lin_slope, log_step, min_log_mel](const double f_hz) -> double {
            return (f_hz < min_log_hz) ? f_hz * lin_slope : min_log_mel + log(f_hz / min_log_hz) / log_step;
        };
        mel_to_hz = [min_log_hz, lin_slope, log_step, min_log_mel](const double m) -> double {
            return (m < min_log_mel) ? m / lin_slope : min_log_hz * exp((m - min_log_mel) * log_step);
        };
    }

    // infer N_fft from n_fft_bins
    const double bin_hz_step = double(sample_rate) / double(n_fft);

    // mel grid: n_mel + 2 edges
    const double        m_lo = hz_to_mel(fmin);
    const double        m_hi = hz_to_mel(fmax);
    std::vector<double> mel_pts(n_mel + 2);
    for (int i = 0; i < n_mel + 2; ++i) {
        mel_pts[i] = m_lo + (m_hi - m_lo) * (double(i) / (n_mel + 1));
    }

    // convert to Hz
    std::vector<double> hz_pts(n_mel + 2);
    for (int i = 0; i < n_mel + 2; ++i) {
        hz_pts[i] = mel_to_hz(mel_pts[i]);
    }

    const int64_t n_fft_bins = n_fft / 2 + 1;

    // Validate allocation size
    if ((size_t)n_mel * (size_t)n_fft_bins > SIZE_MAX) {
        GGML_ASSERT(false && "mel filterbank allocation too large");
    }

    // filterbank
    std::vector<float> out((size_t)n_mel * (size_t)n_fft_bins, 0);
    for (int64_t m = 0; m < n_mel; ++m) {
        const double f_left   = hz_pts[m];
        const double f_center = hz_pts[m + 1];
        const double f_right  = hz_pts[m + 2];

        const double denom_l = std::max(1e-30, f_center - f_left);
        const double denom_r = std::max(1e-30, f_right - f_center);
        const double enorm   = slaney_area_norm ? (2.0 / std::max(1e-30, f_right - f_left)) : 1.0;

        for (int k = 0; k < n_fft_bins; ++k) {
            const double f = k * bin_hz_step;
            double       w = 0.0;
            if (f >= f_left && f <= f_center) {
                w = (f - f_left) / denom_l;
            } else if (f > f_center && f <= f_right) {
                w = (f_right - f) / denom_r;
            }
            out[size_t(m) * size_t(n_fft_bins) + size_t(k)] = float(w * enorm * scale);
        }
    }

    filters.n_mel = n_mel;
    filters.n_fft = n_fft;
    filters.data  = std::move(out);

    if (DEBUG) {  // debug
        for (size_t i = 0; i < filters.data.size(); ++i) {
            if (filters.data[i] != 0.0f) {
                printf("filters[%zu] = %f\n", i, filters.data[i] * 1000.0f);
            }
        }
    }
}

// FFT/IFFT of N = n_sub * n_odd points (n_sub a power of two, n_odd odd): batched odd-size DFT of the n_sub subsequences into bit-reversed blocks, then iterative radix-2 stages
// matches the previous recursive implementation for finite inputs (the twiddle-1 multiply of the first stage is skipped when n_odd == 1)
// Template parameters:
//   Inverse: false = FFT with exp(-2 pi i k / N), no scaling
//            true  = IFFT with exp(+2 pi i k / N), scales by 1/N (1/n_odd in the DFT, 0.5 per stage)
//   RealInput: true = input is real-valued (stride 1)
//              false = input is complex-valued (interleaved real/imag, stride 2)
// in is not modified, out needs 2 * N floats + 2 * max(N / 2, n_sub) floats of scratch
template <bool Inverse, bool RealInput>
static void fft_impl(const mtmd_audio_cache & cache, const float * in, int N, float * out) {
    GGML_ASSERT(N > 0);
    const int n_sin_cos_vals = cache.sin_vals.size();

    constexpr float sign  = Inverse ? 1.0f : -1.0f;
    constexpr float scale = Inverse ? 0.5f : 1.0f;
    constexpr int   n_in  = RealInput ? 1 : 2; // floats per input value

    int n_odd = N;
    while (n_odd % 2 == 0) {
        n_odd /= 2;
    }
    const int n_sub = N / n_odd;

    // j = bitrev(r) for r = 0, 1, ...: add 1 to j starting from its highest bit h
    auto bitrev_next = [](int & j, int h) {
        for (; j & h; h >>= 1) {
            j ^= h;
        }
        j |= h;
    };

    float * scratch = out + 2 * N;
    int     len     = 2 * n_odd; // size of the blocks after the next stage
    if (n_odd > 1) {
        const int   sin_cos_step = n_sin_cos_vals / n_odd;
        const float dft_scale    = Inverse ? (1.0f / n_odd) : 1.0f;
        float * acc = scratch;
        for (int k = 0; k < n_odd; k++) {
            std::fill(acc, acc + 2 * n_sub, 0.0f);
            int idx = 0; // (k * n * sin_cos_step) % n_sin_cos_vals
            for (int n = 0; n < n_odd; n++) {
                const float   cos_val = cache.cos_vals[idx];
                const float   sin_val = cache.sin_vals[idx];
                const float * x       = in + n * n_sub * n_in;
                for (int r = 0; r < n_sub; r++) {
                    if constexpr (RealInput) {
                        acc[2 * r + 0] += x[r] * cos_val;
                        acc[2 * r + 1] += sign * x[r] * sin_val;
                    } else {
                        // (a + bi) * (cos + sign*i*sin) = (a*cos - sign*b*sin) + (sign*a*sin + b*cos)i
                        acc[2 * r + 0] += x[2 * r + 0] * cos_val - sign * x[2 * r + 1] * sin_val;
                        acc[2 * r + 1] += sign * x[2 * r + 0] * sin_val + x[2 * r + 1] * cos_val;
                    }
                }
                idx += k * sin_cos_step;
                if (idx >= n_sin_cos_vals) {
                    idx -= n_sin_cos_vals;
                }
            }
            for (int r = 0, j = 0; r < n_sub; r++, bitrev_next(j, n_sub / 2)) {
                out[2 * (j * n_odd + k) + 0] = acc[2 * r + 0] * dft_scale;
                out[2 * (j * n_odd + k) + 1] = acc[2 * r + 1] * dft_scale;
            }
        }
    } else if (N == 1) {
        out[0] = in[0];
        out[1] = RealInput ? 0.0f : in[1];
        return;
    } else {
        // size 1 subsequences: the values r and r + N / 2 form block bitrev(r) of the first stage
        const int half_N = N / 2;
        for (int j = 0, r = 0; j < half_N; j++, bitrev_next(r, half_N / 2)) {
            const float * a = in + r * n_in;
            const float * b = in + (r + half_N) * n_in;
            if constexpr (RealInput) {
                out[4 * j + 0] = scale * (a[0] + b[0]);
                out[4 * j + 1] = 0.0f;
                out[4 * j + 2] = scale * (a[0] - b[0]);
                out[4 * j + 3] = 0.0f;
            } else {
                out[4 * j + 0] = scale * (a[0] + b[0]);
                out[4 * j + 1] = scale * (a[1] + b[1]);
                out[4 * j + 2] = scale * (a[0] - b[0]);
                out[4 * j + 3] = scale * (a[1] - b[1]);
            }
        }
        len = 4;
    }

    for (; len <= N; len *= 2) {
        const int half_N       = len / 2;
        const int sin_cos_step = n_sin_cos_vals / len;
        // twiddles of this stage, contiguous
        float * twiddle = scratch;
        for (int k = 0; k < half_N; k++) {
            twiddle[2 * k + 0] = cache.cos_vals[k * sin_cos_step];  // t = 2*M_PI*k/len
            twiddle[2 * k + 1] = sign * cache.sin_vals[k * sin_cos_step];
        }
        for (int i = 0; i < N; i += len) {
            float * even_fft = out + 2 * i;
            float * odd_fft  = even_fft + 2 * half_N;
            for (int k = 0; k < half_N; k++) {
                const float re      = twiddle[2 * k + 0];
                const float im      = twiddle[2 * k + 1];
                const float re_even = even_fft[2 * k + 0];
                const float im_even = even_fft[2 * k + 1];
                const float re_odd  = odd_fft[2 * k + 0];
                const float im_odd  = odd_fft[2 * k + 1];

                even_fft[2 * k + 0] = scale * (re_even + re * re_odd - im * im_odd);
                even_fft[2 * k + 1] = scale * (im_even + re * im_odd + im * re_odd);

                odd_fft[2 * k + 0] = scale * (re_even - re * re_odd + im * im_odd);
                odd_fft[2 * k + 1] = scale * (im_even - re * im_odd - im * re_odd);
            }
        }
    }
}

// Forward FFT for real input (used by mel spectrogram)
static void fft(const mtmd_audio_cache & cache, const float * in, int N, float * out) {
    fft_impl<false, true>(cache, in, N, out);
}

// Inverse FFT for complex input
static void ifft(const mtmd_audio_cache & cache, const float * in, int N, float * out) {
    fft_impl<true, false>(cache, in, N, out);
}

void mtmd_audio_fft(const mtmd_audio_cache & cache, const float * in, int N, float * out) {
    fft(cache, in, N, out);
}

void mtmd_audio_ifft(const mtmd_audio_cache & cache, const float * in, int N, float * out) {
    ifft(cache, in, N, out);
}

static void mtmd_audio_fill_entries(std::vector<mtmd_audio_mel> & mels, bool shape_only, std::vector<mtmd_image_f32> & entries) {
    entries.clear();
    for (auto & mel : mels) {
        GGML_ASSERT(mel.n_len <= INT32_MAX && mel.n_len >= 0);
        GGML_ASSERT(mel.n_mel <= INT32_MAX && mel.n_mel >= 0);
        mtmd_image_f32 entry;
        entry.set_size({(int) mel.n_len, (int) mel.n_mel}, shape_only || mel.data.empty(), /* is_audio */ true);
        entry.audio_n_ctx = (int32_t) mel.n_ctx;
        if (!entry.is_placeholder()) {
            entry.cpy_buf(mel.data);
        }
        entries.push_back(std::move(entry));
    }
}

mtmd_audio_preproc_out mtmd_audio_preprocessor::preprocess(const float * samples, size_t n_samples) const {
    mtmd_audio_preproc_out out;
    const bool deferred = mel_config.cache != nullptr;
    std::vector<mtmd_audio_mel> mels;
    if (process(samples, n_samples, mels, deferred)) {
        mtmd_audio_fill_entries(mels, deferred, out.entries);
        if (deferred) {
            out.samples.assign(samples, samples + n_samples);
        }
    }
    return out;
}

bool mtmd_audio_preprocessor::compute(mtmd_audio_preproc_out & out) const {
    if (!out.needs_compute()) {
        return true;
    }
    std::vector<mtmd_audio_mel> mels;
    if (!process(out.samples.data(), out.samples.size(), mels, false)) {
        return false;
    }
    mtmd_audio_fill_entries(mels, false, out.entries);
    out.samples = {};
    return true;
}

void mtmd_audio_log_mel_frame(const mtmd_audio_cache & cache, const float * samples, int n_fft, int n_mel, float * out) {
    const int n_fft_bins = n_fft / 2 + 1;
    GGML_ASSERT((int) cache.hann_window.size() == n_fft);
    GGML_ASSERT(cache.filters.n_mel == n_mel && cache.filters.n_fft == n_fft);

    std::vector<float> fft_in(n_fft * 2, 0.0f);
    std::vector<float> fft_out(n_fft * 2 * 2 * 2);
    for (int j = 0; j < n_fft; j++) {
        fft_in[j] = cache.hann_window[j] * samples[j];
    }
    fft(cache, fft_in.data(), n_fft, fft_out.data());

    for (int j = 0; j < n_fft_bins; j++) {
        fft_out[j] = fft_out[2 * j + 0] * fft_out[2 * j + 0] + fft_out[2 * j + 1] * fft_out[2 * j + 1];
    }

    for (int j = 0; j < n_mel; j++) {
        double sum = 0.0;
        for (int k = 0; k < n_fft_bins; k++) {
            sum += fft_out[k] * cache.filters.data[(size_t) j * n_fft_bins + k];
        }
        out[j] = log10(std::max(sum, 1e-10));
    }
}

// ref: https://github.com/openai/whisper/blob/main/whisper/audio.py#L110-L157
static bool log_mel_spectrogram(
        const float * samples,
        const int     n_samples_in,
        const mtmd_audio_mel_config & params,
        const bool    shape_only,
        mtmd_audio_mel & out) {
    //const int64_t t_start_us = ggml_time_us();

    out.n_len_org = n_samples_in;
    int n_samples = n_samples_in;

    const auto & cache = *params.cache;

    // Hann window
    const float * hann       = cache.hann_window.data();
    const int     frame_size = (params.n_fft_bins - 1) * 2;
    const int     frame_step = params.hop_length;

    // Padding
    std::vector<float> samples_padded;
    if (params.no_padding) {
        // no padding, use samples as-is
        samples_padded = std::vector<float>(samples, samples + n_samples);
        samples = samples_padded.data();
        n_samples = samples_padded.size();
    } else if (params.center_padding) {
        const auto pad_amount = frame_size / 2;
        samples_padded = std::vector<float>(n_samples + 2 * pad_amount, 0);
        std::copy(samples, samples + n_samples, samples_padded.data() + pad_amount);
        samples = samples_padded.data();
        n_samples = samples_padded.size();
    } else {
        // existing padding logic
        int64_t stage_1_pad = params.sample_rate * 30;
        int64_t stage_2_pad = frame_size / 2;
        samples_padded.resize(n_samples + stage_1_pad + stage_2_pad * 2);
        std::copy(samples, samples + n_samples, samples_padded.begin() + stage_2_pad);
        // pad 30 seconds of zeros at the end of audio (480,000 samples) + reflective pad 200 samples at the end of audio
        std::fill(samples_padded.begin() + n_samples + stage_2_pad, samples_padded.begin() + n_samples + stage_1_pad + 2 * stage_2_pad, 0);
        // reflective pad 200 samples at the beginning of audio
        if (n_samples < stage_2_pad + 1) {
            // TODO: Handle short audio differently or return error
            return false;
        }
        std::reverse_copy(samples + 1, samples + 1 + stage_2_pad, samples_padded.begin());

        // expose the padded buffer to downstream FFT and to out.n_len computation
        // mirrors the no_padding and center_padding branches above
        samples   = samples_padded.data();
        n_samples = samples_padded.size();
    }

    // preemphasis
    if (params.preemph) {
        const int   pad_amount = frame_size / 2;
        const float preemph = 0.97f;
        float       prev = samples_padded[pad_amount];
        for (int i = pad_amount + 1; i + pad_amount < n_samples; ++i) {
            float cur = samples_padded[i];
            samples_padded[i] = cur - preemph * prev;
            prev = cur;
        }
    }

    // pad hann window if it's smaller than frame_size
    // TODO: probably unnecessary here? (or better doing it in g_cache?)
    std::vector<float> hann_window_padded;
    if (params.hann_window_size < frame_size) {
        hann_window_padded.resize(frame_size);
        const int padding = (frame_size - params.hann_window_size) / 2;
        std::copy(hann, hann + params.hann_window_size, &hann_window_padded[padding]);
        hann = hann_window_padded.data();
    }


    GGML_ASSERT(params.n_fft_bins > 0);
    GGML_ASSERT(params.hop_length > 0);
    out.n_mel = params.n_mel;
    out.n_len = (n_samples - frame_size) / frame_step + 1;
    // Validate dimensions before allocation to prevent integer overflow
    if (out.n_mel <= 0 || out.n_len <= 0) {
        LOG_ERR("%s: invalid mel dimensions n_mel=%lld n_len=%lld\n", __func__, (long long)out.n_mel, (long long)out.n_len);
        return false;
    }
    const size_t total_size = (size_t)out.n_mel * (size_t)out.n_len;
    if (total_size > SIZE_MAX / sizeof(float)) {
        LOG_ERR("%s: size overflow: n_mel=%lld n_len=%lld\n", __func__, (long long)out.n_mel, (long long)out.n_len);
        return false;
    }
    if (n_samples < frame_size) {
        LOG_ERR("%s: not enough samples after padding\n", __func__);
        return false;
    }
    out.data.resize(total_size);

    if (!shape_only && !mtmd_audio_log_mel(params, samples_padded.data(), hann, out.n_len, out.data.data())) {
        return false;
    }

    const int64_t effective_n_len = n_samples_in / frame_step;
    if (params.norm_per_feature) {
        if (effective_n_len <= 1) {
            LOG_ERR("%s: audio too short for per-feature normalization (n=%lld)\n", __func__, (long long) effective_n_len);
            return false;
        }
        for (int64_t i = 0; i < out.n_mel; i++) {
            double mean = 0;
            for (int64_t j = 0; j < effective_n_len; ++j) {
                mean += out.data[(size_t)i * out.n_len + j];
            }
            mean /= effective_n_len;

            double var = 0.0;
            for (int64_t j = 0; j < effective_n_len; ++j) {
                const double value = out.data[(size_t)i * out.n_len + j] - mean;
                var += value * value;
            }
            var /= effective_n_len - 1;  // unbiased
            const double mstd = params.std_eps_after_sqrt ? std::sqrt(var) + 1e-5 : std::sqrt(var + 1e-5);

            for (int64_t j = 0; j < effective_n_len; ++j) {
                auto &value = out.data[(size_t)i * out.n_len + j];
                value        = (value - mean) / mstd;
            }

            // pad the rest with zeros
            for (int64_t j = effective_n_len; j < out.n_len; ++j) {
                out.data[(size_t)i * out.n_len + j] = 0.0;
            }
        }
    } else if (!params.no_padding) {
        // Whisper-style clamping and normalization (NOT used by Gemma4)
        double mmax = -1e20;
        const size_t mel_size = (size_t)out.n_mel * (size_t)out.n_len;
        for (size_t i = 0; i < mel_size; i++) {
            if (out.data[i] > mmax) {
                mmax = out.data[i];
            }
        }

        mmax -= 8.0;

        for (size_t i = 0; i < mel_size; i++) {
            if (out.data[i] < mmax) {
                out.data[i] = mmax;
            }
            out.data[i] = (out.data[i] + 4.0)/4.0;
        }
    }

    // Dump log_mel_spectrogram
    if (DEBUG) {
        std::ofstream outFile("log_mel_spectrogram.json");
        outFile << "[";
        for (uint64_t i = 0; i < out.data.size() - 1; i++) {
            outFile << out.data[i] << ", ";
        }
        outFile << out.data[out.data.size() - 1] << "]";
        outFile.close();
    }

    return true;
}

//
// mtmd_audio_preprocessor_whisper
//

void mtmd_audio_preprocessor_whisper::initialize() {
    cache.fill_sin_cos_table(hparams.audio_n_fft);
    cache.fill_hann_window(hparams.audio_window_len, true);
    cache.fill_mel_filterbank_matrix(hparams.n_mel_bins, hparams.audio_n_fft, hparams.audio_sample_rate);

    mel_config.n_mel            = hparams.n_mel_bins;
    mel_config.n_fft_bins       = 1 + (hparams.audio_n_fft / 2);
    mel_config.hann_window_size = hparams.audio_window_len;
    mel_config.hop_length       = hparams.audio_hop_len;
    mel_config.sample_rate      = hparams.audio_sample_rate;
    mel_config.center_padding   = false;
    mel_config.preemph          = 0.0f;  // disabled
    mel_config.use_natural_log  = false;
    mel_config.norm_per_feature = false;
    mel_config.cache            = &cache;
}

bool mtmd_audio_preprocessor_whisper::process(const float *                 samples,
                                              size_t                        n_samples,
                                              std::vector<mtmd_audio_mel> & output,
                                              bool                          shape_only) const {
    if (n_samples == 0) {
        // empty audio
        return false;
    }

    std::vector<float> smpl;
    // reflection padding needs one sample plus half an FFT window
    size_t min_samples = (size_t) hparams.audio_n_fft / 2 + 1;
    if (n_samples < min_samples) {
        smpl.resize(min_samples, 0.0f);
        std::memcpy(smpl.data(), samples, n_samples * sizeof(float));
        samples   = smpl.data();
        n_samples = smpl.size();
    }

    // make sure the cache is initialized
    GGML_ASSERT(!cache.sin_vals.empty());
    GGML_ASSERT(!cache.cos_vals.empty());
    GGML_ASSERT(!cache.filters.data.empty());

    mtmd_audio_mel out_full;
    bool           ok = log_mel_spectrogram(samples, n_samples, mel_config, shape_only, out_full);
    if (!ok) {
        return false;
    }

    // because the cgraph only accepts 3000 frames each, we need to split the mel
    // we always expect the mel to have 3000 silent frames at the end
    if (DEBUG) {
        printf("output: n_mel = %d, n_len = %d\n", (int) out_full.n_mel, (int) out_full.n_len);
    }
    const size_t frames_per_chunk = 3000;
    GGML_ASSERT((size_t) out_full.n_len > frames_per_chunk);
    // round up, so a partial audio frame is not dropped with the padding
    const size_t n_audio_frames = (n_samples - 1) / (size_t) mel_config.hop_length + 1;
    for (size_t off = 0; off < n_audio_frames; off += frames_per_chunk) {
        int64_t n_len = std::min((int64_t)frames_per_chunk, out_full.n_len - (int64_t)off);
        if (n_len < (int64_t)frames_per_chunk) {
            break;  // last incomplete chunk will always be a padded chunk, safe to ignore
        }

        mtmd_audio_mel out_chunk;
        out_chunk.n_len     = n_len;
        out_chunk.n_mel     = out_full.n_mel;
        out_chunk.n_len_org = out_full.n_mel;  // unused
        out_chunk.data.reserve((size_t)out_chunk.n_mel * (size_t)out_chunk.n_len);

        for (int64_t i = 0; i < out_full.n_mel; i++) {
            auto src = out_full.data.begin() + (size_t)i * out_full.n_len + off;
            out_chunk.data.insert(out_chunk.data.end(), src, src + frames_per_chunk);
        }

        output.push_back(std::move(out_chunk));
    }

    return true;
}

//
// mtmd_audio_preprocessor_qwen3a
//
// Matches the Python WhisperFeatureExtractor called with truncation=False:
//   - reflection padding of n_fft/2 samples at each end (center=True)
//   - the last STFT frame is dropped, giving n_samples / hop_length frames
//   - Whisper-style log10 + (max-8)/4 normalization over the kept frames
//   - output split into 800-frame (n_window_infer) windows; the graph
//     zero-pads the last 100-frame chunk
//

void mtmd_audio_preprocessor_qwen3a::initialize() {
    cache.fill_sin_cos_table(hparams.audio_n_fft);
    cache.fill_hann_window(hparams.audio_window_len, true);
    cache.fill_mel_filterbank_matrix(hparams.n_mel_bins, hparams.audio_n_fft, hparams.audio_sample_rate);

    mel_config.n_mel            = hparams.n_mel_bins;
    mel_config.n_fft_bins       = 1 + (hparams.audio_n_fft / 2);
    mel_config.hann_window_size = hparams.audio_window_len;
    mel_config.hop_length       = hparams.audio_hop_len;
    mel_config.sample_rate      = hparams.audio_sample_rate;
    mel_config.no_padding       = true; // reflection padding applied in preprocess()
    mel_config.use_natural_log  = false; // log10
    mel_config.cache            = &cache;
}

bool mtmd_audio_preprocessor_qwen3a::process(const float *                 samples,
                                              size_t                        n_samples,
                                              std::vector<mtmd_audio_mel> & output,
                                              bool                          shape_only) const {
    if (n_samples == 0) {
        return false;
    }

    GGML_ASSERT(!cache.sin_vals.empty());
    GGML_ASSERT(!cache.cos_vals.empty());
    GGML_ASSERT(!cache.filters.data.empty());

    // Reflection-pad n_fft/2 samples at each end, matching WhisperFeatureExtractor center=True
    const int pad = hparams.audio_n_fft / 2; // = 200

    std::vector<float> padded(n_samples + 2 * pad, 0.0f);
    // Reflect start: padded[0..pad-1] = samples[pad..1] (reversed)
    for (int i = 0; i < pad; i++) {
        int src = pad - i; // samples[pad], samples[pad-1], ..., samples[1]
        padded[i] = (src < (int)n_samples) ? samples[src] : 0.0f;
    }
    std::copy(samples, samples + n_samples, padded.begin() + pad);
    // Reflect end: padded[n+pad..n+2*pad-1] = samples[n-2..n-pad-1] (reversed)
    for (int i = 0; i < pad; i++) {
        int src = (int)n_samples - 2 - i; // samples[n-2], samples[n-3], ...
        padded[n_samples + pad + i] = (src >= 0) ? samples[src] : 0.0f;
    }

    mtmd_audio_mel mel_full;
    bool ok = log_mel_spectrogram(padded.data(), (int)padded.size(), mel_config, shape_only, mel_full);
    if (!ok) {
        return false;
    }

    // WhisperFeatureExtractor drops the last STFT frame, keeping n_samples / hop_length frames;
    // sub-hop clips would give 0 frames, clamp to 1 so the cgraph stays non-empty
    const int64_t n_eff = std::max<int64_t>(1, std::min(mel_full.n_len - 1, (int64_t)(n_samples / hparams.audio_hop_len)));

    // Whisper-style normalization over the kept frames: clamp to (max - 8), scale to [-1, 1]
    if (!shape_only) {
        double mmax = -1e20;
        for (int64_t m = 0; m < mel_full.n_mel; m++) {
            for (int64_t t = 0; t < n_eff; t++) {
                mmax = std::max(mmax, (double)mel_full.data[m * mel_full.n_len + t]);
            }
        }
        mmax -= 8.0;
        for (float & v : mel_full.data) {
            v = (std::max((double)v, mmax) + 4.0) / 4.0;
        }
    }

    // Split into inference windows matching n_window_infer=800 from model config.
    // The mtmd caller loops over output entries, so long audio is handled automatically.
    const int window_size = 800; // mel frames per forward pass (n_window_infer=800)

    for (int64_t off = 0; off < n_eff; off += window_size) {
        const int64_t win_eff  = std::min((int64_t)window_size, n_eff - off);

        mtmd_audio_mel out;
        out.n_mel     = mel_full.n_mel;
        out.n_len     = win_eff;
        out.n_len_org = win_eff;
        out.data.assign((size_t)out.n_mel * (size_t)out.n_len, 0.0f);
        for (int64_t m = 0; m < out.n_mel; m++) {
            const int64_t copy_len = std::min((int64_t)win_eff, mel_full.n_len - off);
            if (copy_len > 0) {
                std::copy(mel_full.data.begin() + (size_t)m * mel_full.n_len + off,
                          mel_full.data.begin() + (size_t)m * mel_full.n_len + off + copy_len,
                          out.data.begin()      + (size_t)m * out.n_len);
            }
        }
        output.push_back(std::move(out));
    }
    return true;
}

//
// mtmd_audio_preprocessor_fish_rt
//
// Matches LogMelSpectrogram of audio_mel.py (fishaudio/realtime1-mini-atd), used by the thinker:
//   - the waveform is zero-padded to a multiple of 640 samples
//   - center=False STFT, log10 mel, clamped to a fixed floor, then (x + 4) / 4
//

bool mtmd_audio_preprocessor_fish_rt::process(const float *                 samples,
                                               size_t                        n_samples,
                                               std::vector<mtmd_audio_mel> & output,
                                               bool                          shape_only) const {
    using g = mtmd_graph_fish_rt_a;

    if (n_samples == 0) {
        return false;
    }

    std::vector<float> padded((n_samples + g::pad_multiple - 1) / g::pad_multiple * g::pad_multiple, 0.0f);
    std::copy(samples, samples + n_samples, padded.begin());

    mtmd_audio_mel mel;
    if (!log_mel_spectrogram(padded.data(), (int) padded.size(), mel_config, shape_only, mel)) {
        return false;
    }
    if (!shape_only) {
        for (float & v : mel.data) {
            v = (std::max(v, g::log_floor) + 4.0f) / 4.0f;
        }
    }
    output.push_back(std::move(mel));
    return true;
}

//
// mtmd_audio_preprocessor_dots3note
//
// Matches Dots3NoteFeatureExtractor: the waveform is split into audio_chunk_len chunks and each chunk gets
// its own whisper-style log-mel (center=True, log10 + (max-8)/4). Only sample_length//hop frames
// per chunk are valid; the reference masks everything beyond them, so we emit exactly that many.
//

void mtmd_audio_preprocessor_dots3note::initialize() {
    cache.fill_sin_cos_table(hparams.audio_n_fft);
    cache.fill_hann_window(hparams.audio_window_len, true);
    cache.fill_mel_filterbank_matrix(hparams.n_mel_bins, hparams.audio_n_fft, hparams.audio_sample_rate);

    mel_config.n_mel            = hparams.n_mel_bins;
    mel_config.n_fft_bins       = 1 + (hparams.audio_n_fft / 2);
    mel_config.hann_window_size = hparams.audio_window_len;
    mel_config.hop_length       = hparams.audio_hop_len;
    mel_config.sample_rate      = hparams.audio_sample_rate;
    mel_config.no_padding       = true; // padding applied in preprocess()
    mel_config.use_natural_log  = false;
    mel_config.cache            = &cache;
}

bool mtmd_audio_preprocessor_dots3note::process(const float *                 samples,
                                                size_t                        n_samples,
                                                std::vector<mtmd_audio_mel> & output,
                                                bool                          shape_only) const {
    if (n_samples == 0) {
        return false;
    }

    GGML_ASSERT(!cache.sin_vals.empty());
    GGML_ASSERT(!cache.cos_vals.empty());
    GGML_ASSERT(!cache.filters.data.empty());

    const int    pad           = hparams.audio_n_fft / 2; // center=True padding
    const int    hop           = hparams.audio_hop_len;
    const size_t chunk_samples = (size_t) hparams.audio_chunk_len * hparams.audio_sample_rate;

    for (size_t start = 0; start < n_samples; start += chunk_samples) {
        const size_t n_chunk = std::min(chunk_samples, n_samples - start);
        const float * chunk  = samples + start;

        const int64_t n_valid = n_chunk / hop;
        if (n_valid == 0) {
            continue; // sub-hop tail, contributes no frames
        }

        // reflect-pad the start; the reference zero-pads partial chunks to the chunk length before the STFT,
        // so a partial chunk sees zeros past its end while a full chunk reflects its own tail
        std::vector<float> padded(n_chunk + 2 * pad, 0.0f);
        for (int i = 0; i < pad; i++) {
            int src = pad - i;
            padded[i] = (src < (int) n_chunk) ? chunk[src] : 0.0f;
        }
        std::copy(chunk, chunk + n_chunk, padded.begin() + pad);
        if (n_chunk == chunk_samples) {
            for (int i = 0; i < pad; i++) {
                int src = (int) n_chunk - 2 - i;
                padded[n_chunk + pad + i] = (src >= 0) ? chunk[src] : 0.0f;
            }
        }

        mtmd_audio_mel mel_full;
        if (!log_mel_spectrogram(padded.data(), (int) padded.size(), mel_config, shape_only, mel_full)) {
            return false;
        }
        GGML_ASSERT(mel_full.n_len >= n_valid);

        // per-chunk whisper-style normalization, then keep only the valid frames
        mtmd_audio_mel out;
        out.n_mel     = mel_full.n_mel;
        out.n_len     = n_valid;
        out.n_len_org = n_valid;
        out.data.resize((size_t) out.n_mel * (size_t) out.n_len);

        double mmax = -1e20;
        for (int64_t m = 0; m < out.n_mel; m++) {
            for (int64_t t = 0; t < n_valid; t++) {
                mmax = std::max(mmax, (double) mel_full.data[(size_t) m * mel_full.n_len + t]);
            }
        }
        mmax -= 8.0;
        for (int64_t m = 0; m < out.n_mel; m++) {
            for (int64_t t = 0; t < n_valid; t++) {
                const double v = std::max((double) mel_full.data[(size_t) m * mel_full.n_len + t], mmax);
                out.data[(size_t) m * n_valid + t] = (float) ((v + 4.0) / 4.0);
            }
        }

        output.push_back(std::move(out));
    }
    return !output.empty();
}

bool mtmd_audio_preprocessor_higgs_audio::process(const float *                 samples,
                                                   size_t                        n_samples,
                                                   std::vector<mtmd_audio_mel> & output,
                                                   bool                          shape_only) const {
    if (!mtmd_audio_preprocessor_dots3note::process(samples, n_samples, output, shape_only)) {
        return false;
    }
    // a tail under 3 frames gives no token, the reference drops it too
    if (output.size() > 1 && output.back().n_len < 3) {
        output.pop_back();
    }
    return !output.empty() && output.back().n_len >= 3;
}

//
// mtmd_audio_preprocessor_mimo_audio
//
// Matches torchaudio.transforms.MelSpectrogram(power=1.0, center=True) followed by
// log(clip(spec, min=1e-7)): HTK mel scale, no Slaney area norm, magnitude (not power)
// spectrogram, natural log, reflect-padded by n_fft/2 on each side.
//

void mtmd_audio_preprocessor_mimo_audio::initialize() {
    cache.fill_sin_cos_table(hparams.audio_n_fft);
    cache.fill_hann_window(hparams.audio_window_len, true);
    cache.fill_mel_filterbank_matrix(
        hparams.n_mel_bins, hparams.audio_n_fft, hparams.audio_sample_rate,
        0.0f, hparams.audio_sample_rate / 2.0f,
        /*slaney_area_norm=*/ false,
        /*scale=*/ 1.0f,
        /*use_htk=*/ true
    );

    mel_config.n_mel            = hparams.n_mel_bins;
    mel_config.n_fft_bins       = 1 + (hparams.audio_n_fft / 2);
    mel_config.hann_window_size = hparams.audio_window_len;
    mel_config.hop_length       = hparams.audio_hop_len;
    mel_config.sample_rate      = hparams.audio_sample_rate;
    mel_config.no_padding       = true; // reflect padding applied in preprocess()
    mel_config.use_natural_log  = true;
    mel_config.use_magnitude    = true;
    mel_config.mel_floor        = 1e-7f;
    mel_config.norm_per_feature = false;
    mel_config.cache            = &cache;
}

bool mtmd_audio_preprocessor_mimo_audio::process(const float *                 samples,
                                                 size_t                        n_samples,
                                                 std::vector<mtmd_audio_mel> & output,
                                                 bool                          shape_only) const {
    if (n_samples == 0) {
        return false;
    }

    GGML_ASSERT(!cache.sin_vals.empty());
    GGML_ASSERT(!cache.cos_vals.empty());
    GGML_ASSERT(!cache.filters.data.empty());

    const int pad = hparams.audio_n_fft / 2;

    std::vector<float> padded(n_samples + 2 * pad, 0.0f);
    for (int i = 0; i < pad; i++) {
        int src = pad - i;
        padded[i] = (src < (int)n_samples) ? samples[src] : 0.0f;
    }
    std::copy(samples, samples + n_samples, padded.begin() + pad);
    for (int i = 0; i < pad; i++) {
        int src = (int)n_samples - 2 - i;
        padded[n_samples + pad + i] = (src >= 0) ? samples[src] : 0.0f;
    }

    mtmd_audio_mel out;
    bool ok = log_mel_spectrogram(padded.data(), (int)padded.size(), mel_config, shape_only, out);
    if (!ok) {
        return false;
    }

    // the reference cuts the mel of the whole clip in segments and encodes each one on its own
    const int64_t n_seg = (int64_t) hparams.audio_chunk_len * hparams.audio_sample_rate / hparams.audio_hop_len;
    if (n_seg <= 0 || out.n_len <= n_seg) {
        output.push_back(std::move(out));
        return true;
    }
    for (int64_t off = 0; off < out.n_len; off += n_seg) {
        const int64_t n_len = std::min(n_seg, out.n_len - off);
        // a tail under 3 frames gives no token after the stride-2 convs, the reference drops it too
        if (n_len < 3) {
            break;
        }
        mtmd_audio_mel seg;
        seg.n_mel     = out.n_mel;
        seg.n_len     = n_len;
        seg.n_len_org = n_len;
        seg.data.resize((size_t) seg.n_mel * n_len);
        for (int64_t m = 0; m < out.n_mel; m++) {
            std::copy_n(out.data.begin() + (size_t) m * out.n_len + off, n_len, seg.data.begin() + (size_t) m * n_len);
        }
        output.push_back(std::move(seg));
    }
    return true;
}

//
// mtmd_audio_preprocessor_qwen3tts_spk
//
// same as mel_spectrogram() in modeling_qwen3_tts.py
// ECAPA-TDNN takes the whole clip in one pass, so no Whisper-style chunking or normalization
//

void mtmd_audio_preprocessor_qwen3tts_spk::initialize() {
    cache.fill_sin_cos_table(hparams.audio_n_fft);
    cache.fill_hann_window(hparams.audio_window_len, true);
    cache.fill_mel_filterbank_matrix(hparams.n_mel_bins, hparams.audio_n_fft, hparams.audio_sample_rate);

    mel_config.n_mel            = hparams.n_mel_bins;
    mel_config.n_fft_bins       = 1 + (hparams.audio_n_fft / 2);
    mel_config.hann_window_size = hparams.audio_window_len;
    mel_config.hop_length       = hparams.audio_hop_len;
    mel_config.sample_rate      = hparams.audio_sample_rate;
    mel_config.no_padding       = true; // reflect padding applied in preprocess()
    mel_config.use_natural_log  = true;
    mel_config.use_magnitude    = true;
    mel_config.mel_floor        = 1e-5f;
    mel_config.cache            = &cache;
}

bool mtmd_audio_preprocessor_qwen3tts_spk::process(const float *                 samples,
                                                   size_t                        n_samples,
                                                   std::vector<mtmd_audio_mel> & output,
                                                   bool                          shape_only) const {
    if (n_samples == 0) {
        return false;
    }

    GGML_ASSERT(!cache.sin_vals.empty());
    GGML_ASSERT(!cache.cos_vals.empty());
    GGML_ASSERT(!cache.filters.data.empty());

    // reflect pad by (n_fft - hop) / 2 = 384, matching center=False STFT framing
    const int pad = (hparams.audio_n_fft - hparams.audio_hop_len) / 2;
    if (n_samples < (size_t) pad + 1) {
        return false;
    }

    std::vector<float> padded(n_samples + 2 * pad, 0.0f);
    for (int i = 0; i < pad; i++) {
        padded[i] = samples[pad - i];
    }
    std::copy(samples, samples + n_samples, padded.begin() + pad);
    for (int i = 0; i < pad; i++) {
        padded[n_samples + pad + i] = samples[n_samples - 2 - i];
    }

    mtmd_audio_mel out;
    bool ok = log_mel_spectrogram(padded.data(), (int) padded.size(), mel_config, shape_only, out);
    if (!ok) {
        return false;
    }

    output.push_back(std::move(out));
    return true;
}

// windowed frame of a centered, reflect padded signal: dst[i] = x[start + i] * win[i], zeros past the window
static void mtmd_audio_reflect_frame(const float * x, int n, int start, const std::vector<float> & win, std::vector<float> & dst) {
    std::fill(dst.begin(), dst.end(), 0.0f);
    for (int i = 0; i < (int) win.size(); i++) {
        int idx = start + i;
        if (idx < 0) {
            idx = -idx;
        }
        if (idx >= n) {
            idx = 2 * n - 2 - idx;
        }
        dst[(size_t) i] = x[idx] * win[(size_t) i];
    }
}

// mel energies of the frame in fft_in: power (or magnitude) spectrum through cache.filters
static void mtmd_audio_mel_energies(const mtmd_audio_cache & cache, std::vector<float> & fft_in, std::vector<float> & fft_out,
                                    bool magnitude, std::vector<double> & mel) {
    const int n_fft  = (int) cache.filters.n_fft;
    const int n_bins = n_fft / 2 + 1;
    fft(cache, fft_in.data(), n_fft, fft_out.data());
    for (int k = 0; k < n_bins; k++) {
        const float p = fft_out[2 * k + 0] * fft_out[2 * k + 0] + fft_out[2 * k + 1] * fft_out[2 * k + 1];
        fft_out[k] = magnitude ? sqrtf(p + 1e-9f) : p;
    }
    mel.assign(cache.filters.n_mel, 0.0);
    for (int64_t m = 0; m < cache.filters.n_mel; m++) {
        const float * w = cache.filters.data.data() + (size_t) m * n_bins;
        for (int k = 0; k < n_bins; k++) {
            mel[(size_t) m] += w[k] * fft_out[k];
        }
    }
}

// whisper style log-mel of the chatterbox s3 tokenizer (s3tokenizer.py), mel major
static bool mtmd_audio_s3tok_log_mel(const mtmd_audio_cache & cache, const float * samples, size_t n_samples,
                                     std::vector<float> & out, int & n_frames) {
    const int n_fft = 400;
    const int hop   = 160;
    const int n_mel = (int) cache.filters.n_mel;
    const int n     = (int) n_samples;

    n_frames = n / hop;
    if (n_frames <= 0) {
        return false;
    }

    std::vector<float>  fft_in((size_t) n_fft * 2), fft_out((size_t) n_fft * 8);
    std::vector<double> e;
    std::vector<double> mel((size_t) n_mel * n_frames);
    for (int fr = 0; fr < n_frames; fr++) {
        mtmd_audio_reflect_frame(samples, n, fr * hop - n_fft / 2, cache.hann_window, fft_in);
        mtmd_audio_mel_energies(cache, fft_in, fft_out, false, e);
        for (int m = 0; m < n_mel; m++) {
            mel[(size_t) m * n_frames + fr] = log10(std::max(e[(size_t) m], 1e-10));
        }
    }

    const double mx = *std::max_element(mel.begin(), mel.end());
    out.resize(mel.size());
    for (size_t i = 0; i < mel.size(); i++) {
        out[i] = (float) ((std::max(mel[i], mx - 8.0) + 4.0) / 4.0);
    }
    return true;
}

// 16 kHz -> 24 kHz upsampler: hann windowed sinc cut just under the source nyquist
static void mtmd_audio_upsample_3_2(const float * samples, size_t n_samples, std::vector<float> & out) {
    const int    W  = 16;    // sinc half width in source samples
    const double fc = 0.495; // cutoff, normalized to the source rate

    const size_t n_out = n_samples * 3 / 2;
    out.assign(n_out, 0.0f);
    for (size_t n = 0; n < n_out; n++) {
        const double t  = (double) (2 * n) / 3.0;
        const int    k0 = (int) floor(t) - W + 1;
        double acc = 0.0;
        for (int k = k0; k < k0 + 2 * W; k++) {
            if (k < 0 || k >= (int) n_samples) {
                continue;
            }
            const double x = t - k;
            const double s = x == 0.0 ? 1.0 : sin(2.0 * M_PI * fc * x) / (M_PI * x);
            acc += samples[k] * s * 0.5 * (1.0 + cos(M_PI * x / (W + 1)));
        }
        out[n] = (float) acc;
    }
}

// matcha style log-mel of the s3gen prompt features (s3gen/utils/mel.py), frame major
static bool mtmd_audio_matcha_log_mel(const mtmd_audio_cache & cache, const float * samples, size_t n_samples,
                                      std::vector<float> & out, int & n_frames) {
    const int n_fft = 1920;
    const int hop   = 480;
    const int pad   = (n_fft - hop) / 2;
    const int n_mel = 80;
    const int n     = (int) n_samples;

    n_frames = 1 + (n + 2 * pad - n_fft) / hop;
    if (n <= pad || n_frames <= 0) {
        return false;
    }

    std::vector<float>  fft_in((size_t) n_fft * 2), fft_out((size_t) n_fft * 8);
    std::vector<double> e;
    out.resize((size_t) n_mel * n_frames);
    for (int fr = 0; fr < n_frames; fr++) {
        mtmd_audio_reflect_frame(samples, n, fr * hop - pad, cache.hann_window, fft_in);
        mtmd_audio_mel_energies(cache, fft_in, fft_out, true, e);
        for (int m = 0; m < n_mel; m++) {
            out[(size_t) fr * n_mel + m] = logf(std::max((float) e[(size_t) m], 1e-5f));
        }
    }
    return true;
}

// librosa.effects.trim: non-silent where the rms window is within top_db of the peak
static void mtmd_audio_trim_silence(const float * samples, size_t n_samples, float top_db,
                             size_t & start, size_t & end) {
    const int win = 2048;
    const int hop = 512;
    const int n   = (int) n_samples;

    const int n_fr = 1 + n / hop;
    std::vector<double> rms((size_t) n_fr);
    double mx = 0.0;
    for (int fr = 0; fr < n_fr; fr++) {
        double acc = 0.0;
        for (int i = 0; i < win; i++) {
            const int idx = fr * hop - win / 2 + i;
            if (idx >= 0 && idx < n) {
                acc += (double) samples[idx] * samples[idx];
            }
        }
        rms[(size_t) fr] = sqrt(acc / win);
        mx = std::max(mx, rms[(size_t) fr]);
    }

    const double thr = mx * pow(10.0, -top_db / 20.0);
    int first = -1, last = -1;
    for (int fr = 0; fr < n_fr; fr++) {
        if (rms[(size_t) fr] > thr) {
            if (first < 0) {
                first = fr;
            }
            last = fr;
        }
    }
    if (first < 0) {
        start = end = 0;
        return;
    }
    start = (size_t) first * hop;
    end   = std::min((size_t) (last + 1) * hop, n_samples);
}

// power mel of the voice encoder front-end, frame major, no log
static bool mtmd_audio_ve_mel(const mtmd_audio_cache & cache, const float * samples, size_t n_samples,
                              std::vector<float> & out, int & n_frames) {
    const int n_fft = 400;
    const int hop   = 160;
    const int n_mel = 40;
    const int n     = (int) n_samples;

    n_frames = 1 + n / hop;
    if (n < 2) {
        return false;
    }

    std::vector<float>  fft_in((size_t) n_fft * 2), fft_out((size_t) n_fft * 8);
    std::vector<double> e;
    out.resize((size_t) n_mel * n_frames);
    for (int fr = 0; fr < n_frames; fr++) {
        mtmd_audio_reflect_frame(samples, n, fr * hop - n_fft / 2, cache.hann_window, fft_in);
        mtmd_audio_mel_energies(cache, fft_in, fft_out, false, e);
        for (int m = 0; m < n_mel; m++) {
            out[(size_t) fr * n_mel + m] = (float) e[(size_t) m];
        }
    }
    return true;
}

// ITU-R BS.1770 integrated loudness of a mono signal, matching pyloudnorm
static float mtmd_audio_lufs(const float * samples, size_t n_samples, int sample_rate) {
    std::vector<double> y(samples, samples + n_samples);

    auto biquad = [&](double b0, double b1, double b2, double a1, double a2) {
        double x1 = 0.0, x2 = 0.0, y1 = 0.0, y2 = 0.0;
        for (double & v : y) {
            const double x0 = v;
            v = b0 * x0 + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
            x2 = x1; x1 = x0;
            y2 = y1; y1 = v;
        }
    };

    // stage 1: high shelf, f0 1681.9744509555319 Hz, +3.99984385397 dB, Q 0.7071752369554196
    {
        const double A     = pow(10.0, 3.99984385397 / 40.0);
        const double w0    = 2.0 * M_PI * 1681.9744509555319 / sample_rate;
        const double alpha = sin(w0) / (2.0 * 0.7071752369554196);
        const double c     = cos(w0);
        const double sq    = 2.0 * sqrt(A) * alpha;
        const double b0 =      A * ((A + 1.0) + (A - 1.0) * c + sq);
        const double b1 = -2.0 * A * ((A - 1.0) + (A + 1.0) * c);
        const double b2 =      A * ((A + 1.0) + (A - 1.0) * c - sq);
        const double a0 =           (A + 1.0) - (A - 1.0) * c + sq;
        const double a1 =  2.0 *    ((A - 1.0) - (A + 1.0) * c);
        const double a2 =           (A + 1.0) - (A - 1.0) * c - sq;
        biquad(b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0);
    }
    // stage 2: high pass, f0 38.13547087602444 Hz, Q 0.5003270373238773
    {
        const double w0    = 2.0 * M_PI * 38.13547087602444 / sample_rate;
        const double alpha = sin(w0) / (2.0 * 0.5003270373238773);
        const double c     = cos(w0);
        const double b0 =  (1.0 + c) / 2.0;
        const double b1 = -(1.0 + c);
        const double b2 =  (1.0 + c) / 2.0;
        const double a0 =   1.0 + alpha;
        const double a1 =  -2.0 * c;
        const double a2 =   1.0 - alpha;
        biquad(b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0);
    }

    const int win = (int) (0.4 * sample_rate);
    const int hop = win / 4;
    if ((int) n_samples < win) {
        return -HUGE_VALF;
    }
    const int n_blocks = 1 + ((int) n_samples - win) / hop;
    std::vector<double> z((size_t) n_blocks);
    for (int b = 0; b < n_blocks; b++) {
        double acc = 0.0;
        for (int i = 0; i < win; i++) {
            acc += y[(size_t) b * hop + i] * y[(size_t) b * hop + i];
        }
        z[(size_t) b] = acc / win;
    }

    auto gated_mean = [&](double thr_lufs) {
        double acc = 0.0;
        int    n   = 0;
        for (const double v : z) {
            if (-0.691 + 10.0 * log10(std::max(v, 1e-30)) > thr_lufs) {
                acc += v;
                n++;
            }
        }
        return n > 0 ? acc / n : 0.0;
    };

    const double z_abs = gated_mean(-70.0);
    if (z_abs <= 0.0) {
        return -HUGE_VALF;
    }
    const double thr_rel = -0.691 + 10.0 * log10(z_abs) - 10.0;
    const double z_rel   = gated_mean(thr_rel);
    if (z_rel <= 0.0) {
        return -HUGE_VALF;
    }
    return (float) (-0.691 + 10.0 * log10(z_rel));
}

//
// mtmd_audio_preprocessor_chatterbox_ref
//

// torchaudio kaldi.fbank at 16 kHz, the nyquist bin is left out of the mel banks
static constexpr int kaldi_frame_len = 400;
static constexpr int kaldi_hop       = 160;
static constexpr int kaldi_n_fft     = 512;

static void mtmd_audio_kaldi_fbank_init(mtmd_audio_cache & cache, int n_mel, double sr, bool povey) {
    const int n_bins = kaldi_n_fft / 2 + 1;

    cache.fill_sin_cos_table(kaldi_n_fft);
    cache.hann_window.resize(kaldi_frame_len);
    for (int i = 0; i < kaldi_frame_len; i++) {
        const double c = cos(2.0 * M_PI * i / (kaldi_frame_len - 1));
        cache.hann_window[(size_t) i] = (float) (povey ? pow(0.5 - 0.5 * c, 0.85) : 0.54 - 0.46 * c);
    }

    auto mel = [](double f) { return 1127.0 * log(1.0 + f / 700.0); };
    const double mel_lo = mel(20.0);
    const double mel_hi = mel(sr / 2.0);
    const double delta  = (mel_hi - mel_lo) / (n_mel + 1);
    const double bin_hz = sr / kaldi_n_fft;

    auto & filters = cache.filters;
    filters.n_mel = n_mel;
    filters.n_fft = kaldi_n_fft;
    filters.data.assign((size_t) n_mel * n_bins, 0.0f);
    for (int m = 0; m < n_mel; m++) {
        const double left   = mel_lo + m * delta;
        const double center = left + delta;
        const double right  = center + delta;
        for (int i = 0; i < n_bins - 1; i++) {
            const double f = mel(bin_hz * i);
            if (f > left && f < right) {
                const double w = f <= center ? (f - left) / (center - left)
                                             : (right - f) / (right - center);
                filters.data[(size_t) m * n_bins + i] = (float) w;
            }
        }
    }
}

// snip edges, dc removal, preemphasis 0.97, log mel energies mean subtracted over time; out is mel major
static bool mtmd_audio_kaldi_fbank(const mtmd_audio_cache & cache, const float * pcm, size_t n_samples, int n_mel, float scale,
                                   mtmd_audio_mel & out) {
    if ((int) n_samples < kaldi_frame_len) {
        return false;
    }
    const int n_frames = 1 + ((int) n_samples - kaldi_frame_len) / kaldi_hop;

    out.n_len     = n_frames;
    out.n_len_org = n_frames;
    out.n_mel     = n_mel;
    out.data.assign((size_t) n_mel * n_frames, 0.0f);

    const std::vector<float> & win = cache.hann_window;
    std::vector<float>  fft_in((size_t) kaldi_n_fft * 2), fft_out((size_t) kaldi_n_fft * 8);
    std::vector<double> e;
    std::vector<float>  x(kaldi_frame_len);
    for (int fr = 0; fr < n_frames; fr++) {
        for (int i = 0; i < kaldi_frame_len; i++) {
            x[(size_t) i] = pcm[(size_t) fr * kaldi_hop + i] * scale;
        }

        double mean = 0.0;
        for (int i = 0; i < kaldi_frame_len; i++) {
            mean += x[i];
        }
        mean /= kaldi_frame_len;

        std::fill(fft_in.begin(), fft_in.end(), 0.0f);
        fft_in[0] = (float) ((x[0] - mean) * (1.0 - 0.97) * win[0]);
        for (int i = 1; i < kaldi_frame_len; i++) {
            fft_in[(size_t) i] = (float) (((x[i] - mean) - 0.97 * (x[i - 1] - mean)) * win[(size_t) i]);
        }
        mtmd_audio_mel_energies(cache, fft_in, fft_out, false, e);
        for (int m = 0; m < n_mel; m++) {
            out.data[(size_t) m * n_frames + fr] = (float) log(std::max(e[(size_t) m], (double) FLT_EPSILON));
        }
    }

    for (int m = 0; m < n_mel; m++) {
        float * row = out.data.data() + (size_t) m * n_frames;
        double mean = 0.0;
        for (int fr = 0; fr < n_frames; fr++) {
            mean += row[fr];
        }
        mean /= n_frames;
        for (int fr = 0; fr < n_frames; fr++) {
            row[fr] -= (float) mean;
        }
    }
    return true;
}

void mtmd_audio_preprocessor_chatterbox_ref::initialize() {
    // kaldi fbank of CAMPPlus: povey window
    mtmd_audio_kaldi_fbank_init(fbank_cache, hparams.n_mel_bins, (double) hparams.audio_sample_rate, true);

    // s3 tokenizer: librosa slaney mel, 128 bands
    s3tok_cache.fill_sin_cos_table(400);
    s3tok_cache.fill_hann_window(400, true);
    s3tok_cache.fill_mel_filterbank_matrix(128, 400, 16000);

    // voice encoder: slaney mel, 40 bands up to 8 kHz
    ve_cache.fill_sin_cos_table(400);
    ve_cache.fill_hann_window(400, true);
    ve_cache.fill_mel_filterbank_matrix(40, 400, 16000, 0.0f, 8000.0f);

    // s3gen prompt features at the 24 kHz decoder rate
    matcha_cache.fill_sin_cos_table(1920);
    matcha_cache.fill_hann_window(1920, true);
    matcha_cache.fill_mel_filterbank_matrix(80, 1920, 24000, 0.0f, 8000.0f);
}

bool mtmd_audio_preprocessor_chatterbox_ref::process(const float *                 samples,
                                                     size_t                        n_samples,
                                                     std::vector<mtmd_audio_mel> & output,
                                                     bool /*shape_only*/) const {
    output.clear();
    const int sr = (int) hparams.audio_sample_rate;

    // the turbo variant loudness-normalizes the whole clip before any feature
    std::vector<float> pcm(samples, samples + n_samples);
    if (!is_mtl) {
        const float lufs = mtmd_audio_lufs(pcm.data(), pcm.size(), sr);
        if (lufs != -HUGE_VALF) {
            const float gain = powf(10.0f, (-27.0f - lufs) / 20.0f);
            if (std::isfinite(gain) && gain > 0.0f) {
                for (float & v : pcm) {
                    v *= gain;
                }
            }
        }
    }

    using cbx = mtmd_graph_chatterbox;
    const size_t gen_cap = (size_t) cbx::ref_sec_max * sr;
    const size_t t3_cap  = (size_t) (is_mtl ? cbx::t3_ref_sec_max_mtl : cbx::t3_ref_sec_max_turbo) * sr;

    // entry 0: torchaudio kaldi.fbank of CAMPPlus, on the flow-capped clip like the reference x-vector
    {
        mtmd_audio_mel out;
        if (!mtmd_audio_kaldi_fbank(fbank_cache, pcm.data(), std::min(pcm.size(), gen_cap), hparams.n_mel_bins, 1.0f, out)) {
            return false;
        }
        output.push_back(std::move(out));
    }

    // entries 1 and 2: s3 tokenizer log-mels at the flow and t3 caps, padded to whole 40 ms tokens
    auto s3tok_entry = [&](size_t cap) -> bool {
        std::vector<float> clip(pcm.begin(), pcm.begin() + std::min(pcm.size(), cap));
        clip.resize((clip.size() + 639) / 640 * 640, 0.0f);
        std::vector<float> mel;
        int n_frames = 0;
        if (!mtmd_audio_s3tok_log_mel(s3tok_cache, clip.data(), clip.size(), mel, n_frames)) {
            return false;
        }
        mtmd_audio_mel out;
        out.n_len     = n_frames;
        out.n_len_org = n_frames;
        out.n_mel     = s3tok_cache.filters.n_mel;
        out.data      = std::move(mel);
        output.push_back(std::move(out));
        return true;
    };
    if (!s3tok_entry(gen_cap) || !s3tok_entry(t3_cap)) {
        return false;
    }

    // entry 3: s3gen prompt features of the flow-capped clip at 24 kHz
    {
        std::vector<float> clip(pcm.begin(), pcm.begin() + std::min(pcm.size(), gen_cap));
        clip.resize((clip.size() + 639) / 640 * 640, 0.0f);
        std::vector<float> pcm24;
        mtmd_audio_upsample_3_2(clip.data(), clip.size(), pcm24);
        std::vector<float> feat;
        int n_frames = 0;
        if (!mtmd_audio_matcha_log_mel(matcha_cache, pcm24.data(), pcm24.size(), feat, n_frames)) {
            return false;
        }
        mtmd_audio_mel out;
        out.n_len     = n_frames;
        out.n_len_org = n_frames;
        out.n_mel     = 80;
        out.data      = std::move(feat);
        output.push_back(std::move(out));
    }

    // entry 4: voice encoder mel of the silence-trimmed clip, padded to the 160-frame partial grid (rate 1.3)
    {
        size_t t0 = 0, t1 = 0;
        mtmd_audio_trim_silence(pcm.data(), pcm.size(), 20.0f, t0, t1);
        if (t1 <= t0) {
            return false;
        }
        std::vector<float> mel;
        int n_frames = 0;
        if (!mtmd_audio_ve_mel(ve_cache, pcm.data() + t0, t1 - t0, mel, n_frames)) {
            return false;
        }
        const int n_mel     = 40;
        const int n_partial = 160;
        const int step      = (int) lround((16000.0 / 1.3) / n_partial);
        int n_wins = std::max(n_frames - n_partial + step, 0) / step;
        const int rem = std::max(n_frames - n_partial + step, 0) % step;
        if (n_wins == 0 || (double) (rem + n_partial - step) / n_partial >= 0.8) {
            n_wins++;
        }
        const int target = n_partial + step * (n_wins - 1);
        mel.resize((size_t) target * n_mel, 0.0f);
        mtmd_audio_mel out;
        out.n_len     = target;
        out.n_len_org = target;
        out.n_mel     = n_mel;
        out.data      = std::move(mel);
        output.push_back(std::move(out));
    }
    return true;
}

// length of the chunks when n_samples is cut in equal chunks of at most max_samples, so that no chunk is a short tail
// max_samples <= 0: no chunking
static size_t mtmd_audio_even_chunk_len(size_t n_samples, int64_t max_samples) {
    if (max_samples <= 0 || n_samples <= (size_t) max_samples) {
        return n_samples;
    }
    const size_t n_max    = (size_t) max_samples;
    const size_t n_chunks = (n_samples + n_max - 1) / n_max;
    return (n_samples + n_chunks - 1) / n_chunks;
}

//
// mtmd_audio_preprocessor_conformer
//

void mtmd_audio_preprocessor_conformer::initialize() {
    cache.fill_sin_cos_table(hparams.audio_n_fft);
    // NeMo uses a symmetric window: torch.hann_window(periodic=False)
    cache.fill_hann_window(hparams.audio_window_len, false);
    cache.fill_mel_filterbank_matrix(hparams.n_mel_bins, hparams.audio_n_fft, hparams.audio_sample_rate);

    mel_config.n_mel            = hparams.n_mel_bins;
    mel_config.n_fft_bins       = 1 + (hparams.audio_n_fft / 2);
    mel_config.hann_window_size = hparams.audio_window_len;
    mel_config.hop_length       = hparams.audio_hop_len;
    mel_config.sample_rate      = hparams.audio_sample_rate;
    mel_config.center_padding   = true;
    mel_config.preemph          = 0.97f;
    mel_config.use_natural_log  = true;
    mel_config.norm_per_feature = true;
    mel_config.mel_floor_add    = true;
    mel_config.std_eps_after_sqrt = true;
    mel_config.cache            = &cache;
}

bool mtmd_audio_preprocessor_conformer::process(const float *                 samples,
                                                size_t                        n_samples,
                                                std::vector<mtmd_audio_mel> & output,
                                                bool                          shape_only) const {
    // empty audio
    if (n_samples == 0) {
        return false;
    }

    // make sure the cache is initialized
    GGML_ASSERT(!cache.sin_vals.empty());
    GGML_ASSERT(!cache.cos_vals.empty());
    GGML_ASSERT(!cache.filters.data.empty());

    // each chunk is normalized and encoded on its own
    const size_t n_chunk = mtmd_audio_even_chunk_len(n_samples, (int64_t) hparams.audio_chunk_len * hparams.audio_sample_rate);
    for (size_t start = 0; start < n_samples; start += n_chunk) {
        mtmd_audio_mel out;
        if (!log_mel_spectrogram(samples + start, std::min(n_chunk, n_samples - start), mel_config, shape_only, out)) {
            return false;
        }
        output.push_back(std::move(out));
    }
    return true;
}

//
// mtmd_audio_preprocessor_d1omni
//

bool mtmd_audio_preprocessor_d1omni::process(const float *                 samples,
                                             size_t                        n_samples,
                                             std::vector<mtmd_audio_mel> & output,
                                             bool                          shape_only) const {
    if (n_samples == 0) {
        return false;
    }
    const size_t n_max = 30 * hparams.audio_sample_rate;
    const size_t n_min = hparams.audio_sample_rate / 2;

    std::vector<float> buf(samples, samples + std::min(n_samples, n_max));
    buf.resize(std::max(buf.size(), n_min), 0.0f);

    if (!mtmd_audio_preprocessor_conformer::process(buf.data(), buf.size(), output, shape_only)) {
        return false;
    }

    // the encoder reads one frame per hop, not the extra frame of the centre padding (NeMo: seq_len)
    const int64_t n_frames = buf.size() / hparams.audio_hop_len;
    for (auto & mel : output) {
        if (mel.n_len <= n_frames) {
            continue;
        }
        std::vector<float> data((size_t) mel.n_mel * n_frames);
        for (int64_t j = 0; j < mel.n_mel; ++j) {
            std::copy_n(mel.data.begin() + (size_t) j * mel.n_len, n_frames, data.begin() + (size_t) j * n_frames);
        }
        mel.n_len = n_frames;
        mel.data  = std::move(data);
    }
    return true;
}

//
// mtmd_audio_preprocessor_lfm3a
//

void mtmd_audio_preprocessor_lfm3a::initialize() {
    cache.fill_sin_cos_table(hparams.audio_n_fft);
    cache.fill_hann_window(hparams.audio_window_len, true);
    cache.fill_mel_filterbank_matrix(hparams.n_mel_bins, hparams.audio_n_fft, hparams.audio_sample_rate);

    mel_config.n_mel            = hparams.n_mel_bins;
    mel_config.n_fft_bins       = 1 + (hparams.audio_n_fft / 2);
    mel_config.hann_window_size = hparams.audio_window_len;
    mel_config.hop_length       = hparams.audio_hop_len;
    mel_config.sample_rate      = hparams.audio_sample_rate;
    mel_config.no_padding       = true;
    mel_config.mel_floor        = 1e-12f; // log10 floor of -12
    mel_config.cache            = &cache;
}

bool mtmd_audio_preprocessor_lfm3a::process(const float *                 samples,
                                            size_t                        n_samples,
                                            std::vector<mtmd_audio_mel> & output,
                                            bool                          shape_only) const {
    if (n_samples == 0) {
        return false;
    }

    const size_t win = hparams.audio_window_len;
    const size_t hop = hparams.audio_hop_len;

    // pad on the right so that no sample is dropped by the last frame
    size_t n_padded = win;
    if (n_samples > win) {
        n_padded = n_samples + (hop - (n_samples - win) % hop) % hop;
    }
    std::vector<float> padded(samples, samples + n_samples);
    padded.resize(n_padded, 0.0f);

    GGML_ASSERT(!cache.sin_vals.empty());
    GGML_ASSERT(!cache.cos_vals.empty());
    GGML_ASSERT(!cache.filters.data.empty());

    mtmd_audio_mel out;
    bool ok = log_mel_spectrogram(padded.data(), (int) padded.size(), mel_config, shape_only, out);
    if (!ok) {
        return false;
    }

    for (auto & v : out.data) {
        v = (v + 4.0f) / 4.0f;
    }

    output.push_back(std::move(out));
    return true;
}

//
// mtmd_audio_preprocessor_granite_speech
//

void mtmd_audio_preprocessor_granite_speech::initialize() {
    cache.fill_sin_cos_table(hparams.audio_n_fft);
    cache.fill_hann_window(hparams.audio_window_len, true);
    cache.fill_mel_filterbank_matrix(
        hparams.n_mel_bins / 2, hparams.audio_n_fft, hparams.audio_sample_rate,
        0.0f, -1.0f, false, 1.0f, true);

    mel_config.n_mel            = hparams.n_mel_bins / 2;
    mel_config.n_fft_bins       = 1 + (hparams.audio_n_fft / 2);
    mel_config.hann_window_size = hparams.audio_window_len;
    mel_config.hop_length       = hparams.audio_hop_len;
    mel_config.sample_rate      = hparams.audio_sample_rate;
    mel_config.no_padding       = true;
    mel_config.center_padding   = false;
    mel_config.preemph          = 0.0f;
    mel_config.use_natural_log  = false;
    mel_config.norm_per_feature = false;
    mel_config.mel_floor        = 1e-10f;
    mel_config.cache            = &cache;
}

bool mtmd_audio_preprocessor_granite_speech::process(const float *                 samples,
                                                     size_t                        n_samples,
                                                     std::vector<mtmd_audio_mel> & output,
                                                     bool                          shape_only) const {
    if (n_samples == 0) {
        return false;
    }

    GGML_ASSERT(!cache.sin_vals.empty());
    GGML_ASSERT(!cache.cos_vals.empty());
    GGML_ASSERT(!cache.filters.data.empty());

    const int n_fft = hparams.audio_n_fft;
    const int pad   = n_fft / 2;

    // reflect padding
    const int n_padded = (int)n_samples + 2 * pad;
    std::vector<float> padded(n_padded, 0.0f);
    std::copy(samples, samples + n_samples, padded.data() + pad);
    for (int i = 0; i < pad; i++) {
        int src = i + 1;
        if (src >= (int)n_samples) {
            src = (int)n_samples - 1;
        }
        padded[pad - 1 - i] = samples[src];
    }
    for (int i = 0; i < pad; i++) {
        int src = (int)n_samples - 2 - i;
        if (src < 0) {
            src = 0;
        }
        padded[pad + (int)n_samples + i] = samples[src];
    }

    mtmd_audio_mel mel;
    if (!log_mel_spectrogram(padded.data(), n_padded, mel_config, shape_only, mel)) {
        return false;
    }

    double mmax = -1e20;
    const size_t mel_size = (size_t)mel.n_mel * (size_t)mel.n_len;
    for (size_t i = 0; i < mel_size; i++) {
        if (mel.data[i] > mmax) {
            mmax = mel.data[i];
        }
    }
    mmax -= 8.0;

    for (size_t i = 0; i < mel_size; i++) {
        if (mel.data[i] < mmax) {
            mel.data[i] = mmax;
        }
        mel.data[i] = (mel.data[i] + 4.0) / 4.0;
    }

    int64_t n_frames = mel.n_len;
    if (n_frames % 2 == 1) {
        n_frames--;
    }
    const int64_t n_mel     = mel.n_mel;
    const int64_t n_stacked = n_frames / 2;

    mtmd_audio_mel stacked;
    stacked.n_mel     = 2 * n_mel;
    stacked.n_len     = n_stacked;
    stacked.n_len_org = (int64_t)n_samples;
    stacked.data.resize((size_t)2 * (size_t)n_mel * (size_t)n_stacked);

    for (int64_t t = 0; t < n_stacked; t++) {
        for (int64_t m = 0; m < n_mel; m++) {
            stacked.data[(size_t)m * n_stacked + t] = mel.data[(size_t)m * mel.n_len + 2 * t];
            stacked.data[(size_t)(m + n_mel) * n_stacked + t] = mel.data[(size_t)m * mel.n_len + 2 * t + 1];
        }
    }

    output.push_back(std::move(stacked));
    return true;
}

//
// mtmd_audio_preprocessor_gemma4a
//

void mtmd_audio_preprocessor_gemma4a::initialize() {
    cache.fill_sin_cos_table(hparams.audio_n_fft);

    // Standard periodic Hann window, zero-padded to FFT size
    cache.hann_window.assign(hparams.audio_n_fft, 0.0f);
    for (uint32_t i = 0; i < (uint32_t)hparams.audio_window_len; i++) {
        cache.hann_window[i] = 0.5f - 0.5f * cosf((2.0f * (float)M_PI * i) / hparams.audio_window_len);
    }

    // HTK mel scale, no Slaney area normalization
    cache.fill_mel_filterbank_matrix(
        hparams.n_mel_bins, hparams.audio_n_fft, hparams.audio_sample_rate,
        0.0f, hparams.audio_sample_rate / 2.0f,
        /*slaney_area_norm=*/ false,
        /*scale=*/ 1.0f,
        /*use_htk=*/ true
    );

    mel_config.n_mel            = hparams.n_mel_bins;
    mel_config.n_fft_bins       = 1 + (hparams.audio_n_fft / 2);
    mel_config.hann_window_size = hparams.audio_n_fft; // window is zero-padded to FFT size
    mel_config.hop_length       = hparams.audio_hop_len;
    mel_config.sample_rate      = hparams.audio_sample_rate;
    mel_config.no_padding       = true;
    mel_config.center_padding   = false;
    mel_config.preemph          = 0.0f;
    mel_config.use_natural_log  = true;
    mel_config.use_magnitude    = true;
    mel_config.mel_floor        = 0.001f;
    mel_config.norm_per_feature = false;
    mel_config.cache            = &cache;
}

bool mtmd_audio_preprocessor_gemma4a::process(const float *                 samples,
                                               size_t                        n_samples,
                                               std::vector<mtmd_audio_mel> & output,
                                               bool                          shape_only) const {
    if (n_samples == 0) {
        return false;
    }

    GGML_ASSERT(!cache.sin_vals.empty());
    GGML_ASSERT(!cache.cos_vals.empty());
    GGML_ASSERT(!cache.filters.data.empty());

    // Split into 30-second chunks (model context limit, ~750 tokens each)
    const size_t chunk_samples = (size_t) segment_seconds * hparams.audio_sample_rate;
    for (size_t off = 0; off < n_samples; off += chunk_samples) {
        const float * chunk_ptr = samples + off;
        size_t chunk_len = std::min(chunk_samples, n_samples - off);

        // Semicausal left-padding + right-padding to match PyTorch frame count
        const int pad_left = hparams.audio_window_len / 2;
        const int fft_size = hparams.audio_n_fft;
        const int hop = hparams.audio_hop_len;
        const int n_with_left = (int)chunk_len + pad_left;
        // PyTorch: unfold(size=frame_length+1, step=hop) on semicausal-padded waveform
        const int64_t pt_frames = (n_with_left - (hparams.audio_window_len + 1)) / hop + 1;
        const int64_t n_padded_needed = (pt_frames - 1) * hop + fft_size;
        const int total_pad = std::max((int)(n_padded_needed - (int)chunk_len), pad_left);
        std::vector<float> padded_samples(total_pad + chunk_len, 0.0f);
        std::copy(chunk_ptr, chunk_ptr + chunk_len, padded_samples.data() + pad_left);

        mtmd_audio_mel out_chunk;
        bool ok = log_mel_spectrogram(padded_samples.data(), padded_samples.size(), mel_config, shape_only, out_chunk);
        if (!ok) {
            return false;
        }

        // Trim to PyTorch frame count
        out_chunk.n_len = std::min(out_chunk.n_len, pt_frames);

        output.push_back(std::move(out_chunk));
    }

    return true;
}

//
// mtmd_audio_preprocessor_parakeet implementation
//

void mtmd_audio_preprocessor_parakeet::initialize() {
    cache.fill_sin_cos_table(hparams.audio_n_fft);

    const size_t n_fft = hparams.audio_n_fft / 2 + 1;
    GGML_ASSERT(hparams.mel_filters.size() == (size_t)hparams.n_mel_bins * n_fft);
    cache.filters.n_mel = hparams.n_mel_bins;
    cache.filters.n_fft = n_fft;
    cache.filters.data  = hparams.mel_filters;

    GGML_ASSERT(hparams.window.size() == (size_t)hparams.audio_window_len);
    GGML_ASSERT(hparams.window.size() <= (size_t) hparams.audio_n_fft);
    cache.hann_window = hparams.window;

    mel_config.n_mel            = hparams.n_mel_bins;
    mel_config.n_fft_bins       = 1 + (hparams.audio_n_fft / 2);
    mel_config.hann_window_size = hparams.audio_window_len;
    mel_config.hop_length       = hparams.audio_hop_len;
    mel_config.sample_rate      = hparams.audio_sample_rate;
    mel_config.no_padding       = true; // preemphasis and padding already applied in log_mel()
    mel_config.use_natural_log  = true;
    mel_config.mel_floor_add    = true;
    mel_config.cache            = &cache;
}

// log-mel without normalization
bool mtmd_audio_preprocessor_parakeet::log_mel(const float * samples, size_t n_samples_in, mtmd_audio_mel & out_full, bool shape_only) const {
    GGML_ASSERT(!cache.sin_vals.empty());
    GGML_ASSERT(!cache.cos_vals.empty());
    GGML_ASSERT(!cache.filters.data.empty());

    const int frame_size = (mel_config.n_fft_bins - 1) * 2;

    // Apply preemphasis filter (high-pass): x[i] = x[i] - 0.97 * x[i-1]
    std::vector<float> samples_preprocessed(samples, samples + n_samples_in);
    {
        const float preemph = 0.97f;
        for (int i = n_samples_in - 1; i > 0; i--) {
            samples_preprocessed[i] = samples_preprocessed[i] - preemph * samples_preprocessed[i - 1];
        }
    }

    // Parakeet uses centered constant padding
    const size_t pad = (size_t)(frame_size / 2);
    std::vector<float> samples_padded(n_samples_in + 2 * pad, 0.0f);
    std::copy(samples_preprocessed.begin(), samples_preprocessed.end(), samples_padded.begin() + pad);

    if (!log_mel_spectrogram(samples_padded.data(), (int) samples_padded.size(), mel_config, shape_only, out_full)) {
        return false;
    }
    out_full.n_len_org = out_full.n_len;
    return true;
}

bool mtmd_audio_preprocessor_parakeet::process(const float * samples,
                                                    size_t   n_samples_in,
                               std::vector<mtmd_audio_mel> & output,
                               bool                          shape_only) const {
    if (n_samples_in == 0) {
        return false;
    }

    // each chunk is normalized and encoded on its own
    const size_t n_chunk = mtmd_audio_even_chunk_len(n_samples_in, (int64_t) hparams.audio_chunk_len * hparams.audio_sample_rate);
    for (size_t start = 0; start < n_samples_in; start += n_chunk) {
        const size_t n_cur = std::min(n_chunk, n_samples_in - start);

        mtmd_audio_mel out_full;
        if (!log_mel(samples + start, n_cur, out_full, shape_only)) {
            return false;
        }

        // Per-feature normalization (only on valid frames)
        {
            const double eps = 1e-5;
            int valid_frames = n_cur / hparams.audio_hop_len;

            for (int j = 0; j < out_full.n_mel; j++) {
                double sum = 0.0;
                double sq_diff_sum = 0.0;

                // Calculate Mean ONLY on valid audio frames
                for (int i = 0; i < valid_frames; i++) {
                    sum += (double)out_full.data[j * out_full.n_len + i];
                }
                double mean = sum / valid_frames;

                // Calculate Variance ONLY on valid audio frames
                for (int i = 0; i < valid_frames; i++) {
                    double diff = (double)out_full.data[j * out_full.n_len + i] - mean;
                    sq_diff_sum += diff * diff;
                }

                double std_dev = std::sqrt(sq_diff_sum / (valid_frames - 1.0));
                double denominator = std_dev + eps;

                // Apply to ALL frames (including the padded ones)
                for (int i = 0; i < out_full.n_len; i++) {
                    out_full.data[j * out_full.n_len + i] = (float)((out_full.data[j * out_full.n_len + i] - mean) / denominator);
                }
            }
        }

        output.push_back(std::move(out_full));
    }
    return true;
}

//
// mtmd_audio_preprocessor_nemotron_transcribe implementation
//

bool mtmd_audio_preprocessor_nemotron_transcribe::process(const float *                 samples,
                                                          size_t                        n_samples,
                                                          std::vector<mtmd_audio_mel> & output,
                                                          bool                          shape_only) const {
    if (n_samples < (size_t) hparams.audio_n_fft) {
        return false;
    }

    mtmd_audio_mel mel;
    if (!log_mel(samples, n_samples, mel, shape_only)) {
        return false;
    }

    // frames past n_samples / hop are padding (NeMo get_seq_len); kept raw, encode_windows normalizes them for ASR
    const int64_t n_frames = n_samples / hparams.audio_hop_len;
    for (int64_t j = 1; j < mel.n_mel; j++) {
        std::copy_n(mel.data.begin() + j * mel.n_len, n_frames, mel.data.begin() + j * n_frames);
    }
    mel.n_len     = n_frames;
    mel.n_len_org = n_frames;
    mel.data.resize(mel.n_mel * n_frames);
    output.push_back(std::move(mel));
    return true;
}

//
// mtmd_audio_preprocessor_cohere_asr_v2 implementation
//

// ref: CohereAsrFeatureExtractor._split_audio_chunks_energy
static std::vector<std::pair<size_t, size_t>> cohere_asr_v2_split(const float * samples, size_t n_samples, size_t chunk_size, size_t search_size, size_t win) {
    std::vector<std::pair<size_t, size_t>> chunks;
    size_t idx = 0;
    while (idx < n_samples) {
        if (idx + chunk_size >= n_samples) {
            chunks.push_back({idx, n_samples});
            break;
        }

        // cut at the quietest window in the last search_size samples of the chunk
        const size_t s0 = idx + chunk_size - search_size;
        const size_t s1 = idx + chunk_size;
        size_t split = (s0 + s1) / 2;
        if (s1 - s0 > win) {
            double min_energy = INFINITY;
            for (size_t i = s0; i + win < s1; i += win) {
                double energy = 0.0;
                for (size_t j = 0; j < win; j++) {
                    energy += (double) samples[i + j] * samples[i + j];
                }
                if (energy < min_energy) {
                    min_energy = energy;
                    split = i;
                }
            }
        }

        split = std::max(idx + 1, std::min(split, n_samples));
        chunks.push_back({idx, split});
        idx = split;
    }
    return chunks;
}

bool mtmd_audio_preprocessor_cohere_asr_v2::process(const float *                 samples,
                                                    size_t                        n_samples,
                                                    std::vector<mtmd_audio_mel> & output,
                                                    bool                          shape_only) const {
    const size_t sr          = hparams.audio_sample_rate;
    const size_t chunk_size  = (size_t) hparams.audio_chunk_len * sr;
    const size_t search_size = 5 * sr;
    const size_t win         = sr / 10;

    // audio up to chunk_size - search_size is never cut
    std::vector<std::pair<size_t, size_t>> chunks;
    if (n_samples <= chunk_size - search_size) {
        chunks.push_back({0, n_samples});
    } else {
        chunks = cohere_asr_v2_split(samples, n_samples, chunk_size, search_size, win);
    }

    // note: no dither here, the reference adds 1e-5 seeded noise
    for (const auto & [start, end] : chunks) {
        const size_t  n_cur    = end - start;
        const int64_t n_frames = n_cur / hparams.audio_hop_len;
        if (n_frames < 2) {
            // too short to normalize, only a tail of a few ms can be this short
            continue;
        }

        mtmd_audio_mel mel;
        if (!log_mel(samples + start, n_cur, mel, shape_only)) {
            return false;
        }
        GGML_ASSERT(mel.n_len >= n_frames);

        // keep the valid frames only, normalize each mel bin over them
        if (!shape_only) {
            for (int64_t j = 0; j < mel.n_mel; j++) {
                const float * src = mel.data.data() + j * mel.n_len;
                float       * dst = mel.data.data() + j * n_frames;

                double sum = 0.0;
                for (int64_t i = 0; i < n_frames; i++) {
                    sum += src[i];
                }
                const double mean = sum / n_frames;

                double sq_sum = 0.0;
                for (int64_t i = 0; i < n_frames; i++) {
                    const double d = src[i] - mean;
                    sq_sum += d * d;
                }
                const double denom = std::sqrt(sq_sum / (n_frames - 1)) + 1e-5;

                // dst never runs ahead of src, so the rows can be packed in place
                for (int64_t i = 0; i < n_frames; i++) {
                    dst[i] = (float) ((src[i] - mean) / denom);
                }
            }
        }
        mel.n_len     = n_frames;
        mel.n_len_org = n_frames;
        mel.data.resize(mel.n_mel * n_frames);
        output.push_back(std::move(mel));
    }
    return !output.empty();
}


// mtmd_audio_preprocessor_gemma4ua
//

void mtmd_audio_preprocessor_gemma4ua::initialize() {
    // no-op: no FFT or filterbank needed
}

bool mtmd_audio_preprocessor_gemma4ua::process(const float *                 samples,
                                                size_t                        n_samples,
                                                std::vector<mtmd_audio_mel> & output,
                                                bool /*shape_only*/) const {
    if (n_samples == 0) {
        return false;
    }

    const int frame_size = hparams.n_mel_bins; // 640 samples per token @ 16 kHz = 40 ms
    const int n_tokens   = ((int)n_samples + frame_size - 1) / frame_size;

    mtmd_audio_mel mel;
    mel.n_len     = n_tokens;
    mel.n_len_org = n_tokens;
    mel.n_mel     = frame_size;
    mel.data.assign((size_t)frame_size * n_tokens, 0.0f);

    // Store mel-major (data[f * n_tokens + t]) so the ggml tensor loads as
    // [n_tokens, frame_size] with ne[0]=n_tokens, ne[1]=frame_size.
    // The graph builder transposes before RMSNorm so normalization is over frame_size.
    for (int t = 0; t < n_tokens; t++) {
        for (int f = 0; f < frame_size; f++) {
            size_t src = (size_t)t * frame_size + f;
            mel.data[(size_t)f * n_tokens + t] = (src < n_samples) ? samples[src] : 0.0f;
        }
    }

    output.push_back(std::move(mel));
    return true;
}

// mtmd_audio_preprocessor_apertus
//

void mtmd_audio_preprocessor_apertus::initialize() {
}

bool mtmd_apertus_audio_prepare(const float * samples, size_t n_samples, mtmd_audio_mel & output) {
    if (samples == nullptr || n_samples == 0 || n_samples > INT32_MAX) {
        return false;
    }

    float peak = 0.0f;
    for (size_t i = 0; i < n_samples; ++i) {
        if (!std::isfinite(samples[i])) {
            return false;
        }
        peak = std::max(peak, std::abs(samples[i]));
    }
    output.n_len = n_samples;
    output.n_len_org = n_samples;
    output.n_mel = 1;
    output.data.assign(samples, samples + n_samples);
    const float target_peak = std::pow(10.0f, -3.0f / 20.0f);
    const float scale = target_peak / std::max(peak, 1e-10f);
    for (float & sample : output.data) {
        sample *= scale;
    }
    return true;
}

bool mtmd_audio_preprocessor_apertus::process(const float * samples, size_t n_samples,
                                             std::vector<mtmd_audio_mel> & output, bool /*shape_only*/) const {
    mtmd_audio_mel waveform;
    if (!mtmd_apertus_audio_prepare(samples, n_samples, waveform)) {
        return false;
    }
    output.push_back(std::move(waveform));
    return true;
}

//
// mtmd_audio_preprocessor_zonos3_spk
//

void mtmd_audio_preprocessor_zonos3_spk::initialize() {
    mtmd_audio_kaldi_fbank_init(cache, hparams.n_mel_bins, (double) hparams.audio_sample_rate, false);
}

bool mtmd_audio_preprocessor_zonos3_spk::process(const float * samples, size_t n_samples, std::vector<mtmd_audio_mel> & output,
                                                 bool /*shape_only*/) const {
    // on the int16 sample scale
    const size_t n = std::min(n_samples, (size_t) hparams.audio_sample_rate * mtmd_hparams::zonos3_max_spk_seconds);
    mtmd_audio_mel out;
    if (!mtmd_audio_kaldi_fbank(cache, samples, n, hparams.n_mel_bins, 32768.0f, out)) {
        return false;
    }
    output.clear();
    output.push_back(std::move(out));
    return true;
}

//
// mtmd_audio_zonos3_synth implementation
//

mtmd_audio_zonos3_synth::mtmd_audio_zonos3_synth(const std::vector<float> & mixer, const std::vector<float> & resample,
                                                 int n_fft0, int n_fft1, int hop, int rs_orig, int rs_new)
    : mixer(mixer), fir_kernel((int) (mixer.size() / 2)), hop(hop), rs_kernel(resample), rs_orig(rs_orig), rs_new(rs_new) {
    GGML_ASSERT(mixer.size() % 2 == 0 && fir_kernel % 2 == 1);
    GGML_ASSERT(resample.size() % (size_t) rs_new == 0);
    const int rs_len = (int) (resample.size() / rs_new);
    GGML_ASSERT(rs_len >= rs_orig && (rs_len - rs_orig) % 2 == 0);
    rs_width = (rs_len - rs_orig) / 2;

    const int n_fft[2] = { n_fft0, n_fft1 };
    const int h = (fir_kernel - 1) / 2;
    for (int i = 0; i < 2; i++) {
        branch & b = br[i];
        b.n_fft = n_fft[i];
        b.cache.fill_sin_cos_table(b.n_fft);
        b.cache.fill_hann_window(b.n_fft, true);
        b.ifft_in.assign((size_t) b.n_fft * 2, 0.0f);
        b.ifft_out.assign((size_t) b.n_fft * 2 * 4, 0.0f);
        b.mix_in.assign((size_t) h, 0.0f);
        b.mix_avail = h;
    }
}

// the first n_fft / 2 samples are the centering pad
void mtmd_audio_zonos3_synth::ola_finalize(branch & b, int64_t pf) {
    const int64_t pad = b.n_fft / 2;
    const int64_t n   = std::min<int64_t>(pf - b.ola_base, (int64_t) b.ola.size());
    if (n <= 0) {
        return;
    }
    for (int64_t j = 0; j < n; j++) {
        if (b.ola_base + j < pad) {
            continue;
        }
        b.mix_in.push_back(b.env[(size_t) j] > 1e-11f ? b.ola[(size_t) j] / b.env[(size_t) j] : 0.0f);
        b.mix_avail++;
    }
    b.ola.erase(b.ola.begin(), b.ola.begin() + n);
    b.env.erase(b.env.begin(), b.env.begin() + n);
    b.ola_base += n;
}

void mtmd_audio_zonos3_synth::mix_emit(std::vector<float> & out) {
    const int64_t avail = std::min(br[0].mix_avail, br[1].mix_avail);
    const int64_t m1    = avail - fir_kernel + 1;
    if (m1 <= mix_next) {
        return;
    }
    const size_t n  = (size_t) (m1 - mix_next);
    std::vector<float> y(n, 0.0f);
    for (int c = 0; c < 2; c++) {
        const float * w = mixer.data() + (size_t) c * fir_kernel;
        const float * s = br[c].mix_in.data() + (mix_next - mix_base);
        for (int k = 0; k < fir_kernel; k++) {
            for (size_t i = 0; i < n; i++) {
                y[i] += w[k] * s[i + k];
            }
        }
    }
    mix_next = m1;
    for (int c = 0; c < 2; c++) {
        br[c].mix_in.erase(br[c].mix_in.begin(), br[c].mix_in.begin() + (mix_next - mix_base));
    }
    mix_base = mix_next;

    rs_buf.insert(rs_buf.end(), y.begin(), y.end());
    rs_in += (int64_t) n;
    resample(false, out);
}

// on flush, the input is zero-extended and the output is ceil(new * rs_in / orig) samples
void mtmd_audio_zonos3_synth::resample(bool flush, std::vector<float> & out) {
    const int     KL    = 2 * rs_width + rs_orig;
    const int64_t total = flush ? ((int64_t) rs_new * rs_in + rs_orig - 1) / rs_orig : -1;
    std::vector<float> xw(KL);
    for (;; rs_block++) {
        const int64_t x0 = rs_block * rs_orig - rs_width;
        if (flush ? rs_block * rs_new >= total : x0 + KL > rs_in) {
            break;
        }
        for (int k = 0; k < KL; k++) {
            const int64_t j = x0 + k;
            xw[k] = (j < 0 || j >= rs_in) ? 0.0f : rs_buf[(size_t) (j - rs_base)];
        }
        const int64_t n_emit = flush ? std::min<int64_t>(rs_new, total - rs_block * rs_new) : rs_new;
        for (int64_t i = 0; i < n_emit; i++) {
            const float * ki = rs_kernel.data() + (size_t) i * KL;
            float acc = 0.0f;
            for (int k = 0; k < KL; k++) {
                acc += ki[k] * xw[k];
            }
            out.push_back(acc);
        }
    }
    // drop the samples no later block reads
    const int64_t keep_from = std::min(rs_in, std::max<int64_t>(0, rs_block * rs_orig - rs_width));
    if (keep_from > rs_base) {
        rs_buf.erase(rs_buf.begin(), rs_buf.begin() + (keep_from - rs_base));
        rs_base = keep_from;
    }
}

void mtmd_audio_zonos3_synth::push(const float * spec, int64_t n_cols, std::vector<float> & out) {
    const int64_t n_rows = (br[0].n_fft + 2) + (br[1].n_fft + 2);
    const float max_log_mag = logf(100.0f);
    for (int i = 0; i < 2; i++) {
        branch & b = br[i];
        const int n    = b.n_fft;
        const int bins = n / 2 + 1;
        const int64_t row0 = i == 0 ? 0 : br[0].n_fft + 2;
        for (int64_t c = 0; c < n_cols; c++) {
            const float * logmag = spec + c * n_rows + row0;
            const float * phase  = logmag + bins;
            // irfft ignores the imaginary parts of DC and Nyquist
            for (int k = 0; k < bins; k++) {
                const float a = expf(std::min(logmag[k], max_log_mag));
                b.ifft_in[2 * k + 0] = a * cosf(phase[k]);
                b.ifft_in[2 * k + 1] = (k == 0 || k == n / 2) ? 0.0f : a * sinf(phase[k]);
            }
            for (int k = 1; k < n - bins + 1; k++) {
                b.ifft_in[2 * (n - k) + 0] =  b.ifft_in[2 * k + 0];
                b.ifft_in[2 * (n - k) + 1] = -b.ifft_in[2 * k + 1];
            }
            ifft(b.cache, b.ifft_in.data(), n, b.ifft_out.data());

            const int64_t t = n_frames + c;
            const size_t need = (size_t) (t * hop + n - b.ola_base);
            if (b.ola.size() < need) {
                b.ola.resize(need, 0.0f);
                b.env.resize(need, 0.0f);
            }
            float * ola = b.ola.data() + (t * hop - b.ola_base);
            float * env = b.env.data() + (t * hop - b.ola_base);
            const float * win = b.cache.hann_window.data();
            for (int j = 0; j < n; j++) {
                ola[j] += win[j] * b.ifft_out[2 * j];
                env[j] += win[j] * win[j];
            }
        }
    }
    n_frames += n_cols;
    for (auto & b : br) {
        ola_finalize(b, n_frames * hop);
    }
    mix_emit(out);
}

void mtmd_audio_zonos3_synth::flush(std::vector<float> & out) {
    if (done || n_frames == 0) {
        return;
    }
    done = true;
    // the mixer has h zeros of right padding
    const int h = (fir_kernel - 1) / 2;
    const int64_t L = n_frames * hop;
    for (auto & b : br) {
        ola_finalize(b, b.ola_base + (int64_t) b.ola.size());
        const int64_t keep = h + L - mix_base;
        b.mix_in.resize((size_t) keep, 0.0f);
        b.mix_in.resize((size_t) (keep + h), 0.0f);
        b.mix_avail = mix_base + keep + h;
    }
    mix_emit(out);
    resample(true, out);
}

//
// mtmd_audio_streaming_istft implementation
//

mtmd_audio_streaming_istft::mtmd_audio_streaming_istft(int n_fft, int hop_length) :
    n_fft(n_fft),
    hop_length(hop_length),
    n_fft_bins(n_fft / 2 + 1),
    overlap_buffer(n_fft, 0.0f),
    window_sum_buffer(n_fft, 0.0f),
    padding_to_remove((n_fft - hop_length) / 2),
    ifft_in(n_fft * 2, 0.0f),
    ifft_out(n_fft * 2 * 4, 0.0f) {
    GGML_ASSERT(n_fft > 0 && hop_length > 0 && hop_length <= n_fft);
    cache.fill_sin_cos_table(n_fft);
    cache.fill_hann_window(n_fft, true);
}

void mtmd_audio_streaming_istft::reset() {
    std::fill(overlap_buffer.begin(), overlap_buffer.end(), 0.0f);
    std::fill(window_sum_buffer.begin(), window_sum_buffer.end(), 0.0f);
    padding_to_remove = (n_fft - hop_length) / 2;
}

std::vector<float> mtmd_audio_streaming_istft::process_frame(const float * frame_spectrum) {
    std::vector<float> output(hop_length);

    // copy frequencies
    for (int j = 0; j < n_fft_bins; j++) {
        ifft_in[j * 2 + 0] = frame_spectrum[j * 2 + 0];
        ifft_in[j * 2 + 1] = frame_spectrum[j * 2 + 1];
    }

    // mirror negative frequencies
    for (int j = 1; j < n_fft_bins - 1; j++) {
        int mirror_idx              = n_fft - j;
        ifft_in[mirror_idx * 2 + 0] = ifft_in[j * 2 + 0];
        ifft_in[mirror_idx * 2 + 1] = -ifft_in[j * 2 + 1];  // conjugate
    }

    ifft(cache, ifft_in.data(), n_fft, ifft_out.data());

    // update window sum and overlap buffer
    for (int j = 0; j < n_fft; j++) {
        window_sum_buffer[j] += cache.hann_window[j] * cache.hann_window[j];
        overlap_buffer[j] += ifft_out[j * 2] * cache.hann_window[j];
    }

    // extract hop_length samples with normalization
    for (int i = 0; i < hop_length; i++) {
        if (window_sum_buffer[i] > 1e-8f) {
            output[i] = overlap_buffer[i] / window_sum_buffer[i];
        } else {
            output[i] = overlap_buffer[i];
        }
    }

    // shift buffers left by hop_length
    std::copy(overlap_buffer.begin() + hop_length, overlap_buffer.end(), overlap_buffer.begin());
    std::fill(overlap_buffer.end() - hop_length, overlap_buffer.end(), 0.0f);

    std::copy(window_sum_buffer.begin() + hop_length, window_sum_buffer.end(), window_sum_buffer.begin());
    std::fill(window_sum_buffer.end() - hop_length, window_sum_buffer.end(), 0.0f);

    // Remove padding if needed
    int to_remove = std::min(padding_to_remove, (int) output.size());
    padding_to_remove -= to_remove;
    output.erase(output.begin(), output.begin() + to_remove);

    return output;
}

std::vector<float> mtmd_audio_streaming_istft::flush() {
    std::vector<float> output;

    // Extract remaining samples from overlap buffer
    // Continue until we've extracted all meaningful samples
    int remaining = n_fft - hop_length;
    while (remaining > 0) {
        int chunk_size = std::min(remaining, hop_length);

        for (int i = 0; i < chunk_size; i++) {
            float sample;
            if (window_sum_buffer[i] > 1e-8f) {
                sample = overlap_buffer[i] / window_sum_buffer[i];
            } else {
                sample = overlap_buffer[i];
            }
            output.push_back(sample);
        }

        // Shift buffers
        std::copy(overlap_buffer.begin() + chunk_size, overlap_buffer.end(), overlap_buffer.begin());
        std::fill(overlap_buffer.end() - chunk_size, overlap_buffer.end(), 0.0f);

        std::copy(window_sum_buffer.begin() + chunk_size, window_sum_buffer.end(), window_sum_buffer.begin());
        std::fill(window_sum_buffer.end() - chunk_size, window_sum_buffer.end(), 0.0f);

        remaining -= chunk_size;
    }

    return output;
}

//
// mtmd_audio_preprocessor_pockettts
//
// mimi takes the raw 24kHz waveform, there is no mel front-end
// the samples are handed over as a single-row "mel", to reuse the normal chunk path
//

bool mtmd_audio_preprocessor_pockettts::process(const float *                 samples,
                                                size_t                        n_samples,
                                                std::vector<mtmd_audio_mel> & output,
                                                bool /*shape_only*/) const {
    // the encoder needs whole frames, see pad_for_conv1d() in the reference
    const int64_t frame_size = (int64_t) hparams.mimi_downsample * 120;
    if (n_samples == 0 || frame_size <= 0) {
        return false;
    }

    // the mimi transformer mask is dense, so cost is quadratic in the reference length
    const int64_t max_samples = (int64_t) mtmd_hparams::pockettts_max_spk_seconds * hparams.audio_sample_rate;
    if ((int64_t) n_samples > max_samples) {
        LOG_WRN("%s: speaker reference is %.1f s, truncating to the first %d s\n", __func__,
                (double) n_samples / hparams.audio_sample_rate, mtmd_hparams::pockettts_max_spk_seconds);
        n_samples = (size_t) max_samples;
    }

    const int64_t n_frames  = (int64_t) (n_samples + frame_size - 1) / frame_size;
    const int64_t n_padded  = n_frames * frame_size;

    mtmd_audio_mel out;
    out.n_mel     = 1;
    out.n_len     = n_padded;
    out.n_len_org = (int64_t) n_samples;
    out.data.assign((size_t) n_padded, 0.0f);
    std::copy(samples, samples + n_samples, out.data.begin());

    output.push_back(std::move(out));
    return true;
}

bool mtmd_audio_preprocessor_spk_ref::process(const float * samples, size_t n_samples, std::vector<mtmd_audio_mel> & output, bool shape_only) const {
    const size_t max_samples = (size_t) max_seconds * hparams.audio_sample_rate;
    if (n_samples > max_samples) {
        LOG_WRN("%s: speaker reference is %.1f s, truncating to the first %d s\n", __func__,
                (double) n_samples / hparams.audio_sample_rate, max_seconds);
        n_samples = max_samples;
    }
    return mtmd_audio_preprocessor_muse_spark_audio::process(samples, n_samples, output, shape_only);
}

//
// mtmd_audio_preprocessor_vibevoice_asr
//
// Matches VibeVoiceAcousticTokenizerFeatureExtractor: the clip is scaled to -25 dBFS RMS, then zero-padded to a whole number of frames.
// The reference encodes it with a streaming conv cache, here each chunk re-reads audio_n_ctx samples before its start instead, which gives the same output.
//

double mtmd_audio_vibevoice_gain(double sum_sq, int64_t n_samples, double peak) {
    const double rms  = std::max(std::sqrt(sum_sq / std::max<int64_t>(n_samples, 1)), std::pow(10.0, -50.0 / 20.0));
    double       gain = std::pow(10.0, -25.0 / 20.0) / (rms + 1e-6);
    if (peak * gain > 1.0) {
        gain /= peak * gain + 1e-6;
    }
    return gain;
}

bool mtmd_audio_preprocessor_vibevoice_asr::process(const float *                 samples,
                                                    size_t                        n_samples,
                                                    std::vector<mtmd_audio_mel> & output,
                                                    bool /*shape_only*/) const {
    if (n_samples == 0) {
        return false;
    }

    const int64_t hop      = hparams.audio_samples_per_token();
    const int64_t n_ctx    = hparams.audio_n_ctx;
    const int64_t n_chunk  = (int64_t) hparams.audio_chunk_len * hparams.audio_sample_rate / hop * hop;
    const int64_t n_padded = ((int64_t) n_samples + hop - 1) / hop * hop;
    GGML_ASSERT(n_chunk > 0 && n_ctx % hop == 0);

    double sum_sq = 0.0;
    double peak   = 0.0;
    for (size_t i = 0; i < n_samples; i++) {
        sum_sq += (double) samples[i] * samples[i];
        peak    = std::max(peak, (double) std::fabs(samples[i]));
    }
    const double scale = mtmd_audio_vibevoice_gain(sum_sq, (int64_t) n_samples, peak);

    std::vector<float> audio((size_t) n_padded, 0.0f);
    for (size_t i = 0; i < n_samples; i++) {
        audio[i] = (float) (samples[i] * scale);
    }

    output.clear();
    for (int64_t start = 0; start < n_padded; start += n_chunk) {
        const int64_t beg = std::max<int64_t>(0, start - n_ctx);
        const int64_t end = std::min(n_padded, start + n_chunk);

        mtmd_audio_mel mel;
        mel.n_len     = end - beg;
        mel.n_len_org = end - beg;
        mel.n_mel     = 1;
        mel.n_ctx     = start - beg;
        mel.data.assign(audio.begin() + beg, audio.begin() + end);
        output.push_back(std::move(mel));
    }
    return true;
}

// Muse Spark reads the raw waveform: pass the samples through, zero padded to a whole number of embeddings
bool mtmd_audio_preprocessor_muse_spark_audio::process(
     const float * samples,
     size_t n_samples,
     std::vector<mtmd_audio_mel> & output,
     bool /*shape_only*/) const {
    const int64_t fold     = hparams.audio_samples_per_token();
    const int64_t n_padded = ((int64_t) n_samples + fold - 1) / fold * fold;

    output.clear();
    if (hparams.audio_chunk_len <= 0) {
        // speaker references (spk_ref) are not chunked
        mtmd_audio_mel mel;
        mel.n_len     = n_padded;
        mel.n_len_org = (int64_t) n_samples;
        mel.n_mel     = 1;
        mel.data.assign((size_t) n_padded, 0.0f);
        std::copy(samples, samples + n_samples, mel.data.begin());
        output.push_back(std::move(mel));
        return true;
    }

    // each chunk re-reads audio_n_ctx samples before its start, so the causal convs give the same output as one pass
    const int64_t n_ctx   = hparams.audio_n_ctx;
    const int64_t n_chunk = (int64_t) hparams.audio_chunk_len * hparams.audio_sample_rate / fold * fold;
    GGML_ASSERT(n_chunk > 0 && n_ctx % fold == 0);

    std::vector<float> audio((size_t) n_padded, 0.0f);
    std::copy(samples, samples + n_samples, audio.begin());

    for (int64_t start = 0; start < n_padded; start += n_chunk) {
        const int64_t beg = std::max<int64_t>(0, start - n_ctx);
        const int64_t end = std::min(n_padded, start + n_chunk);

        mtmd_audio_mel mel;
        mel.n_len     = end - beg;
        mel.n_len_org = end - beg;
        mel.n_mel     = 1;
        mel.n_ctx     = start - beg;
        mel.data.assign(audio.begin() + beg, audio.begin() + end);
        output.push_back(std::move(mel));
    }
    return true;
}
