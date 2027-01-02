#include "mtmd-image.h"

#include <algorithm>
#include <cmath>
#include <vector>

void mtmd_image_preproc_out::append(const mtmd_hparams & hparams, const mtmd_image_u8 & img, bool normalized) {
    mtmd_image_f32 dst;
    dst.from_u8(img);
    if (normalized) {
        dst.normalize(hparams.image_mean, hparams.image_std);
    }
    entries.push_back(std::move(dst));
}

void mtmd_image_preproc_out::append(const mtmd_hparams & hparams, const std::vector<mtmd_image_u8> & imgs, bool normalized) {
    for (const auto & img : imgs) {
        append(hparams, img, normalized);
    }
}

void mtmd_image_preproc_out::append(const mtmd_hparams & hparams, mtmd_image_f32 & img, bool normalized) {
    if (normalized) {
        img.normalize(hparams.image_mean, hparams.image_std);
    }
    entries.push_back(std::move(img));
}

void mtmd_image_preproc_out::append_overview(const mtmd_hparams & hparams, const mtmd_image_u8 & img, bool normalized) {
    overview.from_u8(img);
    if (normalized) {
        overview.normalize(hparams.image_mean, hparams.image_std);
    }
}

// cv2.INTER_CUBIC on float32 pixels, without antialiasing or clipping
void mtmd_image_f32::resize_bicubic_opencv(const mtmd_image_u8 & img, mtmd_image_size size) {
    const auto src = img.get_size();
    if (src == size) {
        from_u8(img);
        return;
    }
    set_size(size, img.is_placeholder(), false);
    if (img.is_placeholder()) {
        return;
    }

    struct filter {
        int idx[4];
        float w[4];
    };
    auto filters = [](int in, int out) {
        std::vector<filter> result(out);
        const double scale = double(in) / out;
        constexpr float a = -0.75f;
        for (int i = 0; i < out; ++i) {
            const float pos = (i + 0.5) * scale - 0.5;
            const int base = int(std::floor(pos));
            const float x = pos - base;
            const float y = 1.0f - x;
            auto & f = result[i];
            for (int j = 0; j < 4; ++j) {
                f.idx[j] = std::max(0, std::min(base + j - 1, in - 1));
            }
            f.w[0] = a*x*y*y;
            f.w[1] = ((a + 2)*x - (a + 3))*x*x + 1;
            f.w[2] = ((a + 2)*y - (a + 3))*y*y + 1;
            f.w[3] = 1 - f.w[0] - f.w[1] - f.w[2];
        }
        return result;
    };

    const auto cols = filters(src.width,  size.width);
    const auto rows = filters(src.height, size.height);
    size_t offset = 0;
    for (const auto & row : rows) {
        for (const auto & col : cols) {
            float rgb[3] = {};
            for (int j = 0; j < 4; ++j) {
                for (int i = 0; i < 4; ++i) {
                    const auto pixel = img.get_pixel(col.idx[i], row.idx[j]);
                    const float w = col.w[i] * row.w[j];
                    for (int c = 0; c < 3; ++c) {
                        rgb[c] += pixel[c] * w;
                    }
                }
            }
            for (float v : rgb) {
                buf[offset++] = v / 255.0f;
            }
        }
    }
}

// set of tools to manipulate images
// in the future, we can have HW acceleration by allowing this struct to access 3rd party lib like imagick or opencv
struct img_tool {
    static void resize(
            const mtmd_image_u8 & src,
            mtmd_image_u8 & dst,
            const mtmd_image_size & target_resolution,
            resize_algo algo,
            pad_style padding = PAD_CEIL,
            std::array<uint8_t, 3> pad_color = {0, 0, 0}) {
        dst.set_size(target_resolution, src.is_placeholder());

        if (src.is_placeholder()) {
            // no-op for placeholder image, just set the size and return
            return;
        }

        if (dst.get_size() == src.get_size()) {
            // no resize needed, simple copy
            dst.cpy_buf(src.get_ro_buf());
            return;
        }

        if (padding == PAD_NONE) {
            // direct resize
            resize_pillow(src, dst, target_resolution.width, target_resolution.height, algo);
        } else {
            // resize with padding
            mtmd_image_u8 resized_image;
            float scale_w = static_cast<float>(target_resolution.width) / src.get_size().width;
            float scale_h = static_cast<float>(target_resolution.height) / src.get_size().height;
            float scale = std::min(scale_w, scale_h);

            int new_width, new_height;
            if (padding == PAD_NEAREST) {
                // the short edge of a very thin image can round to 0
                new_width  = std::clamp(static_cast<int>(std::round(src.get_size().width * scale)), 1, target_resolution.width);
                new_height = std::clamp(static_cast<int>(std::round(src.get_size().height * scale)), 1, target_resolution.height);
            } else {
                new_width  = std::min(static_cast<int>(std::ceil(src.get_size().width * scale)), target_resolution.width);
                new_height = std::min(static_cast<int>(std::ceil(src.get_size().height * scale)), target_resolution.height);
            }

            resize_pillow(src, resized_image, new_width, new_height, algo);

            // fill dst with pad_color
            fill(dst, pad_color);

            int offset_x, offset_y;
            if (padding == PAD_NEAREST) {
                offset_x = static_cast<int>(std::round((target_resolution.width  - new_width)  / 2.0f));
                offset_y = static_cast<int>(std::round((target_resolution.height - new_height) / 2.0f));
            } else {
                offset_x = (target_resolution.width  - new_width)  / 2;
                offset_y = (target_resolution.height - new_height) / 2;
            }
            composite(dst, resized_image, offset_x, offset_y);
        }
    }

    static void crop(const mtmd_image_u8 & image, mtmd_image_u8 & dst, int x, int y, int w, int h) {
        GGML_ASSERT(x >= 0 && y >= 0 && w > 0 && h > 0);
        GGML_ASSERT(x + w <= image.get_size().width && y + h <= image.get_size().height);
        dst.set_size({w, h}, image.is_placeholder());

        if (image.is_placeholder()) {
            // no-op for placeholder image, just set the size and return
            return;
        }

        for (int i = 0; i < h; ++i) {
            for (int j = 0; j < w; ++j) {
                dst.set_pixel(j, i, image.get_pixel(x + j, y + i));
            }
        }
    }

    struct calc_size_opt {
        int align_size = 1;
        int min_pixels = 0;   // 0 = disabled
        int max_pixels = 0;   // 0 = disabled
        // applied before min/max_pixels, so min_pixels can push an edge back above longest_edge
        int longest_edge = 0; // 0 = disabled
        bool round_half_even = false; // Python round() instead of std::round
    };

    // the short edge of a very thin image is raised to align_size, so the area can be above max_pixels: cut the long edge
    static mtmd_image_size limit_long_edge(mtmd_image_size size, int align_size, int max_pixels) {
        if ((int64_t) size.width * size.height > max_pixels) {
            int & long_edge  = size.width > size.height ? size.width  : size.height;
            int & short_edge = size.width > size.height ? size.height : size.width;
            long_edge = std::max(align_size, max_pixels / short_edge / align_size * align_size);
        }
        return size;
    }

    // calculate the size of the **resized** image, while preserving the aspect ratio and
    // aligning to the nearest multiple of align_size ("smart_resize" in transformers code)
    static mtmd_image_size calc_size_preserved_ratio(const mtmd_image_size & inp_size, const calc_size_opt & opts) {
        GGML_ASSERT(opts.align_size > 0);
        const int width  = inp_size.width;
        const int height = inp_size.height;
        if (width <= 0 || height <= 0) {
            return {0, 0};
        }

        auto round_by_factor = [f = opts.align_size, even = opts.round_half_even](float x) {
            const float q = x / static_cast<float>(f);
            return static_cast<int>(even ? std::nearbyint(q) : std::round(q)) * f;
        };
        auto ceil_by_factor  = [f = opts.align_size](float x) { return static_cast<int>(std::ceil(x / static_cast<float>(f))) * f; };
        auto floor_by_factor = [f = opts.align_size](float x) { return static_cast<int>(std::floor(x / static_cast<float>(f))) * f; };

        int w_bar, h_bar;
        if (opts.longest_edge > 0) {
            const float scale = std::min(static_cast<float>(opts.longest_edge) / width,
                                          static_cast<float>(opts.longest_edge) / height);
            w_bar = ceil_by_factor(width  * scale);
            h_bar = ceil_by_factor(height * scale);
        } else {
            // always align up first
            w_bar = std::max(opts.align_size, round_by_factor(width));
            h_bar = std::max(opts.align_size, round_by_factor(height));
        }

        if (opts.max_pixels > 0 && h_bar * w_bar > opts.max_pixels) {
            const auto beta = std::sqrt(static_cast<float>(height) * width / opts.max_pixels);
            h_bar = std::max(opts.align_size, floor_by_factor(height / beta));
            w_bar = std::max(opts.align_size, floor_by_factor(width  / beta));
        } else if (opts.min_pixels > 0 && h_bar * w_bar < opts.min_pixels) {
            const auto beta = std::sqrt(static_cast<float>(opts.min_pixels) / (static_cast<float>(height) * width));
            h_bar = ceil_by_factor(height * beta);
            w_bar = ceil_by_factor(width * beta);
        }

        if (opts.max_pixels > 0) {
            return limit_long_edge({w_bar, h_bar}, opts.align_size, opts.max_pixels);
        }
        return {w_bar, h_bar};
    }

    // draw src image into dst image at offset (offset_x, offset_y)
    static void composite(mtmd_image_u8 & dst, const mtmd_image_u8 & src, int offset_x, int offset_y) {
        if (src.is_placeholder()) {
            // no-op for placeholder image
            return;
        }

        const auto src_size = src.get_size();
        const auto dst_size = dst.get_size();
        for (int y = 0; y < src_size.height; ++y) {
            for (int x = 0; x < src_size.width; ++x) {
                int dx = x + offset_x;
                int dy = y + offset_y;
                // skip pixels that would be out of bounds in the destination
                if (dx < 0 || dy < 0 || dx >= dst_size.width || dy >= dst_size.height) {
                    continue;
                }
                dst.set_pixel(dx, dy, src.get_pixel(x, y));
            }
        }
    }

    // fill the image with a solid color
    static void fill(mtmd_image_u8 & img, const std::array<uint8_t, 3> & color) {
        if (img.is_placeholder()) {
            // no-op for placeholder image
            return;
        }

        const auto size = img.get_size();
        for (int y = 0; y < size.height; ++y) {
            for (int x = 0; x < size.width; ++x) {
                img.set_pixel(x, y, color);
            }
        }
    }

private:
    // Pillow-compatible separable resampling (Bilinear, Bicubic and Lanczos)
    // Adapted from https://github.com/python-pillow/Pillow/blob/main/src/libImaging/Resample.c
    //
    // Key properties:
    // 1. Separable filtering: horizontal pass followed by vertical pass
    // 2. Pre-computes normalized filter coefficients for each output pixel
    // 3. Fixed-point integer arithmetic (22 fractional bits) for speed and determinism
    //
    // RESIZE_ALGO_FLAG_TORCH is the same, except for the int16 weights of torchvision (aten/src/ATen/native/cpu/UpSampleKernel.cpp)
    static bool resize_pillow(
            const mtmd_image_u8 & img,
            mtmd_image_u8 & dst,
            int target_width,
            int target_height,
            resize_algo algo) {
        // Fixed-point precision: 22 bits = 32 (int32_t) - 8 (uint8_t pixels) - 2 (headroom for accumulation)
        // This allows encoding fractional weights as integers: weight * 2^22
        const int PRECISION_BITS = 32 - 8 - 2;

        const bool int16_weights = algo & RESIZE_ALGO_FLAG_TORCH;
        algo = static_cast<resize_algo>(algo & ~RESIZE_ALGO_FLAG_TORCH);

        if (int16_weights && algo == RESIZE_ALGO_LANCZOS) {
            GGML_ABORT("unsupported resize algo: torchvision has no lanczos");
        }

        // Filter support radius
        double filter_support;
        switch (algo) {
            case RESIZE_ALGO_BILINEAR: filter_support = 1.0; break;
            case RESIZE_ALGO_BICUBIC:  filter_support = 2.0; break;
            case RESIZE_ALGO_LANCZOS:  filter_support = 3.0; break;
            default:
                GGML_ABORT("unsupported resize algo: %d", (int) algo);
        }

        // Returns filter weight for distance x from pixel center
        // Note: for bicubic, Pillow (and PyTorch with antialias) uses a = -0.5 while GGML (and PyTorch without antialias) uses a = -0.75
        auto resample_filter = [algo](double x) -> double {
            if (algo == RESIZE_ALGO_LANCZOS) {
                if (-3.0 <= x && x < 3.0) {
                    auto sinc = [](double v) {
                        if (v == 0.0) {
                            return 1.0;
                        }
                        const double pi_v = v * 3.141592653589793238462643383279502884;
                        return std::sin(pi_v) / pi_v;
                    };
                    return sinc(x) * sinc(x / 3.0);
                }
                return 0.0;
            }

            if (x < 0.0) {
                x = -x;
            }

            if (algo == RESIZE_ALGO_BILINEAR) {
                return x < 1.0 ? 1.0 - x : 0.0;
            }

            constexpr double a = -0.5;
            if (x < 1.0) {
                return ((a + 2.0) * x - (a + 3.0)) * x * x + 1;
            }
            if (x < 2.0) {
                return (((x - 5) * x + 8) * x - 4) * a;
            }
            return 0.0;  // Zero outside [-2, 2]
        };

        // Clipping function for 8-bit values
        auto clip8 = [](int val) -> uint8_t {
            if (val < 0) return 0;
            if (val > 255) return 255;
            return static_cast<uint8_t>(val);
        };

        // Precompute filter coefficients for ONE dimension (horizontal or vertical)
        //
        // Parameters:
        //   inSize  - Number of pixels in input dimension (e.g., src_width or src_height)
        //   outSize - Number of pixels in output dimension (e.g., target_width or target_height)
        //   bounds  - [OUTPUT] Array of size outSize*2 storing input pixel ranges:
        //             bounds[xx*2+0] = first input pixel index for output pixel xx (xmin)
        //             bounds[xx*2+1] = number of input pixels for output pixel xx (xcnt)
        //   weights - [OUTPUT] Array of size outSize*ksize storing fixed-point filter weights:
        //             kk[xx*ksize + x] = weight for input pixel x contributing to output pixel xx
        //
        // Returns: kernel size (ksize) - number of input pixels that contribute to each output pixel
        auto precompute_weights = [&](int inSize, int outSize,
                                     std::vector<int> & bounds, std::vector<int32_t> & weights) -> int {
            GGML_ASSERT(inSize > 0 && outSize > 0);
            double support, scale, filterscale;
            double center, ww, ss;
            int xx, x, ksize, xmin, xmax;

            // Calculate scaling factor: ratio of input range to output size
            filterscale = scale = static_cast<double>(inSize) / outSize;
            // For upsampling (scale < 1), keep filterscale = 1 to maintain filter sharpness
            // For downsampling (scale > 1), widen filter to prevent aliasing
            if (filterscale < 1.0) {
                filterscale = 1.0;
            }

            // Determine filter support radius and kernel size
            support = filter_support * filterscale;  // Widen filter when downsampling
            ksize = static_cast<int>(std::ceil(support)) * 2 + 1;  // Total pixels in kernel

            std::vector<double> pre_weights((size_t) outSize * ksize);  // Temporary weights
            bounds.resize((size_t) outSize * 2);


            // For each output pixel, compute its filter coefficients
            for (xx = 0; xx < outSize; xx++) {
                // Calculate the center position in input space (pixel-center convention: +0.5)
                center = (xx + 0.5) * scale;
                ww = 0.0;  // Sum of weights for normalization
                ss = 1.0 / filterscale;  // Scale factor for filter function

                // Determine the range of input pixels that contribute to this output pixel
                xmin = static_cast<int>(center - support + 0.5);
                if (xmin < 0) {
                    xmin = 0;
                }

                xmax = static_cast<int>(center + support + 0.5);
                if (xmax > inSize) {
                    xmax = inSize;
                }

                xmax -= xmin;

                // Compute filter weights for each contributing input pixel
                for (x = 0; x < xmax; x++) {
                    // Distance from input pixel center to output pixel center in input space
                    double w = resample_filter((x + xmin - center + 0.5) * ss);
                    pre_weights[(size_t) xx * ksize + x] = w;
                    ww += w;  // Accumulate for normalization
                }

                // Normalize weights to sum to 1.0 (preserves brightness)
                for (x = 0; x < xmax; x++) {
                    if (ww != 0.0) {
                        pre_weights[(size_t) xx * ksize + x] /= ww;
                    }
                }

                // Zero-pad remaining kernel positions
                for (; x < ksize; x++) {
                    pre_weights[(size_t) xx * ksize + x] = 0;
                }

                // Store input pixel range for this output pixel
                bounds[xx * 2 + 0] = xmin;
                bounds[xx * 2 + 1] = xmax;
            }

            // Convert floating-point coefficients to fixed-point integers
            // Formula: int32 = round(float * 2^PRECISION_BITS)
            weights.resize((size_t) outSize * ksize);

            // torchvision rounds the weights to int16, with as many fractional bits as the largest weight allows;
            // scaled back to PRECISION_BITS, they give the same output in the passes below
            int precision = PRECISION_BITS;
            if (int16_weights) {
                const double weight_max = *std::max_element(pre_weights.begin(), pre_weights.end());
                for (precision = 0; precision < PRECISION_BITS; precision++) {
                    if (static_cast<int>(0.5 + weight_max * (1 << (precision + 1))) >= (1 << 15)) {
                        break;
                    }
                }
            }

            const double fxp_scale = std::ldexp(1.0, precision); // 1.0 * 2^precision

            for (size_t i = 0; i < (size_t) outSize * ksize; i++) {
                // Pillow adds +/- 0.5 then truncates toward zero; std::round would round twice
                const double rounded = pre_weights[i] * fxp_scale + (pre_weights[i] < 0 ? -0.5 : 0.5);
                weights[i] = static_cast<int32_t>(rounded) * (1 << (PRECISION_BITS - precision));
            }

            return ksize;
        };

        // Horizontal resampling pass
        // Resizes width from src to out_nx, preserving height
        auto resample_horizontal = [&](const uint8_t * src, int in_nx, int in_ny,
                                       int out_nx,
                                       int ksize, const std::vector<int> & bounds, const std::vector<int32_t> & weights) {
            std::vector<uint8_t> out((size_t) out_nx * in_ny * 3);

            // Process each row independently
            for (int yy = 0; yy < in_ny; yy++) {
                const uint8_t * src_row = src + (size_t) yy * in_nx * 3;
                uint8_t * dst_row = out.data() + (size_t) yy * out_nx * 3;

                // For each output pixel in this row
                for (int xx = 0; xx < out_nx; xx++) {
                    const int xmin = bounds[xx * 2 + 0];  // First input pixel index
                    const int xcnt = bounds[xx * 2 + 1];  // Number of input pixels
                    const int32_t * k = &weights[xx * ksize];
                    const uint8_t * p = src_row + (size_t) xmin * 3;

                    // Accumulators for RGB channels, with rounding bias (0.5 in fixed-point)
                    int32_t ss0 = 1 << (PRECISION_BITS - 1);
                    int32_t ss1 = 1 << (PRECISION_BITS - 1);
                    int32_t ss2 = 1 << (PRECISION_BITS - 1);

                    // Convolve: sum weighted input pixels
                    for (int x = 0; x < xcnt; x++) {
                        ss0 += p[0] * k[x];
                        ss1 += p[1] * k[x];
                        ss2 += p[2] * k[x];
                        p += 3;
                    }

                    // Convert back from fixed-point (divide by 2^PRECISION_BITS) and clamp to [0,255]
                    dst_row[xx * 3 + 0] = clip8(ss0 >> PRECISION_BITS);
                    dst_row[xx * 3 + 1] = clip8(ss1 >> PRECISION_BITS);
                    dst_row[xx * 3 + 2] = clip8(ss2 >> PRECISION_BITS);
                }
            }

            return out;
        };

        // Vertical resampling pass
        // Resizes height from src to out_ny, preserving width
        // Accumulates whole rows at once (contiguous access, auto-vectorizes well)
        auto resample_vertical = [&](const uint8_t * src, int in_nx,
                                     int out_ny,
                                     int ksize, const std::vector<int> & bounds, const std::vector<int32_t> & weight) {
            const size_t row_elems = (size_t) in_nx * 3;
            std::vector<uint8_t> out(row_elems * out_ny);
            std::vector<int32_t> acc(row_elems);

            // For each output row
            for (int yy = 0; yy < out_ny; yy++) {
                const int ymin = bounds[yy * 2 + 0];  // First input row index
                const int ycnt = bounds[yy * 2 + 1];  // Number of input rows
                const int32_t * k = &weight[yy * ksize];

                // Rounding bias (0.5 in fixed-point)
                std::fill(acc.begin(), acc.end(), 1 << (PRECISION_BITS - 1));

                // Convolve: accumulate each weighted input row
                for (int y = 0; y < ycnt; y++) {
                    const uint8_t * src_row = src + (size_t) (ymin + y) * row_elems;
                    const int32_t w = k[y];
                    for (size_t i = 0; i < row_elems; i++) {
                        acc[i] += src_row[i] * w;
                    }
                }

                // Convert back from fixed-point and clamp to [0,255]
                uint8_t * dst_row = out.data() + (size_t) yy * row_elems;
                for (size_t i = 0; i < row_elems; i++) {
                    dst_row[i] = clip8(acc[i] >> PRECISION_BITS);
                }
            }

            return out;
        };

        // Main resampling logic using separable two-pass approach
        const int src_width  = img.get_size().width;
        const int src_height = img.get_size().height;

        // sanity check on the target size
        if (target_width <= 0 || target_width > 65536 || target_height <= 0 || target_height > 65536) {
            throw std::runtime_error("resize target " + std::to_string(target_width) + "x" +
                                     std::to_string(target_height) + " is out of range (max 65536)");
        }

        bool need_horizontal = (target_width != src_width);
        bool need_vertical = (target_height != src_height);

        // Precompute filter coefficients for both dimensions
        std::vector<int> bounds_horiz, bounds_vert;
        std::vector<int32_t> weights_horiz, weights_vert;
        int ksize_horiz = 0, ksize_vert = 0;

        if (need_horizontal) {
            ksize_horiz = precompute_weights(src_width, target_width, bounds_horiz, weights_horiz);
        }

        if (need_vertical) {
            ksize_vert = precompute_weights(src_height, target_height, bounds_vert, weights_vert);
        }

        // Perform two-pass resampling
        const uint8_t * src = img.get_ro_buf().data();
        if (need_horizontal && need_vertical) {
            auto temp = resample_horizontal(src, src_width, src_height, target_width, ksize_horiz, bounds_horiz, weights_horiz);
            dst.set_size({target_width, target_height}, false);
            dst.cpy_buf(resample_vertical(temp.data(), target_width, target_height, ksize_vert, bounds_vert, weights_vert));
        } else if (need_horizontal) {
            dst.set_size({target_width, src_height}, false);
            dst.cpy_buf(resample_horizontal(src, src_width, src_height, target_width, ksize_horiz, bounds_horiz, weights_horiz));
        } else if (need_vertical) {
            dst.set_size({src_width, target_height}, false);
            dst.cpy_buf(resample_vertical(src, src_width, target_height, ksize_vert, bounds_vert, weights_vert));
        } else {
            // No resizing needed - direct copy
            dst.set_size(img.get_size(), false);
            dst.cpy_buf(img.get_ro_buf());
        }

        return true;
    }
};


//
// mtmd_image_preprocessor_llava_uhd
//

mtmd_image_preproc_out mtmd_image_preprocessor_llava_uhd::preprocess(const mtmd_image_u8 & img) const {
    const mtmd_image_size original_size = img.get_size();
    auto const inst = get_slice_instructions(original_size);
    auto sliced = slice_image(img, inst);

    mtmd_image_preproc_out output;
    output.append_overview(hparams, sliced.overview, true);
    output.append(hparams, sliced.slices, true);
    output.grid_x = inst.grid_size.width;
    output.grid_y = inst.grid_size.height;

    return output;
}

mtmd_image_preprocessor_llava_uhd::slice_instructions mtmd_image_preprocessor_llava_uhd::get_slice_instructions(const mtmd_image_size & original_size) const {
    mtmd_image_preprocessor_llava_uhd::slice_instructions res;
    const int patch_size      = get_slice_align();
    const int slice_size      = hparams.image_size;
    const int original_width  = original_size.width;
    const int original_height = original_size.height;

    const bool has_slices    = original_size.width > slice_size || original_size.height > slice_size;
    const bool has_pinpoints = !hparams.image_res_candidates.empty();

    if (!has_slices) {
        // skip slicing logic
        res.overview_size = mtmd_image_size{slice_size, slice_size};
        res.refined_size  = mtmd_image_size{0, 0};
        res.grid_size     = mtmd_image_size{0, 0};

        return res;
    }

    if (has_pinpoints) {
        // has pinpoints, use them to calculate the grid size (e.g. llava-1.6)
        auto refine_size = select_best_resolution(
            original_size,
            hparams.image_res_candidates);
        res.overview_size         = mtmd_image_size{slice_size, slice_size};
        res.refined_size          = refine_size;
        res.grid_size             = mtmd_image_size{0, 0};

        LOG_DBG("%s: using pinpoints for slicing\n", __func__);
        LOG_DBG("%s: original size: %d x %d, overview size: %d x %d, refined size: %d x %d\n",
                __func__, original_width, original_height,
                res.overview_size.width, res.overview_size.height,
                res.refined_size.width,  res.refined_size.height);

        for (int y = 0; y < refine_size.height; y += slice_size) {
            for (int x = 0; x < refine_size.width; x += slice_size) {
                slice_coordinates slice;
                slice.x = x;
                slice.y = y;
                slice.size.width  = std::min(slice_size, refine_size.width  - x);
                slice.size.height = std::min(slice_size, refine_size.height - y);
                res.slices.push_back(slice);
                LOG_DBG("%s: slice %d: x=%d, y=%d, size=%dx%d\n",
                        __func__, (int)res.slices.size() - 1,
                        slice.x, slice.y, slice.size.width, slice.size.height);
            }
        }

        res.grid_size.height = refine_size.height / slice_size;
        res.grid_size.width  = refine_size.width  / slice_size;
        LOG_DBG("%s: grid size: %d x %d\n", __func__, res.grid_size.width, res.grid_size.height);

        return res;
    }

    // no pinpoints, dynamically calculate the grid size (e.g. minicpmv)

    auto best_size    = get_best_resize(original_size, slice_size, patch_size, !has_slices);
    res.overview_size = best_size;

    {
        const int max_slice_nums = hparams.max_slice_nums > 0 ? hparams.max_slice_nums : 9;
        const float log_ratio = log((float)original_width / original_height);
        const float ratio = (float)original_width * original_height / (slice_size * slice_size);
        const int multiple = fmin(ceil(ratio), max_slice_nums);

        auto best_grid   = get_best_grid(max_slice_nums, multiple, log_ratio);
        auto refine_size = get_refine_size(original_size, best_grid, slice_size, patch_size, true);
        res.grid_size    = best_grid;
        res.refined_size = refine_size;

        LOG_DBG("%s: original size: %d x %d, overview size: %d x %d, refined size: %d x %d, grid size: %d x %d\n",
                __func__, original_width, original_height,
                res.overview_size.width, res.overview_size.height,
                res.refined_size.width, res.refined_size.height,
                res.grid_size.width, res.grid_size.height);

        int width  = refine_size.width;
        int height = refine_size.height;
        int grid_x = int(width  / best_grid.width);
        int grid_y = int(height / best_grid.height);
        for (int patches_y = 0,                    ic = 0;
                patches_y < refine_size.height && ic < best_grid.height;
                patches_y += grid_y,              ic += 1) {
            for (int patches_x = 0,                   jc = 0;
                    patches_x < refine_size.width && jc < best_grid.width;
                    patches_x += grid_x,             jc += 1) {
                slice_coordinates slice;
                slice.x = patches_x;
                slice.y = patches_y;
                slice.size.width  = grid_x;
                slice.size.height = grid_y;
                res.slices.push_back(slice);
                LOG_DBG("%s: slice %d: x=%d, y=%d, size=%dx%d\n",
                        __func__, (int)res.slices.size() - 1,
                        slice.x, slice.y, slice.size.width, slice.size.height);
            }
        }
    }

    return res;
}

mtmd_image_preprocessor_llava_uhd::slice_output mtmd_image_preprocessor_llava_uhd::slice_image(const mtmd_image_u8 & img, const mtmd_image_preprocessor_llava_uhd::slice_instructions & inst) const {
    slice_output output;

    // resize to overview size
    img_tool::resize(img, output.overview, inst.overview_size, hparams.image_resize_algo_ov,
                        hparams.image_pad_ov, hparams.image_pad_color_ov);

    if (inst.slices.empty()) {
        // no slices, just return the overview image
        return output;
    }

    // resize to refined size
    mtmd_image_u8 refined_img;
    img_tool::resize(img, refined_img, inst.refined_size, hparams.image_resize_algo_rf,
                        hparams.image_pad_rf, hparams.image_pad_color_rf);

    // create slices
    for (const auto & slice : inst.slices) {
        int x = slice.x;
        int y = slice.y;
        int w = slice.size.width;
        int h = slice.size.height;

        mtmd_image_u8 img_slice;
        img_tool::crop(refined_img, img_slice, x, y, w, h);
        output.slices.push_back(std::move(img_slice));
    }

    return output;
}

mtmd_image_size mtmd_image_preprocessor_llava_uhd::get_best_resize(const mtmd_image_size & original_size, int scale_resolution, int patch_size, bool allow_upscale) const {
    int width  = original_size.width;
    int height = original_size.height;
    if ((width * height > scale_resolution * scale_resolution) || allow_upscale) {
        float r = static_cast<float>(width) / height;
        height  = static_cast<int>(scale_resolution / std::sqrt(r));
        width   = static_cast<int>(height * r);
    }
    mtmd_image_size res;
    res.width  = ensure_divide(width,  patch_size);
    res.height = ensure_divide(height, patch_size);
    return img_tool::limit_long_edge(res, patch_size, mtmd_hparams::uhd_max_pixels(scale_resolution, patch_size));
}

mtmd_image_size mtmd_image_preprocessor_llava_uhd::resize_maintain_aspect_ratio(const mtmd_image_size & orig, const mtmd_image_size & target_max) const {
    float scale_width  = static_cast<float>(target_max.width)  / orig.width;
    float scale_height = static_cast<float>(target_max.height) / orig.height;
    float scale = std::min(scale_width, scale_height);
    return mtmd_image_size{
        static_cast<int>(orig.width  * scale),
        static_cast<int>(orig.height * scale),
    };
}

mtmd_image_size mtmd_image_preprocessor_llava_uhd::select_best_resolution(const mtmd_image_size & original_size, const std::vector<mtmd_image_size> & possible_resolutions) const {
    mtmd_image_size best_fit;
    int min_wasted_area = std::numeric_limits<int>::max();
    int max_effective_resolution = 0;

    for (const mtmd_image_size & candidate : possible_resolutions) {
        auto target_size = resize_maintain_aspect_ratio(original_size, candidate);
        int effective_resolution = std::min(
            target_size.width * target_size.height,
            original_size.width * original_size.height);
        int wasted_area = (candidate.width * candidate.height) - effective_resolution;

        if (effective_resolution > max_effective_resolution || (effective_resolution == max_effective_resolution && wasted_area < min_wasted_area)) {
            max_effective_resolution = effective_resolution;
            min_wasted_area = wasted_area;
            best_fit = candidate;
        }

        LOG_DBG("%s: candidate: %d x %d, target: %d x %d, wasted: %d, effective: %d\n", __func__, candidate.width, candidate.height, target_size.width, target_size.height, wasted_area, effective_resolution);
    }

    return best_fit;
}

int mtmd_image_preprocessor_llava_uhd::ensure_divide(int length, int patch_size) const {
    return std::max(align_round(static_cast<double>(length) / patch_size) * patch_size, patch_size);
}

mtmd_image_size mtmd_image_preprocessor_llava_uhd::get_refine_size(const mtmd_image_size & original_size, const mtmd_image_size & grid, int scale_resolution, int patch_size, bool allow_upscale) const {
    int width  = original_size.width;
    int height = original_size.height;
    int grid_x = grid.width;
    int grid_y = grid.height;

    int refine_width  = ensure_divide(width, grid_x);
    int refine_height = ensure_divide(height, grid_y);

    mtmd_image_size grid_size;
    grid_size.width  = refine_width  / grid_x;
    grid_size.height = refine_height / grid_y;

    auto best_grid_size  = get_best_resize(grid_size, scale_resolution, patch_size, allow_upscale);
    int best_grid_width  = best_grid_size.width;
    int best_grid_height = best_grid_size.height;

    mtmd_image_size refine_size;
    refine_size.width  = best_grid_width  * grid_x;
    refine_size.height = best_grid_height * grid_y;
    return refine_size;
}

mtmd_image_size mtmd_image_preprocessor_llava_uhd::get_best_grid(const int max_slice_nums, const int multiple, const float log_ratio) const {
    std::vector<int> candidate_split_grids_nums;
    for (int i : {multiple - 1, multiple, multiple + 1}) {
        if (i == 1 || i > max_slice_nums) {
            continue;
        }
        candidate_split_grids_nums.push_back(i);
    }

    std::vector<mtmd_image_size> candidate_grids;
    for (int split_grids_nums : candidate_split_grids_nums) {
        int m = 1;
        while (m <= split_grids_nums) {
            if (split_grids_nums % m == 0) {
                candidate_grids.push_back(mtmd_image_size{m, split_grids_nums / m});
            }
            ++m;
        }
    }

    mtmd_image_size best_grid{1, 1};
    float min_error = std::numeric_limits<float>::infinity();
    for (const auto& grid : candidate_grids) {
        float error = std::abs(log_ratio - std::log(1.0 * grid.width / grid.height));
        if (error < min_error) {
            best_grid = grid;
            min_error = error;
        }
    }
    return best_grid;
}

//
// mtmd_image_preprocessor_fixed_size
//

mtmd_image_preproc_out mtmd_image_preprocessor_fixed_size::preprocess(const mtmd_image_u8 & img) const {
    mtmd_image_u8 resized_image;
    int sz = hparams.image_size;
    img_tool::resize(img, resized_image, {sz, sz},
                        hparams.image_resize_algo,
                        hparams.image_resize_pad,
                        hparams.image_pad_color);
    mtmd_image_preproc_out output;
    output.append(hparams, resized_image, true);
    return output;
}

//
// mtmd_image_preprocessor_dyn_size
//

mtmd_image_size mtmd_image_preprocessor_dyn_size::get_target_size(const mtmd_hparams & hparams, const mtmd_image_size & original_size) {
    GGML_ASSERT(hparams.image_min_pixels > 0 && hparams.image_max_pixels > 0);
    // the original pixtral model doesn't have n_merge
    const int cur_merge = hparams.n_merge;
    return img_tool::calc_size_preserved_ratio(
        original_size,
        {
            /* align_size      */ hparams.patch_size * cur_merge,
            /* min_pixels      */ hparams.image_min_pixels,
            /* max_pixels      */ hparams.image_max_pixels,
            /* longest_edge    */ 0,
            /* round_half_even */ hparams.image_round_half_even,
        });
}

mtmd_image_preproc_out mtmd_image_preprocessor_dyn_size::preprocess(const mtmd_image_u8 & img) const {
    mtmd_image_u8 resized_image;
    img_tool::resize(img, resized_image, target_size(img.get_size()),
                        hparams.image_resize_algo,
                        hparams.image_resize_pad,
                        hparams.image_pad_color);
    mtmd_image_preproc_out output;
    output.append(hparams, resized_image, true);
    return output;
}

//
// mtmd_image_preprocessor_kimik25
//

mtmd_image_preproc_out mtmd_image_preprocessor_kimik25::preprocess(const mtmd_image_u8 & img) const {
    GGML_ASSERT(hparams.image_max_pixels > 0);
    const int     side_limit     = hparams.kimik25_side_limit;
    const int     ps             = hparams.patch_size;
    const int64_t in_patch_limit = hparams.image_max_pixels / (ps * ps);
    const int     width          = img.get_size().width;
    const int     height         = img.get_size().height;

    const double s1 = std::sqrt((double) in_patch_limit
        / (std::max(1.0, (double) (width / ps)) * std::max(1.0, (double) (height / ps))));
    const double s2 = (double) side_limit * ps / width;
    const double s3 = (double) side_limit * ps / height;
    const double scale = std::min({1.0, s1, s2, s3});
    const int new_w = std::min(std::max(1, (int) (width  * scale)), side_limit * ps);
    const int new_h = std::min(std::max(1, (int) (height * scale)), side_limit * ps);

    mtmd_image_u8 content;
    if (new_w == width && new_h == height) {
        content = img;
    } else {
        img_tool::resize(img, content, mtmd_image_size{new_w, new_h}, hparams.image_resize_algo, PAD_NONE);
    }

    const int align = ps * hparams.n_merge;
    mtmd_image_u8 canvas;
    canvas.set_size(mtmd_image_size{MTMD_ALIGN(new_w, align), MTMD_ALIGN(new_h, align)}, img.is_placeholder());
    img_tool::fill(canvas, {0, 0, 0});
    img_tool::composite(canvas, content, 0, 0);

    mtmd_image_preproc_out output;
    output.append(hparams, canvas, true);
    return output;
}

//
// mtmd_image_preprocessor_qwen3vl
//

// rounds before the pixel checks (an edge may round to 0) and computes in double, as transformers does
mtmd_image_size mtmd_image_preprocessor_qwen3vl::smart_resize(int width, int height, int factor, int64_t min_pixels, int64_t max_pixels,
                                                              int n_frames, int temporal_factor) {
    double h = height;
    double w = width;
    // the video variant first upscales edges below factor
    if (temporal_factor > 1 && (h < factor || w < factor)) {
        const double scale = std::max(factor / h, factor / w);
        h = static_cast<int>(h * scale);
        w = static_cast<int>(w * scale);
    }

    const int64_t t_bar = static_cast<int64_t>(std::nearbyint(static_cast<double>(n_frames) / temporal_factor)) * temporal_factor;
    int h_bar = static_cast<int>(std::nearbyint(h / factor)) * factor;
    int w_bar = static_cast<int>(std::nearbyint(w / factor)) * factor;
    if (t_bar * h_bar * w_bar > max_pixels) {
        const double beta = std::sqrt(n_frames * h * w / max_pixels);
        h_bar = static_cast<int>(std::floor(h / beta / factor)) * factor;
        w_bar = static_cast<int>(std::floor(w / beta / factor)) * factor;
    } else if (t_bar * h_bar * w_bar < min_pixels) {
        const double beta = std::sqrt(min_pixels / (n_frames * h * w));
        h_bar = static_cast<int>(std::ceil(h * beta / factor)) * factor;
        w_bar = static_cast<int>(std::ceil(w * beta / factor)) * factor;
    }

    return {std::max(factor, w_bar), std::max(factor, h_bar)};
}

bool mtmd_image_preprocessor_qwen3vl::get_video_frame_size(int n_frames, int width, int height, mtmd_image_size & out) const {
    // Qwen3VLVideoProcessor (and Lfm3VlVideoProcessor) size: shortest_edge 4096, longest_edge 25165824, temporal_patch_size 2
    const int     factor      = hparams.patch_size * hparams.n_merge;
    const int64_t min_pixels  = 4096;
    if (hparams.video_max_frame_tokens <= 0) {
        out = smart_resize(width, height, factor, min_pixels, 25165824, n_frames, 2);
        return true;
    }
    // cap_pixels_per_frame of Qwen3VLVideoProcessor: an even frame count shares max_frames * frame_cap pixels, each frame at most frame_cap
    const int     n          = n_frames + n_frames % 2;
    const int64_t frame_cap  = (int64_t) hparams.video_max_frame_tokens * factor * factor;
    const int64_t longest    = hparams.video_max_frames > 0 ? frame_cap * hparams.video_max_frames : 25165824;
    const int64_t per_frame  = std::max(std::min(frame_cap, longest / n), (int64_t) (min_pixels * 1.05));
    out = smart_resize(width, height, factor, min_pixels, per_frame * n, n, 2);
    return true;
}

int mtmd_image_preprocessor_qwen3vl::get_video_max_frames() const {
    return hparams.video_max_frames;
}

mtmd_image_preproc_out mtmd_image_preprocessor_qwen3vl::preprocess_video_frame(const mtmd_image_u8 & img) const {
    const int f = hparams.patch_size * hparams.n_merge;
    const auto size = img.get_size();
    return resize_to(img, {
        std::max(f, static_cast<int>(std::nearbyint(static_cast<double>(size.width)  / f)) * f),
        std::max(f, static_cast<int>(std::nearbyint(static_cast<double>(size.height) / f)) * f),
    });
}

mtmd_image_preproc_out mtmd_image_preprocessor_qwen3vl::resize_to(const mtmd_image_u8 & img, const mtmd_image_size & size) const {
    mtmd_image_u8 resized_image;
    img_tool::resize(img, resized_image, size,
                        hparams.image_resize_algo,
                        hparams.image_resize_pad,
                        hparams.image_pad_color);
    mtmd_image_preproc_out output;
    output.append(hparams, resized_image, true);
    return output;
}

//
// mtmd_image_preprocessor_lfm3vl
//

mtmd_image_preproc_out mtmd_image_preprocessor_lfm3vl::preprocess(const mtmd_image_u8 & img) const {
    const auto size = img.get_size();
    const int64_t n_pixels = (int64_t) size.width * size.height;
    if (hparams.image_input_max_pixels <= 0 || n_pixels <= hparams.image_input_max_pixels) {
        return mtmd_image_preprocessor_qwen3vl::preprocess(img);
    }
    const double scale = std::sqrt((double) hparams.image_input_max_pixels / n_pixels);
    mtmd_image_u8 capped;
    img_tool::resize(img, capped, {std::max(1, (int) (size.width * scale)), std::max(1, (int) (size.height * scale))}, RESIZE_ALGO_BICUBIC, PAD_NONE);
    return mtmd_image_preprocessor_qwen3vl::preprocess(capped);
}

mtmd_image_size mtmd_image_preprocessor_lfm3vl::target_size(const mtmd_image_size & original_size) const {
    return smart_resize(original_size.width, original_size.height, hparams.patch_size * hparams.n_merge,
                        hparams.image_min_pixels, hparams.image_max_pixels);
}

//
// mtmd_image_preprocessor_glm5v
//

// The canvas is ceil-aligned to patch_size*n_merge and fitted to the token budget.
// Only rescaled to meet the budget and sits top-left, with black padding on the right and bottom
mtmd_image_preproc_out mtmd_image_preprocessor_glm5v::preprocess(const mtmd_image_u8 & img) const {
    GGML_ASSERT(hparams.image_min_pixels > 0 && hparams.image_max_pixels > 0);

    const int64_t factor  = hparams.patch_size * hparams.n_merge;
    const int64_t min_px  = hparams.image_min_pixels; // single-frame pixel counts
    const int64_t max_px  = hparams.image_max_pixels;
    const int64_t height  = img.get_size().height;
    const int64_t width   = img.get_size().width;

    auto align = [factor](int64_t v) { return (v + factor - 1) / factor * factor; };

    // aligned canvas within the budget
    int64_t canvas_h = align(height);
    int64_t canvas_w = align(width);

    if (canvas_h * canvas_w < min_px) {
        const double scale = std::sqrt((double) min_px / (double) (height * width));
        canvas_h = align(std::max<int64_t>(1, (int64_t) std::ceil(height * scale)));
        canvas_w = align(std::max<int64_t>(1, (int64_t) std::ceil(width  * scale)));
    }

    if (canvas_h * canvas_w > max_px) {
        // largest content height whose aligned canvas fits the budget
        int64_t lo = 1, hi = height;
        int64_t best_h = factor, best_w = factor;
        while (lo <= hi) {
            const int64_t ch = (lo + hi) / 2;
            const int64_t cw = std::max<int64_t>(1, width * ch / height);
            const int64_t ah = align(ch);
            const int64_t aw = align(cw);
            if (ah * aw <= max_px) {
                best_h = ah;
                best_w = aw;
                lo = ch + 1;
            } else {
                hi = ch - 1;
            }
        }
        canvas_h = best_h;
        canvas_w = best_w;
    }

    // Scaled to fit the canvas, and never upscaled, unless below the min budget
    double scale = std::min((double) canvas_h / height, (double) canvas_w / width);
    if (height * width >= min_px) {
        scale = std::min(1.0, scale);
    }
    const int content_h = (int) std::max<int64_t>(1, std::min<int64_t>(canvas_h, (int64_t) std::floor(height * scale)));
    const int content_w = (int) std::max<int64_t>(1, std::min<int64_t>(canvas_w, (int64_t) std::floor(width  * scale)));

    mtmd_image_u8 content;
    img_tool::resize(img, content, mtmd_image_size{content_w, content_h}, hparams.image_resize_algo, PAD_NONE);

    mtmd_image_u8 canvas;
    canvas.set_size(mtmd_image_size{(int) canvas_w, (int) canvas_h}, img.is_placeholder());
    img_tool::fill(canvas, {0, 0, 0});
    img_tool::composite(canvas, content, 0, 0);

    mtmd_image_preproc_out output;
    output.append(hparams, canvas, true);
    return output;
}

//
// mtmd_image_preprocessor_longest_edge
//

mtmd_image_size mtmd_image_preprocessor_longest_edge::get_target_size(const mtmd_hparams & hparams, const mtmd_image_size & original_size) {
    GGML_ASSERT(hparams.image_longest_edge > 0);
    mtmd_image_size size = original_size;
    if (hparams.image_floor_before_align || hparams.image_round_half_even) {
        const double ratio = double(std::max(size.width, size.height)) / hparams.image_longest_edge;
        if (ratio > 1.0) {
            auto resize = [&](int edge) {
                if (hparams.image_round_half_even) {
                    return std::max(1, static_cast<int>(std::nearbyint(edge / ratio)));
                }
                return static_cast<int>(std::floor(edge / ratio));
            };
            size.width  = resize(size.width);
            size.height = resize(size.height);
            if (size.width <= 0 || size.height <= 0) {
                throw std::runtime_error("image dimensions must be positive after resizing");
            }
        }
    }

    // the original pixtral model doesn't have n_merge
    const int cur_merge = hparams.n_merge == 0 ? 1 : hparams.n_merge;
    return img_tool::calc_size_preserved_ratio(
        size,
        {
            /* align_size   */ hparams.patch_size * cur_merge,
            /* min_pixels   */ std::max(0, hparams.image_min_pixels),
            /* max_pixels   */ std::max(0, hparams.image_max_pixels),
            /* longest_edge */ std::min(hparams.image_longest_edge,
                                        std::max(size.width, size.height)),
        });
}

mtmd_image_preproc_out mtmd_image_preprocessor_longest_edge::preprocess(const mtmd_image_u8 & img) const {
    const mtmd_image_size target_size = get_target_size(hparams, img.get_size());
    mtmd_image_preproc_out output;
    if (hparams.image_resize_algo & RESIZE_ALGO_FLAG_OPENCV) {
        GGML_ASSERT(hparams.image_resize_algo == (RESIZE_ALGO_BICUBIC | RESIZE_ALGO_FLAG_OPENCV));
        mtmd_image_f32 resized;
        resized.resize_bicubic_opencv(img, target_size);
        output.append(hparams, resized);
    } else {
        mtmd_image_u8 resized;
        img_tool::resize(img, resized, target_size, hparams.image_resize_algo, hparams.image_resize_pad, hparams.image_pad_color);
        output.append(hparams, resized);
    }
    return output;
}

//
// mtmd_image_preprocessor_minicpmv
//

mtmd_image_preprocessor_llava_uhd::slice_instructions mtmd_image_preprocessor_minicpmv::get_slice_instructions(const mtmd_image_size & original_size) const {
    // overview only for small images, unlike generic llava-uhd which slices once one side exceeds scale resolution
    const int   slice_size = hparams.image_size;
    const float ratio      = (float) original_size.width * original_size.height / (slice_size * slice_size);
    if (ratio <= 1.0f) {
        mtmd_image_preprocessor_llava_uhd::slice_instructions inst;
        inst.overview_size = get_best_resize(original_size, slice_size, get_slice_align(), true);
        inst.refined_size  = mtmd_image_size{0, 0};
        inst.grid_size     = mtmd_image_size{0, 0};
        return inst;
    }
    return mtmd_image_preprocessor_llava_uhd::get_slice_instructions(original_size);
}

//
// mtmd_image_preprocessor_lfm2
//

mtmd_image_preproc_out mtmd_image_preprocessor_lfm2::preprocess(const mtmd_image_u8 & img) const {
    auto const inst = get_slice_instructions(img.get_size());
    if (!inst.slices.empty()) {
        return mtmd_image_preprocessor_llava_uhd::preprocess(img);
    }

    // single tile: no thumbnail
    // note: not using output.overview here because it will emit <|img_thumbnail|> token, which we don't want in this case
    auto sliced = slice_image(img, inst);
    mtmd_image_preproc_out output;
    output.append(hparams, sliced.overview, true);
    return output;
}

bool mtmd_image_preprocessor_lfm2::should_tile(
        const mtmd_hparams & hparams,
        const mtmd_image_size & original_size) {
    const int align_size = hparams.patch_size * hparams.n_merge;

    const auto round_by_factor = [align_size](float x) {
        // see https://github.com/ggml-org/llama.cpp/pull/27057#discussion_r3796264887
        return static_cast<int>(std::nearbyint(static_cast<double>(x) / align_size)) * align_size;
    };

    const int h_bar = std::max(hparams.patch_size, round_by_factor(original_size.height));
    const int w_bar = std::max(hparams.patch_size, round_by_factor(original_size.width));

    return hparams.preproc_max_tiles > 1 &&
           static_cast<double>(h_bar) * static_cast<double>(w_bar) >
           static_cast<double>(hparams.image_max_pixels) * hparams.preproc_max_pixels_tolerance;
}

// same as Lfm2VlImageProcessor.smart_resize: Python's round half to even, double precision
mtmd_image_size mtmd_image_preprocessor_lfm2::smart_resize(
        const mtmd_hparams & hparams,
        const mtmd_image_size & original_size) {
    const int    align_size = hparams.patch_size * hparams.n_merge;
    const double height     = original_size.height;
    const double width      = original_size.width;

    int h_bar = std::max(align_size, static_cast<int>(std::nearbyint(height / align_size)) * align_size);
    int w_bar = std::max(align_size, static_cast<int>(std::nearbyint(width  / align_size)) * align_size);

    if (static_cast<double>(h_bar) * w_bar > hparams.image_max_pixels) {
        const double beta = std::sqrt(height * width / hparams.image_max_pixels);
        h_bar = std::max(align_size, static_cast<int>(std::floor(height / beta / align_size)) * align_size);
        w_bar = std::max(align_size, static_cast<int>(std::floor(width  / beta / align_size)) * align_size);
    } else if (static_cast<double>(h_bar) * w_bar < hparams.image_min_pixels) {
        const double beta = std::sqrt(hparams.image_min_pixels / (height * width));
        h_bar = static_cast<int>(std::ceil(height * beta / align_size)) * align_size;
        w_bar = static_cast<int>(std::ceil(width  * beta / align_size)) * align_size;
    }

    return img_tool::limit_long_edge({w_bar, h_bar}, align_size, hparams.image_max_pixels);
}

mtmd_image_preprocessor_llava_uhd::slice_instructions mtmd_image_preprocessor_lfm2::get_slice_instructions(const mtmd_image_size & original_size) const {
    mtmd_image_preprocessor_llava_uhd::slice_instructions inst;
    inst.overview_size = smart_resize(hparams, original_size);

    const bool needs_tiling = should_tile(hparams, original_size);
    const int  tile_size    = hparams.preproc_tile_size;

    if (!needs_tiling) {
        inst.refined_size = mtmd_image_size{0, 0};
        inst.grid_size    = mtmd_image_size{0, 0};
        return inst;
    }

    const mtmd_image_size grid = get_grid_layout(hparams, original_size.height, original_size.width);

    inst.grid_size    = grid;
    inst.refined_size = mtmd_image_size{tile_size * grid.width, tile_size * grid.height};

    LOG_DBG("%s: original size: %d x %d, overview size: %d x %d, refined size: %d x %d, grid size: %d x %d\n",
            __func__,
            original_size.width, original_size.height,
            inst.overview_size.width, inst.overview_size.height,
            inst.refined_size.width, inst.refined_size.height,
            grid.width, grid.height);

    for (int row = 0; row < grid.height; row++) {
        for (int col = 0; col < grid.width; col++) {
            mtmd_image_preprocessor_llava_uhd::slice_coordinates slice;
            slice.x    = col * tile_size;
            slice.y    = row * tile_size;
            slice.size = mtmd_image_size{tile_size, tile_size};
            inst.slices.push_back(slice);
            LOG_DBG("%s: slice %d: x=%d, y=%d, size=%d x %d\n",
                    __func__, (int)inst.slices.size() - 1,
                    slice.x, slice.y, slice.size.width, slice.size.height);
        }
    }

    return inst;
}

// double precision as in Python, float breaks exact ties such as 720/1600 between 2/4 and 2/5
mtmd_image_size mtmd_image_preprocessor_lfm2::find_closest_aspect_ratio(
        const mtmd_hparams & hparams,
        double aspect_ratio,
        const std::vector<mtmd_image_size> & target_ratios,
        int width, int height) {
    double best_ratio_diff = std::numeric_limits<double>::max();
    mtmd_image_size best_ratio = {1, 1};
    const double area = static_cast<double>(width) * height;

    for (const auto & ratio : target_ratios) {
        const double target_aspect_ratio = static_cast<double>(ratio.width) / ratio.height;
        const double ratio_diff = std::abs(aspect_ratio - target_aspect_ratio);
        if (ratio_diff < best_ratio_diff) {
            best_ratio_diff = ratio_diff;
            best_ratio = ratio;
        } else if (ratio_diff == best_ratio_diff) {
            const int    tile_size   = hparams.preproc_tile_size;
            const double target_area = static_cast<double>(tile_size * tile_size * ratio.width * ratio.height);
            if (area > 0.5 * target_area) {
                best_ratio = ratio;
            }
        }
    }
    return best_ratio;
}

std::vector<mtmd_image_size> mtmd_image_preprocessor_lfm2::get_target_ratios(const mtmd_hparams & hparams) {
    const int min_tiles = hparams.preproc_min_tiles;
    const int max_tiles = hparams.preproc_max_tiles;
    std::vector<mtmd_image_size> ratios;
    for (int n = min_tiles; n <= max_tiles; n++) {
        for (int w = 1; w <= n; w++) {
            for (int h = 1; h <= n; h++) {
                if (w * h >= min_tiles && w * h <= max_tiles) {
                    bool found = false;
                    for (const auto & r : ratios) {
                        if (r.width == w && r.height == h) {
                            found = true;
                            break;
                        }
                    }
                    if (!found) {
                        ratios.push_back({w, h});
                    }
                }
            }
        }
    }
    std::sort(ratios.begin(), ratios.end(), [](const mtmd_image_size & a, const mtmd_image_size & b) {
        return a.width * a.height < b.width * b.height;
    });
    return ratios;
}

mtmd_image_size mtmd_image_preprocessor_lfm2::get_grid_layout(const mtmd_hparams & hparams, int height, int width) {
    const double aspect_ratio = static_cast<double>(width) / height;
    const auto ratios = get_target_ratios(hparams);
    return find_closest_aspect_ratio(hparams, aspect_ratio, ratios, width, height);
}

//
// mtmd_image_preprocessor_idefics3
//

mtmd_image_preproc_out mtmd_image_preprocessor_idefics3::preprocess(const mtmd_image_u8 & img) const {
    // The refined size has two steps:
    // 1. Resize w/ aspect-ratio preserving such that the longer side is
    //      the preprocessor longest size
    // 2. Resize w/out preserving aspect ratio such that both sides are
    //      multiples of image_size (always rounding up)
    //
    // CITE: https://github.com/huggingface/transformers/blob/main/src/transformers/models/idefics3/image_processing_idefics3.py#L737
    const mtmd_image_size original_size = img.get_size();

    // old gguf files have no preprocessor longest size, custom token limits also need the generic size below
    if (hparams.image_longest_edge > 0 && hparams.image_min_pixels <= 0 && hparams.image_max_pixels <= 0) {
        const int    tile_size    = hparams.image_size;
        const int    longest_edge = hparams.image_longest_edge;
        const double aspect_ratio = (double) original_size.width / original_size.height;

        mtmd_image_size resized_size;
        if (original_size.width >= original_size.height) {
            resized_size.width   = longest_edge;
            resized_size.height  = (int) (longest_edge / aspect_ratio);
            resized_size.height += resized_size.height % 2;
        } else {
            resized_size.height  = longest_edge;
            resized_size.width   = (int) (longest_edge * aspect_ratio);
            resized_size.width  += resized_size.width % 2;
        }

        const int grid_x = (resized_size.width  + tile_size - 1) / tile_size;
        const int grid_y = (resized_size.height + tile_size - 1) / tile_size;
        const mtmd_image_size refined_size = mtmd_image_size{grid_x * tile_size, grid_y * tile_size};

        mtmd_image_u8 resized_img;
        img_tool::resize(img, resized_img, resized_size, hparams.image_resize_algo, PAD_NONE);

        mtmd_image_u8 refined_img;
        img_tool::resize(resized_img, refined_img, refined_size, hparams.image_resize_algo, PAD_NONE);

        mtmd_image_u8 overview;
        img_tool::resize(refined_img, overview, {tile_size, tile_size}, hparams.image_resize_algo, PAD_NONE);

        std::vector<mtmd_image_u8> slices;
        for (int y = 0; y < grid_y; y++) {
            for (int x = 0; x < grid_x; x++) {
                mtmd_image_u8 slice;
                img_tool::crop(refined_img, slice, x * tile_size, y * tile_size, tile_size, tile_size);
                slices.push_back(std::move(slice));
            }
        }

        LOG_DBG("%s: grid size: %d x %d (%d tiles) + overview\n", __func__, grid_x, grid_y, grid_x * grid_y);

        mtmd_image_preproc_out output;
        output.append_overview(hparams, overview, true);
        output.append(hparams, slices, true);
        output.grid_x = grid_x;
        output.grid_y = grid_y;
        return output;
    }

    const mtmd_image_size refined_size = img_tool::calc_size_preserved_ratio(
        original_size,
        { hparams.image_size, std::max(0, hparams.image_min_pixels), std::max(0, hparams.image_max_pixels), hparams.image_longest_edge });
    // LOG_INF("%s: original size: %d x %d, refined size: %d x %d\n",
    //         __func__, original_size.width, original_size.height,
    //         refined_size.width, refined_size.height);

    mtmd_image_preprocessor_llava_uhd::slice_instructions instructions;
    instructions.overview_size = mtmd_image_size{hparams.image_size, hparams.image_size};
    instructions.refined_size = refined_size;
    instructions.grid_size = mtmd_image_size{
        static_cast<int>(std::ceil(static_cast<float>(refined_size.width) / hparams.image_size)),
        static_cast<int>(std::ceil(static_cast<float>(refined_size.height) / hparams.image_size)),
    };
    for (int y = 0; y < refined_size.height; y += hparams.image_size) {
        for (int x = 0; x < refined_size.width; x += hparams.image_size) {
            // LOG_INF("%s: adding slice at x=%d, y=%d\n", __func__, x, y);
            instructions.slices.push_back(mtmd_image_preprocessor_llava_uhd::slice_coordinates{
                /* x    */x,
                /* y    */y,
                /* size */mtmd_image_size{
                    std::min(hparams.image_size, refined_size.width - x),
                    std::min(hparams.image_size, refined_size.height - y)
                }
            });
        }
    }
    auto sliced = slice_image(img, instructions);

    mtmd_image_preproc_out output;
    output.append_overview(hparams, sliced.overview, true);
    output.append(hparams, sliced.slices, true);
    output.grid_x = instructions.grid_size.width;
    output.grid_y = instructions.grid_size.height;
    return output;
}

//
// mtmd_image_preprocessor_cohere2v
//

mtmd_image_preproc_out mtmd_image_preprocessor_cohere2v::preprocess(const mtmd_image_u8 & img) const {
    const auto inst = get_slice_instructions(img.get_size());
    auto sliced = slice_image(img, inst);

    mtmd_image_preproc_out output;
    if (sliced.slices.empty()) {
        output.append_overview(hparams, sliced.overview, true);
        return output;
    }
    // slices first, then thumbnail
    output.append(hparams, sliced.slices, true);
    output.append_overview(hparams, sliced.overview, true);
    output.grid_x = inst.grid_size.width;
    output.grid_y = inst.grid_size.height;
    return output;
}

mtmd_image_preprocessor_llava_uhd::slice_instructions mtmd_image_preprocessor_cohere2v::get_slice_instructions(const mtmd_image_size & original_size) const {
    const int tile = hparams.image_size;

    // pick the grid with the least upscale; if all grids need downscale, pick the one with the least downscale
    // grids are visited by tile count, then by width, same order as HF for ties
    double best_down = -1.0;
    double best_up   = std::numeric_limits<double>::max();
    mtmd_image_size grid_down = { 1, 1 };
    mtmd_image_size grid_up   = { 0, 0 };
    for (int n = 1; n <= hparams.preproc_max_tiles; n++) {
        for (int w = 1; w <= n; w++) {
            if (n % w != 0) {
                continue;
            }
            const mtmd_image_size g = { w, n / w };
            const double scale = std::min(
                (double) (g.width  * tile) / original_size.width,
                (double) (g.height * tile) / original_size.height);
            if (scale < 1.0) {
                if (scale > best_down) {
                    best_down = scale;
                    grid_down = g;
                }
            } else if (scale < best_up) {
                best_up = scale;
                grid_up = g;
            }
        }
    }
    const mtmd_image_size grid = grid_up.width > 0 ? grid_up : grid_down;

    slice_instructions inst;
    inst.overview_size = { tile, tile };
    inst.refined_size  = { tile * grid.width, tile * grid.height };
    inst.grid_size     = grid;
    if (grid.width * grid.height > 1) {
        for (int y = 0; y < grid.height; y++) {
            for (int x = 0; x < grid.width; x++) {
                inst.slices.push_back({ x * tile, y * tile, { tile, tile } });
            }
        }
    }
    return inst;
}

//
// mtmd_image_preprocessor_internvl
//

mtmd_image_preproc_out mtmd_image_preprocessor_internvl::preprocess(const mtmd_image_u8 & img) const {
    GGML_ASSERT(!hparams.image_res_candidates.empty());
    const mtmd_image_size original_size = img.get_size();
    auto const inst = get_slice_instructions(original_size);
    auto sliced = slice_image(img, inst);

    mtmd_image_preproc_out output;
    // InternVL: slices first, then overview
    output.append(hparams, sliced.slices, true);
    output.append_overview(hparams, sliced.overview, true);
    output.grid_x = inst.grid_size.width;
    output.grid_y = inst.grid_size.height;
    return output;
}

//
// mtmd_image_preprocessor_deepseekocr
//

std::vector<mtmd_image_size> mtmd_image_preprocessor_deepseekocr::get_target_ratios() const {
    std::vector<mtmd_image_size> ratios;
    for (int n = min_tiles; n <= max_tiles; n++) {
        for (int w = 1; w <= n; w++) {
            for (int h = 1; h <= n; h++) {
                if (w * h < min_tiles || w * h > max_tiles) {
                    continue;
                }
                bool found = false;
                for (const auto & r : ratios) {
                    if (r.width == w && r.height == h) {
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    ratios.push_back({ w, h });
                }
            }
        }
    }
    std::sort(ratios.begin(), ratios.end(), [](const mtmd_image_size & a, const mtmd_image_size & b) {
        return a.width * a.height < b.width * b.height;
    });
    return ratios;
}

mtmd_image_size mtmd_image_preprocessor_deepseekocr::find_closest_aspect_ratio(
    float                                aspect_ratio,
    const std::vector<mtmd_image_size> & target_ratios,
    int                                  width,
    int                                  height) const {
    float           best_ratio_diff = std::numeric_limits<float>::max();
    mtmd_image_size best_ratio      = { 1, 1 };
    const float     area            = static_cast<float>(width * height);

    for (const auto & ratio : target_ratios) {
        const float target_aspect_ratio = static_cast<float>(ratio.width) / ratio.height;
        const float ratio_diff          = std::abs(aspect_ratio - target_aspect_ratio);
        if (ratio_diff < best_ratio_diff) {
            best_ratio_diff = ratio_diff;
            best_ratio      = ratio;
        } else if (ratio_diff == best_ratio_diff) {
            const float target_area = static_cast<float>(tile_size * tile_size * ratio.width * ratio.height);
            if (area > 0.5f * target_area) {
                best_ratio = ratio;
            }
        }
    }
    return best_ratio;
}

//
// DeepSeek-V4-Flash-Vision (deepseek4v)
//
// port of load_image / safe_resize / solve_resize_ratio / grid_tokens from inference/image_processor.py
// the resize solver picks the largest target size (multiple of patch_size) whose LLM token block fits max_n_token
//

// ref: grid_tokens()
mtmd_image_preprocessor_deepseek4v::grid_info mtmd_image_preprocessor_deepseek4v::grid_tokens(int best_height, int best_width, int patch_size, int r) {
    grid_info g;
    g.n_llm_h = ((best_height / patch_size) + r - 1) / r;
    g.n_llm_w = ((best_width  / patch_size) + r - 1) / r;
    g.n_tokens = dsv4_get_block_layout(g.n_llm_w, g.n_llm_h, 0).n_out;
    return g;
}

// ref: solve_resize_ratio()
void mtmd_image_preprocessor_deepseek4v::solve_resize_ratio(int height, int width, int p, int r, int max_n_token,
                                                            int & best_height, int & best_width) {
    const double ratio   = (double) height / width;
    const double max_w_f = std::sqrt((max_n_token - 2) / ratio + 0.25) - 0.5;
    const double max_h_f = max_w_f * ratio;
    if (max_w_f < 1.0) {
        const int max_w = 1;
        int max_h = (max_n_token - 2) / (max_w + 1);
        if (max_h % 2 == 1) {
            max_h -= 1;
        }
        best_width  = max_w * p * r;
        best_height = max_h * p * r;
    } else if (max_h_f < 2.0) {
        const int max_h = 2;
        // guard tiny budgets; cannot be hit with the current lower bound on max_n_token
        const int max_w = std::max(((max_n_token - 2) / max_h) - 1, 2);
        best_width  = max_w * p * r;
        best_height = max_h * p * r;
    } else {
        const int max_w_i = (int) std::floor(max_w_f);
        int max_h_i = (int) std::floor(max_h_f);
        if (max_h_i % 2 == 1) {
            max_h_i -= 1;
        }
        const double beta = std::min(
            (double) max_w_i * p * r / width,
            (double) max_h_i * p * r / height);
        best_width  = (int) std::floor(width  * beta / p) * p;
        best_height = (int) std::floor(height * beta / p) * p;
    }
}

// ref: safe_resize()
void mtmd_image_preprocessor_deepseek4v::safe_resize(int height, int width, int & best_height, int & best_width,
                                                     int p, int r, int max_n_token) {
    max_n_token -= 4 - 1; // reserve room for the position-dependent lead pads (COMPRESS_PAD_TO - 1)
    grid_info g = grid_tokens(best_height, best_width, p, r);
    int budget = max_n_token;
    while (g.n_tokens > max_n_token) {
        solve_resize_ratio(height, width, p, r, budget, best_height, best_width);
        g = grid_tokens(best_height, best_width, p, r);
        budget -= 1;
    }
}

// ref: load_image()
mtmd_image_preproc_out mtmd_image_preprocessor_deepseek4v::preprocess(const mtmd_image_u8 & img) const {
    mtmd_image_preproc_out out;

    const int p           = hparams.patch_size;
    const int r           = hparams.n_merge;
    const int max_n_token = hparams.dsv4_max_n_token;
    const int max_wh      = hparams.dsv4_max_wh_ratio;

    const mtmd_image_size orig = img.get_size();
    int width  = orig.width;
    int height = orig.height;
    if (max_wh > 0 && width > height * max_wh) {
        width = height * max_wh;
    }
    if (hparams.image_min_pixels > 0 && width * height > 0
            && width * height < hparams.image_min_pixels) {
        const double up = std::sqrt((double) hparams.image_min_pixels / ((double) width * height));
        width  = (int) (width  * up);
        height = (int) (height * up);
    }
    int best_width  = MTMD_ALIGN(width,  p);
    int best_height = MTMD_ALIGN(height, p);
    safe_resize(height, width, best_height, best_width, p, r, max_n_token);

    mtmd_image_u8 resized;
    if (max_wh > 0 && orig.width >= max_wh * orig.height) {
        // extreme aspect ratio: plain stretch resize, no padding
        img_tool::resize(img, resized, {best_width, best_height}, hparams.image_resize_algo, PAD_NONE);
    } else {
        // aspect-preserving resize + centered padding (PIL ImageOps.pad)
        img_tool::resize(img, resized, {best_width, best_height}, hparams.image_resize_algo,
                         PAD_NEAREST, hparams.image_pad_color);
    }

    out.append(hparams, resized);
    return out;
}

//
// DeepSeek-V4.1-Flash (deepseek41v)
//
// port of plan_image_grid / load_image from inference/image_processor.py (V4.1)
// differs from deepseek4v: block = h * (w + 1) + 2 tokens, no even-row rounding, a single solve, no stretch path
//

void mtmd_image_preprocessor_deepseek41v::plan_grid(int width, int height, int p, int r, int max_n_token, int min_pixels,
                                                    int & best_width, int & best_height) {
    auto n_tokens = [&](int bh, int bw) {
        const int n_llm_h = ((bh / p) + r - 1) / r;
        const int n_llm_w = ((bw / p) + r - 1) / r;
        return n_llm_h * (n_llm_w + 1) + 2;
    };
    if (min_pixels > 0 && (int64_t) width * height > 0 && (int64_t) width * height < min_pixels) {
        // python: ratio = (min_pixels / (w * h)) ** 0.5; int(w * ratio)
        const double ratio = std::sqrt((double) min_pixels / ((double) width * (double) height));
        width  = (int) (width  * ratio);
        height = (int) (height * ratio);
    }
    best_width  = MTMD_ALIGN(width,  p);
    best_height = MTMD_ALIGN(height, p);
    if (n_tokens(best_height, best_width) > max_n_token) {
        // solve_resize_ratio: largest aspect-preserving size whose token block fits
        const double ratio   = (double) height / width;
        const double max_w_f = std::sqrt((max_n_token - 2) / ratio + 0.25) - 0.5;
        const double max_h_f = max_w_f * ratio;
        const int cell = p * r;
        if (max_w_f < 1.0) {
            best_height = (max_n_token - 2) / 2 * cell;
            best_width  = cell;
        } else if (max_h_f < 1.0) {
            best_height = cell;
            best_width  = (max_n_token - 3) * cell;
        } else {
            const double beta = std::min(std::floor(max_w_f) * cell / width, std::floor(max_h_f) * cell / height);
            best_height = (int) std::floor(height * beta / p) * p;
            best_width  = (int) std::floor(width  * beta / p) * p;
        }
        GGML_ASSERT(n_tokens(best_height, best_width) <= max_n_token);
    }
}

mtmd_image_preproc_out mtmd_image_preprocessor_deepseek41v::preprocess(const mtmd_image_u8 & img) const {
    mtmd_image_preproc_out out;

    const int p = hparams.patch_size;
    const mtmd_image_size orig = img.get_size();
    int best_width = 0, best_height = 0;
    plan_grid(orig.width, orig.height, p, hparams.n_merge, hparams.dsv4_max_n_token, hparams.image_min_pixels,
              best_width, best_height);

    // PIL ImageOps.pad(color=127): ImageOps.contain then a centered paste; python round is half to even
    auto round_half_even = [](double x) { return (int) std::nearbyint(x); };
    int new_w = best_width;
    int new_h = best_height;
    const double im_ratio   = (double) orig.width / orig.height;
    const double dest_ratio = (double) best_width / best_height;
    if (im_ratio != dest_ratio) {
        if (im_ratio > dest_ratio) {
            new_h = round_half_even((double) orig.height / orig.width * best_width);
        } else {
            new_w = round_half_even((double) orig.width / orig.height * best_height);
        }
    }
    mtmd_image_u8 resized;
    img_tool::resize(img, resized, {new_w, new_h}, hparams.image_resize_algo, PAD_NONE);

    mtmd_image_u8 padded;
    if (new_w == best_width && new_h == best_height) {
        padded = std::move(resized);
    } else {
        padded.set_size({best_width, best_height}, img.is_placeholder());
        if (!img.is_placeholder()) {
            img_tool::fill(padded, hparams.image_pad_color);
            const int off_x = round_half_even((best_width  - new_w) * 0.5);
            const int off_y = round_half_even((best_height - new_h) * 0.5);
            img_tool::composite(padded, resized, off_x, off_y);
        }
    }

    out.append(hparams, padded);

    // load_image rounds the normalized input to bf16 (round to nearest even)
    for (auto & e : out.entries) {
        std::vector<float> buf = e.get_ro_buf();
        for (float & v : buf) {
            v = ggml_bf16_to_fp32(ggml_fp32_to_bf16(v));
        }
        e.cpy_buf(buf);
    }
    return out;
}

mtmd_image_preproc_out mtmd_image_preprocessor_deepseekvl2::preprocess(const mtmd_image_u8 & img) const {
    GGML_ASSERT(!hparams.image_res_candidates.empty());
    const int tile_size = hparams.image_size;
    mtmd_image_preproc_out output;

    mtmd_image_u8 overview;
    img_tool::resize(img, overview, {tile_size, tile_size}, hparams.image_resize_algo, PAD_NEAREST, hparams.image_pad_color);
    output.append_overview(hparams, overview, true);
    output.overview.add_viewsep = true;

    // there is always at least one tile, even for a small image
    const mtmd_image_size best = select_best_resolution(img.get_size(), hparams.image_res_candidates);
    const int grid_w = best.width  / tile_size;
    const int grid_h = best.height / tile_size;

    mtmd_image_u8 refined;
    img_tool::resize(img, refined, best, hparams.image_resize_algo, PAD_NEAREST, hparams.image_pad_color);

    // stack the tiles of one row on Y so the graph stitches the row in one pass
    for (int row = 0; row < grid_h; row++) {
        mtmd_image_u8 row_img;
        row_img.set_size({tile_size, tile_size * grid_w}, refined.is_placeholder());
        if (!refined.is_placeholder()) {
            for (int col = 0; col < grid_w; col++) {
                for (int py = 0; py < tile_size; py++) {
                    for (int px = 0; px < tile_size; px++) {
                        row_img.set_pixel(px, col * tile_size + py, refined.get_pixel(col * tile_size + px, row * tile_size + py));
                    }
                }
            }
        }
        output.append(hparams, row_img, true);
    }

    LOG_DBG("%s: grid size: %d x %d + global view\n", __func__, grid_w, grid_h);
    output.grid_x = 1;
    output.grid_y = grid_h;
    return output;
}

mtmd_image_preproc_out mtmd_image_preprocessor_deepseekocr::preprocess(const mtmd_image_u8 & img) const {
    mtmd_image_preproc_out output;
    int grid_w = 0;
    int grid_h = 0;
    const auto img_size = img.get_size();

    // global view: aspect-preserving fit-and-pad to base_size
    mtmd_image_u8 padded;
    img_tool::resize(img, padded,
                    { base_size, base_size },
                    RESIZE_ALGO_BICUBIC,
                    PAD_NEAREST,
                    hparams.image_pad_color);
    output.append_overview(hparams, padded, true);
    output.overview.add_viewsep = true;

    // if this condition doesn't hold, the output is overview only, no tiles
    if (img_size.width > tile_size || img_size.height > tile_size) {
        const float           aspect_ratio  = static_cast<float>(img_size.width) / img_size.height;
        const auto            target_ratios = get_target_ratios();
        const mtmd_image_size grid =
            find_closest_aspect_ratio(aspect_ratio, target_ratios, img_size.width, img_size.height);
        grid_w = grid.width;
        grid_h = grid.height;

        mtmd_image_u8 refined;
        img_tool::resize(img, refined, { tile_size * grid_w, tile_size * grid_h }, RESIZE_ALGO_BICUBIC,
                         PAD_NONE);

        for (int row = 0; row < grid_h; row++) {
            if (fuse_row) {
                // concat all tiles in this row into a single image, along the H axis
                // output image size: w = tile_size, h = tile_size * grid_w
                // this is to ensure the whole row is always processed together
                mtmd_image_u8 row_img;
                row_img.set_size({tile_size, tile_size * grid_w}, false);
                for (int col = 0; col < grid_w; col++) {
                    for (int py = 0; py < tile_size; py++) {
                        for (int px = 0; px < tile_size; px++) {
                            row_img.set_pixel(px, col * tile_size + py,
                                              refined.get_pixel(col * tile_size + px, row * tile_size + py));
                        }
                    }
                }
                output.append(hparams, row_img, true);
            } else {
                for (int col = 0; col < grid_w; col++) {
                    mtmd_image_u8 tile;
                    img_tool::crop(refined, tile, col * tile_size, row * tile_size, tile_size, tile_size);
                    output.append(hparams, tile, true);
                }
            }
        }
        if (fuse_row) {
            grid_w = 1; // each fused row is one image; a single output column
        }
    }

    LOG_DBG("%s: grid size: %d x %d (%d tiles) + global view\n", __func__, grid_w, grid_h, grid_w * grid_h);
    LOG_DBG("%s: overview size: %d x %d\n", __func__, padded.get_size().width, padded.get_size().height);

    output.grid_x = grid_w;
    output.grid_y = grid_h;
    return output;
}

//
// mtmd_image_preprocessor_step3vl
//

void mtmd_image_preprocessor_step3vl::img_u8_resize_bilinear_to_f32(
        const mtmd_image_u8 & src,
        mtmd_image_f32 & dst,
        int target_width,
        int target_height,
        const float mean[3],
        const float std[3]) const {
    const auto src_size = src.get_size();
    if (src_size.width == target_width && src_size.height == target_height) {
        dst.from_u8(src);
        dst.normalize(mean, std);
        return;
    }

    dst.set_size({target_width, target_height}, false, false);

    if (src.is_placeholder()) {
        // no-op for placeholder image, just set the size and return
        return;
    }

    const float scale_x = static_cast<float>(src_size.width)  / target_width;
    const float scale_y = static_cast<float>(src_size.height) / target_height;

    std::vector<float> local_buf((size_t) 3 * (size_t) target_width * (size_t) target_height);

    for (int y = 0; y < target_height; ++y) {
        const float src_y = (static_cast<float>(y) + 0.5f) * scale_y - 0.5f;
        const int y0_floor = static_cast<int>(std::floor(src_y));
        const int y0 = std::max(0, std::min(y0_floor,     src_size.height - 1));
        const int y1 = std::max(0, std::min(y0_floor + 1, src_size.height - 1));
        const float ly = src_y - y0_floor;

        for (int x = 0; x < target_width; ++x) {
            const float src_x = (static_cast<float>(x) + 0.5f) * scale_x - 0.5f;
            const int x0_floor = static_cast<int>(std::floor(src_x));
            const int x0 = std::max(0, std::min(x0_floor,     src_size.width - 1));
            const int x1 = std::max(0, std::min(x0_floor + 1, src_size.width - 1));
            const float lx = src_x - x0_floor;

            const auto p00 = src.get_pixel(x0, y0);
            const auto p01 = src.get_pixel(x1, y0);
            const auto p10 = src.get_pixel(x0, y1);
            const auto p11 = src.get_pixel(x1, y1);

            const size_t idx_dst = (size_t) 3 * ((size_t) y * (size_t) target_width + (size_t) x);
            for (int c = 0; c < 3; ++c) {
                const float v00 = (static_cast<float>(p00[c]) / 255.0f - mean[c]) / std[c];
                const float v01 = (static_cast<float>(p01[c]) / 255.0f - mean[c]) / std[c];
                const float v10 = (static_cast<float>(p10[c]) / 255.0f - mean[c]) / std[c];
                const float v11 = (static_cast<float>(p11[c]) / 255.0f - mean[c]) / std[c];

                const float top = v00 + (v01 - v00) * lx;
                const float bot = v10 + (v11 - v10) * lx;
                local_buf[idx_dst + c] = top + (bot - top) * ly;
            }
        }
    }
    dst.cpy_buf(local_buf);
}

int mtmd_image_preprocessor_step3vl::get_image_longest_edge(const mtmd_hparams & params) {
    return params.image_longest_edge > 0 ? params.image_longest_edge : default_image_longest_edge;
}

int mtmd_image_preprocessor_step3vl::determine_window_size(const mtmd_hparams & params, int longer, int shorter) {
    const int image_size = params.image_size;
    const int crop_size  = default_image_crop_size;
    const float aspect_ratio = static_cast<float>(longer) / shorter;

    if (longer <= image_size) {
        return aspect_ratio > small_aspect_ratio_limit ? shorter : 0;
    }

    return aspect_ratio > wide_aspect_ratio_limit ? std::min(shorter, crop_size) : crop_size;
}

int mtmd_image_preprocessor_step3vl::calc_crop_extent(int length, int window_size) {
    const float ratio = static_cast<float>(length) / window_size;
    if (ratio < 1.0f) {
        return length;
    }

    const float decimal = ratio - std::floor(ratio);
    const int rounded = decimal > crop_rounding_threshold
        ? static_cast<int>(std::floor(ratio)) + 1
        : static_cast<int>(std::floor(ratio));
    return window_size * rounded;
}

std::vector<int> mtmd_image_preprocessor_step3vl::calc_grid(int length, int window_size) {
    const int n = length <= window_size
        ? 1
        : static_cast<int>(std::ceil(static_cast<float>(length - window_size) / window_size + 1.0f));
    std::vector<int> starts(n);

    for (int i = 0; i < n; ++i) {
        starts[i] = window_size * i;
    }

    if (n > 1 && starts.back() + window_size > length) {
        starts.back() = length - window_size;
    }

    return starts;
}

mtmd_image_u8 mtmd_image_preprocessor_step3vl::prepare_image(const mtmd_image_u8 & img, const mtmd_hparams & params) {
    mtmd_image_u8 resized = img;
    const auto img_size = img.get_size();
    const float aspect_ratio = img_size.height > 0 ? static_cast<float>(img_size.width) / img_size.height : 1.0f;
    if (std::min(img_size.width, img_size.height) < 32 &&
        (aspect_ratio > wide_aspect_ratio_limit ||
         aspect_ratio < 1.0f / wide_aspect_ratio_limit)) {
        const int square_size = std::max(img_size.width, img_size.height);
        mtmd_image_u8 padded;
        padded.set_size({square_size, square_size}, false);
        img_tool::fill(padded, {0, 0, 0});
        img_tool::composite(padded, img, 0, 0);
        resized = std::move(padded);
    }

    const int max_image_size = get_image_longest_edge(params);
    const auto resized_size = resized.get_size();
    if (std::max(resized_size.width, resized_size.height) > max_image_size) {
        const float scale = static_cast<float>(max_image_size) / std::max(resized_size.width, resized_size.height);
        const mtmd_image_size new_size = {
            std::max(1, static_cast<int>(std::floor(resized_size.width  * scale))),
            std::max(1, static_cast<int>(std::floor(resized_size.height * scale))),
        };
        mtmd_image_u8 scaled;
        img_tool::resize(resized, scaled, new_size, RESIZE_ALGO_BILINEAR, PAD_NONE);
        resized = std::move(scaled);
    }

    return resized;
}

mtmd_image_u8 mtmd_image_preprocessor_step3vl::crop_with_black_padding(const mtmd_image_u8 & image, int x, int y, int w, int h) {
    mtmd_image_u8 dst;
    dst.set_size({w, h}, false);
    img_tool::fill(dst, {0, 0, 0});

    const auto img_size = image.get_size();
    const int src_x0 = std::max(0, x);
    const int src_y0 = std::max(0, y);
    const int src_x1 = std::min(img_size.width,  x + w);
    const int src_y1 = std::min(img_size.height, y + h);

    if (src_x0 >= src_x1 || src_y0 >= src_y1) {
        return dst;
    }

    const int dst_x0 = src_x0 - x;
    const int dst_y0 = src_y0 - y;

    for (int yy = 0; yy < src_y1 - src_y0; ++yy) {
        for (int xx = 0; xx < src_x1 - src_x0; ++xx) {
            dst.set_pixel(dst_x0 + xx, dst_y0 + yy, image.get_pixel(src_x0 + xx, src_y0 + yy));
        }
    }

    return dst;
}

mtmd_image_preprocessor_step3vl::slice_instructions mtmd_image_preprocessor_step3vl::build_slice_instructions(
        const mtmd_hparams & params,
        const mtmd_image_size & prepared_size) {
    slice_instructions instructions;
    instructions.overview_size = prepared_size;

    const int window_size = determine_window_size(
        params,
        std::max(prepared_size.width, prepared_size.height),
        std::min(prepared_size.width, prepared_size.height));
    if (window_size <= 0) {
        instructions.refined_size = mtmd_image_size{0, 0};
        instructions.grid_size    = mtmd_image_size{0, 0};
        return instructions;
    }

    const int crop_width  = calc_crop_extent(prepared_size.width,  window_size);
    const int crop_height = calc_crop_extent(prepared_size.height, window_size);
    instructions.refined_size = mtmd_image_size{crop_width, crop_height};

    const auto xs = calc_grid(crop_width,  window_size);
    const auto ys = calc_grid(crop_height, window_size);
    instructions.grid_size = mtmd_image_size{
        static_cast<int>(xs.size()),
        static_cast<int>(ys.size()),
    };

    for (int y : ys) {
        for (int x : xs) {
            instructions.slices.push_back(slice_coordinates{
                /* x    */ x,
                /* y    */ y,
                /* size */ mtmd_image_size{window_size, window_size},
            });
        }
    }

    return instructions;
}

mtmd_image_preproc_out mtmd_image_preprocessor_step3vl::preprocess(const mtmd_image_u8 & img) const {
    mtmd_image_u8 prepared = prepare_image(img, hparams);
    const auto instructions = build_slice_instructions(hparams, prepared.get_size());

    mtmd_image_preproc_out output;
    // overview (normalized f32, already includes mean/std)
    img_u8_resize_bilinear_to_f32(
        prepared,
        output.overview,
        hparams.image_size,
        hparams.image_size,
        hparams.image_mean,
        hparams.image_std);

    if (instructions.slices.empty()) {
        output.grid_x = 0;
        output.grid_y = 0;
        return output;
    }

    mtmd_image_u8 img_for_crop = prepared;
    const auto prepared_size = prepared.get_size();
    if (instructions.refined_size.width != prepared_size.width || instructions.refined_size.height != prepared_size.height) {
        mtmd_image_u8 refined;
        img_tool::resize(prepared, refined, instructions.refined_size, RESIZE_ALGO_BILINEAR, PAD_NONE);
        img_for_crop = std::move(refined);
    }

    const int crop_size = default_image_crop_size;
    for (const auto & slice : instructions.slices) {
        // If the requested patch extends past the source image, pad the out-of-bounds area with black.
        mtmd_image_u8 patch = crop_with_black_padding(img_for_crop, slice.x, slice.y, slice.size.width, slice.size.height);

        mtmd_image_f32 patch_f32;
        img_u8_resize_bilinear_to_f32(
            patch,
            patch_f32,
            crop_size,
            crop_size,
            hparams.image_mean,
            hparams.image_std);
        output.append(hparams, patch_f32, false);
    }

    output.grid_x = instructions.grid_size.width;
    output.grid_y = instructions.grid_size.height;

    return output;
}

//
// mtmd_image_preprocessor_youtuvl
//

mtmd_image_preproc_out mtmd_image_preprocessor_youtuvl::preprocess(const mtmd_image_u8 & img) const {
    const int patch_size = hparams.patch_size;   // typically 16
    const int merge_size = hparams.n_merge;      // typically 2
    const int align_size = patch_size * merge_size;  // 32

    const int max_num_patches = hparams.image_max_pixels > 0 ?
        hparams.image_max_pixels / (patch_size * patch_size) : 256;

    // Linear search for optimal scale to fit within max_num_patches
    const auto img_size = img.get_size();
    float scale = 1.0f;
    int target_height = img_size.height;
    int target_width  = img_size.width;

    auto get_scaled_image_size = [align_size](float scale, int size) -> int {
        float scaled_size = size * scale;
        // Round up to nearest multiple of align_size
        int aligned = static_cast<int>(std::ceil(scaled_size / align_size)) * align_size;
        // Ensure at least one patch
        return std::max(align_size, aligned);
    };

    // Linear search with 0.02 step size
    while (scale > 0.0f) {
        target_height = get_scaled_image_size(scale, img_size.height);
        target_width  = get_scaled_image_size(scale, img_size.width);

        int num_patches_h = target_height / patch_size;
        int num_patches_w = target_width / patch_size;
        int num_patches = num_patches_h * num_patches_w;

        if (num_patches > max_num_patches) {
            scale -= 0.02f;
        } else {
            break;
        }
    }

    mtmd_image_size new_size = {target_width, target_height};

    // Resize the image
    mtmd_image_u8 resized;
    img_tool::resize(img, resized, new_size, hparams.image_resize_algo, hparams.image_resize_pad);

    mtmd_image_preproc_out output;
    output.append(hparams, resized, true);
    return output;
}

mtmd_image_preproc_out mtmd_image_preprocessor_granite::preprocess(const mtmd_image_u8 & img) const {
    GGML_ASSERT(!hparams.image_res_candidates.empty());

    const mtmd_image_size orig_size = img.get_size();
    const int             tile_size = hparams.image_size;
    GGML_ASSERT(tile_size > 0);

    // llava-next always encodes an overview plus a grid of tiles, even for small images
    const mtmd_image_size refined_size = select_best_resolution(orig_size, hparams.image_res_candidates);
    const int             grid_x       = refined_size.width  / tile_size;
    const int             grid_y       = refined_size.height / tile_size;

    // the tiles are stacked on the Y axis, a big grid overflows the stacked image height
    GGML_ASSERT(grid_x >= 0 && grid_x <= 1024 && grid_y >= 0 && grid_y <= 1024);

    mtmd_image_u8 overview;
    img_tool::resize(img, overview, {tile_size, tile_size}, hparams.image_resize_algo_ov,
                        hparams.image_pad_ov, hparams.image_pad_color_ov);

    mtmd_image_u8 refined;
    img_tool::resize(img, refined, refined_size, hparams.image_resize_algo_rf,
                        hparams.image_pad_rf, hparams.image_pad_color_rf);

    // stack the overview and the tiles on the Y axis, so the whole grid goes through one graph
    mtmd_image_u8 stacked;
    stacked.set_size({tile_size, tile_size * (1 + grid_x * grid_y)}, false);
    auto copy_tile = [&](const mtmd_image_u8 & src, int src_x, int src_y, int dst_idx) {
        for (int py = 0; py < tile_size; py++) {
            for (int px = 0; px < tile_size; px++) {
                stacked.set_pixel(px, dst_idx * tile_size + py, src.get_pixel(src_x + px, src_y + py));
            }
        }
    };
    copy_tile(overview, 0, 0, 0);
    for (int ty = 0; ty < grid_y; ty++) {
        for (int tx = 0; tx < grid_x; tx++) {
            copy_tile(refined, tx * tile_size, ty * tile_size, 1 + ty * grid_x + tx);
        }
    }

    LOG_DBG("%s: grid size: %d x %d (%d tiles) + overview\n", __func__, grid_x, grid_y, grid_x * grid_y);

    mtmd_image_preproc_out output;
    output.append(hparams, stacked, true);
    auto & entry = output.entries.back();
    entry.anyres.grid_x  = grid_x;
    entry.anyres.grid_y  = grid_y;
    entry.anyres.orig_nx = orig_size.width;
    entry.anyres.orig_ny = orig_size.height;
    return output;
}

//
// mtmd_image_preprocessor_granite_docling_v2
//

// HF get_tile_budget: dense_max_patches applies only when the page aspect is inside (dense_min_aspect, dense_max_aspect] and the tiled canvas under-resolves the page width.
int mtmd_image_preprocessor_granite_docling_v2::get_page_max_patches(const mtmd_image_size & orig) const {
    const int max_patches = hparams.preproc_max_patches > 0 ? hparams.preproc_max_patches : 1;
    // Granite Docling V2 always crops to patches with min_patches = 1
    if (max_patches <= 1) {
        return 1;
    }

    const int   dense_max_patches = hparams.preproc_dense_max_patches;
    const float dense_max_scale   = hparams.preproc_dense_max_scale;
    const float dense_min_aspect  = hparams.preproc_dense_min_aspect;
    const float dense_max_aspect  = hparams.preproc_dense_max_aspect;
    if (dense_max_patches <= 0 || (dense_max_scale <= 0.0f && dense_min_aspect <= 0.0f)) {
        return max_patches;
    }
    if (orig.width <= 0 || orig.height <= 0) {
        return max_patches;
    }

    const float aspect_ratio = (float) orig.width / (float) orig.height;
    if (dense_min_aspect > 0.0f && aspect_ratio <= dense_min_aspect) {
        return max_patches;
    }
    if (dense_max_aspect > 0.0f && aspect_ratio > dense_max_aspect) {
        return max_patches;
    }

    if (dense_max_scale > 0.0f) {
        int grid_x = 1;
        int grid_y = 1;
        get_optimal_tiled_canvas(orig, max_patches, grid_x, grid_y);
        if (!((float) grid_x * (float) hparams.image_size / (float) orig.width < dense_max_scale)) {
            return max_patches;
        }
    }
    return dense_max_patches;
}

// HF get_optimal_tiled_canvas: pick the grid whose aspect ratio is closest to the page, favouring more tiles on ties while the tiles still cover at most twice the page area.
void mtmd_image_preprocessor_granite_docling_v2::get_optimal_tiled_canvas(
        const mtmd_image_size & orig, int max_patches, int & grid_x, int & grid_y) const {
    const int min_patches = 1;
    const int tile        = hparams.image_size;
    const int max_side    = std::min(max_patches, 16);

    // grids ordered by tile count, then by width (HF sorted() is stable)
    std::vector<mtmd_image_size> grids;
    for (int w = 1; w <= max_side; w++) {
        for (int h = 1; h <= max_side; h++) {
            if (w * h >= min_patches && w * h <= max_patches) {
                grids.push_back({w, h});
            }
        }
    }
    std::stable_sort(grids.begin(), grids.end(), [](const mtmd_image_size & a, const mtmd_image_size & b) {
        return a.width * a.height < b.width * b.height;
    });

    const double aspect = (double) orig.width / (double) orig.height;
    const double area   = (double) orig.width * (double) orig.height;

    double best_ratio_diff = std::numeric_limits<double>::infinity();
    mtmd_image_size best = {1, 1};
    for (const auto & g : grids) {
        const double ratio_diff = std::abs(aspect - (double) g.width / (double) g.height);
        if (ratio_diff < best_ratio_diff) {
            best_ratio_diff = ratio_diff;
            best = g;
        } else if (ratio_diff == best_ratio_diff) {
            if (area > 0.5 * (double) tile * (double) tile * (double) g.width * (double) g.height) {
                best = g;
            }
        }
    }

    grid_x = best.width;
    grid_y = best.height;
}

mtmd_image_preproc_out mtmd_image_preprocessor_granite_docling_v2::preprocess(const mtmd_image_u8 & img) const {
    const mtmd_image_size orig = img.get_size();
    const int tile = hparams.image_size;
    GGML_ASSERT(tile > 0);

    int grid_x = 1;
    int grid_y = 1;
    const int max_patches = get_page_max_patches(orig);
    if (max_patches > 1) {
        get_optimal_tiled_canvas(orig, max_patches, grid_x, grid_y);
    }

    // the page is stretched to the canvas, so every tile is exactly image_size x image_size
    slice_instructions inst;
    inst.overview_size = {tile, tile};
    inst.refined_size  = {tile * grid_x, tile * grid_y};
    inst.grid_size     = {grid_x, grid_y};
    for (int y = 0; y < grid_y; y++) {
        for (int x = 0; x < grid_x; x++) {
            inst.slices.push_back({x * tile, y * tile, {tile, tile}});
        }
    }

    LOG_DBG("%s: grid size: %d x %d (%d tiles + %s)\n", __func__, grid_x, grid_y,
            grid_x * grid_y, grid_x * grid_y > 1 ? "thumbnail" : "no thumbnail");

    auto sliced = slice_image(img, inst);

    mtmd_image_preproc_out output;
    output.append(hparams, sliced.slices, true);
    if (grid_x * grid_y > 1) {
        output.append_overview(hparams, sliced.overview, true);
    }
    output.grid_x = grid_x;
    output.grid_y = grid_y;
    return output;
}

//
// mtmd_image_preprocessor_muse_glimmer
//

// Replicates transformers' get_aspect_ratio_preserving_size
static mtmd_image_size muse_glimmer_grid_size(int img_w, int img_h, int patch_hw, int max_tokens) {
    double i_nph = (double) img_h / patch_hw;
    double i_npw = (double) img_w / patch_hw;
    const double ratio = i_nph > 0.0 ? i_npw / i_nph : 1.0;
    if (i_nph * i_npw > (double) max_tokens) {
        i_nph = std::sqrt((double) max_tokens / ratio);
        i_npw = i_nph * ratio;
    }
    const int hs[2] = { (int) std::floor(i_nph), (int) std::ceil(i_nph) };
    const int ws[2] = { (int) std::floor(i_npw), (int) std::ceil(i_npw) };
    const double target_ar = (double) img_h / (double) img_w;
    int    best_nph = -1;
    int    best_npw = -1;
    double best_d   = 0.0;
    for (int a = 0; a < 2; ++a) {
        for (int b = 0; b < 2; ++b) {
            const int nph = hs[a];
            const int npw = ws[b];
            if (nph < 1 || npw < 1 || nph * npw > max_tokens) {
                continue;
            }
            const double d = std::fabs((double) nph / (double) npw - target_ar);
            const int n_tokens      = nph * npw;
            const int best_n_tokens = best_nph * best_npw;
            if (best_nph < 0 || d < best_d || (d == best_d && n_tokens > best_n_tokens)) {
                best_nph = nph;
                best_npw = npw;
                best_d   = d;
            }
        }
    }
    if (best_nph < 0) { // no candidate fit under the cap: round and clamp
        best_nph = std::max(1, (int) std::lround(i_nph));
        best_npw = std::max(1, (int) std::lround(i_npw));
    }
    return mtmd_image_size{ best_npw * patch_hw, best_nph * patch_hw };
}

mtmd_image_preproc_out mtmd_image_preprocessor_muse_glimmer::preprocess(const mtmd_image_u8 & img) const {
    const int patch_hw   = hparams.patch_size * hparams.n_merge;
    const int patch_area = hparams.patch_size * hparams.patch_size * hparams.n_merge * hparams.n_merge;
    GGML_ASSERT(patch_area > 0 && hparams.image_max_pixels > 0);
    const int max_tokens = hparams.image_max_pixels / patch_area;

    const mtmd_image_size original_size = img.get_size();
    const mtmd_image_size target_size   = muse_glimmer_grid_size(
        original_size.width, original_size.height, patch_hw, max_tokens);

    // PIL resizes directly to (target_w, target_h) -- a stretch, no padding.
    mtmd_image_u8 resized_image;
    img_tool::resize(img, resized_image, target_size, hparams.image_resize_algo, PAD_NONE);

    mtmd_image_preproc_out output;
    output.append(hparams, resized_image, true);
    return output;
}

mtmd_image_preproc_out mtmd_image_preprocessor_muse_glimmer::preprocess_video_frame(const mtmd_image_u8 & img) const {
    const int patch_hw   = hparams.patch_size * hparams.n_merge * hparams.video_pool_factor;
    const int max_tokens = hparams.video_max_frame_tokens;

    const mtmd_image_size original_size = img.get_size();
    const mtmd_image_size target_size   = muse_glimmer_grid_size(
        original_size.width, original_size.height, patch_hw, max_tokens);

    mtmd_image_u8 resized_image;
    img_tool::resize(img, resized_image, target_size, hparams.image_resize_algo, PAD_NONE);

    mtmd_image_preproc_out output;
    output.append(hparams, resized_image, true);
    return output;
}

int mtmd_image_preprocessor_muse_glimmer::get_video_max_frames() const {
    return hparams.video_max_frames;
}

//
// mtmd_image_preprocessor_inkling2v
//

mtmd_image_preproc_out mtmd_image_preprocessor_inkling2v::preprocess(const mtmd_image_u8 & input) const {
    const int align = hparams.patch_size * hparams.n_merge;
    auto size = input.get_size();
    mtmd_image_u8 resized;
    const bool too_large = hparams.image_max_pixels > 0 &&
        int64_t(MTMD_ALIGN(size.width, align)) * MTMD_ALIGN(size.height, align) > hparams.image_max_pixels;
    if (too_large) {
        // the reference does not resize; this only bounds the number of image tokens
        img_tool::calc_size_opt opts;
        opts.align_size = align;
        opts.max_pixels = hparams.image_max_pixels;
        size = img_tool::calc_size_preserved_ratio(size, opts);
        img_tool::resize(input, resized, size, hparams.image_resize_algo, PAD_NONE);
    }
    const mtmd_image_u8 & img = too_large ? resized : input;
    const int width  = MTMD_ALIGN(size.width,  align);
    const int height = MTMD_ALIGN(size.height, align);
    mtmd_image_f32 padded;
    padded.set_size({width, height}, img.is_placeholder(), false);
    if (!img.is_placeholder()) {
        std::vector<float> pixels(size_t(width) * height * 3, -1.0f);
        const auto & src = img.get_ro_buf();
        for (int y = 0; y < size.height; ++y) {
            std::copy_n(src.begin() + size_t(y) * size.width * 3, size_t(size.width) * 3, pixels.begin() + size_t(y) * width * 3);
        }
        padded.cpy_buf(pixels);
        // Match the reference's fused rescale and normalization, including negative padding.
        float mean[3], std[3];
        for (int c = 0; c < 3; ++c) {
            mean[c] = hparams.image_mean[c] * 255.0f;
            std[c] = hparams.image_std[c] * 255.0f;
        }
        padded.normalize(mean, std);
    }
    mtmd_image_preproc_out result;
    result.append(hparams, padded, false);
    return result;
}

//#define MTMD_DEBUG_FUNCTIONS

#ifdef MTMD_DEBUG_FUNCTIONS
static void mtmd_image_write_image_to_ppm(const mtmd_image_u8& img, const std::string& filename) {
    std::ofstream file(filename, std::ios::binary);
    if (!file.is_open()) {
        LOG_ERR("Failed to open file for writing: %s\n", filename.c_str());
        return;
    }

    // PPM header: P6 format, width, height, and max color value
    const auto ppm_size = img.get_size();
    file << "P6\n" << ppm_size.width << " " << ppm_size.height << "\n255\n";

    // Write pixel data
    const auto & ppm_buf = img.get_ro_buf();
    for (size_t i = 0; i < ppm_buf.size(); i += 3) {
        // PPM expects binary data in RGB format, which matches our image buffer
        file.write(reinterpret_cast<const char*>(&ppm_buf[i]), 3);
    }

    file.close();
}

static void mtmd_image_save_to_bmp(const mtmd_image_u8& img, const std::string& filename) {
    std::ofstream file(filename, std::ios::binary);
    if (!file.is_open()) {
        LOG_ERR("Failed to open file for writing: %s\n", filename.c_str());
        return;
    }

    const auto bmp_size = img.get_size();
    int fileSize = 54 + 3 * bmp_size.width * bmp_size.height; // File header + info header + pixel data
    int bytesPerPixel = 3;
    int widthInBytes = bmp_size.width * bytesPerPixel;
    int paddingAmount = (4 - (widthInBytes % 4)) % 4;
    int stride = widthInBytes + paddingAmount;

    // Bitmap file header
    unsigned char fileHeader[14] = {
        'B','M',     // Signature
        0,0,0,0,    // Image file size in bytes
        0,0,0,0,    // Reserved
        54,0,0,0    // Start of pixel array
    };

    // Total file size
    fileSize = 54 + (stride * bmp_size.height);
    fileHeader[2] = (unsigned char)(fileSize);
    fileHeader[3] = (unsigned char)(fileSize >> 8);
    fileHeader[4] = (unsigned char)(fileSize >> 16);
    fileHeader[5] = (unsigned char)(fileSize >> 24);

    // Bitmap information header (BITMAPINFOHEADER)
    unsigned char infoHeader[40] = {
        40,0,0,0,   // Size of this header (40 bytes)
        0,0,0,0,    // Image width
        0,0,0,0,    // Image height
        1,0,        // Number of color planes
        24,0,       // Bits per pixel
        0,0,0,0,    // No compression
        0,0,0,0,    // Image size (can be 0 for no compression)
        0,0,0,0,    // X pixels per meter (not specified)
        0,0,0,0,    // Y pixels per meter (not specified)
        0,0,0,0,    // Total colors (color table not used)
        0,0,0,0     // Important colors (all are important)
    };

    // Width and height in the information header
    infoHeader[4] = (unsigned char)(bmp_size.width);
    infoHeader[5] = (unsigned char)(bmp_size.width >> 8);
    infoHeader[6] = (unsigned char)(bmp_size.width >> 16);
    infoHeader[7] = (unsigned char)(bmp_size.width >> 24);
    infoHeader[8] = (unsigned char)(bmp_size.height);
    infoHeader[9] = (unsigned char)(bmp_size.height >> 8);
    infoHeader[10] = (unsigned char)(bmp_size.height >> 16);
    infoHeader[11] = (unsigned char)(bmp_size.height >> 24);

    // Write file headers
    file.write(reinterpret_cast<char*>(fileHeader), sizeof(fileHeader));
    file.write(reinterpret_cast<char*>(infoHeader), sizeof(infoHeader));

    // Pixel data
    std::vector<unsigned char> padding(3, 0); // Max padding size to be added to each row
    for (int y = bmp_size.height - 1; y >= 0; --y) { // BMP files are stored bottom-to-top
        for (int x = 0; x < bmp_size.width; ++x) {
            // Each pixel
            const auto px = img.get_pixel(x, y);
            unsigned char pixel[3] = {
                px[2], // BMP stores pixels in BGR format
                px[1],
                px[0]
            };
            file.write(reinterpret_cast<char*>(pixel), 3);
        }
        // Write padding for the row
        file.write(reinterpret_cast<char*>(padding.data()), paddingAmount);
    }

    file.close();
}

// debug function to convert f32 to u8
static void mtmd_image_convert_f32_to_u8(const mtmd_image_f32& src, mtmd_image_u8& dst) {
    dst.set_size(src.get_size(), false);
    const auto & src_buf = src.get_ro_buf();
    std::vector<uint8_t> dst_buf(src.n_elements());
    for (size_t i = 0; i < src.n_elements(); ++i) {
        dst_buf[i] = static_cast<uint8_t>(std::min(std::max(int(src_buf[i] * 255.0f), 0), 255));
    }
    dst.cpy_buf(dst_buf);
}
#endif


