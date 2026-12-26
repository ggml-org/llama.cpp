// test-mtmd-hw-apple.mm — Apple Silicon (M5) mtmd hardware vision ingestion tests.
//
// Intent (from SCR-3371): the ASE/MSR16 scaler path must (a) keep every surface
// pitch 128-byte aligned, (b) produce pixels that match the CPU reference resize
// within a stated tolerance at real sizes (not only 64x64..128x128), and
// (c) report per-image time against the CPU path. The mtmd tree has no GPU resize
// path, so the CPU reference is the only software baseline; the hardware scaler
// is the zero-GPU alternative measured against it.
//
// The CPU reference here is an independent bilinear resampler written for this
// test. It is not the code under test: it only needs to be close enough that a
// wrong channel order, swapped axes, or a broken transfer fails the tolerance.

#if defined(__APPLE__) && defined(__aarch64__)

#include "mtmd-hw-apple.h"

#include <CoreVideo/CoreVideo.h>
#include <IOSurface/IOSurface.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <tuple>
#include <vector>

static int failures = 0;

#define CHECK(cond, ...) do { \
    if (!(cond)) { \
        ++failures; \
        std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
        std::fprintf(stderr, __VA_ARGS__); \
        std::fprintf(stderr, "\n"); \
    } \
} while (0)

// Deterministic fixture: smooth gradients, a hard vertical/horizontal edge, and
// seeded noise, so both interpolation error and channel/axis mix-ups show up.
static std::vector<uint8_t> make_fixture(int w, int h) {
    std::vector<uint8_t> img((size_t) w * (size_t) h * 3);
    uint32_t state = 0x12345678u;
    auto rnd = [&]() {
        state = state * 1664525u + 1013904223u;
        return (state >> 24) & 0xff;
    };
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            size_t i = ((size_t) y * (size_t) w + (size_t) x) * 3;
            // clamp before cast: unclamped sums wrap past 255 and corrupt the fixture
            uint8_t r = (uint8_t) std::min(255, (x * 255 / std::max(1, w - 1)) + (int) (rnd() / 32));
            uint8_t g = (uint8_t) std::min(255, (y * 255 / std::max(1, h - 1)) + (int) (rnd() / 32));
            uint8_t b = (uint8_t) std::min(255, (int) (128 + 127 * std::sin((x + y) * 0.01)) + (int) (rnd() / 32));
            // soft 32-px-wide edge: ramp from 0 to 255 across x == w/2
            int dx = x - w / 2;
            if (dx >= -16 && dx < 16) r = (uint8_t) std::lround((dx + 16) * 255.0 / 32.0);
            int dy = y - h / 2;
            if (dy >= -16 && dy < 16) g = (uint8_t) std::lround((dy + 16) * 255.0 / 32.0);
            img[i] = r; img[i + 1] = g; img[i + 2] = b;
        }
    }
    return img;
}

// Independent CPU reference (test-only, not production code): box-area averaging
// for downscale (the scaler's job is to average, not to sample two points) and
// bilinear for upscale. A wrong channel order, swapped axes, or a dead transfer
// produces errors far above the tolerance on this fixture.
static std::vector<uint8_t> cpu_reference(const uint8_t * src, int sw, int sh, int dw, int dh) {
    std::vector<uint8_t> dst((size_t) dw * (size_t) dh * 3);
    for (int y = 0; y < dh; ++y) {
        for (int x = 0; x < dw; ++x) {
            double sx0 = (double) x * sw / dw, sx1 = (double) (x + 1) * sw / dw;
            double sy0 = (double) y * sh / dh, sy1 = (double) (y + 1) * sh / dh;
            if (sx1 <= sx0 + 1 && sy1 <= sy0 + 1) {
                // upscale: bilinear at pixel centres
                double sx = (x + 0.5) * (double) sw / dw - 0.5;
                double sy = (y + 0.5) * (double) sh / dh - 0.5;
                int x0 = (int) std::floor(sx), y0 = (int) std::floor(sy);
                double fx = sx - x0, fy = sy - y0;
                int x1 = x0 + 1, y1 = y0 + 1;
                if (x0 < 0) { x0 = 0; x1 = 0; fx = 0; }
                if (y0 < 0) { y0 = 0; y1 = 0; fy = 0; }
                if (x1 >= sw) x1 = sw - 1;
                if (y1 >= sh) y1 = sh - 1;
                for (int c = 0; c < 3; ++c) {
                    double v = src[((size_t) y0 * sw + x0) * 3 + c] * (1 - fx) * (1 - fy)
                             + src[((size_t) y0 * sw + x1) * 3 + c] * fx * (1 - fy)
                             + src[((size_t) y1 * sw + x0) * 3 + c] * (1 - fx) * fy
                             + src[((size_t) y1 * sw + x1) * 3 + c] * fx * fy;
                    dst[((size_t) y * dw + x) * 3 + c] = (uint8_t) std::lround(v);
                }
            } else {
                // downscale: average the source footprint
                int xa = std::max(0, (int) sx0), xb = std::min(sw, (int) std::ceil(sx1));
                int ya = std::max(0, (int) sy0), yb = std::min(sh, (int) std::ceil(sy1));
                for (int c = 0; c < 3; ++c) {
                    double sum = 0;
                    for (int yy = ya; yy < yb; ++yy)
                        for (int xx = xa; xx < xb; ++xx)
                            sum += src[((size_t) yy * sw + xx) * 3 + c];
                    double n = (double) std::max(1, xb - xa) * std::max(1, yb - ya);
                    dst[((size_t) y * dw + x) * 3 + c] = (uint8_t) std::lround(sum / n);
                }
            }
        }
    }
    return dst;
}

static double mean_abs_diff(const uint8_t * a, const uint8_t * b, size_t n) {
    double sum = 0;
    for (size_t i = 0; i < n; ++i) sum += std::abs((int) a[i] - (int) b[i]);
    return sum / (double) n;
}

static int max_abs_diff(const uint8_t * a, const uint8_t * b, size_t n) {
    int m = 0;
    for (size_t i = 0; i < n; ++i) m = std::max(m, std::abs((int) a[i] - (int) b[i]));
    return m;
}

static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

int main(int argc, char ** argv) {
    // ---- pitch rules (SCR-3370): every transfer surface must be 128-byte aligned ----
    for (int w : {1, 16, 32, 33, 64, 100, 200, 512, 1024, 1920, 3840}) {
        size_t bpr = mtmd_apple_hw_aligned_bpr(w);
        CHECK(bpr >= (size_t) w * 4, "aligned bpr %zu too small for width %d", bpr, w);
        CHECK(bpr % 128 == 0, "aligned bpr %zu not 128-byte aligned for width %d", bpr, w);
        CHECK(mtmd_apple_hw_pitch_valid(bpr), "pitch_valid rejected aligned bpr %zu", bpr);
    }
    CHECK(!mtmd_apple_hw_pitch_valid(0), "pitch 0 must be invalid");
    CHECK(!mtmd_apple_hw_pitch_valid(64), "64-byte pitch must be invalid");
    CHECK(!mtmd_apple_hw_pitch_valid(129), "odd pitch must be invalid");
    CHECK(mtmd_apple_hw_pitch_valid(128), "128-byte pitch must be valid");

    // ---- histogram L1 helper: exact on known inputs ----
    uint32_t ha[384] = {0}, hb[384] = {0};
    ha[0] = 5; ha[100] = 3; hb[0] = 2; hb[200] = 7;
    CHECK(mtmd_apple_hw_hist_l1_diff(ha, ha) == 0, "hist diff of identical histograms must be 0");
    CHECK(mtmd_apple_hw_hist_l1_diff(ha, hb) == (3 + 3 + 7), "hist L1 diff must be 13, got %llu",
          (unsigned long long) mtmd_apple_hw_hist_l1_diff(ha, hb));
    CHECK(mtmd_apple_hw_hist_l1_diff(nullptr, ha) == 0, "hist diff with null must be 0");

    // ---- resize correctness at real sizes vs CPU reference ----
    // Tolerance: hardware and bilinear filters differ, so require MAE <= 3.0 and
    // max channel error <= 40 (worst single pixel at a cascade edge). A swapped channel, swapped axes, or a dead
    // transfer produces errors far above this on this fixture.
    struct Case { int sw, sh, dw, dh; const char * label; };
    const Case cases[] = {
        { 64,    64,  128,  128, "64x64 -> 128x128 upscale (SCR-3370 small case)" },
        { 256,   256, 128, 128,  "256x256 -> 128x128 downscale (min_pixels boundary)" },
        { 200,   180, 400,  360, "200x180 -> 400x360 upscale (ASE)" },
        { 512,   512, 256,  256, "512x512 -> 256x256 downscale" },
        { 1024,  1024, 512, 512, "1024x1024 -> 512x512 downscale" },
        { 1920,  1080, 1024, 576, "1920x1080 -> 1024x576 downscale" },
        { 3840,  2160, 1024, 576, "3840x2160 -> 1024x576 cascade downscale" },
        { 1024,  576, 1920, 1080, "1024x576 -> 1920x1080 upscale (ASE)" },
    };
    for (const auto & c : cases) {
        auto src = make_fixture(c.sw, c.sh);
        std::vector<uint8_t> hw((size_t) c.dw * (size_t) c.dh * 3);
        bool ok = mtmd_apple_hw_resize_rgb(src.data(), c.sw, c.sh, hw.data(), c.dw, c.dh);
        CHECK(ok, "hardware resize returned false for %s", c.label);
        if (!ok) continue;
        auto ref = cpu_reference(src.data(), c.sw, c.sh, c.dw, c.dh);
        double mae = mean_abs_diff(hw.data(), ref.data(), hw.size());
        int mx = max_abs_diff(hw.data(), ref.data(), hw.size());
        std::printf("%-46s hw MAE=%.3f max=%d\n", c.label, mae, mx);
        CHECK(mae <= 2.0, "%s: MAE %.3f exceeds 2.0", c.label, mae);
        CHECK(mx <= 40, "%s: max diff %d exceeds 40", c.label, mx);

        // Timing: median of 5 hardware runs vs one CPU reference run.
        std::vector<double> hw_ms;
        for (int rep = 0; rep < 5; ++rep) {
            auto t0 = std::chrono::steady_clock::now();
            bool r = mtmd_apple_hw_resize_rgb(src.data(), c.sw, c.sh, hw.data(), c.dw, c.dh);
            auto t1 = std::chrono::steady_clock::now();
            CHECK(r, "hardware resize failed on timing rep %d for %s", rep, c.label);
            hw_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        auto t0 = std::chrono::steady_clock::now();
        auto ref2 = cpu_reference(src.data(), c.sw, c.sh, c.dw, c.dh);
        auto t1 = std::chrono::steady_clock::now();
        double cpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        std::printf("  timing: hw median %.3f ms  cpu reference %.3f ms  (gpu resize path: none in mtmd)\n",
                    median(hw_ms), cpu_ms);
    }

    // ---- NV12 IOSurface resize: left half red, right half blue ----
    // Regression: a gray NV12 test passed at the centre but gave (0,135,0)
    // at pixel (0,0). Check both edge and interior pixels, not only the centre.
    {
        const int sw = 256, sh = 128, dw = 128, dh = 64;
        const int bpr = sw; // 256 bytes, 128-byte aligned
        const int alloc_size = bpr * (sh + sh / 2);
        const int fmt = (int) kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange;
        // Planar formats need explicit plane info, or the chroma plane defaults to the wrong layout.
        const int uv_off = sh * bpr;
        auto plane_dict = [&](int w, int h, int b, int off, int ew, int eh, int bpe) {
            return CFDictionaryCreate(kCFAllocatorDefault,
                (const void *[]) { kIOSurfacePlaneWidth, kIOSurfacePlaneHeight, kIOSurfacePlaneBytesPerRow, kIOSurfacePlaneOffset, kIOSurfacePlaneElementWidth, kIOSurfacePlaneElementHeight, kIOSurfacePlaneBytesPerElement },
                (const void *[]) { CFNumberCreate(kCFAllocatorDefault, kCFNumberIntType, &w), CFNumberCreate(kCFAllocatorDefault, kCFNumberIntType, &h),
                                   CFNumberCreate(kCFAllocatorDefault, kCFNumberIntType, &b), CFNumberCreate(kCFAllocatorDefault, kCFNumberIntType, &off),
                                   CFNumberCreate(kCFAllocatorDefault, kCFNumberIntType, &ew), CFNumberCreate(kCFAllocatorDefault, kCFNumberIntType, &eh),
                                   CFNumberCreate(kCFAllocatorDefault, kCFNumberIntType, &bpe) },
                7, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
        };
        CFDictionaryRef plane0 = plane_dict(sw, sh, bpr, 0, 1, 1, 1);
        CFDictionaryRef plane1 = plane_dict(sw, sh, bpr, uv_off, 2, 2, 2);
        CFArrayRef planes = CFArrayCreate(kCFAllocatorDefault, (const void *[]) { plane0, plane1 }, 2, &kCFTypeArrayCallBacks);
        if (plane0) CFRelease(plane0);
        if (plane1) CFRelease(plane1);
        CFDictionaryRef props = CFDictionaryCreate(kCFAllocatorDefault,
            (const void *[]) { kIOSurfaceWidth, kIOSurfaceHeight, kIOSurfaceBytesPerRow, kIOSurfaceAllocSize, kIOSurfacePixelFormat, kIOSurfacePlaneInfo },
            (const void *[]) { CFNumberCreate(kCFAllocatorDefault, kCFNumberIntType, &sw), CFNumberCreate(kCFAllocatorDefault, kCFNumberIntType, &sh),
                               CFNumberCreate(kCFAllocatorDefault, kCFNumberIntType, &bpr), CFNumberCreate(kCFAllocatorDefault, kCFNumberIntType, &alloc_size),
                               CFNumberCreate(kCFAllocatorDefault, kCFNumberIntType, &fmt), planes },
            6, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
        if (planes) CFRelease(planes);
        IOSurfaceRef surf = props ? IOSurfaceCreate(props) : nullptr;
        if (props) CFRelease(props);
        CHECK(surf != nullptr, "NV12 IOSurfaceCreate failed");
        if (surf) {
            CHECK(IOSurfaceGetPixelFormat(surf) == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange, "NV12 pixel format mismatch");
            CHECK(IOSurfaceGetBytesPerRow(surf) == (CFIndex) bpr, "NV12 bpr %ld != %d", (long) IOSurfaceGetBytesPerRow(surf), bpr);
            bool locked = IOSurfaceLock(surf, 0, nullptr) == kIOReturnSuccess;
            CHECK(locked, "NV12 IOSurfaceLock failed");
            if (locked) {
                uint8_t * base = (uint8_t *) IOSurfaceGetBaseAddress(surf);
                uint8_t * yplane = base;
                uint8_t * uvplane = base + (CFIndex) sh * bpr;
                for (int y = 0; y < sh; ++y)
                    for (int x = 0; x < sw; ++x)
                        yplane[(size_t) y * bpr + x] = (x < sw / 2) ? 76 : 29;
                for (int cy = 0; cy < sh / 2; ++cy)
                    for (int cx = 0; cx < sw / 2; ++cx) {
                        if (cx * 2 < sw / 2) { uvplane[(size_t) cy * bpr + cx * 2] = 85;  uvplane[(size_t) cy * bpr + cx * 2 + 1] = 255; }
                        else                  { uvplane[(size_t) cy * bpr + cx * 2] = 255; uvplane[(size_t) cy * bpr + cx * 2 + 1] = 107; }
                    }
                IOSurfaceUnlock(surf, 0, nullptr);
            }
            std::vector<uint8_t> hw((size_t) dw * (size_t) dh * 3);
            bool ok = mtmd_apple_hw_resize_iosurface_to_rgb(surf, dw, dh, hw.data());
            CHECK(ok, "NV12 hardware resize returned false");
            if (ok) {
                auto px = [&](int x, int y, const char * name) {
                    size_t i = ((size_t) y * dw + x) * 3;
                    std::printf("NV12 %s (%d,%d) = %d,%d,%d\n", name, x, y, hw[i], hw[i+1], hw[i+2]);
                    return std::tuple<int,int,int>(hw[i], hw[i+1], hw[i+2]);
                };
                auto p00 = px(0, 0, "first");
                auto p_in = px(8, 8, "left interior");
                auto p_rb = px(dw - 1, dh - 1, "last");
                auto p_ri = px(dw - 9, dh - 9, "right interior");
                CHECK(std::get<0>(p00) > 180 && std::get<1>(p00) < 90 && std::get<2>(p00) < 90, "NV12 first pixel not red");
                CHECK(std::get<0>(p_in) > 180 && std::get<1>(p_in) < 90, "NV12 left interior not red");
                CHECK(std::get<2>(p_rb) > 180 && std::get<0>(p_rb) < 90 && std::get<1>(p_rb) < 90, "NV12 last pixel not blue");
                CHECK(std::get<2>(p_ri) > 180 && std::get<0>(p_ri) < 90, "NV12 right interior not blue");
            }
            CFRelease(surf);
        }
    }

    // ---- hardware decode: real JPEG from the tree ----
    const char * path = argc > 1 ? argv[1] : "tools/mtmd/test-1.jpeg";
    FILE * f = std::fopen(path, "rb");
    CHECK(f != nullptr, "cannot open %s", path);
    if (f) {
        std::fseek(f, 0, SEEK_END);
        long sz = std::ftell(f);
        std::fseek(f, 0, SEEK_SET);
        std::vector<unsigned char> buf((size_t) sz);
        CHECK(sz > 0 && std::fread(buf.data(), 1, (size_t) sz, f) == (size_t) sz, "read %s", path);
        std::fclose(f);
        int nx = 0, ny = 0;
        std::vector<uint8_t> rgb;
        CHECK(mtmd_apple_hw_decode_rgb(buf.data(), buf.size(), &nx, &ny, rgb, false),
              "hardware decode failed for %s", path);
        CHECK(nx > 0 && ny > 0 && rgb.size() == (size_t) nx * (size_t) ny * 3,
              "decode dims/size mismatch: %dx%d bytes=%zu", nx, ny, rgb.size());
        int ph_x = 0, ph_y = 0;
        std::vector<uint8_t> ph_rgb;
        CHECK(mtmd_apple_hw_decode_rgb(buf.data(), buf.size(), &ph_x, &ph_y, ph_rgb, true),
              "placeholder decode failed for %s", path);
        CHECK(ph_x == nx && ph_y == ny && ph_rgb.empty(), "placeholder dims %dx%d vs %dx%d", ph_x, ph_y, nx, ny);
        std::printf("decode %s: %dx%d hw ok\n", path, nx, ny);
    }

    if (failures) {
        std::fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    std::printf("all mtmd-hw-apple tests passed\n");
    return 0;
}

#else
int main() { return 0; }
#endif
