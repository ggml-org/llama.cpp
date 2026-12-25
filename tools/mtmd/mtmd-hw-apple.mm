// mtmd-hw-apple.mm — Zero-GPU Apple Silicon hardware vision ingestion for mtmd:
//   Stage 1: Dedicated hardware image decode via ImageIO (AppleAJPEGHal jpeg0+jpeg1, PNG/WebP/HEIC)
//   Stage 2: Dedicated hardware scaler via IOSurfaceAccelerator (AppleM2ScalerCSC / MSR16)
//            with automatic <=3.75x cascaded pyramid passes (stays strictly inside MSR16's 4.00x
//            single-pass wall; 0% Metal GPU usage, 0% VideoToolbox GPU fallback).

#if defined(__APPLE__) && defined(__aarch64__)

#include "mtmd-hw-apple.h"

#import <Accelerate/Accelerate.h>
#import <CoreGraphics/CoreGraphics.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#import <IOSurface/IOSurface.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <mutex>
#include <utility>
#include <vector>

namespace {

typedef CFTypeRef IOSurfaceAcceleratorRef;
typedef int32_t (*fn_iosa_create_t)(CFAllocatorRef, CFDictionaryRef, IOSurfaceAcceleratorRef *);
typedef int32_t (*fn_iosa_transfer_t)(IOSurfaceAcceleratorRef, IOSurfaceRef, IOSurfaceRef,
                                      CFDictionaryRef, void *, void *, void *);
typedef int32_t (*fn_iosa_get_hist_t)(IOSurfaceAcceleratorRef, void *);

struct HwVisionCfg {
    bool decode_en   = true;
    bool resize_en   = true;
    bool msr_ase     = true; // upscale-only MSR_ASE_CORE DirectionalScalingEnable=@YES (anti-ringing; M5-proven in SCR-3370)
    int  min_pixels  = 256 * 256; // skip MSR16 setup overhead on tiny downscale thumbnails (bypassed for ASE upscales >=32x32)
    bool log_stats   = false;
};

static const HwVisionCfg & get_cfg() {
    static const HwVisionCfg cfg = []() {
        HwVisionCfg c;
        if (const char * v = std::getenv("MTMD_APPLE_HW_DECODE")) {
            if (v[0] != '\0') c.decode_en = (std::atoi(v) != 0);
        }
        if (const char * v = std::getenv("MTMD_APPLE_HW_RESIZE")) {
            if (v[0] != '\0') c.resize_en = (std::atoi(v) != 0);
        }
        if (const char * v = std::getenv("MTMD_APPLE_HW_RESIZE_MIN_PX")) {
            if (v[0] != '\0') {
                int px = std::atoi(v);
                if (px >= 4096 && px <= 4096 * 4096) c.min_pixels = px;
            }
        }
        if (const char * v = std::getenv("MTMD_APPLE_HW_MSR_ASE")) {
            if (v[0] != '\0') c.msr_ase = (std::atoi(v) != 0);
        }
        if (const char * v = std::getenv("MTMD_APPLE_HW_STATS")) {
            if (v[0] != '\0') c.log_stats = (std::atoi(v) != 0);
        }
        return c;
    }();
    return cfg;
}

struct HwVisionStats {
    std::atomic<uint64_t> decodes{0};
    std::atomic<uint64_t> decode_us{0};
    std::atomic<uint64_t> resizes{0};
    std::atomic<uint64_t> resize_passes{0};
    std::atomic<uint64_t> resize_us{0};
    std::atomic<uint64_t> fallbacks{0};

    ~HwVisionStats() {
        if (get_cfg().log_stats &&
            (decodes.load(std::memory_order_relaxed) > 0 || resizes.load(std::memory_order_relaxed) > 0)) {
            mtmd_apple_hw_vision_log_stats();
        }
    }
};

static HwVisionStats & get_stats() {
    static HwVisionStats s;
    return s;
}

static inline uint64_t now_us() {
    using clock = std::chrono::steady_clock;
    return (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(
        clock::now().time_since_epoch()).count();
}

// Identify static image containers supported cleanly by Apple ImageIO hardware decoders.
static bool is_imageio_still_image(const unsigned char * buf, size_t len) {
    if (!buf || len < 12) return false;
    // JPEG: FF D8 FF
    if (buf[0] == 0xFF && buf[1] == 0xD8 && buf[2] == 0xFF) return true;
    // PNG: 89 50 4E 47 0D 0A 1A 0A
    if (buf[0] == 0x89 && buf[1] == 0x50 && buf[2] == 0x4E && buf[3] == 0x47 &&
        buf[4] == 0x0D && buf[5] == 0x0A && buf[6] == 0x1A && buf[7] == 0x0A) return true;
    // WebP: RIFF....WEBP (skip animated WebP -> let ffmpeg/fallback handle if needed)
    if (std::memcmp(buf, "RIFF", 4) == 0 && std::memcmp(buf + 8, "WEBP", 4) == 0) return true;
    // HEIC / HEIF / AVIF: ....ftyp{heic,heix,hevc,mif1,msf1,avif}
    if (std::memcmp(buf + 4, "ftyp", 4) == 0) {
        const char * brand = (const char *) (buf + 8);
        if (std::memcmp(brand, "heic", 4) == 0 || std::memcmp(brand, "heix", 4) == 0 ||
            std::memcmp(brand, "hevc", 4) == 0 || std::memcmp(brand, "mif1", 4) == 0 ||
            std::memcmp(brand, "msf1", 4) == 0 || std::memcmp(brand, "avif", 4) == 0) {
            return true;
        }
    }
    return false;
}

// RAII IOSurfaceRef wrapper for 32BGRA surfaces (128-byte row-aligned for MSR16 DMA).
// SCR-3370: a pitch that is not 128-byte aligned can fault the scaler driver; validate every
// created surface before any transfer. Validation failure returns false so callers fall back.
struct ScopedBgraSurface {
    IOSurfaceRef ref = nullptr;
    int w = 0;
    int h = 0;
    size_t bpr = 0;

    bool ensure(int width, int height) {
        if (ref && w == width && h == height) return true;
        return create(width, height);
    }

    bool create(int width, int height) {
        reset();
        if (width <= 0 || height <= 0 || width > 16384 || height > 16384) return false;
        const size_t raw_bpr = (size_t) width * 4;
        const size_t aligned_bpr = (raw_bpr + 127) & ~(size_t) 127;
        const size_t alloc_size = aligned_bpr * (size_t) height;
        NSDictionary * props = @{
            (id) kIOSurfaceWidth           : @(width),
            (id) kIOSurfaceHeight          : @(height),
            (id) kIOSurfaceBytesPerElement : @4,
            (id) kIOSurfaceBytesPerRow     : @(aligned_bpr),
            (id) kIOSurfaceAllocSize       : @(alloc_size),
            (id) kIOSurfacePixelFormat     : @((uint32_t) 'BGRA'),
        };
        ref = IOSurfaceCreate((__bridge CFDictionaryRef) props);
        if (!ref) return false;
        w   = width;
        h   = height;
        bpr = IOSurfaceGetBytesPerRow(ref);
        // Validate pitch before any transfer: driver-assigned row must cover the row and
        // stay 128-byte aligned; a bad pitch can fault the scaler (SCR-3370).
        if (bpr < raw_bpr || (bpr % 128) != 0 || (aligned_bpr % 128) != 0) {
            reset();
            return false;
        }
        return true;
    }

    void reset() {
        if (ref) {
            CFRelease(ref);
            ref = nullptr;
        }
        w = 0;
        h = 0;
        bpr = 0;
    }

    ~ScopedBgraSurface() { reset(); }
};

struct Msr16Engine {
    std::mutex                mtx;
    bool                      probed      = false;
    bool                      avail       = false;
    fn_iosa_transfer_t        transfer_fn = nullptr;
    fn_iosa_get_hist_t        get_hist_fn = nullptr;
    IOSurfaceAcceleratorRef   acc         = nullptr;
    // Cached reusable surfaces (protected by mtx) -- eliminates per-frame IOSurfaceCreate churn.
    ScopedBgraSurface         bgra_pool[3]; // [0]=src upload, [1..2]=ping-pong cascade / dst
    uint32_t                  hbuf[4096];   // IosaColorManager 3x128-bin hardware histogram scratch

    void ensure_init_locked() {
        if (probed) return;
        probed = true;
        void * handle = dlopen(
            "/System/Library/PrivateFrameworks/IOSurfaceAccelerator.framework/IOSurfaceAccelerator",
            RTLD_LAZY);
        if (!handle) return;
        auto create_fn = (fn_iosa_create_t)   dlsym(handle, "IOSurfaceAcceleratorCreate");
        transfer_fn    = (fn_iosa_transfer_t) dlsym(handle, "IOSurfaceAcceleratorTransferSurface");
        get_hist_fn    = (fn_iosa_get_hist_t) dlsym(handle, "IOSurfaceAcceleratorGetHistogram");
        if (!create_fn || !transfer_fn) return;
        if (create_fn(kCFAllocatorDefault, nullptr, &acc) != 0 || !acc) {
            acc = nullptr;
            return;
        }
        avail = true;
    }

    ~Msr16Engine() {
        for (auto & s : bgra_pool) s.reset();
        if (acc) {
            CFRelease(acc);
            acc = nullptr;
        }
    }
};

static Msr16Engine & get_msr16() {
    static Msr16Engine eng;
    return eng;
}


static bool build_msr16_pyramid(int src_w, int src_h, int dst_w, int dst_h, std::vector<std::pair<int, int>> & steps) {
    steps.clear();
    int cur_w = src_w;
    int cur_h = src_h;
    constexpr double kMaxPassRatio = 3.75;
    for (int guard = 0; guard < 6; guard++) {
        const bool need_w_mid = ((double) cur_w > (double) dst_w * kMaxPassRatio);
        const bool need_h_mid = ((double) cur_h > (double) dst_h * kMaxPassRatio);
        if (!need_w_mid && !need_h_mid) {
            steps.push_back({ dst_w, dst_h });
            break;
        }
        int next_w = need_w_mid ? std::max(dst_w, (((int) std::ceil((double) cur_w / kMaxPassRatio) + 1) & ~1)) : dst_w;
        int next_h = need_h_mid ? std::max(dst_h, (((int) std::ceil((double) cur_h / kMaxPassRatio) + 1) & ~1)) : dst_h;
        if (next_w >= cur_w && need_w_mid) next_w = std::max(dst_w, cur_w / 2);
        if (next_h >= cur_h && need_h_mid) next_h = std::max(dst_h, cur_h / 2);
        steps.push_back({ next_w, next_h });
        cur_w = next_w;
        cur_h = next_h;
    }
    return !steps.empty() && steps.back().first == dst_w && steps.back().second == dst_h;
}

static bool is_ycbcr_nv12_format(uint32_t fmt) {
    return fmt == (uint32_t) kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange ||
           fmt == (uint32_t) kCVPixelFormatType_420YpCbCr8BiPlanarFullRange;
}

// Run a <=3.75x pyramid through the scaler. Caller must hold eng.mtx.
// ASE (DirectionalScalingEnable) is scoped to upscale passes with input >=32x32
// (hardware MinAseSource); a failed ASE pass retries without the flag, then plain.
// Returns false on any unrecoverable transfer failure so callers fall back to CPU.
static bool run_msr16_cascade_locked(
    Msr16Engine & eng,
    IOSurfaceRef src_ref,
    int src_w,
    int src_h,
    uint32_t src_fmt,
    const std::vector<std::pair<int, int>> & steps,
    const HwVisionCfg & cfg,
    int roi_x, int roi_y, int roi_w, int roi_h,
    uint32_t * out_hist384,
    bool enhance_nv12,
    ScopedBgraSurface ** out_final_bgra,
    bool * out_used_ase,
    bool * out_hist_ok
) {
    eng.ensure_init_locked();
    if (!eng.avail || !eng.acc || !eng.transfer_fn) return false;

    const bool want_hist = (out_hist384 != nullptr && eng.get_hist_fn != nullptr);
    const bool allow_enh = enhance_nv12 && is_ycbcr_nv12_format(src_fmt);
    NSDictionary * opts_std = @{ @"ForceMaxSpeed" : @YES };
    bool any_ase_used = false;
    bool hist_ok      = false;

    auto transfer_pass = [&](IOSurfaceRef in_s, IOSurfaceRef out_s, int in_w, int in_h, int out_w, int out_h, bool first_pass) -> int32_t {
        const bool pass_up = (out_w > in_w || out_h > in_h) && in_w >= 32 && in_h >= 32;
        const bool want_ase = cfg.msr_ase && pass_up;
        const bool do_hist  = first_pass && want_hist;
        const bool do_enh   = first_pass && allow_enh;

        if (!want_ase && !do_hist && !do_enh) {
            return eng.transfer_fn(eng.acc, in_s, out_s, (__bridge CFDictionaryRef) opts_std, nullptr, nullptr, nullptr);
        }

        NSMutableDictionary * opts = [NSMutableDictionary dictionaryWithCapacity:10];
        opts[@"ForceMaxSpeed"] = @YES;
        if (want_ase) {
            opts[@"DirectionalScalingEnable"] = @YES;
        }
        if (do_enh) {
            opts[@"EnhanceEnable"]         = @YES;
            opts[@"NoiseEstimationEnable"] = @YES;
        }
        if (do_hist) {
            // IosaColorManager operates on post-scaler output coordinates (out_w x out_h).
            const int rx = (roi_w > 0 && roi_h > 0) ? std::clamp(roi_x, 0, std::max(0, out_w - 2)) : 0;
            const int ry = (roi_w > 0 && roi_h > 0) ? std::clamp(roi_y, 0, std::max(0, out_h - 2)) : 0;
            const int rw = (roi_w > 0 && roi_h > 0) ? std::clamp(roi_w, 2, out_w - rx) : out_w;
            const int rh = (roi_h > 0 && roi_w > 0) ? std::clamp(roi_h, 2, out_h - ry) : out_h;
            opts[@"HistogramBinMode"]   = @1;
            opts[@"HistogramOffsetX"]   = @(rx);
            opts[@"HistogramOffsetY"]   = @(ry);
            opts[@"HistogramWidth"]     = @(rw);
            opts[@"HistogramHeight"]    = @(rh);
            opts[@"HistogramPixelBins"] = @64;
        }

        int32_t rc = eng.transfer_fn(eng.acc, in_s, out_s, (__bridge CFDictionaryRef) opts, nullptr, nullptr, nullptr);
        bool used_ase_here = (rc == 0 && want_ase);

        // Graceful fallback ladder: drop Enhance -> drop ASE -> plain ForceMaxSpeed.
        if (rc != 0 && do_enh) {
            [opts removeObjectForKey:@"EnhanceEnable"];
            [opts removeObjectForKey:@"NoiseEstimationEnable"];
            rc = eng.transfer_fn(eng.acc, in_s, out_s, (__bridge CFDictionaryRef) opts, nullptr, nullptr, nullptr);
            used_ase_here = (rc == 0 && want_ase);
        }
        if (rc != 0 && want_ase) {
            [opts removeObjectForKey:@"DirectionalScalingEnable"];
            rc = eng.transfer_fn(eng.acc, in_s, out_s, (__bridge CFDictionaryRef) opts, nullptr, nullptr, nullptr);
            used_ase_here = false;
        }
        if (rc != 0 && do_hist) {
            rc = eng.transfer_fn(eng.acc, in_s, out_s, (__bridge CFDictionaryRef) opts_std, nullptr, nullptr, nullptr);
            if (out_hist384) std::memset(out_hist384, 0, 384 * sizeof(uint32_t));
            return rc;
        }
        if (used_ase_here) any_ase_used = true;
        if (rc == 0 && do_hist) {
            std::memset(eng.hbuf, 0, sizeof(eng.hbuf));
            if (eng.get_hist_fn(eng.acc, eng.hbuf) == 0 && eng.hbuf[0] == 128) {
                std::memcpy(out_hist384, &eng.hbuf[1], 384 * sizeof(uint32_t));
                hist_ok = true;
            } else {
                std::memset(out_hist384, 0, 384 * sizeof(uint32_t));
            }
        }
        return rc;
    };

    // Standard cached 32BGRA pyramid (zero per-frame IOSurfaceCreate/CFRelease on repeated dimensions).
    IOSurfaceRef cur_ref = src_ref;
    int cur_w = src_w;
    int cur_h = src_h;
    int dst_idx = 1; // ping-pong between bgra_pool[1] and bgra_pool[2] (keeps bgra_pool[0] untouched as src)
    for (size_t si = 0; si < steps.size(); ++si) {
        const auto & st = steps[si];
        ScopedBgraSurface & nxt = eng.bgra_pool[dst_idx];
        if (!nxt.ensure(st.first, st.second)) return false;
        if (transfer_pass(cur_ref, nxt.ref, cur_w, cur_h, st.first, st.second, si == 0) != 0) {
            return false;
        }
        cur_ref = nxt.ref;
        cur_w   = st.first;
        cur_h   = st.second;
        if (si + 1 < steps.size()) {
            dst_idx = (dst_idx == 1) ? 2 : 1;
        }
    }

    *out_final_bgra = &eng.bgra_pool[dst_idx];
    if (out_used_ase) *out_used_ase = any_ase_used;
    if (out_hist_ok)  *out_hist_ok  = hist_ok;
    return true;
}

} // namespace

bool mtmd_apple_hw_decode_rgb(
    const unsigned char * buf,
    size_t len,
    int * out_nx,
    int * out_ny,
    std::vector<uint8_t> & out_rgb,
    bool placeholder
) {
    if (!get_cfg().decode_en || !out_nx || !out_ny) return false;
    if (!is_imageio_still_image(buf, len)) return false;

    const uint64_t t0 = now_us();
    @autoreleasepool {
        CFDataRef cf_data = CFDataCreateWithBytesNoCopy(
            kCFAllocatorDefault, (const UInt8 *) buf, (CFIndex) len, kCFAllocatorNull);
        if (!cf_data) return false;

        CGImageSourceRef isrc = CGImageSourceCreateWithData(cf_data, nullptr);
        if (!isrc) {
            CFRelease(cf_data);
            return false;
        }

        // Skip multi-frame animations (e.g., animated WebP) so video decoder can handle them.
        const size_t img_count = CGImageSourceGetCount(isrc);
        if (img_count != 1) {
            CFRelease(isrc);
            CFRelease(cf_data);
            return false;
        }

        CFDictionaryRef props = CGImageSourceCopyPropertiesAtIndex(isrc, 0, nullptr);
        int width = 0, height = 0;
        if (props) {
            CFNumberRef wn = (CFNumberRef) CFDictionaryGetValue(props, kCGImagePropertyPixelWidth);
            CFNumberRef hn = (CFNumberRef) CFDictionaryGetValue(props, kCGImagePropertyPixelHeight);
            if (wn) CFNumberGetValue(wn, kCFNumberIntType, &width);
            if (hn) CFNumberGetValue(hn, kCFNumberIntType, &height);
            CFRelease(props);
        }

        if (width <= 0 || height <= 0 || width > 32768 || height > 32768 ||
            (int64_t) width * (int64_t) height > 100000000LL) {
            CFRelease(isrc);
            CFRelease(cf_data);
            return false;
        }

        if (placeholder) {
            *out_nx = width;
            *out_ny = height;
            out_rgb.clear();
            CFRelease(isrc);
            CFRelease(cf_data);
            get_stats().decodes.fetch_add(1, std::memory_order_relaxed);
            get_stats().decode_us.fetch_add(now_us() - t0, std::memory_order_relaxed);
            return true;
        }

        NSDictionary * opts = @{
            (id) kCGImageSourceShouldCacheImmediately : @YES,
            (id) kCGImageSourceShouldCache            : @NO,
        };
        CGImageRef cg_img = CGImageSourceCreateImageAtIndex(isrc, 0, (__bridge CFDictionaryRef) opts);
        CFRelease(isrc);
        CFRelease(cf_data);
        if (!cg_img) {
            get_stats().fallbacks.fetch_add(1, std::memory_order_relaxed);
            return false;
        }

        const int dec_w = (int) CGImageGetWidth(cg_img);
        const int dec_h = (int) CGImageGetHeight(cg_img);
        if (dec_w <= 0 || dec_h <= 0 || dec_w > 32768 || dec_h > 32768 ||
            (int64_t) dec_w * (int64_t) dec_h > 100000000LL) {
            CGImageRelease(cg_img);
            get_stats().fallbacks.fetch_add(1, std::memory_order_relaxed);
            return false;
        }

        // Preserve original RGB colorspace when available to avoid unnecessary gamut transforms;
        // fall back to DeviceRGB for grayscale/CMYK/indexed inputs.
        CGColorSpaceRef src_cs = CGImageGetColorSpace(cg_img);
        CGColorSpaceRef dst_cs = nullptr;
        bool release_cs = false;
        if (src_cs && CGColorSpaceGetModel(src_cs) == kCGColorSpaceModelRGB) {
            dst_cs = src_cs;
        } else {
            dst_cs = CGColorSpaceCreateDeviceRGB();
            release_cs = true;
        }
        if (!dst_cs) {
            CGImageRelease(cg_img);
            get_stats().fallbacks.fetch_add(1, std::memory_order_relaxed);
            return false;
        }

        const size_t rgba_bpr = ((size_t) dec_w * 4 + 63) & ~(size_t) 63;
        const size_t rgba_bytes = rgba_bpr * (size_t) dec_h;
        uint8_t * rgba_buf = (uint8_t *) std::malloc(rgba_bytes);
        if (!rgba_buf) {
            if (release_cs) CGColorSpaceRelease(dst_cs);
            CGImageRelease(cg_img);
            get_stats().fallbacks.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
        const CGImageAlphaInfo ai = CGImageGetAlphaInfo(cg_img);
        if (ai != kCGImageAlphaNone && ai != kCGImageAlphaNoneSkipFirst && ai != kCGImageAlphaNoneSkipLast) {
            std::memset(rgba_buf, 0, rgba_bytes);
        }

        CGContextRef ctx = CGBitmapContextCreate(
            rgba_buf, (size_t) dec_w, (size_t) dec_h, 8, rgba_bpr, dst_cs,
            kCGBitmapByteOrder32Big | kCGImageAlphaNoneSkipLast);
        if (release_cs) CGColorSpaceRelease(dst_cs);
        if (!ctx) {
            std::free(rgba_buf);
            CGImageRelease(cg_img);
            get_stats().fallbacks.fetch_add(1, std::memory_order_relaxed);
            return false;
        }

        CGContextSetBlendMode(ctx, kCGBlendModeCopy);
        CGContextDrawImage(ctx, CGRectMake(0, 0, (CGFloat) dec_w, (CGFloat) dec_h), cg_img);
        CGContextRelease(ctx);
        CGImageRelease(cg_img);

        out_rgb.resize((size_t) dec_w * (size_t) dec_h * 3);
        vImage_Buffer vsrc { rgba_buf, (vImagePixelCount) dec_h, (vImagePixelCount) dec_w, rgba_bpr };
        vImage_Buffer vdst { out_rgb.data(), (vImagePixelCount) dec_h, (vImagePixelCount) dec_w, (size_t) dec_w * 3 };
        const vImage_Error verr = vImageConvert_RGBA8888toRGB888(&vsrc, &vdst, kvImageNoFlags);
        std::free(rgba_buf);
        if (verr != kvImageNoError) {
            out_rgb.clear();
            get_stats().fallbacks.fetch_add(1, std::memory_order_relaxed);
            return false;
        }

        *out_nx = dec_w;
        *out_ny = dec_h;
        get_stats().decodes.fetch_add(1, std::memory_order_relaxed);
        get_stats().decode_us.fetch_add(now_us() - t0, std::memory_order_relaxed);
        return true;
    }
}

bool mtmd_apple_hw_resize_rgb(
    const uint8_t * src_rgb,
    int src_w,
    int src_h,
    uint8_t * dst_rgb,
    int dst_w,
    int dst_h
) {
    const auto & cfg = get_cfg();
    if (!cfg.resize_en || !src_rgb || !dst_rgb) return false;
    if (src_w > 16384 || src_h > 16384 || dst_w > 16384 || dst_h > 16384) return false;
    if (dst_w < 16 || dst_h < 16) return false;

    const bool is_upscale = (dst_w > src_w || dst_h > src_h);
    // Hardware MinAseSource is 32: allow small UI/text crop upscales down to 32x32.
    if (cfg.msr_ase && is_upscale) {
        if (src_w < 32 || src_h < 32) return false;
    } else {
        if (src_w < 64 || src_h < 64) return false;
        if ((int64_t) src_w * (int64_t) src_h < (int64_t) cfg.min_pixels) return false;
    }
    // Only use MSR16 for downscaling or modest upscaling (<= 4x); extreme upscaling stays on CPU bicubic.
    if (dst_w > src_w * 4 || dst_h > src_h * 4) return false;

    const uint64_t t0 = now_us();

    std::vector<std::pair<int, int>> steps;
    if (!build_msr16_pyramid(src_w, src_h, dst_w, dst_h, steps)) {
        get_stats().fallbacks.fetch_add(1, std::memory_order_relaxed);
        return false;
    }

    @autoreleasepool {
        auto & eng = get_msr16();
        std::lock_guard<std::mutex> lock(eng.mtx);

        ScopedBgraSurface & surf_in = eng.bgra_pool[0];
        if (!surf_in.ensure(src_w, src_h)) {
            get_stats().fallbacks.fetch_add(1, std::memory_order_relaxed);
            return false;
        }

        // Vectorized RGB888 -> BGRA8888 directly into cached IOSurface 0.
        if (IOSurfaceLock(surf_in.ref, 0, nullptr) != kIOReturnSuccess) {
            get_stats().fallbacks.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
        void * in_base = IOSurfaceGetBaseAddress(surf_in.ref);
        if (!in_base) {
            IOSurfaceUnlock(surf_in.ref, 0, nullptr);
            get_stats().fallbacks.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
        vImage_Buffer vsrc { (void *) src_rgb, (vImagePixelCount) src_h, (vImagePixelCount) src_w, (size_t) src_w * 3 };
        vImage_Buffer vbgra_in { in_base, (vImagePixelCount) src_h, (vImagePixelCount) src_w, surf_in.bpr };
        const vImage_Error enc_err = vImageConvert_RGB888toBGRA8888(&vsrc, nullptr, 255, &vbgra_in, false, kvImageNoFlags);
        IOSurfaceUnlock(surf_in.ref, 0, nullptr);
        if (enc_err != kvImageNoError) {
            get_stats().fallbacks.fetch_add(1, std::memory_order_relaxed);
            return false;
        }

        ScopedBgraSurface * final_surf = nullptr;
        if (!run_msr16_cascade_locked(eng, surf_in.ref, src_w, src_h, (uint32_t) 'BGRA',
                                      steps, cfg, 0, 0, 0, 0, nullptr, false,
                                      &final_surf, nullptr, nullptr) || !final_surf) {
            get_stats().fallbacks.fetch_add(1, std::memory_order_relaxed);
            return false;
        }

        // Vectorized BGRA8888 -> RGB888 directly from cached final IOSurface into dst_rgb.
        if (IOSurfaceLock(final_surf->ref, kIOSurfaceLockReadOnly, nullptr) != kIOReturnSuccess) {
            get_stats().fallbacks.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
        void * out_base = IOSurfaceGetBaseAddress(final_surf->ref);
        if (!out_base) {
            IOSurfaceUnlock(final_surf->ref, kIOSurfaceLockReadOnly, nullptr);
            get_stats().fallbacks.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
        vImage_Buffer vbgra_out { out_base, (vImagePixelCount) dst_h, (vImagePixelCount) dst_w, final_surf->bpr };
        vImage_Buffer vdst { dst_rgb, (vImagePixelCount) dst_h, (vImagePixelCount) dst_w, (size_t) dst_w * 3 };
        const vImage_Error dec_err = vImageConvert_BGRA8888toRGB888(&vbgra_out, &vdst, kvImageNoFlags);
        IOSurfaceUnlock(final_surf->ref, kIOSurfaceLockReadOnly, nullptr);
        if (dec_err != kvImageNoError) {
            get_stats().fallbacks.fetch_add(1, std::memory_order_relaxed);
            return false;
        }

        get_stats().resizes.fetch_add(1, std::memory_order_relaxed);
        get_stats().resize_passes.fetch_add((uint64_t) steps.size(), std::memory_order_relaxed);
        get_stats().resize_us.fetch_add(now_us() - t0, std::memory_order_relaxed);
        return true;
    }
}

// Direct zero-copy IOSurfaceRef (32BGRA or 420v/420f NV12) -> RGB888 hardware resize.
bool mtmd_apple_hw_resize_iosurface_to_rgb(
    void * src_iosurface,
    int dst_w,
    int dst_h,
    uint8_t * dst_rgb,
    int roi_x,
    int roi_y,
    int roi_w,
    int roi_h,
    uint32_t * out_hist384,
    bool enhance_nv12,
    bool * out_used_ase,
    bool * out_hist_ok
) {
    const auto & cfg = get_cfg();
    if (!cfg.resize_en || !src_iosurface || !dst_rgb) return false;
    if (dst_w < 16 || dst_h < 16 || dst_w > 16384 || dst_h > 16384) return false;

    IOSurfaceRef src_ref = (IOSurfaceRef) src_iosurface;
    const int src_w = (int) IOSurfaceGetWidth(src_ref);
    const int src_h = (int) IOSurfaceGetHeight(src_ref);
    if (src_w < 32 || src_h < 32 || src_w > 16384 || src_h > 16384) return false;
    if (dst_w > src_w * 4 || dst_h > src_h * 4) return false;

    const uint64_t t0 = now_us();

    std::vector<std::pair<int, int>> steps;
    if (!build_msr16_pyramid(src_w, src_h, dst_w, dst_h, steps)) {
        get_stats().fallbacks.fetch_add(1, std::memory_order_relaxed);
        return false;
    }

    @autoreleasepool {
        auto & eng = get_msr16();
        std::lock_guard<std::mutex> lock(eng.mtx);

        const uint32_t src_fmt = (uint32_t) IOSurfaceGetPixelFormat(src_ref);
        ScopedBgraSurface * final_surf = nullptr;
        if (!run_msr16_cascade_locked(eng, src_ref, src_w, src_h, src_fmt,
                                      steps, cfg, roi_x, roi_y, roi_w, roi_h,
                                      out_hist384, enhance_nv12,
                                      &final_surf, out_used_ase, out_hist_ok) || !final_surf) {
            get_stats().fallbacks.fetch_add(1, std::memory_order_relaxed);
            return false;
        }

        if (IOSurfaceLock(final_surf->ref, kIOSurfaceLockReadOnly, nullptr) != kIOReturnSuccess) {
            get_stats().fallbacks.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
        void * out_base = IOSurfaceGetBaseAddress(final_surf->ref);
        if (!out_base) {
            IOSurfaceUnlock(final_surf->ref, kIOSurfaceLockReadOnly, nullptr);
            get_stats().fallbacks.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
        vImage_Buffer vbgra_out { out_base, (vImagePixelCount) dst_h, (vImagePixelCount) dst_w, final_surf->bpr };
        vImage_Buffer vdst { dst_rgb, (vImagePixelCount) dst_h, (vImagePixelCount) dst_w, (size_t) dst_w * 3 };
        const vImage_Error dec_err = vImageConvert_BGRA8888toRGB888(&vbgra_out, &vdst, kvImageNoFlags);
        IOSurfaceUnlock(final_surf->ref, kIOSurfaceLockReadOnly, nullptr);
        if (dec_err != kvImageNoError) {
            get_stats().fallbacks.fetch_add(1, std::memory_order_relaxed);
            return false;
        }

        get_stats().resizes.fetch_add(1, std::memory_order_relaxed);
        get_stats().resize_passes.fetch_add((uint64_t) steps.size(), std::memory_order_relaxed);
        get_stats().resize_us.fetch_add(now_us() - t0, std::memory_order_relaxed);
        return true;
    }
}

uint64_t mtmd_apple_hw_hist_l1_diff(const uint32_t * hist_a384, const uint32_t * hist_b384) {
    if (!hist_a384 || !hist_b384) return 0;
    uint64_t diff = 0;
    for (int i = 0; i < 384; ++i) {
        const uint32_t a = hist_a384[i];
        const uint32_t b = hist_b384[i];
        diff += (a > b) ? (uint64_t) (a - b) : (uint64_t) (b - a);
    }
    return diff;
}

size_t mtmd_apple_hw_aligned_bpr(int width) {
    if (width <= 0) return 0;
    const size_t raw_bpr = (size_t) width * 4;
    return (raw_bpr + 127) & ~(size_t) 127;
}

bool mtmd_apple_hw_pitch_valid(size_t bpr) {
    return bpr != 0 && (bpr % 128) == 0;
}

void mtmd_apple_hw_vision_log_stats() {
    const auto & s = get_stats();
    std::fprintf(stderr,
        "[mtmd-hw-apple] decodes=%llu (%.1f ms) | resizes=%llu (%llu MSR16 passes, %.1f ms) | fallbacks=%llu\n",
        (unsigned long long) s.decodes.load(std::memory_order_relaxed),
        (double) s.decode_us.load(std::memory_order_relaxed) / 1000.0,
        (unsigned long long) s.resizes.load(std::memory_order_relaxed),
        (unsigned long long) s.resize_passes.load(std::memory_order_relaxed),
        (double) s.resize_us.load(std::memory_order_relaxed) / 1000.0,
        (unsigned long long) s.fallbacks.load(std::memory_order_relaxed));
}

#endif // defined(__APPLE__) && defined(__aarch64__)
