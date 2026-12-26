#pragma once

// mtmd-hw-apple.h — Zero-GPU Apple Silicon hardware vision ingestion:
//   1. Dedicated jpeg0+jpeg1 (ImageIO / AppleAJPEGHal) hardware image decode (JPEG/PNG/WebP/HEIC)
//   2. Dedicated scaler0 (AppleM2ScalerCSC / MSR16 + MSR_ASE_CORE) cascaded <=3.75x hardware pyramid resize
//      with cached 128-byte-aligned IOSurfaces and upscale anti-ringing (DirectionalScalingEnable)

#include <cstddef>
#include <cstdint>
#include <vector>

#if defined(__APPLE__) && defined(__aarch64__)

// Decode JPEG/PNG/WebP/HEIC image bytes into tightly packed RGB888 using Apple Silicon HW decode.
// When placeholder == true, reads dimensions only without decoding pixels (out_rgb stays empty).
// Returns true on success; returns false cleanly to fall back to stb_image / ffmpeg.
bool mtmd_apple_hw_decode_rgb(
    const unsigned char * buf,
    size_t len,
    int * out_nx,
    int * out_ny,
    std::vector<uint8_t> & out_rgb,
    bool placeholder);

// Resize tightly packed RGB888 image using Apple Silicon MSR16 (scaler0) hardware scaler
// via automatic <=3.75x multi-pass cascade (0% Metal GPU fallback), cached 128-byte-aligned
// IOSurfaces, and default-ON upscale MSR_ASE_CORE (DirectionalScalingEnable, down to 32x32).
// Every surface pitch is validated as a multiple of 128 before any transfer (SCR-3370).
// Returns true on success; returns false cleanly to fall back to CPU resample.
bool mtmd_apple_hw_resize_rgb(
    const uint8_t * src_rgb,
    int src_w,
    int src_h,
    uint8_t * dst_rgb,
    int dst_w,
    int dst_h);

// Direct zero-copy IOSurfaceRef (32BGRA or 420v/420f NV12) -> RGB888 hardware resize via MSR16 /
// MSR_ASE_CORE with optional single-pass IosaColorManager 3x128-bin hardware ROI histogram
// (out_hist384 != nullptr; roi_x/y/w/h are in first-pass output coordinates, or 0 for full frame)
// and optional YCbCr-only NV12 hardware enhancement + denoise (enhance_nv12 == true, ignored on BGRA).
// src_iosurface is an IOSurfaceRef passed as void* to keep C++ headers Objective-C-free.
// Planar (NV12) sources must be created with explicit kIOSurfacePlaneInfo for both
// planes (chroma plane: element width/height 2, bytes per element 2); without it the
// scaler reads the chroma plane at the wrong offset and returns green pixels.
bool mtmd_apple_hw_resize_iosurface_to_rgb(
    void * src_iosurface,
    int dst_w,
    int dst_h,
    uint8_t * dst_rgb,
    int roi_x = 0,
    int roi_y = 0,
    int roi_w = 0,
    int roi_h = 0,
    uint32_t * out_hist384 = nullptr,
    bool enhance_nv12 = false,
    bool * out_used_ase = nullptr,
    bool * out_hist_ok = nullptr);

// Compute exact L1 difference between two 3x128-bin hardware ROI histograms (384 uint32_t bins).
uint64_t mtmd_apple_hw_hist_l1_diff(const uint32_t * hist_a384, const uint32_t * hist_b384);

// 128-byte-aligned bytes-per-row for a 32-bit surface of the given width (BGRA8888).
size_t mtmd_apple_hw_aligned_bpr(int width);
// A surface pitch is transfer-safe only when it is a nonzero multiple of 128.
bool mtmd_apple_hw_pitch_valid(size_t bpr);

// Log cumulative hardware vision ingestion telemetry to stderr.
void mtmd_apple_hw_vision_log_stats();

#else

inline bool mtmd_apple_hw_decode_rgb(
    const unsigned char *, size_t, int *, int *, std::vector<uint8_t> &, bool) {
    return false;
}

inline bool mtmd_apple_hw_resize_rgb(
    const uint8_t *, int, int, uint8_t *, int, int) {
    return false;
}

inline bool mtmd_apple_hw_resize_iosurface_to_rgb(
    void *, int, int, uint8_t *,
    int = 0, int = 0, int = 0, int = 0,
    uint32_t * = nullptr, bool = false,
    bool * = nullptr, bool * = nullptr) {
    return false;
}

inline uint64_t mtmd_apple_hw_hist_l1_diff(const uint32_t *, const uint32_t *) {
    return 0;
}

inline size_t mtmd_apple_hw_aligned_bpr(int) { return 0; }
inline bool mtmd_apple_hw_pitch_valid(size_t bpr) { return bpr != 0 && (bpr % 128) == 0; }

inline void mtmd_apple_hw_vision_log_stats() {}

#endif
