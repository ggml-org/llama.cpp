#pragma once

#include "qwen35-protocol.h"

#include <cstddef>
#include <cstdint>

namespace q35_hex {

bool   q35_is_supported_gguf_qtype(uint32_t gguf_qtype);
size_t q35_gguf_row_bytes(uint32_t gguf_qtype, uint64_t ne0);

bool   q35_plan_1d_f32(uint32_t ne0, uint32_t ne1, q35_wt_desc & out);
bool   q35_plan_2d_tiled(uint32_t gguf_qtype, uint32_t ne0, uint32_t ne1, q35_wt_desc & out);

bool   q35_dequant_1d_f32(float * dst, const void * src, uint32_t gguf_qtype, uint32_t n);
bool   q35_repack_2d_rows(void * dst, const void * src, uint32_t gguf_qtype, uint32_t ne0, uint32_t ne1);
size_t q35_tiled_slice_bytes(uint32_t htp_type, uint32_t ne0, uint32_t slice_rows);

} // namespace q35_hex
