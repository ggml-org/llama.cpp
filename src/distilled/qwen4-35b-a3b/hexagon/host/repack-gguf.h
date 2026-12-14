#pragma once

#include <cstdint>
#include <string>

namespace q4_hex {

// Repack a vanilla Qwen4-35B-A3B GGUF into Hexagon HTP-tiled 4KB-aligned format.
// options: optional comma/semicolon-separated key=val (e.g. "threads=8,expert_q4_0=1").
// Returns: 0 on success, 1 if input is already HTP-repacked (no-op), <0 on error.
int32_t repack_qwen4_gguf(
    const char *  path_in,
    const char *  path_out,
    const char *  options,
    std::string & err);

} // namespace q4_hex
