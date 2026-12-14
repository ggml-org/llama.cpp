set(SHADERS
    "common.metal"
    "gemv-gemm.metal"
    "hc.metal"
    "moe.metal"
    "gdn.metal"
    "attn.metal"
    "mtp.metal"
)

file(WRITE "${OUT_FILE}" "// Auto-generated embedded Metal shader source\n")
file(APPEND "${OUT_FILE}" "static const char * k_q4m_embedded_shaders = R\"Q4M_MSL(\n")

file(READ "${CONFIG_H}" CONFIG_CONTENT)
file(APPEND "${OUT_FILE}" "// ===== qwen4-metal-config.h =====\n")
file(APPEND "${OUT_FILE}" "${CONFIG_CONTENT}\n")

foreach(f ${SHADERS})
    file(READ "${SHADER_DIR}/${f}" CONTENT)
    file(APPEND "${OUT_FILE}" "// ===== ${f} =====\n")
    file(APPEND "${OUT_FILE}" "${CONTENT}\n")
endforeach()

file(APPEND "${OUT_FILE}" ")Q4M_MSL\";\n")
