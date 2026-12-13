set(SHADERS
    "common.metal"
    "gemv.metal"
    "gemm.metal"
    "gdn.metal"
    "attn.metal"
)

file(WRITE "${OUT_FILE}" "// Auto-generated embedded Metal shader source\n")
file(APPEND "${OUT_FILE}" "static const char * k_q35m_embedded_shaders = R\"Q35M_MSL(\n")

file(READ "${CONFIG_H}" CONFIG_CONTENT)
file(APPEND "${OUT_FILE}" "// ===== qwen35-metal-config.h =====\n")
file(APPEND "${OUT_FILE}" "${CONFIG_CONTENT}\n")

foreach(f ${SHADERS})
    file(READ "${SHADER_DIR}/${f}" CONTENT)
    file(APPEND "${OUT_FILE}" "// ===== ${f} =====\n")
    file(APPEND "${OUT_FILE}" "${CONTENT}\n")
endforeach()

file(APPEND "${OUT_FILE}" ")Q35M_MSL\";\n")
