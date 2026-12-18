// Larger keys win. Reserve zero for padding, below NaNs and all numeric values.
uint topk_key(uint bits) {
    const uint magnitude = bits & 0x7fffffffu;
    const uint key = bits ^ ((0u - (bits >> 31u)) | 0x80000000u);
    return magnitude > 0x7f800000u ? 1u : magnitude == 0u ? 0x80000000u : key;
}
