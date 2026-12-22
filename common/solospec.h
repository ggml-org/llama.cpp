#pragma once

#include "llama.h"

#include <algorithm>
#include <charconv>
#include <stdexcept>

// Training can repurpose a token other than the tokenizer's default mask.
inline llama_token common_solospec_mask(const llama_adapter_lora * adapter, llama_token mask, int32_t n_vocab) {
    for (const char * key : {"adapter.solospec.mask_token_id", "solospec.mask_token_id"}) {
        char buf[32];
        const int n = llama_adapter_meta_val_str(adapter, key, buf, sizeof(buf));
        if (n < 0) {
            continue;
        }
        if (n >= int(sizeof(buf))) {
            throw std::invalid_argument("SoloSpec mask token ID is too long");
        }
        const auto parsed = std::from_chars(buf, buf + n, mask);
        if (parsed.ec != std::errc() || parsed.ptr != buf + n) {
            throw std::invalid_argument("Invalid SoloSpec mask token ID");
        }
        break;
    }
    if (n_vocab < 2 || mask < 0 || mask >= n_vocab) {
        throw std::invalid_argument("SoloSpec requires a valid mask token ID in the adapter or tokenizer");
    }
    return mask;
}

// Keep the first maximum, including when the mask is at either end of the vocabulary.
inline llama_token common_solospec_pick(const float * logits, int32_t n, llama_token mask) {
    const auto * a = std::max_element(logits, logits + mask);
    const auto * b = std::max_element(logits + mask + 1, logits + n);
    return llama_token((mask > 0 && (b == logits + n || *a >= *b) ? a : b) - logits);
}
