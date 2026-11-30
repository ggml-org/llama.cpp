#ifndef ROPE_YARN_GLSL
#define ROPE_YARN_GLSL

// The rotation of a rope pair, with YaRN's corrections. Used by rope_funcs.glsl and by generated
// epilogues.

float rope_yarn_ramp(const float low, const float high, const uint i0) {
    const float y = (i0 / 2 - low) / max(0.001f, high - low);
    return 1.0f - min(1.0f, max(0.0f, y));
}

void rope_yarn_rotation(const float theta_extrap, const uint i0, const float freq_scale, const float ext_factor,
                        const float attn_factor, const float corr_low, const float corr_high, const bool is_back,
                        out float cos_theta, out float sin_theta) {
    float mscale = attn_factor;
    // Get n-d rotational scaling corrected for extrapolation
    float theta_interp = freq_scale * theta_extrap;
    float theta = theta_interp;
    if (ext_factor != 0.0f) {
        float ramp_mix = rope_yarn_ramp(corr_low, corr_high, i0) * ext_factor;
        theta = theta_interp * (1 - ramp_mix) + theta_extrap * ramp_mix;

        // Get n-d magnitude scaling corrected for interpolation
        mscale *= 1.0f + 0.1f * log(1.0f / freq_scale);
    }
    // Backprogagation uses inverted rotation
    if (is_back) {
        theta = -theta;
    }
    cos_theta = cos(theta) * mscale;
    sin_theta = sin(theta) * mscale;
}

#endif // ROPE_YARN_GLSL
