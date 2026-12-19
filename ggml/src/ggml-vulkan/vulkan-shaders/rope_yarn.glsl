#ifndef ROPE_YARN_GLSL
#define ROPE_YARN_GLSL

// The rotation of a rope pair with YaRN's corrections, for rope_funcs.glsl and generated epilogues.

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
    // Range-reduce theta into [-pi, pi] using 2-part Cody-Waite constants for 2*pi.
    // Vulkan/SPIR-V GLSL.std.450 only guarantees Sin/Cos precision on [-pi, pi], and
    // Intel Xe / Mesa ANV hardware trig breaks sharply for |theta| >= 32768*pi (~102943.7).
    const float inv_two_pi = 0.15915494309189535f;
    const float two_pi_hi  = 6.2831854820251465f;
    const float two_pi_lo  = -1.7484555314695172e-7f;
    const float k = round(theta * inv_two_pi);
    const float theta_red = fma(-k, two_pi_lo, fma(-k, two_pi_hi, theta));
    cos_theta = cos(theta_red) * mscale;
    sin_theta = sin(theta_red) * mscale;
}

#endif // ROPE_YARN_GLSL
