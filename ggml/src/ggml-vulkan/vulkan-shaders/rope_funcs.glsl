#include "rope_yarn.glsl"

uint rope_a_coord(const uint i0, const uint i01, const uint i02, const uint i03, rope_params p) {
    const uint ix = p.a_offset + i03*p.nb03 + i02*p.nb02 + i01*p.nb01 + i0;
    return ix;
}

void rope_yarn(const float theta_extrap, const uint i0, out float cos_theta, out float sin_theta, rope_params p) {
    rope_yarn_rotation(theta_extrap, i0, p.freq_scale, p.ext_factor, p.attn_factor, p.corr_dims[0], p.corr_dims[1],
                       p.is_back != 0, cos_theta, sin_theta);
}

void rope_norm(const uint i0, const uint i1, const uint i2, const uint i3, rope_params p) {
    if (i0 >= p.ne00) {
        return;
    }

    const uint idst = i0 + i1 * p.nb11 + i2 * p.nb12 + i3 * p.nb13;
    const uint ix = rope_a_coord(i0, i1, i2, i3, p);

    if (i0 < p.n_offs || i0 >= p.n_offs + p.n_dims) {
        store_result(idst + 0, A_TO_FLOAT(rope_data_a[ix + 0]));
        if (i0 + 1 < p.ne00) { // the last element of an odd-length row has no partner
            store_result(idst + 1, A_TO_FLOAT(rope_data_a[ix + 1]));
        }

        return;
    }

    const uint iw = i0 - p.n_offs; // relative idx

    const float theta_base = rope_data_pos[p.pos_offset + i2] * pow(p.theta_scale, iw/2.0f);

    const float freq_factor = p.has_ff != 0 ? rope_data_ff[p.ff_offset + iw/2] : 1.0f;

    float cos_theta, sin_theta;
    rope_yarn(theta_base / freq_factor, iw, cos_theta, sin_theta, p);

    const float x0 = A_TO_FLOAT(rope_data_a[ix + 0]);
    const float x1 = A_TO_FLOAT(rope_data_a[ix + 1]);

    store_result(idst + 0, x0*cos_theta - x1*sin_theta);
    store_result(idst + 1, x0*sin_theta + x1*cos_theta);
}

void rope_neox(const uint i0, const uint i1, const uint i2, const uint i3, rope_params p) {
    if (i0 >= p.ne00) {
        return;
    }

    const uint idst = i0/2 + i1 * p.nb11 + i2 * p.nb12 + i3 * p.nb13;
    const uint ix = rope_a_coord(i0/2, i1, i2, i3, p);

    if (i0 < p.n_offs || i0 >= p.n_offs + p.n_dims) {
        store_result(idst + i0/2 + 0, A_TO_FLOAT(rope_data_a[ix + i0/2 + 0]));
        if (i0 + 1 < p.ne00) { // the last element of an odd-length row has no partner
            store_result(idst + i0/2 + 1, A_TO_FLOAT(rope_data_a[ix + i0/2 + 1]));
        }

        return;
    }

    const uint iw = i0 - p.n_offs; // relative idx

    const float theta_base = rope_data_pos[p.pos_offset + i2] * pow(p.theta_scale, iw/2.0f);

    const float freq_factor = p.has_ff != 0 ? rope_data_ff[p.ff_offset + iw/2] : 1.0f;

    float cos_theta, sin_theta;
    rope_yarn(theta_base / freq_factor, iw, cos_theta, sin_theta, p);

    // idst/ix point at channel i0/2; the first channel of the rotated pair is p.n_offs + iw/2 = i0/2 + p.n_offs/2
    const float x0 = A_TO_FLOAT(rope_data_a[ix + p.n_offs/2 + 0]);
    const float x1 = A_TO_FLOAT(rope_data_a[ix + p.n_offs/2 + p.n_dims/2]);

    store_result(idst + p.n_offs/2 + 0, x0*cos_theta - x1*sin_theta);
    store_result(idst + p.n_offs/2 + p.n_dims/2, x0*sin_theta + x1*cos_theta);
}


void rope_multi(const uint i0, const uint i1, const uint i2, const uint i3, rope_params p) {
    if (i0 >= p.ne00) {
        return;
    }

    const uint idst = i0/2 + i1 * p.nb11 + i2 * p.nb12 + i3 * p.nb13;
    const uint ix = rope_a_coord(i0/2, i1, i2, i3, p);

    if (i0 < p.n_offs || i0 >= p.n_offs + p.n_dims) {
        store_result(idst + i0/2 + 0, A_TO_FLOAT(rope_data_a[ix + i0/2 + 0]));
        if (i0 + 1 < p.ne00) { // the last element of an odd-length row has no partner
            store_result(idst + i0/2 + 1, A_TO_FLOAT(rope_data_a[ix + i0/2 + 1]));
        }

        return;
    }

    const uint iw = i0 - p.n_offs; // relative idx

    const int sect_dims = p.sections[0] + p.sections[1] + p.sections[2] + p.sections[3];
    const int sec_w = p.sections[1] + p.sections[0];
    const uint sector = (iw / 2) % sect_dims;

    float theta_base = 0.0;
    if (p.is_imrope != 0) {
        if (sector % 3 == 1 && sector < 3 * p.sections[1]) {
            theta_base = rope_data_pos[p.pos_offset + i2 + p.ne02 * 1]*pow(p.theta_scale, iw/2.0f);
        } else if (sector % 3 == 2 && sector < 3 * p.sections[2]) {
            theta_base = rope_data_pos[p.pos_offset + i2 + p.ne02 * 2]*pow(p.theta_scale, iw/2.0f);
        } else if (sector % 3 == 0 && sector < 3 * p.sections[0]) {
            theta_base = rope_data_pos[p.pos_offset + i2]*pow(p.theta_scale, iw/2.0f);
        } else {
            theta_base = rope_data_pos[p.pos_offset + i2 + p.ne02 * 3]*pow(p.theta_scale, iw/2.0f);
        }
    } else {
        if (sector < p.sections[0]) {
            theta_base = rope_data_pos[p.pos_offset + i2]*pow(p.theta_scale, iw/2.0f);
        }
        else if (sector >= p.sections[0] && sector < sec_w) {
            theta_base = rope_data_pos[p.pos_offset + i2 + p.ne02 * 1]*pow(p.theta_scale, iw/2.0f);
        }
        else if (sector >= sec_w && sector < sec_w + p.sections[2]) {
            theta_base = rope_data_pos[p.pos_offset + i2 + p.ne02 * 2]*pow(p.theta_scale, iw/2.0f);
        }
        else if (sector >= sec_w + p.sections[2]) {
            theta_base = rope_data_pos[p.pos_offset + i2 + p.ne02 * 3]*pow(p.theta_scale, iw/2.0f);
        }
    }

    const float freq_factor = p.has_ff != 0 ? rope_data_ff[p.ff_offset + iw/2] : 1.0f;

    float cos_theta, sin_theta;
    rope_yarn(theta_base / freq_factor, iw, cos_theta, sin_theta, p);

    // idst/ix point at channel i0/2; the first channel of the rotated pair is p.n_offs + iw/2 = i0/2 + p.n_offs/2
    const float x0 = A_TO_FLOAT(rope_data_a[ix + p.n_offs/2 + 0]);
    const float x1 = A_TO_FLOAT(rope_data_a[ix + p.n_offs/2 + p.n_dims/2]);

    store_result(idst + p.n_offs/2 + 0, x0*cos_theta - x1*sin_theta);
    store_result(idst + p.n_offs/2 + p.n_dims/2, x0*sin_theta + x1*cos_theta);
}

void rope_vision(const uint i0, const uint i1, const uint i2, const uint i3, rope_params p) {
    if (i0 >= p.ne00) {
        return;
    }

    const uint idst = i0/2 + i1 * p.nb11 + i2 * p.nb12 + i3 * p.nb13;
    const uint ix = rope_a_coord(i0/2, i1, i2, i3, p);

    const int sect_dims = p.sections[0] + p.sections[1];
    const int sec_w = p.sections[1] + p.sections[0];
    const uint sector = (i0 / 2) % sect_dims;

    float theta_base = 0.0;
    if (sector < p.sections[0]) {
        const uint p0 = sector;
        theta_base = rope_data_pos[p.pos_offset + i2]*pow(p.theta_scale, p0);
    }
    else if (sector >= p.sections[0] && sector < sec_w) {
        const uint p0 = sector - p.sections[0];
        theta_base = rope_data_pos[p.pos_offset + i2 + p.ne02]*pow(p.theta_scale, p0);
    }

    const float freq_factor = p.has_ff != 0 ? rope_data_ff[p.ff_offset + i0/2] : 1.0f;

    float cos_theta, sin_theta;
    rope_yarn(theta_base / freq_factor, i0, cos_theta, sin_theta, p);

    const float x0 = A_TO_FLOAT(rope_data_a[ix + 0]);
    const float x1 = A_TO_FLOAT(rope_data_a[ix + p.n_dims]);

    store_result(idst + 0, x0*cos_theta - x1*sin_theta);
    store_result(idst + p.n_dims, x0*sin_theta + x1*cos_theta);
}

