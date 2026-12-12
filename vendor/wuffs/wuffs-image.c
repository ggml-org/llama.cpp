#include "wuffs-image.h"

#include <limits.h>
#include <stddef.h>

extern int stbi_info_from_memory(const unsigned char * buffer, int len, int * x, int * y, int * components);
extern unsigned char * stbi_load_from_memory(const unsigned char * buffer, int len, int * x, int * y,
                                             int * channels_in_file, int desired_channels);
extern void stbi_image_free(void * data);

int wuffs_image_info_from_memory(const unsigned char * buffer, size_t len, int * x, int * y) {
    if (len > INT_MAX) {
        return 0;
    }
    return stbi_info_from_memory(buffer, (int) len, x, y, NULL);
}

unsigned char * wuffs_image_load_rgb_from_memory(const unsigned char * buffer, size_t len, int * x, int * y) {
    if (len > INT_MAX) {
        return NULL;
    }
    // Wuffs premultiplies alpha when converting to RGB. Keep STB's behavior of dropping alpha.
    unsigned char * data = stbi_load_from_memory(buffer, (int) len, x, y, NULL, 4);
    if (!data) {
        return NULL;
    }

    const size_t n_pixels = (size_t) *x * (size_t) *y;
    for (size_t i = 0; i < n_pixels; i++) {
        data[3 * i + 0] = data[4 * i + 0];
        data[3 * i + 1] = data[4 * i + 1];
        data[3 * i + 2] = data[4 * i + 2];
    }
    return data;
}

void wuffs_image_free(void * data) {
    stbi_image_free(data);
}
