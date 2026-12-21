#ifndef WUFFS_IMAGE_H
#define WUFFS_IMAGE_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

int wuffs_image_info_from_memory(const unsigned char * buffer, size_t len, int * x, int * y);

unsigned char * wuffs_image_load_rgb_from_memory(const unsigned char * buffer, size_t len, int * x, int * y);

void wuffs_image_free(void * data);

#ifdef __cplusplus
}
#endif

#endif // WUFFS_IMAGE_H
