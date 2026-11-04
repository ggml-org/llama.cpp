#include <cstdio>
#include <cstdlib>
#include <cstring>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

int main(int argc, char ** argv) {
    const char * input = "";
    int max_frames = 0;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-show_entries") == 0) {
            fputs("width=2\nheight=2\nr_frame_rate=2/1\nnb_frames=5\nversion=6.1\n", stdout);
            return 0;
        }
        if (i + 1 < argc && strcmp(argv[i], "-i") == 0) {
            input = argv[++i];
        } else if (i + 1 < argc && strcmp(argv[i], "-frames:v") == 0) {
            max_frames = atoi(argv[++i]);
        }
    }

#ifdef _WIN32
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    const unsigned char frame[12] = {};
    if (strcmp(input, "empty") == 0) {
        return 0;
    }
    if (strcmp(input, "partial") == 0) {
        fwrite(frame, 1, sizeof(frame) / 2, stdout);
        return 0;
    }
    if (strcmp(input, "stderr") == 0) {
        char bytes[4096] = {};
        for (int i = 0; i < 256; ++i) {
            fwrite(bytes, 1, sizeof(bytes), stderr);
        }
    }
    int frames = 1;
    if (strncmp(input, "indexed-", 8) == 0) {
        frames = max_frames > 0 ? max_frames : 20;
        if (strcmp(input, "indexed-short") == 0) {
            --frames;
        } else if (strcmp(input, "indexed-extra") == 0) {
            ++frames;
        }
    }
    for (int i = 0; i < frames; ++i) {
        fwrite(frame, 1, sizeof(frame), stdout);
    }
    if (strcmp(input, "cancel") == 0) {
        fflush(stdout);
        getchar();
    }
    return strcmp(input, "nonzero") == 0 || strcmp(input, "indexed-nonzero") == 0 ||
           strcmp(input, "custom-nonzero") == 0 ? 7 : 0;
}
