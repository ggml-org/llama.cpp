// Linux access to the model file for the restore of released host weights; see ggml-openvino-file.h.

#ifdef __linux__

#    include "ggml-openvino-file.h"

#    include <fcntl.h>
#    include <unistd.h>

#    include <cerrno>
#    include <cstring>

const ggml_openvino_file ggml_openvino_no_file = -1;

ggml_openvino_file ggml_openvino_file_open(const std::string & path) {
    return open(path.c_str(), O_RDONLY | O_CLOEXEC);
}

void ggml_openvino_file_close(ggml_openvino_file fd) {
    close(fd);
}

bool ggml_openvino_file_read(ggml_openvino_file fd, uint64_t offset, uint8_t * dst, size_t size) {
    while (size > 0) {
        const ssize_t n = pread(fd, dst, size, (off_t) offset);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) {
                continue;
            }
            return false;
        }
        dst += n;
        offset += (uint64_t) n;
        size -= (size_t) n;
    }
    return true;
}

std::string ggml_openvino_file_error() {
    return strerror(errno);
}

#endif  // __linux__
