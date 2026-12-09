// Windows access to the model file for the restore of released host weights; see ggml-openvino-file.h.
// Windows needs its own versions of these functions because
//   - the model file is known by the NT device path of its mapping (\\?\GLOBALROOT\Device\...), which only
//     CreateFileW opens;
//   - the identity check (ggml_openvino_file_identity) works on a HANDLE, as when the mapping was found;
//   - there is no pread: ReadFile with an OVERLAPPED offset reads at a position without a shared file pointer.

#ifdef _WIN32

#    include "ggml-openvino-file.h"

#    define WIN32_LEAN_AND_MEAN
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>

#    include <algorithm>

const ggml_openvino_file ggml_openvino_no_file = INVALID_HANDLE_VALUE;

ggml_openvino_file ggml_openvino_file_open(const std::string & path) {
    const int n = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), static_cast<int>(path.size()), nullptr, 0);
    if (n <= 0) {
        return ggml_openvino_no_file;
    }
    std::wstring wpath(n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, path.c_str(), static_cast<int>(path.size()), wpath.data(), n);
    // share everything, so the open does not conflict with how the loader or other programs hold the file
    return CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                       OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
}

void ggml_openvino_file_close(ggml_openvino_file file) {
    CloseHandle(file);
}

bool ggml_openvino_file_read(ggml_openvino_file file, uint64_t offset, uint8_t * dst, size_t size) {
    while (size > 0) {
        OVERLAPPED at = {};
        at.Offset     = static_cast<DWORD>(offset);
        at.OffsetHigh = static_cast<DWORD>(offset >> 32);
        DWORD n       = 0;
        // ReadFile takes a DWORD size
        if (!ReadFile(file, dst, static_cast<DWORD>(std::min<size_t>(size, 1u << 30)), &n, &at) || n == 0) {
            return false;
        }
        dst += n;
        offset += n;
        size -= n;
    }
    return true;
}

std::string ggml_openvino_file_error() {
    return "error " + std::to_string(GetLastError());
}

#endif  // _WIN32
