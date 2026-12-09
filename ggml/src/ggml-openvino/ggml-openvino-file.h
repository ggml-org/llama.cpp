#pragma once

// Access to the model file for writing released host weights again (GGML_OPENVINO_RELEASE_WEIGHTS): the restore in
// ggml-openvino.cpp reopens the file a weight was loaded from, checks that it is unchanged and reads the weight's
// bytes again. Implemented in ggml-openvino-file-linux.cpp and ggml-openvino-file-win32.cpp.

#include <cstddef>
#include <cstdint>
#include <string>

#ifdef _WIN32
using ggml_openvino_file = void *;  // HANDLE
#else
using ggml_openvino_file = int;  // file descriptor
#endif

// the value of a file that is not open
extern const ggml_openvino_file ggml_openvino_no_file;

// |path| is UTF-8 on Windows, as ggml_openvino_find_source_mapping stores it
ggml_openvino_file ggml_openvino_file_open(const std::string & path);

void ggml_openvino_file_close(ggml_openvino_file file);

// Reads exactly |size| bytes at |offset| without moving a shared file position; false on an error or at the end of
// the file.
bool ggml_openvino_file_read(ggml_openvino_file file, uint64_t offset, uint8_t * dst, size_t size);

// The error of the last failed call, for a log message.
std::string ggml_openvino_file_error();
