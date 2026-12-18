#pragma once

// Internal video decoder adapter. This header is not installed.
#include "mtmd-helper.h"

// The built-in decoder's richer status stays outside the public decoder callback API.
const mtmd_helper_video_decoder * mtmd_helper_video_decoder_ffmpeg();
enum class mtmd_helper_video_frame_result { frame, eof, error };
bool mtmd_helper_video_start_ffmpeg(void * state, uint32_t width, uint32_t height, float fps, uint32_t max_frames);
mtmd_helper_video_frame_result mtmd_helper_video_read_ffmpeg(void * state, unsigned char * rgb,
                                                            uint32_t width, uint32_t height);
bool mtmd_helper_video_finish_ffmpeg(void * state);

struct mtmd_helper_video : mtmd_helper_video_seq {
    mtmd_helper_video_decoder dec   = {};
    void *                    state = nullptr;
#ifdef MTMD_VIDEO
    bool builtin_ffmpeg = false;
    bool decoder_error = false;
    int32_t terminal_status = 0;
#endif

    ~mtmd_helper_video() override;
    bool read_raw_frame() override;
    bool skip_raw_frame() override;
    bool start(const mtmd_helper_video_stream_info & src, float fps);
    int32_t read_next_with_status(mtmd_bitmap ** out_bitmap, char ** out_text);
    void load_soundtrack(const mtmd_context * mctx);

private:
    bool read_decoder_frame(unsigned char * rgb);
};
