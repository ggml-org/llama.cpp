#ifndef HTP_MATMUL_HVX_H
#define HTP_MATMUL_HVX_H

#include "matmul-internal.h"

int hvx_mm_matmul(struct htp_ops_context * octx);
int hvx_mm_smallk_matmul(struct htp_ops_context * octx);
int hvx_mm_matmul_nx(struct htp_ops_context * octx);
int hvx_mm_matmul_id(struct htp_ops_context * octx, const struct htp_mmid_mapping * map);
int hvx_mm_matmul_id_nx(struct htp_ops_context * octx, const struct htp_mmid_mapping * map);

#endif // HTP_MATMUL_HVX_H
