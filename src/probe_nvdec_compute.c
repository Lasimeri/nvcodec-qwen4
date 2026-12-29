#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <dlfcn.h>

#include "ffnvcodec/dynlink_cuda.h"
#include "ffnvcodec/dynlink_cuviddec.h"
#include "ffnvcodec/dynlink_nvcuvid.h"
#include "ffnvcodec/nvEncodeAPI.h"

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* --- Dynamic CUDA / CUVID / NVENC function pointers --- */
typedef CUresult (*p_cuInit)(unsigned int);
typedef CUresult (*p_cuDeviceGet)(CUdevice *, int);
typedef CUresult (*p_cuCtxCreate_v2)(CUcontext *, unsigned int, CUdevice);
typedef CUresult (*p_cuCtxDestroy_v2)(CUcontext);
typedef CUresult (*p_cuMemAllocPitch_v2)(CUdeviceptr *, size_t *, size_t, size_t, unsigned int);
typedef CUresult (*p_cuMemFree_v2)(CUdeviceptr);
typedef CUresult (*p_cuMemcpy2D_v2)(const CUDA_MEMCPY2D *);
typedef CUresult (*p_cuCtxSynchronize)(void);

typedef CUresult (*p_cuvidCreateVideoParser)(CUvideoparser *, CUVIDPARSERPARAMS *);
typedef CUresult (*p_cuvidParseVideoData)(CUvideoparser, CUVIDSOURCEDATAPACKET *);
typedef CUresult (*p_cuvidDestroyVideoParser)(CUvideoparser);
typedef CUresult (*p_cuvidCreateDecoder)(CUvideodecoder *, CUVIDDECODECREATEINFO *);
typedef CUresult (*p_cuvidDecodePicture)(CUvideodecoder, CUVIDPICPARAMS *);
typedef CUresult (*p_cuvidMapVideoFrame64)(CUvideodecoder, int, unsigned long long *, unsigned int *, CUVIDPROCPARAMS *);
typedef CUresult (*p_cuvidUnmapVideoFrame64)(CUvideodecoder, unsigned long long);
typedef CUresult (*p_cuvidDestroyDecoder)(CUvideodecoder);

typedef NVENCSTATUS (*p_NvEncodeAPICreateInstance)(NV_ENCODE_API_FUNCTION_LIST *);

static p_cuMemcpy2D_v2 g_cuMemcpy2D;
static p_cuvidCreateDecoder g_cuvidCreateDecoder;
static p_cuvidDecodePicture g_cuvidDecodePicture;
static p_cuvidMapVideoFrame64 g_cuvidMapVideoFrame64;
static p_cuvidUnmapVideoFrame64 g_cuvidUnmapVideoFrame64;
static p_cuvidDestroyDecoder g_cuvidDestroyDecoder;

/* --- Minimal H.264 Annex-B RBSP Bitstream Writer --- */
typedef struct {
    uint8_t *buf;
    size_t cap;
    size_t len;
    uint32_t bitbuf;
    int bitcnt;
} BitWriter;

static void bw_init(BitWriter *bw, size_t cap) {
    bw->buf = malloc(cap);
    bw->cap = cap;
    bw->len = 0;
    bw->bitbuf = 0;
    bw->bitcnt = 0;
}

static void bw_ensure(BitWriter *bw, size_t extra) {
    if (bw->len + extra + 16 > bw->cap) {
        bw->cap = (bw->cap + extra + 1024) * 2;
        bw->buf = realloc(bw->buf, bw->cap);
    }
}

static void bw_put_bits(BitWriter *bw, uint32_t val, int n) {
    for (int i = n - 1; i >= 0; i--) {
        bw->bitbuf = (bw->bitbuf << 1) | ((val >> i) & 1u);
        bw->bitcnt++;
        if (bw->bitcnt == 8) {
            bw_ensure(bw, 1);
            bw->buf[bw->len++] = (uint8_t)(bw->bitbuf & 0xffu);
            bw->bitbuf = 0;
            bw->bitcnt = 0;
        }
    }
}

static void bw_put_ue(BitWriter *bw, uint32_t v) {
    uint32_t code = v + 1;
    int bits = 0;
    for (uint32_t t = code; t > 1; t >>= 1) bits++;
    bw_put_bits(bw, 0, bits);
    bw_put_bits(bw, code, bits + 1);
}

static void bw_put_se(BitWriter *bw, int32_t v) {
    uint32_t u = (v <= 0) ? (uint32_t)(-2 * v) : (uint32_t)(2 * v - 1);
    bw_put_ue(bw, u);
}

static void bw_align_zero(BitWriter *bw) {
    if (bw->bitcnt > 0) bw_put_bits(bw, 0, 8 - bw->bitcnt);
}

static void bw_rbsp_trailing(BitWriter *bw) {
    bw_put_bits(bw, 1, 1);
    bw_align_zero(bw);
}

/* Append Annex-B NAL unit with emulation prevention (00 00 00/01/02/03 -> 00 00 03 xx) */
static void append_nal(uint8_t **out, size_t *out_len, size_t *out_cap, uint8_t nal_hdr, const uint8_t *rbsp, size_t rbsp_len) {
    size_t need = *out_len + 5 + rbsp_len * 2;
    if (need > *out_cap) {
        *out_cap = need * 2;
        *out = realloc(*out, *out_cap);
    }
    uint8_t *p = *out + *out_len;
    *p++ = 0x00; *p++ = 0x00; *p++ = 0x00; *p++ = 0x01;
    *p++ = nal_hdr;
    int zeros = 0;
    for (size_t i = 0; i < rbsp_len; i++) {
        uint8_t b = rbsp[i];
        if (zeros == 2 && b <= 3) {
            *p++ = 0x03;
            zeros = 0;
        }
        *p++ = b;
        zeros = (b == 0) ? (zeros + 1) : 0;
    }
    *out_len = (size_t)(p - *out);
}

/* Build 1080p (1920x1080, 120x68 MBs, crop bottom 8px) H.264 Main Profile SPS */
static void emit_sps_1080p(uint8_t **out, size_t *len, size_t *cap) {
    BitWriter bw; bw_init(&bw, 256);
    bw_put_bits(&bw, 77, 8);   /* profile_idc = 77 (Main) */
    bw_put_bits(&bw, 0, 8);    /* constraint flags */
    bw_put_bits(&bw, 42, 8);   /* level_idc = 42 (4.2) */
    bw_put_ue(&bw, 0);         /* seq_parameter_set_id */
    bw_put_ue(&bw, 4);         /* log2_max_frame_num_minus4 => max 256 */
    bw_put_ue(&bw, 0);         /* pic_order_cnt_type = 0 */
    bw_put_ue(&bw, 4);         /* log2_max_pic_order_cnt_lsb_minus4 */
    bw_put_ue(&bw, 4);         /* max_num_ref_frames = 4 */
    bw_put_bits(&bw, 0, 1);    /* gaps_in_frame_num_value_allowed_flag */
    bw_put_ue(&bw, 119);       /* pic_width_in_mbs_minus1 = 120 - 1 */
    bw_put_ue(&bw, 67);        /* pic_height_in_map_units_minus1 = 68 - 1 */
    bw_put_bits(&bw, 1, 1);    /* frame_mbs_only_flag = 1 */
    bw_put_bits(&bw, 1, 1);    /* direct_8x8_inference_flag = 1 */
    bw_put_bits(&bw, 1, 1);    /* frame_cropping_flag = 1 */
    bw_put_ue(&bw, 0);         /* left */
    bw_put_ue(&bw, 0);         /* right */
    bw_put_ue(&bw, 0);         /* top */
    bw_put_ue(&bw, 4);         /* bottom = 4 * 2 = 8 px (1088 -> 1080) */
    bw_put_bits(&bw, 1, 1);    /* vui_parameters_present_flag = 1 (set max_num_reorder_frames=0 for zero-delay!) */
    bw_put_bits(&bw, 0, 1);    /* aspect_ratio_info_present_flag */
    bw_put_bits(&bw, 0, 1);    /* overscan_info_present_flag */
    bw_put_bits(&bw, 0, 1);    /* video_signal_type_present_flag */
    bw_put_bits(&bw, 0, 1);    /* chroma_loc_info_present_flag */
    bw_put_bits(&bw, 0, 1);    /* timing_info_present_flag */
    bw_put_bits(&bw, 0, 1);    /* nal_hrd_parameters_present_flag */
    bw_put_bits(&bw, 0, 1);    /* vcl_hrd_parameters_present_flag */
    bw_put_bits(&bw, 0, 1);    /* pic_struct_present_flag */
    bw_put_bits(&bw, 1, 1);    /* bitstream_restriction_flag = 1 */
    bw_put_bits(&bw, 1, 1);    /* motion_vectors_over_pic_boundaries_flag */
    bw_put_ue(&bw, 0);         /* max_bytes_per_pic_denom */
    bw_put_ue(&bw, 0);         /* max_bits_per_mb_denom */
    bw_put_ue(&bw, 10);        /* log2_max_mv_length_horizontal */
    bw_put_ue(&bw, 10);        /* log2_max_mv_length_vertical */
    bw_put_ue(&bw, 0);         /* max_num_reorder_frames = 0 (immediate output!) */
    bw_put_ue(&bw, 4);         /* max_dec_frame_buffering = 4 */
    bw_rbsp_trailing(&bw);
    append_nal(out, len, cap, 0x67, bw.buf, bw.len);
    free(bw.buf);
}

/* Build PPS with weighted_pred_flag=1, weighted_bipred_idc=1 (explicit), deblocking_filter_control_present_flag=1 */
static void emit_pps(uint8_t **out, size_t *len, size_t *cap) {
    BitWriter bw; bw_init(&bw, 128);
    bw_put_ue(&bw, 0);         /* pic_parameter_set_id */
    bw_put_ue(&bw, 0);         /* seq_parameter_set_id */
    bw_put_bits(&bw, 0, 1);    /* entropy_coding_mode_flag = 0 (CAVLC) */
    bw_put_bits(&bw, 0, 1);    /* bottom_field_pic_order_in_frame_present_flag */
    bw_put_ue(&bw, 0);         /* num_slice_groups_minus1 */
    bw_put_ue(&bw, 1);         /* num_ref_idx_l0_default_active_minus1 = 1 (2 refs) */
    bw_put_ue(&bw, 1);         /* num_ref_idx_l1_default_active_minus1 = 1 (2 refs) */
    bw_put_bits(&bw, 1, 1);    /* weighted_pred_flag = 1 */
    bw_put_bits(&bw, 1, 2);    /* weighted_bipred_idc = 1 (EXPLICIT!) */
    bw_put_se(&bw, 0);         /* pic_init_qp_minus26 */
    bw_put_se(&bw, 0);         /* pic_init_qs_minus26 */
    bw_put_se(&bw, 0);         /* chroma_qp_index_offset */
    bw_put_bits(&bw, 1, 1);    /* deblocking_filter_control_present_flag = 1 */
    bw_put_bits(&bw, 0, 1);    /* constrained_intra_pred_flag */
    bw_put_bits(&bw, 0, 1);    /* redundant_pic_cnt_present_flag */
    bw_rbsp_trailing(&bw);
    append_nal(out, len, cap, 0x68, bw.buf, bw.len);
    free(bw.buf);
}

/* Emit lossless 1080p I_PCM frame (reference frame: IDR if is_idr=1, else non-IDR I ref) */
static void emit_ipcm_frame(uint8_t **out, size_t *len, size_t *cap,
                            const uint8_t *yplane, const uint8_t *cbplane, const uint8_t *crplane,
                            int is_idr, int frame_num, int poc_lsb) {
    BitWriter bw; bw_init(&bw, 3500000);
    bw_put_ue(&bw, 0);                       /* first_mb_in_slice */
    bw_put_ue(&bw, 7);                       /* slice_type = 7 (all I) */
    bw_put_ue(&bw, 0);                       /* pic_parameter_set_id */
    bw_put_bits(&bw, (uint32_t)frame_num, 8);/* frame_num (log2_max_frame_num = 8) */
    if (is_idr) bw_put_ue(&bw, 0);           /* idr_pic_id */
    bw_put_bits(&bw, (uint32_t)poc_lsb, 8);  /* pic_order_cnt_lsb (8 bits) */
    /* dec_ref_pic_marking */
    if (is_idr) {
        bw_put_bits(&bw, 0, 1);              /* no_output_of_prior_pics_flag */
        bw_put_bits(&bw, 0, 1);              /* long_term_reference_flag */
    } else {
        bw_put_bits(&bw, 0, 1);              /* adaptive_ref_pic_marking_mode_flag */
    }
    bw_put_se(&bw, 0);                       /* slice_qp_delta */
    bw_put_ue(&bw, 1);                       /* disable_deblocking_filter_idc = 1 (OFF!) */

    const int W = 1920, H = 1080, MBW = 120, MBH = 68;
    for (int mby = 0; mby < MBH; mby++) {
        for (int mbx = 0; mbx < MBW; mbx++) {
            bw_put_ue(&bw, 25);              /* mb_type = 25 (I_PCM) */
            bw_align_zero(&bw);
            bw_ensure(&bw, 384);
            for (int y = 0; y < 16; y++) {
                int py = mby * 16 + y;
                if (py >= H) py = H - 1;
                memcpy(bw.buf + bw.len, yplane + (size_t)py * W + mbx * 16, 16);
                bw.len += 16;
            }
            for (int y = 0; y < 8; y++) {
                int cy = mby * 8 + y;
                if (cy >= H / 2) cy = H / 2 - 1;
                memcpy(bw.buf + bw.len, cbplane + (size_t)cy * (W / 2) + mbx * 8, 8);
                bw.len += 8;
            }
            for (int y = 0; y < 8; y++) {
                int cy = mby * 8 + y;
                if (cy >= H / 2) cy = H / 2 - 1;
                memcpy(bw.buf + bw.len, crplane + (size_t)cy * (W / 2) + mbx * 8, 8);
                bw.len += 8;
            }
        }
    }
    bw_rbsp_trailing(&bw);
    append_nal(out, len, cap, is_idr ? 0x65 : 0x61, bw.buf, bw.len);
    free(bw.buf);
}

/* Emit non-reference 1080p P-slice with explicit weighted prediction:
   Out = Clip(((w0 * R0 + round) >> L) + o0) across all 8,160 MBs (P_L0_16x16, CBP=0, mv=(0,0), deblock OFF)! */
static void emit_p_weighted_frame(uint8_t **out, size_t *len, size_t *cap,
                                  int frame_num, int poc_lsb, int log2_wd, int w0, int o0) {
    BitWriter bw; bw_init(&bw, 65536);
    bw_put_ue(&bw, 0);                       /* first_mb_in_slice */
    bw_put_ue(&bw, 5);                       /* slice_type = 5 (all P) */
    bw_put_ue(&bw, 0);                       /* pic_parameter_set_id */
    bw_put_bits(&bw, (uint32_t)frame_num, 8);/* frame_num */
    bw_put_bits(&bw, (uint32_t)poc_lsb, 8);  /* pic_order_cnt_lsb */
    bw_put_bits(&bw, 1, 1);                  /* num_ref_idx_active_override_flag = 1 */
    bw_put_ue(&bw, 0);                       /* num_ref_idx_l0_active_minus1 = 0 (1 ref: R_most_recent) */
    bw_put_bits(&bw, 0, 1);                  /* ref_pic_list_modification_flag_l0 = 0 */
    /* pred_weight_table */
    bw_put_ue(&bw, (uint32_t)log2_wd);       /* luma_log2_weight_denom */
    bw_put_ue(&bw, 0);                       /* chroma_log2_weight_denom */
    bw_put_bits(&bw, 1, 1);                  /* luma_weight_l0_flag[0] = 1 */
    bw_put_se(&bw, w0);                      /* luma_weight_l0[0] */
    bw_put_se(&bw, o0);                      /* luma_offset_l0[0] */
    bw_put_bits(&bw, 0, 1);                  /* chroma_weight_l0_flag[0] = 0 */
    /* nal_ref_idc == 0 => NO dec_ref_pic_marking! */
    bw_put_se(&bw, 0);                       /* slice_qp_delta */
    bw_put_ue(&bw, 1);                       /* disable_deblocking_filter_idc = 1 (OFF!) */

    const int NMBS = 120 * 68;
    for (int mb = 0; mb < NMBS; mb++) {
        bw_put_ue(&bw, 0);                   /* mb_skip_run = 0 */
        bw_put_ue(&bw, 0);                   /* mb_type = 0 (P_L0_16x16) */
        /* num_ref_idx_l0_active_minus1 == 0 => no ref_idx_l0 syntax! */
        bw_put_se(&bw, 0);                   /* mvd_l0 x = 0 */
        bw_put_se(&bw, 0);                   /* mvd_l0 y = 0 */
        bw_put_ue(&bw, 0);                   /* coded_block_pattern = 0 (me(v) codeNum 0 -> cbp=0 for Inter!) */
    }
    bw_rbsp_trailing(&bw);
    append_nal(out, len, cap, 0x01, bw.buf, bw.len); /* nal_ref_idc=0 (non-ref), nal_unit_type=1 */
    free(bw.buf);
}

/* Emit non-reference 1080p B-slice with explicit weighted BI-prediction over 2 refs in L0 & L1!
   Note: with 2 refs in DPB (R0 at poc=0, R1 at poc=2) and current B-slice at poc=4:
   For B-slice with reorder_frames=0, both refs have POC < current POC (4):
   RefPicList0 default order: [R1(poc=2), R0(poc=0)]
   RefPicList1 default order: [R1(poc=2), R0(poc=0)]
   We use ref_pic_list_modification on L1 to put R0(poc=0, frame_num=0) at L1[0],
   so L0[0] = R1 and L1[0] = R0!
   Then B_Bi_16x16 computes:
   Out = Clip(((w0 * R1 + w1 * R0 + (1 << L)) >> (L + 1)) + ((o0 + o1 + 1) >> 1))! */
static void emit_b_bipred_weighted_frame(uint8_t **out, size_t *len, size_t *cap,
                                         int frame_num, int poc_lsb, int log2_wd,
                                         int w_r1, int o_r1, int w_r0, int o_r0) {
    BitWriter bw; bw_init(&bw, 65536);
    bw_put_ue(&bw, 0);                       /* first_mb_in_slice */
    bw_put_ue(&bw, 6);                       /* slice_type = 6 (all B) */
    bw_put_ue(&bw, 0);                       /* pic_parameter_set_id */
    bw_put_bits(&bw, (uint32_t)frame_num, 8);/* frame_num (same as next ref: 2) */
    bw_put_bits(&bw, (uint32_t)poc_lsb, 8);  /* pic_order_cnt_lsb */
    bw_put_bits(&bw, 1, 1);                  /* direct_spatial_mv_pred_flag = 1 */
    bw_put_bits(&bw, 1, 1);                  /* num_ref_idx_active_override_flag = 1 */
    bw_put_ue(&bw, 0);                       /* num_ref_idx_l0_active_minus1 = 0 (1 entry: L0[0] = R1) */
    bw_put_ue(&bw, 0);                       /* num_ref_idx_l1_active_minus1 = 0 (1 entry: L1[0] = R0) */
    /* ref_pic_list_modification */
    bw_put_bits(&bw, 0, 1);                  /* ref_pic_list_modification_flag_l0 = 0 => L0[0] = R1 (frame_num=1) */
    bw_put_bits(&bw, 1, 1);                  /* ref_pic_list_modification_flag_l1 = 1 */
    bw_put_ue(&bw, 0);                       /* modification_of_pic_nums_idc = 0 (subtract abs_diff_pic_num_minus1+1 from curr frame_num=2) */
    bw_put_ue(&bw, 1);                       /* abs_diff_pic_num_minus1 = 1 => diff = 2 => picNum = 2 - 2 = 0 (R0!) */
    bw_put_ue(&bw, 3);                       /* modification_of_pic_nums_idc = 3 (end) */
    /* pred_weight_table (B slice, weighted_bipred_idc == 1) */
    bw_put_ue(&bw, (uint32_t)log2_wd);       /* luma_log2_weight_denom */
    bw_put_ue(&bw, 0);                       /* chroma_log2_weight_denom */
    /* L0[0] (R1) */
    bw_put_bits(&bw, 1, 1);                  /* luma_weight_l0_flag[0] */
    bw_put_se(&bw, w_r1);                    /* luma_weight_l0[0] */
    bw_put_se(&bw, o_r1);                    /* luma_offset_l0[0] */
    bw_put_bits(&bw, 0, 1);                  /* chroma_weight_l0_flag[0] */
    /* L1[0] (R0) */
    bw_put_bits(&bw, 1, 1);                  /* luma_weight_l1_flag[0] */
    bw_put_se(&bw, w_r0);                    /* luma_weight_l1[0] */
    bw_put_se(&bw, o_r0);                    /* luma_offset_l1[0] */
    bw_put_bits(&bw, 0, 1);                  /* chroma_weight_l1_flag[0] */
    /* non-ref => no dec_ref_pic_marking */
    bw_put_se(&bw, 0);                       /* slice_qp_delta */
    bw_put_ue(&bw, 1);                       /* disable_deblocking_filter_idc = 1 (OFF!) */

    const int NMBS = 120 * 68;
    for (int mb = 0; mb < NMBS; mb++) {
        bw_put_ue(&bw, 0);                   /* mb_skip_run = 0 */
        bw_put_ue(&bw, 3);                   /* mb_type = 3 (B_Bi_16x16) */
        bw_put_se(&bw, 0);                   /* mvd_l0 x */
        bw_put_se(&bw, 0);                   /* mvd_l0 y */
        bw_put_se(&bw, 0);                   /* mvd_l1 x */
        bw_put_se(&bw, 0);                   /* mvd_l1 y */
        bw_put_ue(&bw, 0);                   /* cbp = 0 */
    }
    bw_rbsp_trailing(&bw);
    append_nal(out, len, cap, 0x01, bw.buf, bw.len);
    free(bw.buf);
}

/* --- CUVID Decoder Context --- */
typedef struct {
    CUvideodecoder dec;
    int width, height;
    int decoded_count;
    int displayed_count;
    int capture_frames;
    uint8_t *last_y;
    uint8_t **captured_y;
    int max_capture;
} DecCtx;

static int CUDAAPI on_sequence(void *ud, CUVIDEOFORMAT *fmt) {
    DecCtx *dc = (DecCtx *)ud;
    if (dc->dec) return 6;
    CUVIDDECODECREATEINFO ci;
    memset(&ci, 0, sizeof(ci));
    ci.ulWidth = fmt->coded_width;
    ci.ulHeight = fmt->coded_height;
    ci.ulNumDecodeSurfaces = 8;
    ci.CodecType = fmt->codec;
    ci.ChromaFormat = fmt->chroma_format;
    ci.ulCreationFlags = cudaVideoCreate_PreferCUVID;
    ci.bitDepthMinus8 = fmt->bit_depth_luma_minus8;
    ci.ulMaxWidth = fmt->coded_width;
    ci.ulMaxHeight = fmt->coded_height;
    ci.display_area.left = (short)fmt->display_area.left;
    ci.display_area.top = (short)fmt->display_area.top;
    ci.display_area.right = (short)fmt->display_area.right;
    ci.display_area.bottom = (short)fmt->display_area.bottom;
    ci.OutputFormat = cudaVideoSurfaceFormat_NV12;
    ci.DeinterlaceMode = cudaVideoDeinterlaceMode_Weave;
    ci.ulTargetWidth = (tcu_ulong)(fmt->display_area.right - fmt->display_area.left);
    ci.ulTargetHeight = (tcu_ulong)(fmt->display_area.bottom - fmt->display_area.top);
    ci.ulNumOutputSurfaces = 2;
    CUresult r = g_cuvidCreateDecoder(&dc->dec, &ci);
    if (r != CUDA_SUCCESS) {
        fprintf(stderr, "cuvidCreateDecoder failed: %d\n", (int)r);
        return 0;
    }
    dc->width = (int)ci.ulTargetWidth;
    dc->height = (int)ci.ulTargetHeight;
    return 8;
}

static int CUDAAPI on_decode(void *ud, CUVIDPICPARAMS *pp) {
    DecCtx *dc = (DecCtx *)ud;
    CUresult r = g_cuvidDecodePicture(dc->dec, pp);
    if (r != CUDA_SUCCESS) {
        fprintf(stderr, "cuvidDecodePicture failed: %d\n", (int)r);
        return 0;
    }
    dc->decoded_count++;
    return 1;
}

static int CUDAAPI on_display(void *ud, CUVIDPARSERDISPINFO *di) {
    DecCtx *dc = (DecCtx *)ud;
    unsigned long long dptr = 0;
    unsigned int pitch = 0;
    CUVIDPROCPARAMS pp;
    memset(&pp, 0, sizeof(pp));
    pp.progressive_frame = 1;
    CUresult r = g_cuvidMapVideoFrame64(dc->dec, di->picture_index, &dptr, &pitch, &pp);
    if (r != CUDA_SUCCESS) {
        fprintf(stderr, "cuvidMapVideoFrame64 failed: %d\n", (int)r);
        return 0;
    }
    if (dc->capture_frames && dc->displayed_count < dc->max_capture) {
        CUDA_MEMCPY2D cp = {0};
        cp.srcMemoryType = CU_MEMORYTYPE_DEVICE;
        cp.dstMemoryType = CU_MEMORYTYPE_HOST;
        cp.srcDevice = (CUdeviceptr)dptr;
        cp.srcPitch = pitch;
        cp.dstHost = dc->captured_y[dc->displayed_count];
        cp.dstPitch = (size_t)dc->width;
        cp.WidthInBytes = (size_t)dc->width;
        cp.Height = (size_t)dc->height;
        g_cuMemcpy2D(&cp);
    }
    g_cuvidUnmapVideoFrame64(dc->dec, dptr);
    dc->displayed_count++;
    return 1;
}

static inline int clip_u8(int v) { return v < 0 ? 0 : (v > 255 ? 255 : v); }

static uint32_t xorshift32(uint32_t *st) {
    uint32_t x = *st; x ^= x << 13; x ^= x >> 17; x ^= x << 5; return (*st = x);
}

int main(void) {
    void *libcuda = dlopen("libcuda.so.1", RTLD_LAZY);
    void *libcuvid = dlopen("libnvcuvid.so.1", RTLD_LAZY);
    void *libnvenc = dlopen("libnvidia-encode.so.1", RTLD_LAZY);

    p_cuInit fn_cuInit = (p_cuInit)dlsym(libcuda, "cuInit");
    p_cuDeviceGet fn_cuDeviceGet = (p_cuDeviceGet)dlsym(libcuda, "cuDeviceGet");
    p_cuCtxCreate_v2 fn_cuCtxCreate = (p_cuCtxCreate_v2)dlsym(libcuda, "cuCtxCreate_v2");
    p_cuCtxDestroy_v2 fn_cuCtxDestroy = (p_cuCtxDestroy_v2)dlsym(libcuda, "cuCtxDestroy_v2");
    p_cuMemAllocPitch_v2 fn_cuMemAllocPitch = (p_cuMemAllocPitch_v2)dlsym(libcuda, "cuMemAllocPitch_v2");
    p_cuMemFree_v2 fn_cuMemFree = (p_cuMemFree_v2)dlsym(libcuda, "cuMemFree_v2");
    g_cuMemcpy2D = (p_cuMemcpy2D_v2)dlsym(libcuda, "cuMemcpy2D_v2");
    p_cuCtxSynchronize fn_cuCtxSynchronize = (p_cuCtxSynchronize)dlsym(libcuda, "cuCtxSynchronize");

    p_cuvidCreateVideoParser fn_createParser = (p_cuvidCreateVideoParser)dlsym(libcuvid, "cuvidCreateVideoParser");
    p_cuvidParseVideoData fn_parseData = (p_cuvidParseVideoData)dlsym(libcuvid, "cuvidParseVideoData");
    p_cuvidDestroyVideoParser fn_destroyParser = (p_cuvidDestroyVideoParser)dlsym(libcuvid, "cuvidDestroyVideoParser");
    g_cuvidCreateDecoder = (p_cuvidCreateDecoder)dlsym(libcuvid, "cuvidCreateDecoder");
    g_cuvidDecodePicture = (p_cuvidDecodePicture)dlsym(libcuvid, "cuvidDecodePicture");
    g_cuvidMapVideoFrame64 = (p_cuvidMapVideoFrame64)dlsym(libcuvid, "cuvidMapVideoFrame64");
    g_cuvidUnmapVideoFrame64 = (p_cuvidUnmapVideoFrame64)dlsym(libcuvid, "cuvidUnmapVideoFrame64");
    g_cuvidDestroyDecoder = (p_cuvidDestroyDecoder)dlsym(libcuvid, "cuvidDestroyDecoder");
    p_NvEncodeAPICreateInstance fn_nvencCreate = (p_NvEncodeAPICreateInstance)dlsym(libnvenc, "NvEncodeAPICreateInstance");

    fn_cuInit(0);
    CUdevice dev = 0; CUcontext ctx = NULL;
    fn_cuDeviceGet(&dev, 0);
    fn_cuCtxCreate(&ctx, 0, dev);

    const int W = 1920, H = 1080;
    const size_t YSZ = (size_t)W * H;
    const size_t CSZ = (size_t)(W / 2) * (H / 2);

    uint8_t *r0_y = malloc(YSZ), *r1_y = malloc(YSZ);
    uint8_t *uv_zero = malloc(CSZ);
    memset(uv_zero, 128, CSZ);
    uint32_t rng = 0x55AA1234u;
    for (size_t i = 0; i < YSZ; i++) {
        r0_y[i] = (uint8_t)(xorshift32(&rng) & 0xffu);
        r1_y[i] = (uint8_t)(xorshift32(&rng) & 0xffu);
    }

    /* === TEST 1: 1080p H.264 NVDEC EXPLICIT WEIGHTED PREDICTION (P-SLICE + B-SLICE) === */
    printf("=== 1. 1080p H.264 NVDEC EXPLICIT WEIGHTED PREDICTION ===\n");
    uint8_t *stream = NULL;
    size_t slen = 0, scap = 0;
    emit_sps_1080p(&stream, &slen, &scap);
    emit_pps(&stream, &slen, &scap);
    /* Frame 0 (IDR ref): R0, frame_num=0, poc=0 */
    emit_ipcm_frame(&stream, &slen, &scap, r0_y, uv_zero, uv_zero, 1, 0, 0);
    /* Frame 1 (I ref): R1, frame_num=1, poc=2 */
    emit_ipcm_frame(&stream, &slen, &scap, r1_y, uv_zero, uv_zero, 0, 1, 2);
    /* Frame 2 (P weighted non-ref): computes Clip(((w0 * R1 + (1<<(L-1))) >> L) + o0) */
    const int p_L = 5, p_w0 = 27, p_o0 = -8;
    size_t p_off = slen;
    emit_p_weighted_frame(&stream, &slen, &scap, 2, 4, p_L, p_w0, p_o0);
    size_t p_bytes = slen - p_off;
    /* Frame 3 (B bipred weighted non-ref): computes Clip(((w_r1 * R1 + w_r0 * R0 + (1<<L)) >> (L+1)) + ((o_r1+o_r0+1)>>1)) */
    const int b_L = 6, b_wr1 = 43, b_or1 = 5, b_wr0 = -19, b_or0 = 12;
    size_t b_off = slen;
    emit_b_bipred_weighted_frame(&stream, &slen, &scap, 2, 6, b_L, b_wr1, b_or1, b_wr0, b_or0);
    size_t b_bytes = slen - b_off;
    printf("Synthesized 1080p compute frames: P-slice=%zu B, B-bipred-slice=%zu B\n", p_bytes, b_bytes);

    DecCtx dc = {0};
    dc.capture_frames = 1;
    dc.max_capture = 4;
    dc.captured_y = malloc(4 * sizeof(uint8_t *));
    for (int i = 0; i < 4; i++) dc.captured_y[i] = calloc(1, YSZ);

    CUVIDPARSERPARAMS pp = {0};
    pp.CodecType = cudaVideoCodec_H264;
    pp.ulMaxNumDecodeSurfaces = 8;
    pp.ulMaxDisplayDelay = 0;
    pp.pUserData = &dc;
    pp.pfnSequenceCallback = on_sequence;
    pp.pfnDecodePicture = on_decode;
    pp.pfnDisplayPicture = on_display;

    CUvideoparser parser = NULL;
    fn_createParser(&parser, &pp);

    CUVIDSOURCEDATAPACKET pkt = {0};
    pkt.payload = stream;
    pkt.payload_size = slen;
    pkt.flags = 0;
    fn_parseData(parser, &pkt);

    /* Flush EOS to force final display */
    CUVIDSOURCEDATAPACKET eos = {0};
    eos.flags = CUVID_PKT_ENDOFSTREAM;
    fn_parseData(parser, &eos);
    fn_cuCtxSynchronize();

    printf("NVDEC decoded=%d displayed=%d (%dx%d)\n", dc.decoded_count, dc.displayed_count, dc.width, dc.height);
    if (dc.displayed_count >= 4) {
        size_t err_r0 = 0, err_r1 = 0, err_p = 0, err_b = 0;
        for (size_t i = 0; i < YSZ; i++) {
            if (dc.captured_y[0][i] != r0_y[i]) err_r0++;
            if (dc.captured_y[1][i] != r1_y[i]) err_r1++;
            int exp_p = clip_u8(((p_w0 * (int)r1_y[i] + (1 << (p_L - 1))) >> p_L) + p_o0);
            if (dc.captured_y[2][i] != (uint8_t)exp_p) err_p++;
            int exp_b = clip_u8(((b_wr1 * (int)r1_y[i] + b_wr0 * (int)r0_y[i] + (1 << b_L)) >> (b_L + 1)) + ((b_or1 + b_or0 + 1) >> 1));
            if (dc.captured_y[3][i] != (uint8_t)exp_b) err_b++;
        }
        printf("  Frame 0 (I_PCM R0)      errors: %zu / %zu\n", err_r0, YSZ);
        printf("  Frame 1 (I_PCM R1)      errors: %zu / %zu\n", err_r1, YSZ);
        printf("  Frame 2 (P Weighted)    errors: %zu / %zu\n", err_p, YSZ);
        printf("  Frame 3 (B Bipred MAC)  errors: %zu / %zu\n", err_b, YSZ);
        if (err_b > 0) {
            for (size_t i = 0; i < 8; i++) {
                int exp_b = clip_u8(((b_wr1 * (int)r1_y[i] + b_wr0 * (int)r0_y[i] + (1 << b_L)) >> (b_L + 1)) + ((b_or1 + b_or0 + 1) >> 1));
                printf("    px[%zu] R0=%u R1=%u got=%u exp=%d\n", i, r0_y[i], r1_y[i], dc.captured_y[3][i], exp_b);
            }
        }
    }

    /* Benchmark 500 1080p B-bipred weighted compute frames directly on NVDEC (zero host copy)! */
    dc.capture_frames = 0;
    fn_destroyParser(parser);
    if (dc.dec) { g_cuvidDestroyDecoder(dc.dec); dc.dec = NULL; }
    dc.decoded_count = 0; dc.displayed_count = 0;
    fn_createParser(&parser, &pp);

    /* Feed SPS+PPS+R0+R1 once, then 500 B-bipred compute frames! */
    uint8_t *hdr = NULL; size_t hlen = 0, hcap = 0;
    emit_sps_1080p(&hdr, &hlen, &hcap);
    emit_pps(&hdr, &hlen, &hcap);
    emit_ipcm_frame(&hdr, &hlen, &hcap, r0_y, uv_zero, uv_zero, 1, 0, 0);
    emit_ipcm_frame(&hdr, &hlen, &hcap, r1_y, uv_zero, uv_zero, 0, 1, 2);
    pkt.payload = hdr; pkt.payload_size = hlen; pkt.flags = 0;
    fn_parseData(parser, &pkt);

    uint8_t *bframes = NULL; size_t bflen = 0, bfcap = 0;
    const int NBENCH = 500;
    for (int i = 0; i < NBENCH; i++) {
        emit_b_bipred_weighted_frame(&bframes, &bflen, &bfcap, 2, (4 + 2 * i) & 0xff, b_L, b_wr1, b_or1, b_wr0, b_or0);
    }
    fn_cuCtxSynchronize();
    double t0 = now_sec();
    pkt.payload = bframes; pkt.payload_size = bflen; pkt.flags = CUVID_PKT_ENDOFSTREAM;
    fn_parseData(parser, &pkt);
    fn_cuCtxSynchronize();
    double t1 = now_sec();
    double bfps = (double)NBENCH / (t1 - t0);
    printf("1080p H.264 NVDEC Bipred Compute (%d frames, decoded=%d displayed=%d): elapsed=%.4f s  fps=%.2f  ms/frame=%.3f  G-MAC/s=%.3f\n",
           NBENCH, dc.decoded_count - 2, dc.displayed_count - 2, t1 - t0, bfps, (t1 - t0) * 1000.0 / NBENCH,
           bfps * (double)YSZ * 2.0 / 1e9);

    fn_destroyParser(parser);
    if (dc.dec) { g_cuvidDestroyDecoder(dc.dec); dc.dec = NULL; }
    free(hdr); free(bframes);

    /* === TEST 2: 1080p HEVC LOSSLESS NVENC -> 1080p HEVC NVDEC BIT-EXACT ROUND-TRIP === */
    printf("\n=== 2. 1080p HEVC LOSSLESS NVENC -> NVDEC ROUND-TRIP ===\n");
    NV_ENCODE_API_FUNCTION_LIST nv = {0};
    nv.version = NV_ENCODE_API_FUNCTION_LIST_VER;
    fn_nvencCreate(&nv);

    NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS sess = {0};
    sess.version = NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER;
    sess.deviceType = NV_ENC_DEVICE_TYPE_CUDA;
    sess.device = ctx;
    sess.apiVersion = NVENCAPI_VERSION;
    void *enc = NULL;
    nv.nvEncOpenEncodeSessionEx(&sess, &enc);

    NV_ENC_PRESET_CONFIG pcfg = {0};
    pcfg.version = NV_ENC_PRESET_CONFIG_VER;
    pcfg.presetCfg.version = NV_ENC_CONFIG_VER;
    NVENCSTATUS st = nv.nvEncGetEncodePresetConfigEx(enc, NV_ENC_CODEC_HEVC_GUID, NV_ENC_PRESET_P1_GUID,
                                                     NV_ENC_TUNING_INFO_LOSSLESS, &pcfg);
    NV_ENC_CONFIG ecfg = pcfg.presetCfg;
    ecfg.gopLength = 1; /* All-I lossless random-access weight frames! */
    ecfg.frameIntervalP = 1;
    ecfg.encodeCodecConfig.hevcConfig.idrPeriod = 1;
    ecfg.encodeCodecConfig.hevcConfig.repeatSPSPPS = 1;

    NV_ENC_INITIALIZE_PARAMS ip = {0};
    ip.version = NV_ENC_INITIALIZE_PARAMS_VER;
    ip.encodeGUID = NV_ENC_CODEC_HEVC_GUID;
    ip.presetGUID = NV_ENC_PRESET_P1_GUID;
    ip.tuningInfo = NV_ENC_TUNING_INFO_LOSSLESS;
    ip.encodeWidth = (uint32_t)W; ip.encodeHeight = (uint32_t)H;
    ip.darWidth = (uint32_t)W; ip.darHeight = (uint32_t)H;
    ip.frameRateNum = 60; ip.frameRateDen = 1;
    ip.enablePTD = 1;
    ip.encodeConfig = &ecfg;
    st = nv.nvEncInitializeEncoder(enc, &ip);
    printf("HEVC Lossless NVENC init rc=%d\n", (int)st);
    if (st == NV_ENC_SUCCESS) {
        CUdeviceptr d_in = 0; size_t dpitch = 0;
        fn_cuMemAllocPitch(&d_in, &dpitch, (size_t)W, (size_t)H * 3 / 2, 16);
        uint8_t *h_nv12 = malloc(YSZ * 3 / 2);
        memcpy(h_nv12, r0_y, YSZ);
        memset(h_nv12 + YSZ, 128, YSZ / 2);
        CUDA_MEMCPY2D cp = {0};
        cp.srcMemoryType = CU_MEMORYTYPE_HOST; cp.dstMemoryType = CU_MEMORYTYPE_DEVICE;
        cp.srcHost = h_nv12; cp.srcPitch = (size_t)W;
        cp.dstDevice = d_in; cp.dstPitch = dpitch;
        cp.WidthInBytes = (size_t)W; cp.Height = (size_t)H * 3 / 2;
        g_cuMemcpy2D(&cp);

        NV_ENC_REGISTER_RESOURCE rr = {0};
        rr.version = NV_ENC_REGISTER_RESOURCE_VER;
        rr.resourceType = NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR;
        rr.width = (uint32_t)W; rr.height = (uint32_t)H; rr.pitch = (uint32_t)dpitch;
        rr.resourceToRegister = (void *)d_in;
        rr.bufferFormat = NV_ENC_BUFFER_FORMAT_NV12;
        rr.bufferUsage = NV_ENC_INPUT_IMAGE;
        nv.nvEncRegisterResource(enc, &rr);

        NV_ENC_MAP_INPUT_RESOURCE mr = {0};
        mr.version = NV_ENC_MAP_INPUT_RESOURCE_VER;
        mr.registeredResource = rr.registeredResource;
        nv.nvEncMapInputResource(enc, &mr);

        NV_ENC_CREATE_BITSTREAM_BUFFER bs = {0};
        bs.version = NV_ENC_CREATE_BITSTREAM_BUFFER_VER;
        nv.nvEncCreateBitstreamBuffer(enc, &bs);

        NV_ENC_PIC_PARAMS pic = {0};
        pic.version = NV_ENC_PIC_PARAMS_VER;
        pic.inputWidth = (uint32_t)W; pic.inputHeight = (uint32_t)H; pic.inputPitch = (uint32_t)dpitch;
        pic.inputBuffer = mr.mappedResource;
        pic.outputBitstream = bs.bitstreamBuffer;
        pic.bufferFmt = NV_ENC_BUFFER_FORMAT_NV12;
        pic.pictureStruct = NV_ENC_PIC_STRUCT_FRAME;
        pic.pictureType = NV_ENC_PIC_TYPE_IDR;

        st = nv.nvEncEncodePicture(enc, &pic);
        NV_ENC_LOCK_BITSTREAM lb = {0};
        lb.version = NV_ENC_LOCK_BITSTREAM_VER;
        lb.outputBitstream = bs.bitstreamBuffer;
        nv.nvEncLockBitstream(enc, &lb);
        printf("HEVC Lossless 1080p encode rc=%d bitstream=%u bytes (raw Y=%zu bytes)\n",
               (int)st, lb.bitstreamSizeInBytes, YSZ);

        /* Decode with 1080p HEVC NVDEC and verify bit-exact 0 error! */
        DecCtx hdc = {0};
        hdc.capture_frames = 1; hdc.max_capture = 1;
        hdc.captured_y = malloc(sizeof(uint8_t *));
        hdc.captured_y[0] = calloc(1, YSZ);

        CUVIDPARSERPARAMS hpp = {0};
        hpp.CodecType = cudaVideoCodec_HEVC;
        hpp.ulMaxNumDecodeSurfaces = 4;
        hpp.ulMaxDisplayDelay = 0;
        hpp.pUserData = &hdc;
        hpp.pfnSequenceCallback = on_sequence;
        hpp.pfnDecodePicture = on_decode;
        hpp.pfnDisplayPicture = on_display;
        CUvideoparser hparser = NULL;
        fn_createParser(&hparser, &hpp);

        CUVIDSOURCEDATAPACKET hpkt = {0};
        hpkt.payload = (const unsigned char *)lb.bitstreamBufferPtr;
        hpkt.payload_size = lb.bitstreamSizeInBytes;
        hpkt.flags = CUVID_PKT_ENDOFPICTURE | CUVID_PKT_ENDOFSTREAM;
        fn_parseData(hparser, &hpkt);
        fn_cuCtxSynchronize();

        size_t herr = 0;
        for (size_t i = 0; i < YSZ; i++) if (hdc.captured_y[0][i] != r0_y[i]) herr++;
        printf("HEVC Lossless NVENC -> NVDEC bit-exact check: displayed=%d errors=%zu / %zu\n",
               hdc.displayed_count, herr, YSZ);

        /* Benchmark 200x HEVC Lossless NVENC encode + 200x HEVC NVDEC decode */
        uint8_t *bs_copy = malloc(lb.bitstreamSizeInBytes);
        memcpy(bs_copy, lb.bitstreamBufferPtr, lb.bitstreamSizeInBytes);
        size_t bs_sz = lb.bitstreamSizeInBytes;
        nv.nvEncUnlockBitstream(enc, bs.bitstreamBuffer);

        double e0 = now_sec();
        for (int it = 0; it < 200; it++) {
            nv.nvEncEncodePicture(enc, &pic);
            nv.nvEncLockBitstream(enc, &lb);
            nv.nvEncUnlockBitstream(enc, bs.bitstreamBuffer);
        }
        double e1 = now_sec();
        printf("HEVC Lossless 1080p NVENC (200 iters): %.2f fps (%.3f ms/frame)\n",
               200.0 / (e1 - e0), (e1 - e0) * 1000.0 / 200.0);

        hdc.capture_frames = 0;
        fn_destroyParser(hparser);
        if (hdc.dec) { g_cuvidDestroyDecoder(hdc.dec); hdc.dec = NULL; }
        fn_createParser(&hparser, &hpp);
        double d0 = now_sec();
        for (int it = 0; it < 200; it++) {
            CUVIDSOURCEDATAPACKET p2 = {0};
            p2.payload = bs_copy; p2.payload_size = bs_sz; p2.flags = CUVID_PKT_ENDOFPICTURE;
            fn_parseData(hparser, &p2);
        }
        CUVIDSOURCEDATAPACKET p3 = {0}; p3.flags = CUVID_PKT_ENDOFSTREAM; fn_parseData(hparser, &p3);
        fn_cuCtxSynchronize();
        double d1 = now_sec();
        printf("HEVC Lossless 1080p NVDEC (200 iters, displayed=%d): %.2f fps (%.3f ms/frame)\n",
               hdc.displayed_count, 200.0 / (d1 - d0), (d1 - d0) * 1000.0 / 200.0);

        fn_destroyParser(hparser);
        if (hdc.dec) g_cuvidDestroyDecoder(hdc.dec);
        free(hdc.captured_y[0]); free(hdc.captured_y); free(bs_copy); free(h_nv12);
        nv.nvEncDestroyBitstreamBuffer(enc, bs.bitstreamBuffer);
        nv.nvEncUnmapInputResource(enc, mr.mappedResource);
        nv.nvEncUnregisterResource(enc, rr.registeredResource);
        fn_cuMemFree(d_in);
    } else {
        fprintf(stderr, "HEVC Lossless init err=%s\n", nv.nvEncGetLastErrorString(enc));
    }

    nv.nvEncDestroyEncoder(enc);
    for (int i = 0; i < 4; i++) free(dc.captured_y[i]);
    free(dc.captured_y); free(stream); free(r0_y); free(r1_y); free(uv_zero);
    fn_cuCtxDestroy(ctx);
    return 0;
}
