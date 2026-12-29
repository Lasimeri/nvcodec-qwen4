#ifndef NVCODEC_COMPUTE_H
#define NVCODEC_COMPUTE_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int use_nvcodec;             /* 1 = 1080p NVENC + NVDEC silicon compute; 0 = exact CUDA reference oracle */
    int use_hevc_transport;      /* 1 = encode/decode 1080p weight frames via NVENC HEVC Lossless -> NVDEC HEVC */
    int use_nvdec_bipred;        /* 1 = execute HC combine & MoE fusion via 1080p H.264 NVDEC weighted bipred */
    int act_bits_moe;            /* activation bit-planes for 4bpw MoE experts (default 6) */
    int act_bits_dense;          /* activation bit-planes for 8bpw dense / attn / lm_head (default 8) */
    int weight_planes_moe;       /* 1 (29 dB) or 2 (55+ dB) weight planes for 4bpw MoE */
    int weight_planes_dense;     /* 1 or 2 weight planes for 8bpw dense spine (default 2) */
    int sabotage_nvenc;          /* 1 = zero NVENC vidmem MV output after hw call (causal proof) */
    int sabotage_nvdec;          /* 1 = zero NVDEC mapped frame after hw decode (causal proof) */
    size_t hevc_cache_max_bytes; /* host RAM cap for 1080p HEVC weight video atlas (default 4 GiB) */
} NvCodecConfig;

typedef struct {
    uint64_t nvenc_me_frames;
    uint64_t nvenc_hevc_frames;
    uint64_t nvdec_hevc_frames;
    uint64_t nvdec_h264_bipred_frames;
    uint64_t total_macs_nvenc;
    uint64_t total_ops_nvdec;
    uint64_t mv_lock_errors;
    uint64_t hevc_cache_hits;
    uint64_t hevc_cache_bytes;
    double   time_nvenc_me_sec;
    double   time_hevc_enc_sec;
    double   time_hevc_dec_sec;
    double   time_h264_bipred_sec;
} NvCodecStats;

typedef struct NvCodecEngine NvCodecEngine;

NvCodecEngine *nvcodec_create(const NvCodecConfig *cfg);
void nvcodec_destroy(NvCodecEngine *eng);
void nvcodec_update_config(NvCodecEngine *eng, const NvCodecConfig *cfg);
void nvcodec_get_config(const NvCodecEngine *eng, NvCodecConfig *out);
void nvcodec_reset_stats(NvCodecEngine *eng);
void nvcodec_get_stats(const NvCodecEngine *eng, NvCodecStats *out);

/* EXL3-MCG GEMV: y[N] = ((x[K] * suh -> H128) @ T[K, N]) -> H128 * svh
   d_trellis: GPU/UVA pointer to EXL3 trellis words [K/16, N/16, 8*bits] (uint32_t)
   d_suh: GPU/UVA F16[K], d_svh: GPU/UVA F16[N]
   is_dense: 1 uses dense precision settings, 0 uses MoE settings */
void nvcodec_exl3_gemv(NvCodecEngine *eng,
                       const uint32_t *d_trellis, const uint16_t *d_suh, const uint16_t *d_svh,
                       int K, int N, int bits,
                       const float *d_x, float *d_y,
                       int is_dense);

/* BF16 row-major GEMV: y[N] = W[N, K] @ x[K] (used for routers, in_proj_a/b, hc_inject, hc_head) */
void nvcodec_bf16_gemv(NvCodecEngine *eng,
                       const uint16_t *d_w_bf16, int K, int N,
                       const float *d_x, float *d_y,
                       int is_dense);

/* 1080p H.264 NVDEC Explicit Weighted Prediction (Multi-Slice B-Bipred, 14-bit HI/LO lanes):
   Computes out[s][i] = wa[s] * a[s][i] + wb[s] * b[s][i] for s = 0..n_streams-1, i = 0..D-1
   directly inside GA102 1080p NVDEC silicon (or exact CUDA when !use_nvdec_bipred).
   a_stride and b_stride allow broadcasting b (b_stride=0) for HC combine res[s] + w[s]*block_out! */
void nvcodec_nvdec_weighted_combine(NvCodecEngine *eng,
                                    const float *d_a, int a_stride,
                                    const float *d_b, int b_stride,
                                    const float *h_wa, const float *h_wb,
                                    int n_streams, int D,
                                    float *d_out);

/* Exact FP32 CUDA EXL3-MCG reference oracle (for parity comparison) */
void nvcodec_exl3_gemv_ref_cuda(NvCodecEngine *eng,
                                const uint32_t *d_trellis, const uint16_t *d_suh, const uint16_t *d_svh,
                                int K, int N, int bits,
                                const float *d_x, float *d_y);

#ifdef __cplusplus
}
#endif

#endif
