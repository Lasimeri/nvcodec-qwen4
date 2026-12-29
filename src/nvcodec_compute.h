#ifndef NVCODEC_COMPUTE_H
#define NVCODEC_COMPUTE_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int use_nvcodec;             /* 1 = 4K multi-tier NVENC + NVDEC silicon compute; 0 = exact CUDA oracle */
    int use_hevc_transport;      /* 1 = encode/decode weight tiles via flat-pilot HEVC Lossless NVENC->NVDEC */
    int use_nvdec_bipred;        /* 1 = execute HC combine & MoE fusion via 512x64 H.264 NVDEC bipred */
    int act_bits_moe;            /* activation bit-planes for 4bpw MoE experts (default 5) */
    int act_bits_dense;          /* activation bit-planes for 8bpw dense spine / lm_head (default 6) */
    int weight_planes_moe;       /* 1 or 2 weight planes for 4bpw MoE (default 1) */
    int weight_planes_dense;     /* 1 or 2 weight planes for 8bpw dense spine (default 1) */
    int moe_wrange;              /* max |what| quantization cap for 4bpw MoE (48=native entropy, 104=full) */
    int async_overlap;           /* 1 = 2-thread double-buffered NVDEC-under-NVENC overlap (default 1) */
    int sabotage_nvenc;          /* 1 = zero NVENC vidmem MV output after hw call (causal proof) */
    int sabotage_nvdec;          /* 1 = zero NVDEC decoded weight/bipred frame after hw decode (causal proof) */
    size_t hevc_cache_max_bytes; /* host RAM cap for HEVC weight video atlas (default 12 GiB) */
} NvCodecConfig;

typedef struct {
    uint64_t nvenc_me_frames;
    uint64_t nvenc_me_mbs;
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

/* Descriptor for fused multi-matrix GEMV execution inside shared 4096xH frames */
typedef struct {
    const uint32_t *d_trellis;   /* non-NULL for EXL3-MCG; NULL for BF16 */
    const uint16_t *d_suh;       /* F16[K] for EXL3; NULL for BF16 */
    const uint16_t *d_svh;       /* F16[N] for EXL3; NULL for BF16 */
    const uint16_t *d_bf16;      /* BF16[N, K] when d_trellis == NULL */
    const float    *d_x;         /* input activation [K] */
    float          *d_y;         /* output activation [N] */
    int K;
    int N;
    int bits;                    /* EXL3 bits (4 or 8); ignored for BF16 */
    int is_dense;                /* 1 = dense precision, 0 = MoE precision */
} NvCodecGemvOp;

typedef struct NvCodecEngine NvCodecEngine;

NvCodecEngine *nvcodec_create(const NvCodecConfig *cfg);
void nvcodec_destroy(NvCodecEngine *eng);
void nvcodec_update_config(NvCodecEngine *eng, const NvCodecConfig *cfg);
void nvcodec_get_config(const NvCodecEngine *eng, NvCodecConfig *out);
void nvcodec_reset_stats(NvCodecEngine *eng);
void nvcodec_get_stats(const NvCodecEngine *eng, NvCodecStats *out);
void nvcodec_get_stats_fast(const NvCodecEngine *eng, NvCodecStats *out);

/* Single EXL3-MCG GEMV: y[N] = ((x[K] * suh -> H128) @ T[K, N]) -> H128 * svh */
void nvcodec_exl3_gemv(NvCodecEngine *eng,
                       const uint32_t *d_trellis, const uint16_t *d_suh, const uint16_t *d_svh,
                       int K, int N, int bits,
                       const float *d_x, float *d_y,
                       int is_dense);

/* Single BF16 row-major GEMV: y[N] = W[N, K] @ x[K] */
void nvcodec_bf16_gemv(NvCodecEngine *eng,
                       const uint16_t *d_w_bf16, int K, int N,
                       const float *d_x, float *d_y,
                       int is_dense);

/* Fused multi-matrix GEMV batch: packs multiple independent EXL3/BF16 matrices
   (sharing the same K and precision tier) into high-occupancy 4096x{400,1024,2048,4096}
   NVENC ME-Only frames with double-buffered concurrent NVDEC weight decode! */
void nvcodec_gemv_fused(NvCodecEngine *eng, const NvCodecGemvOp *ops, int n_ops);

/* Same as nvcodec_gemv_fused, plus optional cross-call lookahead hint (next_ops, n_next):
   while NVENC executes the final frame of ops on cur_slot, the NVDEC worker thread
   concurrently prefetches Frame 0 of next_ops into cur_slot^1! */
void nvcodec_gemv_fused_ex(NvCodecEngine *eng,
                           const NvCodecGemvOp *ops, int n_ops,
                           const NvCodecGemvOp *next_ops, int n_next);

/* Batched T-token EXL3-MCG GEMM for fast pure video-engine prefill:
   Decodes each HEVC weight tile ONCE via NVDEC for all T tokens, then evaluates
   all T tokens on H.264 ME-Only (spatially packing multiple tokens when small)! */
void nvcodec_exl3_gemm_batch(NvCodecEngine *eng,
                             const uint32_t *d_trellis, const uint16_t *d_suh, const uint16_t *d_svh,
                             int K, int N, int bits,
                             const float *d_X, int x_stride,
                             float *d_Y, int y_stride,
                             int T, int is_dense);

/* Batched T-token BF16 GEMM for fast pure video-engine prefill */
void nvcodec_bf16_gemm_batch(NvCodecEngine *eng,
                             const uint16_t *d_w_bf16, int K, int N,
                             const float *d_X, int x_stride,
                             float *d_Y, int y_stride,
                             int T, int is_dense);

/* Micro-res 512x64 H.264 NVDEC Explicit Weighted Prediction (3-lane base-32, 96.25 dB SQNR):
   Computes out[s][i] = wa[s] * a[s][i] + wb[s] * b[s][i] for s = 0..n_streams-1, i = 0..D-1
   directly inside GA102 NVDEC silicon (or exact CUDA when !use_nvdec_bipred). */
void nvcodec_nvdec_weighted_combine(NvCodecEngine *eng,
                                    const float *d_a, int a_stride,
                                    const float *d_b, int b_stride,
                                    const float *h_wa, const float *h_wb,
                                    int n_streams, int D,
                                    float *d_out);

/* Exact FP32 CUDA EXL3-MCG reference oracle */
void nvcodec_exl3_gemv_ref_cuda(NvCodecEngine *eng,
                                const uint32_t *d_trellis, const uint16_t *d_suh, const uint16_t *d_svh,
                                int K, int N, int bits,
                                const float *d_x, float *d_y);

#ifdef __cplusplus
}
#endif

#endif
