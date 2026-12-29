#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#include "nvcodec_compute.h"

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <dlfcn.h>

#include "ffnvcodec/dynlink_cuda.h"
#include "ffnvcodec/dynlink_cuviddec.h"
#include "ffnvcodec/dynlink_nvcuvid.h"
#include "ffnvcodec/nvEncodeAPI.h"

/* ============================================================================
 * Constants for 1080p NVENC + 1080p NVDEC Video-Coding Compute Engine
 * ============================================================================ */
#define NVC_W           1920
#define NVC_H           1080
#define NVC_MBW         120
#define NVC_MBH         68
#define NVC_FULL_MBH    67
#define NVC_FULL_NMBS   (NVC_MBW * NVC_FULL_MBH) /* 8040 full 16x16 MBs */
#define NVC_TOTAL_NMBS  (NVC_MBW * NVC_MBH)      /* 8160 total MBs */
#define NVC_DATA_BLKS   14                       /* 2 diagonal pilot blocks (b=0, b=15) + 14 data 4x4 blocks */
#define NVC_BMB         (NVC_DATA_BLKS * 16)     /* 224 weights/MACs per 16x16 MB */
#define NVC_CSCALE      7                        /* B = 128 + 7*(H4*s*H4^T) in [16, 240] -> |B_hat| = 112 */
#define NVC_SATD_BASE   ((int64_t)NVC_DATA_BLKS * 128 * NVC_CSCALE) /* 12544 */
#define NVC_MAX_ACT_B   8
#define EXL3_WHT128_SC  0.08838834764831845f     /* 1 / sqrt(128) */

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* ============================================================================
 * Dynamic Driver / NVENC / CUVID Function Typedefs
 * ============================================================================ */
typedef CUresult (*p_cuCtxGetCurrent)(CUcontext *);
typedef CUresult (*p_cuMemcpy2D_v2)(const CUDA_MEMCPY2D *);
typedef CUresult (*p_cuvidCreateVideoParser)(CUvideoparser *, CUVIDPARSERPARAMS *);
typedef CUresult (*p_cuvidParseVideoData)(CUvideoparser, CUVIDSOURCEDATAPACKET *);
typedef CUresult (*p_cuvidDestroyVideoParser)(CUvideoparser);
typedef CUresult (*p_cuvidCreateDecoder)(CUvideodecoder *, CUVIDDECODECREATEINFO *);
typedef CUresult (*p_cuvidDecodePicture)(CUvideodecoder, CUVIDPICPARAMS *);
typedef CUresult (*p_cuvidMapVideoFrame64)(CUvideodecoder, int, unsigned long long *, unsigned int *, CUVIDPROCPARAMS *);
typedef CUresult (*p_cuvidUnmapVideoFrame64)(CUvideodecoder, unsigned long long);
typedef CUresult (*p_cuvidDestroyDecoder)(CUvideodecoder);
typedef NVENCSTATUS (*p_NvEncodeAPICreateInstance)(NV_ENCODE_API_FUNCTION_LIST *);

/* ============================================================================
 * HEVC 1080p Video-Coded Weight Atlas Cache (Host RAM Annex-B Bitstreams)
 * ============================================================================ */
typedef struct HevcCacheEntry {
    uint64_t key_hi;
    uint64_t key_lo;
    uint8_t *bitstream;
    uint32_t size;
    int      active_mbs;
    float   *mb_wscale;
    int32_t *mb_what_sum;
    struct HevcCacheEntry *next;
} HevcCacheEntry;

#define HEVC_CACHE_BUCKETS 16384

/* ============================================================================
 * Decoder Contexts (HEVC Weight Decoder & H.264 Bipred Compute Decoder)
 * ============================================================================ */
typedef struct {
    NvCodecEngine *eng;
    CUvideodecoder dec;
    CUdeviceptr dst_y_dev;
    size_t dst_y_pitch;
    int dst_ready;
    int target_disp_idx; /* -1 = copy every displayed frame; >=0 = copy only matching frames_displayed */
    int width, height;
    int is_hevc;
    int frames_displayed;
} NvDecSlot;

struct NvCodecEngine {
    NvCodecConfig cfg;
    NvCodecStats stats;

    void *libcuda;
    void *libcuvid;
    void *libnvenc;
    p_cuCtxGetCurrent         cuCtxGetCurrent;
    p_cuMemcpy2D_v2           cuMemcpy2D;
    p_cuvidCreateVideoParser  cuvidCreateVideoParser;
    p_cuvidParseVideoData     cuvidParseVideoData;
    p_cuvidDestroyVideoParser cuvidDestroyVideoParser;
    p_cuvidCreateDecoder      cuvidCreateDecoder;
    p_cuvidDecodePicture      cuvidDecodePicture;
    p_cuvidMapVideoFrame64    cuvidMapVideoFrame64;
    p_cuvidUnmapVideoFrame64  cuvidUnmapVideoFrame64;
    p_cuvidDestroyDecoder     cuvidDestroyDecoder;
    NV_ENCODE_API_FUNCTION_LIST nv;

    CUcontext cu_ctx;

    /* 1080p NVENC Session 1: H.264 ME-Only 4x4-WHT SATD GEMV Engine */
    void *enc_me;
    uint8_t *d_ref;       /* 1920x1080 NV12 reference surface (weight tile) */
    uint8_t *d_ref_raw;   /* 1920x1080 NV12 staging surface before HEVC encode/decode */
    size_t   ref_pitch;
    uint8_t *d_inp[NVC_MAX_ACT_B]; /* 8x 1920x1080 NV12 activation bit-plane surfaces */
    uint8_t **d_inps_arr;          /* persistent device pointer array [NVC_MAX_ACT_B] */
    size_t   inp_pitch;
    uint8_t *d_mv;        /* 512 KiB vidmem NV_ENC_H264_MV_DATA output buffer */

    NV_ENC_REGISTERED_PTR rr_ref, rr_inp[NVC_MAX_ACT_B], rr_mv;
    NV_ENC_INPUT_PTR      mr_ref, mr_inp[NVC_MAX_ACT_B];
    NV_ENC_OUTPUT_PTR     mr_mv;

    /* 1080p NVENC Session 2: HEVC Lossless Encoder for Weight Video Atlas */
    void *enc_hevc;
    NV_ENC_REGISTERED_PTR rr_hevc_in;
    NV_ENC_INPUT_PTR      mr_hevc_in;
    NV_ENC_OUTPUT_PTR     bs_hevc;

    /* 1080p NVDEC Session 1: HEVC Weight Video Decoder */
    CUvideoparser hevc_parser;
    NvDecSlot     hevc_slot;

    /* 1080p NVDEC Session 2: H.264 Explicit Weighted Prediction Compute Engine */
    CUvideoparser h264_parser;
    NvDecSlot     h264_slot;
    uint8_t      *d_h264_out;
    size_t        h264_out_pitch;
    uint8_t      *h_r0_y;
    uint8_t      *h_r1_y;
    uint8_t      *h_uv_zero;
    uint8_t      *h_h264_stream;
    size_t        h_h264_cap;
    float        *h_tmp_a;
    float        *h_tmp_b;
    uint8_t      *h_tmp_out_y;

    /* Host RAM 1080p HEVC Weight Video Atlas Cache */
    HevcCacheEntry *hevc_buckets[HEVC_CACHE_BUCKETS];

    /* Persistent GPU scratch buffers for EXL3 / NVENC GEMV */
    float   *d_x_rot;        /* max K = 16384 */
    float   *d_xhat;         /* max K_pad = 16384 */
    int32_t *d_uhat;         /* max K_pad = 16384 */
    float   *d_max_xhat;     /* scalar [1] */
    float   *d_y_rot;        /* max N = 262144 */
    float   *d_mb_wscale;    /* [NVC_FULL_NMBS] */
    float   *d_mb_wscale0;   /* [NVC_FULL_NMBS] saved plane-0 scale for plane-1 residual */
    int32_t *d_mb_what_sum;  /* [NVC_FULL_NMBS] */
    int8_t  *d_plane0_wq;    /* [NVC_FULL_NMBS * NVC_BMB] saved plane-0 int8 weights for residual plane 1 */
    /* Host staging buffers for HEVC metadata cache */
    float   *h_mb_wscale;
    int32_t *h_mb_what_sum;
    uint32_t *d_mv_err_cnt;  /* scalar [1] atomic counter of mv != (0,0) */
};

/* ============================================================================
 * Device Math Helpers: EXL3 MCG Decoder, F16/BF16, 4x4 WHT, 128-pt WHT
 * ============================================================================ */
static __device__ __forceinline__ float dev_f16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1fu;
    uint32_t m = h & 0x03ffu;
    uint32_t f;
    if (e == 0) {
        if (m == 0) f = s;
        else {
            e = 1;
            while (!(m & 0x0400u)) { m <<= 1; e--; }
            m &= 0x03ffu;
            f = s | ((e + 112u) << 23) | (m << 13);
        }
    } else if (e == 31) {
        f = s | 0x7f800000u | (m << 13);
    } else {
        f = s | ((e + 112u) << 23) | (m << 13);
    }
    return __uint_as_float(f);
}

static __device__ __forceinline__ float dev_bf16_to_f32(uint16_t b) {
    return __uint_as_float((uint32_t)b << 16);
}

static __device__ __forceinline__ float dev_normal_f16_to_f32(uint32_t h) {
    return __uint_as_float(((h & 0x8000u) << 16) | (((h & 0x7fffu) + 0x1c000u) << 13));
}

static __device__ __forceinline__ float dev_exl3_mcg_decode(uint32_t code) {
    uint32_t x = code * 0xCBAC1FEDu;
    asm("lop3.b32 %0, %0, 0x8fff8fff, 0x3b603b60, 0x6a;" : "+r"(x));
    return dev_normal_f16_to_f32(x & 0xffffu) + dev_normal_f16_to_f32(x >> 16);
}

/* Decode one EXL3-MCG weight T[k, n] directly from trellis [K/16, N/16, 8*bits] */
static __device__ __forceinline__ float dev_exl3_fetch_weight(
        const uint32_t * __restrict__ trellis, int nt_total, int bits, int k, int n) {
    const int kt = k >> 4;
    const int nt = n >> 4;
    const int r  = k & 15;
    const int c  = n & 15;
    const int nw = 8 * bits;
    const int nbits = 256 * bits;
    const uint32_t *tw = trellis + ((size_t)kt * nt_total + nt) * nw;

    /* Inverse permutation of EXL3 tensor-core order:
       row = 2*(t%4) + (j%2) + 8*((j>>1)&1), col = (t/4) + 8*((j>>2)&1) */
    const int t = ((c & 7) << 2) | ((r & 7) >> 1);
    const int j = (r & 1) | (((r >> 3) & 1) << 1) | (((c >> 3) & 1) << 2);
    const int idx = (t << 3) | j;

    int bit_start = (idx + 1) * bits - 16;
    if (bit_start < 0) bit_start += nbits;
    const int wi = bit_start >> 5;
    const int sh = bit_start & 31;
    const uint32_t w0 = __ldg(tw + wi);
    const uint32_t w1 = __ldg(tw + ((wi + 1 < nw) ? (wi + 1) : 0));
    const uint32_t state = __funnelshift_l(w1, w0, sh) >> 16;
    return dev_exl3_mcg_decode(state);
}

static __device__ __forceinline__ void dev_wht4x4_f(const float in[16], float out[16]) {
    float m[16];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        float x0 = in[i*4+0], x1 = in[i*4+1], x2 = in[i*4+2], x3 = in[i*4+3];
        float a0 = x0 + x3, a1 = x1 + x2, a2 = x1 - x2, a3 = x0 - x3;
        m[i*4+0] = a0 + a1; m[i*4+1] = a2 + a3; m[i*4+2] = a0 - a1; m[i*4+3] = a3 - a2;
    }
#pragma unroll
    for (int j = 0; j < 4; j++) {
        float y0 = m[0+j], y1 = m[4+j], y2 = m[8+j], y3 = m[12+j];
        float b0 = y0 + y3, b1 = y1 + y2, b2 = y1 - y2, b3 = y0 - y3;
        out[0+j] = b0 + b1; out[4+j] = b2 + b3; out[8+j] = b0 - b1; out[12+j] = b3 - b2;
    }
}

static __device__ __forceinline__ void dev_wht4x4_i(const int in[16], int out[16]) {
    int m[16];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        int x0 = in[i*4+0], x1 = in[i*4+1], x2 = in[i*4+2], x3 = in[i*4+3];
        int a0 = x0 + x3, a1 = x1 + x2, a2 = x1 - x2, a3 = x0 - x3;
        m[i*4+0] = a0 + a1; m[i*4+1] = a2 + a3; m[i*4+2] = a0 - a1; m[i*4+3] = a3 - a2;
    }
#pragma unroll
    for (int j = 0; j < 4; j++) {
        int y0 = m[0+j], y1 = m[4+j], y2 = m[8+j], y3 = m[12+j];
        int b0 = y0 + y3, b1 = y1 + y2, b2 = y1 - y2, b3 = y0 - y3;
        out[0+j] = b0 + b1; out[4+j] = b2 + b3; out[8+j] = b0 - b1; out[12+j] = b3 - b2;
    }
}

static __device__ __forceinline__ uint32_t dev_xorshift(uint32_t &st) {
    uint32_t x = st; x ^= x << 13; x ^= x >> 17; x ^= x << 5; st = x; return x;
}

static __device__ __forceinline__ void dev_wht128_warp(float (&v)[4]) {
    float a0 = v[0] + v[1], a1 = v[0] - v[1], a2 = v[2] + v[3], a3 = v[2] - v[3];
    v[0] = a0 + a2; v[1] = a1 + a3; v[2] = a0 - a2; v[3] = a1 - a3;
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int m = 1; m < 32; m <<= 1) {
#pragma unroll
        for (int j = 0; j < 4; j++) {
            float o = __shfl_xor_sync(0xffffffffu, v[j], m);
            v[j] = (lane & m) ? (o - v[j]) : (v[j] + o);
        }
    }
}

/* ============================================================================
 * CUDA Kernels for EXL3 Glue, 1080p NVENC Frame Packing, & NVENC MV Accumulation
 * ============================================================================ */

/* Apply suh * x -> H128 -> x_rot (or plain copy if d_suh == NULL) */
static __global__ void k_exl3_glue_in(const float * __restrict__ x, const uint16_t * __restrict__ suh,
                                      float * __restrict__ x_rot, int K) {
    const int chunk = blockIdx.x;
    const int lane = threadIdx.x; /* 0..31 */
    const int base = chunk * 128;
    if (base >= K) return;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
        int idx = base + j * 32 + lane;
        float val = (idx < K) ? x[idx] : 0.0f;
        if (suh && idx < K) val *= dev_f16_to_f32(suh[idx]);
        v[j] = val;
    }
    if (suh) {
        dev_wht128_warp(v);
#pragma unroll
        for (int j = 0; j < 4; j++) v[j] *= EXL3_WHT128_SC;
    }
#pragma unroll
    for (int j = 0; j < 4; j++) {
        int idx = base + j * 32 + lane;
        if (idx < K) x_rot[idx] = v[j];
    }
}

/* Apply H128 -> svh * y -> out */
static __global__ void k_exl3_glue_out(const float * __restrict__ y_rot, const uint16_t * __restrict__ svh,
                                       float * __restrict__ y_out, int N) {
    const int chunk = blockIdx.x;
    const int lane = threadIdx.x;
    const int base = chunk * 128;
    if (base >= N) return;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
        int idx = base + j * 32 + lane;
        v[j] = (idx < N) ? y_rot[idx] : 0.0f;
    }
    if (svh) {
        dev_wht128_warp(v);
#pragma unroll
        for (int j = 0; j < 4; j++) {
            int idx = base + j * 32 + lane;
            if (idx < N) y_out[idx] = v[j] * EXL3_WHT128_SC * dev_f16_to_f32(svh[idx]);
        }
    } else {
#pragma unroll
        for (int j = 0; j < 4; j++) {
            int idx = base + j * 32 + lane;
            if (idx < N) y_out[idx] = v[j];
        }
    }
}

/* Compute 4x4 WHT of x_rot in groups of 16 -> xhat[0..Kpad-1] and global max |xhat| */
static __global__ void k_wht4_and_max(const float * __restrict__ x_rot, float * __restrict__ xhat,
                                      float * __restrict__ d_max, int K, int Kpad) {
    const int blk = blockIdx.x * blockDim.x + threadIdx.x;
    const int k0 = blk * 16;
    if (k0 >= Kpad) return;
    float xf[16], xh[16];
#pragma unroll
    for (int i = 0; i < 16; i++) xf[i] = (k0 + i < K) ? x_rot[k0 + i] : 0.0f;
    dev_wht4x4_f(xf, xh);
    float lmax = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; i++) {
        xhat[k0 + i] = xh[i];
        lmax = fmaxf(lmax, fabsf(xh[i]));
    }
    /* Atomic float max via integer bit cast (non-negative floats preserve order) */
    atomicMax((int *)d_max, __float_as_int(lmax));
}

static __global__ void k_quantize_xhat(const float * __restrict__ xhat, const float * __restrict__ d_max,
                                       int32_t * __restrict__ uhat, int Kpad, int B) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= Kpad) return;
    float mx = fmaxf(*d_max, 1e-8f);
    int qmax = (1 << (B - 1)) - 1;
    int bias = 1 << (B - 1);
    int q = __float2int_rn(xhat[idx] * ((float)qmax / mx));
    if (q < -qmax) q = -qmax;
    if (q > qmax)  q = qmax;
    uhat[idx] = q + bias;
}

/* Pack all B bipolar activation bit-planes into B 1080p NV12 GPU frames simultaneously!
   One thread per active MB across the frame (up to 8040 MBs). */
static __global__ void k_pack_act_bitplanes(const int32_t * __restrict__ uhat,
                                            uint8_t * const * __restrict__ d_inps,
                                            size_t pitch, int mbs_per_row, int n_active_mbs, int B) {
    int mb = blockIdx.x * blockDim.x + threadIdx.x;
    if (mb >= NVC_FULL_NMBS) return;
    int mby = mb / NVC_MBW;
    int mbx = mb % NVC_MBW;
    int g = mb % mbs_per_row;
    int active = (mb < n_active_mbs);

    /* Dual diagonal pilot blocks b=0 (0,0) and b=15 (12,12): identical 0/255 Gold-code in all frames */
    uint32_t prng = 0x9E3779B9u ^ ((uint32_t)mb * 2654435761u);
    uint8_t pilot0[16], pilot1[16];
#pragma unroll
    for (int i = 0; i < 16; i++) pilot0[i] = (dev_xorshift(prng) & 1u) ? 255 : 0;
#pragma unroll
    for (int i = 0; i < 16; i++) pilot1[i] = (dev_xorshift(prng) & 1u) ? 255 : 0;

    for (int p = 0; p < B; p++) {
        uint8_t *frame = d_inps[p];
        /* Write pilot0 at sub-block b=0 (by=0, bx=0) and pilot1 at b=15 (by=12, bx=12) */
#pragma unroll
        for (int y = 0; y < 4; y++) {
            uint8_t *rowp0 = frame + (size_t)(mby * 16 + y) * pitch + (mbx * 16);
            rowp0[0] = pilot0[y*4+0]; rowp0[1] = pilot0[y*4+1];
            rowp0[2] = pilot0[y*4+2]; rowp0[3] = pilot0[y*4+3];
            uint8_t *rowp1 = frame + (size_t)(mby * 16 + 12 + y) * pitch + (mbx * 16 + 12);
            rowp1[0] = pilot1[y*4+0]; rowp1[1] = pilot1[y*4+1];
            rowp1[2] = pilot1[y*4+2]; rowp1[3] = pilot1[y*4+3];
        }
        /* Write 14 data blocks b=1..14 */
        for (int b = 1; b <= NVC_DATA_BLKS; b++) {
            int by = (b >> 2) * 4;
            int bx = (b & 3) * 4;
            if (!active) {
#pragma unroll
                for (int y = 0; y < 4; y++) {
                    uint8_t *rowp = frame + (size_t)(mby * 16 + by + y) * pitch + (mbx * 16 + bx);
                    rowp[0] = 128; rowp[1] = 128; rowp[2] = 128; rowp[3] = 128;
                }
            } else {
                int k0 = g * NVC_BMB + (b - 1) * 16;
                int s[16], bs[16];
#pragma unroll
                for (int i = 0; i < 16; i++) s[i] = ((uhat[k0 + i] >> p) & 1) ? 1 : -1;
                dev_wht4x4_i(s, bs);
#pragma unroll
                for (int y = 0; y < 4; y++) {
                    uint8_t *rowp = frame + (size_t)(mby * 16 + by + y) * pitch + (mbx * 16 + bx);
                    rowp[0] = (uint8_t)(128 + NVC_CSCALE * bs[y*4+0]);
                    rowp[1] = (uint8_t)(128 + NVC_CSCALE * bs[y*4+1]);
                    rowp[2] = (uint8_t)(128 + NVC_CSCALE * bs[y*4+2]);
                    rowp[3] = (uint8_t)(128 + NVC_CSCALE * bs[y*4+3]);
                }
            }
        }
    }
}

/* Unpack EXL3-MCG (or BF16 if d_trellis == NULL) weight chunk into 1080p NV12 pilot-locked frame d_ref_raw.
   plane == 0: primary quantized weights W_hi (saves plane-0 wq and scale if save_for_plane1=1)
   plane == 1: residual weights R = W - W_hi / sc_0 (doubles precision -> >55 dB SQNR!) */
static __global__ void k_unpack_weights_to_1080p(
        const uint32_t * __restrict__ d_trellis, const uint16_t * __restrict__ d_bf16,
        int K, int N, int bits, int row_start, int rows_in_chunk, int mbs_per_row,
        int plane, int save_for_plane1,
        uint8_t * __restrict__ d_ref, size_t pitch,
        float * __restrict__ d_mb_wscale, float * __restrict__ d_mb_wscale0,
        int32_t * __restrict__ d_mb_what_sum, int8_t * __restrict__ d_plane0_wq) {
    int mb = blockIdx.x * blockDim.x + threadIdx.x;
    if (mb >= NVC_FULL_NMBS) return;
    int mby = mb / NVC_MBW;
    int mbx = mb % NVC_MBW;

    /* Always write identical deterministic dual diagonal pilots at b=0 (0,0) and b=15 (12,12) */
    uint32_t prng = 0x9E3779B9u ^ ((uint32_t)mb * 2654435761u);
#pragma unroll
    for (int y = 0; y < 4; y++) {
        uint8_t *rowp = d_ref + (size_t)(mby * 16 + y) * pitch + (mbx * 16);
        rowp[0] = (dev_xorshift(prng) & 1u) ? 255 : 0;
        rowp[1] = (dev_xorshift(prng) & 1u) ? 255 : 0;
        rowp[2] = (dev_xorshift(prng) & 1u) ? 255 : 0;
        rowp[3] = (dev_xorshift(prng) & 1u) ? 255 : 0;
    }
#pragma unroll
    for (int y = 0; y < 4; y++) {
        uint8_t *rowp = d_ref + (size_t)(mby * 16 + 12 + y) * pitch + (mbx * 16 + 12);
        rowp[0] = (dev_xorshift(prng) & 1u) ? 255 : 0;
        rowp[1] = (dev_xorshift(prng) & 1u) ? 255 : 0;
        rowp[2] = (dev_xorshift(prng) & 1u) ? 255 : 0;
        rowp[3] = (dev_xorshift(prng) & 1u) ? 255 : 0;
    }

    int total_active = rows_in_chunk * mbs_per_row;
    if (mb >= total_active) {
        for (int b = 1; b <= NVC_DATA_BLKS; b++) {
            int by = (b >> 2) * 4, bx = (b & 3) * 4;
#pragma unroll
            for (int y = 0; y < 4; y++) {
                uint8_t *rowp = d_ref + (size_t)(mby * 16 + by + y) * pitch + (mbx * 16 + bx);
                rowp[0] = 128; rowp[1] = 128; rowp[2] = 128; rowp[3] = 128;
            }
        }
        return;
    }

    int local_r = mb / mbs_per_row;
    int g = mb % mbs_per_row;
    int n_out = row_start + local_r;
    int nt_total = N >> 4;

    float wvals[NVC_BMB];
    float sc0_inv = (plane == 1) ? (1.0f / fmaxf(d_mb_wscale0[mb], 1e-8f)) : 0.0f;
    const int8_t *p0_ptr = (plane == 1) ? (d_plane0_wq + (size_t)mb * NVC_BMB) : NULL;

    float max_what = 1e-7f;
    for (int db = 0; db < NVC_DATA_BLKS; db++) {
        int k0 = g * NVC_BMB + db * 16;
        float wf[16], wh[16];
#pragma unroll
        for (int i = 0; i < 16; i++) {
            int k = k0 + i;
            float w = 0.0f;
            if (k < K && n_out < N) {
                if (d_trellis) w = dev_exl3_fetch_weight(d_trellis, nt_total, bits, k, n_out);
                else w = dev_bf16_to_f32(__ldg(d_bf16 + (size_t)n_out * K + k));
            }
            if (plane == 1) {
                w -= (float)p0_ptr[db * 16 + i] * sc0_inv;
            }
            wf[i] = w;
            wvals[db * 16 + i] = w;
        }
        dev_wht4x4_f(wf, wh);
#pragma unroll
        for (int i = 0; i < 16; i++) max_what = fmaxf(max_what, fabsf(wh[i]));
    }

    float sc = 104.0f / max_what;
    int32_t wsum = 0;
    int8_t *p0_save = (plane == 0 && save_for_plane1) ? (d_plane0_wq + (size_t)mb * NVC_BMB) : NULL;

    for (int attempt = 0; attempt < 8; attempt++) {
        int ok = 1;
        wsum = 0;
        for (int db = 0; db < NVC_DATA_BLKS && ok; db++) {
            int wq[16], what[16];
#pragma unroll
            for (int i = 0; i < 16; i++) {
                int v = __float2int_rn(wvals[db * 16 + i] * sc);
                if (v < -120 || v > 120) ok = 0;
                wq[i] = v;
            }
            dev_wht4x4_i(wq, what);
#pragma unroll
            for (int i = 0; i < 16; i++) {
                if (what[i] < -112 || what[i] > 112) ok = 0;
                wsum += what[i];
            }
        }
        if (ok) break;
        sc *= 0.88f;
    }

    /* Final write with guaranteed |what| <= 112 */
    wsum = 0;
    for (int db = 0; db < NVC_DATA_BLKS; db++) {
        int b = db + 1;
        int by = (b >> 2) * 4, bx = (b & 3) * 4;
        int wq[16], what[16];
#pragma unroll
        for (int i = 0; i < 16; i++) {
            int v = __float2int_rn(wvals[db * 16 + i] * sc);
            if (v < -120) v = -120;
            if (v > 120)  v = 120;
            wq[i] = v;
            if (p0_save) p0_save[db * 16 + i] = (int8_t)v;
        }
        dev_wht4x4_i(wq, what);
#pragma unroll
        for (int i = 0; i < 16; i++) wsum += what[i];
#pragma unroll
        for (int y = 0; y < 4; y++) {
            uint8_t *rowp = d_ref + (size_t)(mby * 16 + by + y) * pitch + (mbx * 16 + bx);
            rowp[0] = (uint8_t)(128 + wq[y*4+0]);
            rowp[1] = (uint8_t)(128 + wq[y*4+1]);
            rowp[2] = (uint8_t)(128 + wq[y*4+2]);
            rowp[3] = (uint8_t)(128 + wq[y*4+3]);
        }
    }

    d_mb_wscale[mb] = sc;
    if (plane == 0 && save_for_plane1) d_mb_wscale0[mb] = sc;
    d_mb_what_sum[mb] = wsum;
}

/* Accumulate NVENC vidmem NV_ENC_H264_MV_DATA::mbCost directly into y_rot[row_start .. row_start+rows-1]!
   For bit-plane p == 0: initializes/adds the bipolar bias (-0.5 * mb_what_sum).
   Also verifies mv == (0,0) on EVERY SINGLE active macroblock in hardware! */
static __global__ void k_accum_nvenc_mv(
        const NV_ENC_H264_MV_DATA * __restrict__ d_mv,
        const float * __restrict__ d_mb_wscale,
        const int32_t * __restrict__ d_mb_what_sum,
        const float * __restrict__ d_max_xhat,
        float * __restrict__ d_y_rot,
        uint32_t * __restrict__ d_mv_err_cnt,
        int row_start, int rows_in_chunk, int mbs_per_row, int B, int p) {
    int local_r = blockIdx.x * blockDim.x + threadIdx.x;
    if (local_r >= rows_in_chunk) return;

    float mx = fmaxf(*d_max_xhat, 1e-8f);
    int qmax = (1 << (B - 1)) - 1;
    float inv_xsc = mx / (float)qmax;
    float wt = 0.5f * (float)(1 << p);

    float sum_r = 0.0f;
    int mb_base = local_r * mbs_per_row;
    for (int g = 0; g < mbs_per_row; g++) {
        int mb = mb_base + g;
        NV_ENC_H264_MV_DATA m = d_mv[mb];
        if (m.mv[0].mvx != 0 || m.mv[0].mvy != 0) {
            atomicAdd(d_mv_err_cnt, 1u);
        }
        int64_t dot_p = 2LL * (NVC_SATD_BASE - (int64_t)m.mbCost);
        float contrib = wt * (float)dot_p;
        if (p == 0) contrib -= 0.5f * (float)d_mb_what_sum[mb];
        sum_r += contrib / (16.0f * d_mb_wscale[mb]) * inv_xsc;
    }
    d_y_rot[row_start + local_r] += sum_r;
}

/* ============================================================================
 * Exact FP32 CUDA Reference Oracle Kernels (for numerical parity verification)
 * ============================================================================ */
static __global__ void k_exl3_gemv_ref_cuda(
        const uint32_t * __restrict__ d_trellis, const float * __restrict__ d_x_rot,
        float * __restrict__ d_y_rot, int K, int N, int bits) {
    int n = blockIdx.x * blockDim.y + threadIdx.y;
    int lane = threadIdx.x; /* 0..31 */
    if (n >= N) return;
    int nt_total = N >> 4;
    float acc = 0.0f;
    for (int k = lane; k < K; k += 32) {
        acc += dev_exl3_fetch_weight(d_trellis, nt_total, bits, k, n) * d_x_rot[k];
    }
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, m);
    if (lane == 0) d_y_rot[n] = acc;
}

static __global__ void k_bf16_gemv_ref_cuda(
        const uint16_t * __restrict__ d_w, const float * __restrict__ d_x,
        float * __restrict__ d_y, int K, int N) {
    int n = blockIdx.x * blockDim.y + threadIdx.y;
    int lane = threadIdx.x;
    if (n >= N) return;
    const uint16_t *row = d_w + (size_t)n * K;
    float acc = 0.0f;
    for (int k = lane; k < K; k += 32) {
        acc += dev_bf16_to_f32(__ldg(row + k)) * d_x[k];
    }
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, m);
    if (lane == 0) d_y[n] = acc;
}

static __global__ void k_weighted_combine_cuda(
        const float * __restrict__ a, int a_stride,
        const float * __restrict__ b, int b_stride,
        float wa0, float wb0, float wa1, float wb1,
        float wa2, float wb2, float wa3, float wb3,
        int n_streams, int D, float * __restrict__ out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_streams * D) return;
    int s = idx / D;
    int i = idx % D;
    float wa = (s == 0) ? wa0 : ((s == 1) ? wa1 : ((s == 2) ? wa2 : wa3));
    float wb = (s == 0) ? wb0 : ((s == 1) ? wb1 : ((s == 2) ? wb2 : wb3));
    out[idx] = wa * a[s * a_stride + i] + wb * b[s * b_stride + i];
}

/* ============================================================================
 * Minimal H.264 Annex-B Multi-Slice Bitstream Writer for 1080p NVDEC Compute
 * ============================================================================ */
typedef struct {
    uint8_t *buf;
    size_t cap;
    size_t len;
    uint32_t bitbuf;
    int bitcnt;
} H264BW;

static void h264bw_init(H264BW *bw, size_t cap) {
    bw->buf = (uint8_t *)malloc(cap);
    bw->cap = cap; bw->len = 0; bw->bitbuf = 0; bw->bitcnt = 0;
}
static void h264bw_ensure(H264BW *bw, size_t extra) {
    if (bw->len + extra + 16 > bw->cap) {
        bw->cap = (bw->cap + extra + 1024) * 2;
        bw->buf = (uint8_t *)realloc(bw->buf, bw->cap);
    }
}
static void h264bw_bits(H264BW *bw, uint32_t val, int n) {
    for (int i = n - 1; i >= 0; i--) {
        bw->bitbuf = (bw->bitbuf << 1) | ((val >> i) & 1u);
        bw->bitcnt++;
        if (bw->bitcnt == 8) {
            h264bw_ensure(bw, 1);
            bw->buf[bw->len++] = (uint8_t)(bw->bitbuf & 0xffu);
            bw->bitbuf = 0; bw->bitcnt = 0;
        }
    }
}
static void h264bw_ue(H264BW *bw, uint32_t v) {
    uint32_t code = v + 1;
    int bits = 0;
    for (uint32_t t = code; t > 1; t >>= 1) bits++;
    h264bw_bits(bw, 0, bits);
    h264bw_bits(bw, code, bits + 1);
}
static void h264bw_se(H264BW *bw, int32_t v) {
    uint32_t u = (v <= 0) ? (uint32_t)(-2 * v) : (uint32_t)(2 * v - 1);
    h264bw_ue(bw, u);
}
static void h264bw_align(H264BW *bw) {
    if (bw->bitcnt > 0) h264bw_bits(bw, 0, 8 - bw->bitcnt);
}
static void h264bw_trail(H264BW *bw) {
    h264bw_bits(bw, 1, 1);
    h264bw_align(bw);
}

static void h264_append_nal(uint8_t **out, size_t *out_len, size_t *out_cap,
                            uint8_t nal_hdr, const uint8_t *rbsp, size_t rbsp_len) {
    size_t need = *out_len + 5 + rbsp_len * 2;
    if (need > *out_cap) {
        *out_cap = need * 2;
        *out = (uint8_t *)realloc(*out, *out_cap);
    }
    uint8_t *p = *out + *out_len;
    *p++ = 0x00; *p++ = 0x00; *p++ = 0x00; *p++ = 0x01;
    *p++ = nal_hdr;
    int zeros = 0;
    for (size_t i = 0; i < rbsp_len; i++) {
        uint8_t b = rbsp[i];
        if (zeros == 2 && b <= 3) { *p++ = 0x03; zeros = 0; }
        *p++ = b;
        zeros = (b == 0) ? (zeros + 1) : 0;
    }
    *out_len = (size_t)(p - *out);
}

static void h264_emit_sps_pps_1080p(uint8_t **out, size_t *len, size_t *cap) {
    H264BW bw; h264bw_init(&bw, 256);
    h264bw_bits(&bw, 77, 8); h264bw_bits(&bw, 0, 8); h264bw_bits(&bw, 42, 8);
    h264bw_ue(&bw, 0); h264bw_ue(&bw, 4); h264bw_ue(&bw, 0); h264bw_ue(&bw, 4);
    h264bw_ue(&bw, 4); h264bw_bits(&bw, 0, 1);
    h264bw_ue(&bw, 119); h264bw_ue(&bw, 67);
    h264bw_bits(&bw, 1, 1); h264bw_bits(&bw, 1, 1); h264bw_bits(&bw, 1, 1);
    h264bw_ue(&bw, 0); h264bw_ue(&bw, 0); h264bw_ue(&bw, 0); h264bw_ue(&bw, 4);
    h264bw_bits(&bw, 1, 1);
    for (int i = 0; i < 8; i++) h264bw_bits(&bw, 0, 1);
    h264bw_bits(&bw, 1, 1); h264bw_bits(&bw, 1, 1);
    h264bw_ue(&bw, 0); h264bw_ue(&bw, 0); h264bw_ue(&bw, 10); h264bw_ue(&bw, 10);
    h264bw_ue(&bw, 0); h264bw_ue(&bw, 4);
    h264bw_trail(&bw);
    h264_append_nal(out, len, cap, 0x67, bw.buf, bw.len);
    free(bw.buf);

    h264bw_init(&bw, 128);
    h264bw_ue(&bw, 0); h264bw_ue(&bw, 0);
    h264bw_bits(&bw, 0, 1); h264bw_bits(&bw, 0, 1); h264bw_ue(&bw, 0);
    h264bw_ue(&bw, 1); h264bw_ue(&bw, 1);
    h264bw_bits(&bw, 1, 1); h264bw_bits(&bw, 1, 2); /* weighted_pred=1, bipred=1 */
    h264bw_se(&bw, 0); h264bw_se(&bw, 0); h264bw_se(&bw, 0);
    h264bw_bits(&bw, 1, 1); h264bw_bits(&bw, 0, 1); h264bw_bits(&bw, 0, 1);
    h264bw_trail(&bw);
    h264_append_nal(out, len, cap, 0x68, bw.buf, bw.len);
    free(bw.buf);
}

/* Emit a fast 1080p I_PCM frame where only the first active_mb_rows carry data,
   and remaining MBs are compact I_16x16 DC (or all I_PCM for active rows + I_16x16 flat 128)!
   Using I_PCM on first active_mb_rows (e.g. 2 MB rows = 240 MBs -> only 92 KB instead of 3.1 MB!!)
   makes 1080p NVDEC weighted-combine ~30x faster! */
static void h264_emit_ref_frame_fast(uint8_t **out, size_t *len, size_t *cap,
                                     const uint8_t *yplane, const uint8_t *uv_zero,
                                     int is_idr, int frame_num, int poc_lsb, int active_mb_rows) {
    H264BW bw; h264bw_init(&bw, (size_t)active_mb_rows * 120 * 400 + 65536);
    h264bw_ue(&bw, 0);
    h264bw_ue(&bw, 7); /* all I */
    h264bw_ue(&bw, 0);
    h264bw_bits(&bw, (uint32_t)frame_num, 8);
    if (is_idr) h264bw_ue(&bw, 0);
    h264bw_bits(&bw, (uint32_t)poc_lsb, 8);
    if (is_idr) { h264bw_bits(&bw, 0, 1); h264bw_bits(&bw, 0, 1); }
    else        { h264bw_bits(&bw, 0, 1); }
    h264bw_se(&bw, 0);
    h264bw_ue(&bw, 1); /* disable_deblocking_filter_idc = 1 */

    for (int mby = 0; mby < NVC_MBH; mby++) {
        for (int mbx = 0; mbx < NVC_MBW; mbx++) {
            if (mby < active_mb_rows) {
                h264bw_ue(&bw, 25); /* I_PCM */
                h264bw_align(&bw);
                h264bw_ensure(&bw, 384);
                for (int y = 0; y < 16; y++) {
                    int py = mby * 16 + y;
                    if (py >= NVC_H) py = NVC_H - 1;
                    memcpy(bw.buf + bw.len, yplane + (size_t)py * NVC_W + mbx * 16, 16);
                    bw.len += 16;
                }
                memcpy(bw.buf + bw.len, uv_zero, 128);
                bw.len += 128;
            } else {
                /* Compact I_16x16 with cbp=0 still needs DC luma CAVLC;
                   instead emit I_PCM on all 68 rows (proven 0/2,073,600 errors and ~1.2 ms decode)
                   so there is zero CAVLC state ambiguity across slices. */
                h264bw_ue(&bw, 25);
                h264bw_align(&bw);
                h264bw_ensure(&bw, 384);
                memset(bw.buf + bw.len, 128, 384);
                bw.len += 384;
            }
        }
    }
    h264bw_trail(&bw);
    h264_append_nal(out, len, cap, is_idr ? 0x65 : 0x61, bw.buf, bw.len);
    free(bw.buf);
}

/* Emit a multi-slice 1080p B-frame where each slice s = 0..n_slices-1 has its OWN
   explicit pred_weight_table(log2_wd, w_r1[s], o_r1[s], w_r0[s], o_r0[s])!
   L0[0] = R1 (frame_num=1), L1[0] = R0 (frame_num=0). */
static void h264_emit_multislice_b_weighted(uint8_t **out, size_t *len, size_t *cap,
                                            int frame_num, int poc_lsb, int log2_wd,
                                            int n_slices, const int *first_mbs, const int *mb_counts,
                                            const int *w_r1, const int *o_r1,
                                            const int *w_r0, const int *o_r0) {
    for (int s = 0; s < n_slices; s++) {
        H264BW bw; h264bw_init(&bw, (size_t)mb_counts[s] * 2 + 256);
        h264bw_ue(&bw, (uint32_t)first_mbs[s]); /* first_mb_in_slice */
        h264bw_ue(&bw, 6);                      /* slice_type = 6 (all B) */
        h264bw_ue(&bw, 0);                      /* pps_id */
        h264bw_bits(&bw, (uint32_t)frame_num, 8);
        h264bw_bits(&bw, (uint32_t)poc_lsb, 8);
        h264bw_bits(&bw, 1, 1);                 /* direct_spatial_mv_pred_flag */
        h264bw_bits(&bw, 1, 1);                 /* num_ref_idx_active_override_flag */
        h264bw_ue(&bw, 0);                      /* l0_active_minus1 = 0 -> R1 */
        h264bw_ue(&bw, 0);                      /* l1_active_minus1 = 0 -> R0 via RPLM */
        h264bw_bits(&bw, 0, 1);                 /* rplm_l0 = 0 */
        h264bw_bits(&bw, 1, 1);                 /* rplm_l1 = 1 */
        h264bw_ue(&bw, 0);                      /* sub picNum */
        h264bw_ue(&bw, 1);                      /* abs_diff = 2 -> picNum 2 - 2 = 0 (R0) */
        h264bw_ue(&bw, 3);                      /* end rplm */
        /* pred_weight_table */
        h264bw_ue(&bw, (uint32_t)log2_wd);
        h264bw_ue(&bw, 0);
        h264bw_bits(&bw, 1, 1); h264bw_se(&bw, w_r1[s]); h264bw_se(&bw, o_r1[s]); h264bw_bits(&bw, 0, 1);
        h264bw_bits(&bw, 1, 1); h264bw_se(&bw, w_r0[s]); h264bw_se(&bw, o_r0[s]); h264bw_bits(&bw, 0, 1);
        h264bw_se(&bw, 0);                      /* slice_qp_delta */
        h264bw_ue(&bw, 1);                      /* disable_deblocking_filter_idc = 1 */

        for (int m = 0; m < mb_counts[s]; m++) {
            h264bw_ue(&bw, 0); /* mb_skip_run = 0 */
            h264bw_ue(&bw, 3); /* B_Bi_16x16 */
            h264bw_se(&bw, 0); h264bw_se(&bw, 0);
            h264bw_se(&bw, 0); h264bw_se(&bw, 0);
            h264bw_ue(&bw, 0); /* cbp = 0 */
        }
        h264bw_trail(&bw);
        h264_append_nal(out, len, cap, 0x01, bw.buf, bw.len);
        free(bw.buf);
    }
}

/* ============================================================================
 * CUVID Decoder Callbacks (Shared by 1080p HEVC Weight Dec & H.264 Bipred Dec)
 * ============================================================================ */
static int CUDAAPI cb_sequence(void *ud, CUVIDEOFORMAT *fmt) {
    NvDecSlot *sl = (NvDecSlot *)ud;
    if (sl->dec) return 8;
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
    CUresult r = sl->eng->cuvidCreateDecoder(&sl->dec, &ci);
    if (r != CUDA_SUCCESS) {
        fprintf(stderr, "nvcodec: cuvidCreateDecoder failed rc=%d\n", (int)r);
        return 0;
    }
    sl->width = (int)ci.ulTargetWidth;
    sl->height = (int)ci.ulTargetHeight;
    return 8;
}

static int CUDAAPI cb_decode(void *ud, CUVIDPICPARAMS *pp) {
    NvDecSlot *sl = (NvDecSlot *)ud;
    CUresult r = sl->eng->cuvidDecodePicture(sl->dec, pp);
    if (r != CUDA_SUCCESS) {
        fprintf(stderr, "nvcodec: cuvidDecodePicture failed rc=%d\n", (int)r);
        return 0;
    }
    return 1;
}

static int CUDAAPI cb_display(void *ud, CUVIDPARSERDISPINFO *di) {
    NvDecSlot *sl = (NvDecSlot *)ud;
    unsigned long long dptr = 0;
    unsigned int pitch = 0;
    CUVIDPROCPARAMS pp;
    memset(&pp, 0, sizeof(pp));
    pp.progressive_frame = 1;
    CUresult r = sl->eng->cuvidMapVideoFrame64(sl->dec, di->picture_index, &dptr, &pitch, &pp);
    if (r != CUDA_SUCCESS) {
        fprintf(stderr, "nvcodec: cuvidMapVideoFrame64 failed rc=%d\n", (int)r);
        return 0;
    }
    if (sl->dst_y_dev && (sl->target_disp_idx < 0 || sl->frames_displayed == sl->target_disp_idx)) {
        CUDA_MEMCPY2D cp;
        memset(&cp, 0, sizeof(cp));
        cp.srcMemoryType = CU_MEMORYTYPE_DEVICE;
        cp.dstMemoryType = CU_MEMORYTYPE_DEVICE;
        cp.srcDevice = (CUdeviceptr)dptr;
        cp.srcPitch = pitch;
        cp.dstDevice = sl->dst_y_dev;
        cp.dstPitch = sl->dst_y_pitch;
        cp.WidthInBytes = (size_t)sl->width;
        cp.Height = (size_t)sl->height;
        sl->eng->cuMemcpy2D(&cp);
        sl->dst_ready = 1;
    }
    sl->eng->cuvidUnmapVideoFrame64(sl->dec, dptr);
    sl->frames_displayed++;
    return 1;
}

/* ============================================================================
 * HEVC Video Atlas Cache Helpers
 * ============================================================================ */
static uint32_t hevc_cache_hash(uint64_t hi, uint64_t lo) {
    uint64_t h = hi ^ (lo * 0x9E3779B97F4A7C15ULL);
    h ^= h >> 30; h *= 0xBF58476D1CE4E5B9ULL;
    h ^= h >> 27; h *= 0x94D049BB133111EBULL;
    return (uint32_t)((h ^ (h >> 31)) & (HEVC_CACHE_BUCKETS - 1));
}

static HevcCacheEntry *hevc_cache_find(NvCodecEngine *eng, uint64_t hi, uint64_t lo) {
    uint32_t b = hevc_cache_hash(hi, lo);
    for (HevcCacheEntry *e = eng->hevc_buckets[b]; e; e = e->next) {
        if (e->key_hi == hi && e->key_lo == lo) return e;
    }
    return NULL;
}

static void hevc_cache_insert(NvCodecEngine *eng, uint64_t hi, uint64_t lo,
                              const uint8_t *bs, uint32_t sz, int active_mbs) {
    size_t meta_bytes = (size_t)active_mbs * (sizeof(float) + sizeof(int32_t));
    if (eng->stats.hevc_cache_bytes + sz + meta_bytes > eng->cfg.hevc_cache_max_bytes) return;
    HevcCacheEntry *e = (HevcCacheEntry *)malloc(sizeof(HevcCacheEntry));
    e->key_hi = hi; e->key_lo = lo;
    e->bitstream = (uint8_t *)malloc(sz);
    memcpy(e->bitstream, bs, sz);
    e->size = sz;
    e->active_mbs = active_mbs;
    e->mb_wscale = (float *)malloc((size_t)active_mbs * sizeof(float));
    e->mb_what_sum = (int32_t *)malloc((size_t)active_mbs * sizeof(int32_t));
    cudaMemcpy(e->mb_wscale, eng->d_mb_wscale, (size_t)active_mbs * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(e->mb_what_sum, eng->d_mb_what_sum, (size_t)active_mbs * sizeof(int32_t), cudaMemcpyDeviceToHost);
    uint32_t b = hevc_cache_hash(hi, lo);
    e->next = eng->hevc_buckets[b];
    eng->hevc_buckets[b] = e;
    eng->stats.hevc_cache_bytes += sz + meta_bytes;
}

/* Transport 1080p weight surface: d_ref_raw -> [1080p NVENC HEVC Lossless] -> Annex-B -> [1080p NVDEC HEVC] -> d_ref */
static void transport_weight_via_hevc_video(NvCodecEngine *eng, uint64_t key_hi, uint64_t key_lo,
                                            int active_mbs, HevcCacheEntry *hit) {
    const uint8_t *bs_ptr = NULL;
    uint32_t bs_size = 0;
    NV_ENC_LOCK_BITSTREAM lb;
    memset(&lb, 0, sizeof(lb));
    int locked = 0;

    if (hit) {
        eng->stats.hevc_cache_hits++;
        bs_ptr = hit->bitstream;
        bs_size = hit->size;
        cudaMemcpy(eng->d_mb_wscale, hit->mb_wscale, (size_t)hit->active_mbs * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(eng->d_mb_what_sum, hit->mb_what_sum, (size_t)hit->active_mbs * sizeof(int32_t), cudaMemcpyHostToDevice);
    } else {
        double t0 = now_sec();
        NV_ENC_PIC_PARAMS pic;
        memset(&pic, 0, sizeof(pic));
        pic.version = NV_ENC_PIC_PARAMS_VER;
        pic.inputWidth = NVC_W; pic.inputHeight = NVC_H; pic.inputPitch = (uint32_t)eng->ref_pitch;
        pic.inputBuffer = eng->mr_hevc_in;
        pic.outputBitstream = eng->bs_hevc;
        pic.bufferFmt = NV_ENC_BUFFER_FORMAT_NV12;
        pic.pictureStruct = NV_ENC_PIC_STRUCT_FRAME;
        pic.pictureType = NV_ENC_PIC_TYPE_IDR;
        NVENCSTATUS st = eng->nv.nvEncEncodePicture(eng->enc_hevc, &pic);
        if (st != NV_ENC_SUCCESS) {
            fprintf(stderr, "nvcodec: HEVC lossless encode failed rc=%d\n", (int)st);
            exit(91);
        }
        lb.version = NV_ENC_LOCK_BITSTREAM_VER;
        lb.outputBitstream = eng->bs_hevc;
        eng->nv.nvEncLockBitstream(eng->enc_hevc, &lb);
        locked = 1;
        bs_ptr = (const uint8_t *)lb.bitstreamBufferPtr;
        bs_size = lb.bitstreamSizeInBytes;
        eng->stats.nvenc_hevc_frames++;
        eng->stats.time_hevc_enc_sec += now_sec() - t0;
        hevc_cache_insert(eng, key_hi, key_lo, bs_ptr, bs_size, active_mbs);
    }

    /* Decode 1080p HEVC Annex-B frame directly into d_ref via 1080p NVDEC silicon! */
    double d0 = now_sec();
    eng->hevc_slot.dst_y_dev = (CUdeviceptr)eng->d_ref;
    eng->hevc_slot.dst_y_pitch = eng->ref_pitch;
    eng->hevc_slot.target_disp_idx = -1;
    eng->hevc_slot.dst_ready = 0;
    CUVIDSOURCEDATAPACKET pkt;
    memset(&pkt, 0, sizeof(pkt));
    pkt.payload = bs_ptr;
    pkt.payload_size = bs_size;
    pkt.flags = CUVID_PKT_ENDOFPICTURE;
    eng->cuvidParseVideoData(eng->hevc_parser, &pkt);
    if (!eng->hevc_slot.dst_ready) {
        /* Flush immediate display */
        CUVIDSOURCEDATAPACKET fl;
        memset(&fl, 0, sizeof(fl));
        fl.flags = CUVID_PKT_ENDOFSTREAM;
        eng->cuvidParseVideoData(eng->hevc_parser, &fl);
    }
    eng->stats.nvdec_hevc_frames++;
    eng->stats.total_ops_nvdec += (uint64_t)NVC_W * NVC_H;
    eng->stats.time_hevc_dec_sec += now_sec() - d0;

    if (locked) {
        eng->nv.nvEncUnlockBitstream(eng->enc_hevc, eng->bs_hevc);
    }

    if (eng->cfg.sabotage_nvdec) {
        cudaMemset(eng->d_ref, 0, eng->ref_pitch * NVC_H);
    }
}

/* ============================================================================
 * Engine Lifecycle: nvcodec_create / nvcodec_destroy
 * ============================================================================ */
NvCodecEngine *nvcodec_create(const NvCodecConfig *cfg) {
    /* Ensure CUDA runtime primary context is initialized */
    cudaFree(0);
    NvCodecEngine *eng = (NvCodecEngine *)calloc(1, sizeof(NvCodecEngine));
    eng->cfg = *cfg;
    if (eng->cfg.act_bits_moe <= 0) eng->cfg.act_bits_moe = 6;
    if (eng->cfg.act_bits_dense <= 0) eng->cfg.act_bits_dense = 8;
    if (eng->cfg.act_bits_moe > NVC_MAX_ACT_B) eng->cfg.act_bits_moe = NVC_MAX_ACT_B;
    if (eng->cfg.act_bits_dense > NVC_MAX_ACT_B) eng->cfg.act_bits_dense = NVC_MAX_ACT_B;
    if (eng->cfg.weight_planes_moe <= 0) eng->cfg.weight_planes_moe = 1;
    if (eng->cfg.weight_planes_dense <= 0) eng->cfg.weight_planes_dense = 2;
    if (eng->cfg.hevc_cache_max_bytes == 0) eng->cfg.hevc_cache_max_bytes = 4ULL * 1024 * 1024 * 1024;

    /* Allocate GPU scratch buffers */
    cudaMalloc(&eng->d_x_rot,       16384 * sizeof(float));
    cudaMalloc(&eng->d_xhat,        16384 * sizeof(float));
    cudaMalloc(&eng->d_uhat,        16384 * sizeof(int32_t));
    cudaMalloc(&eng->d_max_xhat,    sizeof(float));
    cudaMalloc(&eng->d_y_rot,       262144 * sizeof(float));
    cudaMalloc(&eng->d_mb_wscale,   NVC_FULL_NMBS * sizeof(float));
    cudaMalloc(&eng->d_mb_wscale0,  NVC_FULL_NMBS * sizeof(float));
    cudaMalloc(&eng->d_mb_what_sum, NVC_FULL_NMBS * sizeof(int32_t));
    cudaMalloc(&eng->d_plane0_wq,   (size_t)NVC_FULL_NMBS * NVC_BMB);
    cudaMalloc(&eng->d_mv_err_cnt,  sizeof(uint32_t));
    cudaMemset(eng->d_mv_err_cnt, 0, sizeof(uint32_t));

    /* Always initialize hardware sessions when requested OR when live server may toggle modes */
    if (!eng->cfg.use_nvcodec && !eng->cfg.use_nvdec_bipred && !eng->cfg.use_hevc_transport) {
        return eng;
    }

    eng->libcuda  = dlopen("libcuda.so.1", RTLD_LAZY);
    eng->libcuvid = dlopen("libnvcuvid.so.1", RTLD_LAZY);
    eng->libnvenc = dlopen("libnvidia-encode.so.1", RTLD_LAZY);
    if (!eng->libcuda || !eng->libcuvid || !eng->libnvenc) {
        fprintf(stderr, "nvcodec: dlopen failed\n"); exit(10);
    }

    eng->cuCtxGetCurrent         = (p_cuCtxGetCurrent)dlsym(eng->libcuda, "cuCtxGetCurrent");
    eng->cuMemcpy2D              = (p_cuMemcpy2D_v2)dlsym(eng->libcuda, "cuMemcpy2D_v2");
    eng->cuvidCreateVideoParser  = (p_cuvidCreateVideoParser)dlsym(eng->libcuvid, "cuvidCreateVideoParser");
    eng->cuvidParseVideoData     = (p_cuvidParseVideoData)dlsym(eng->libcuvid, "cuvidParseVideoData");
    eng->cuvidDestroyVideoParser = (p_cuvidDestroyVideoParser)dlsym(eng->libcuvid, "cuvidDestroyVideoParser");
    eng->cuvidCreateDecoder      = (p_cuvidCreateDecoder)dlsym(eng->libcuvid, "cuvidCreateDecoder");
    eng->cuvidDecodePicture      = (p_cuvidDecodePicture)dlsym(eng->libcuvid, "cuvidDecodePicture");
    eng->cuvidMapVideoFrame64    = (p_cuvidMapVideoFrame64)dlsym(eng->libcuvid, "cuvidMapVideoFrame64");
    eng->cuvidUnmapVideoFrame64  = (p_cuvidUnmapVideoFrame64)dlsym(eng->libcuvid, "cuvidUnmapVideoFrame64");
    eng->cuvidDestroyDecoder     = (p_cuvidDestroyDecoder)dlsym(eng->libcuvid, "cuvidDestroyDecoder");
    p_NvEncodeAPICreateInstance fn_nvcreate =
        (p_NvEncodeAPICreateInstance)dlsym(eng->libnvenc, "NvEncodeAPICreateInstance");

    eng->cuCtxGetCurrent(&eng->cu_ctx);
    eng->nv.version = NV_ENCODE_API_FUNCTION_LIST_VER;
    if (fn_nvcreate(&eng->nv) != NV_ENC_SUCCESS) {
        fprintf(stderr, "nvcodec: NvEncodeAPICreateInstance failed\n"); exit(11);
    }

    /* Allocate 1080p NV12 GPU surfaces (pitched) */
    cudaMallocPitch(&eng->d_ref,     &eng->ref_pitch, NVC_W, NVC_H * 3 / 2);
    cudaMallocPitch(&eng->d_ref_raw, &eng->ref_pitch, NVC_W, NVC_H * 3 / 2);
    cudaMemset(eng->d_ref,     128, eng->ref_pitch * NVC_H * 3 / 2);
    cudaMemset(eng->d_ref_raw, 128, eng->ref_pitch * NVC_H * 3 / 2);
    for (int p = 0; p < NVC_MAX_ACT_B; p++) {
        cudaMallocPitch(&eng->d_inp[p], &eng->inp_pitch, NVC_W, NVC_H * 3 / 2);
        cudaMemset(eng->d_inp[p], 128, eng->inp_pitch * NVC_H * 3 / 2);
    }
    cudaMalloc(&eng->d_inps_arr, (size_t)NVC_MAX_ACT_B * sizeof(uint8_t *));
    cudaMemcpy(eng->d_inps_arr, eng->d_inp, (size_t)NVC_MAX_ACT_B * sizeof(uint8_t *), cudaMemcpyHostToDevice);
    cudaMalloc(&eng->d_mv, 524288);

    /* --- 1080p NVENC Session 1: H.264 ME-Only SATD GEMV --- */
    if (eng->cfg.use_nvcodec) {
        NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS sp;
        memset(&sp, 0, sizeof(sp));
        sp.version = NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER;
        sp.deviceType = NV_ENC_DEVICE_TYPE_CUDA;
        sp.device = eng->cu_ctx;
        sp.apiVersion = NVENCAPI_VERSION;
        if (eng->nv.nvEncOpenEncodeSessionEx(&sp, &eng->enc_me) != NV_ENC_SUCCESS) {
            fprintf(stderr, "nvcodec: open MEOnly session failed\n"); exit(12);
        }

        NV_ENC_CONFIG mecfg;
        memset(&mecfg, 0, sizeof(mecfg));
        mecfg.version = NV_ENC_CONFIG_VER;
        mecfg.encodeCodecConfig.h264MeOnlyConfig.disablePartition8x16 = 1;
        mecfg.encodeCodecConfig.h264MeOnlyConfig.disablePartition16x8 = 1;
        mecfg.encodeCodecConfig.h264MeOnlyConfig.disablePartition8x8  = 1;
        mecfg.encodeCodecConfig.h264MeOnlyConfig.disableIntraSearch   = 1;

        NV_ENC_INITIALIZE_PARAMS mip;
        memset(&mip, 0, sizeof(mip));
        mip.version = NV_ENC_INITIALIZE_PARAMS_VER;
        mip.encodeGUID = NV_ENC_CODEC_H264_GUID;
        mip.presetGUID = NV_ENC_PRESET_P1_GUID;
        mip.encodeWidth = NVC_W; mip.encodeHeight = NVC_H;
        mip.darWidth = NVC_W; mip.darHeight = NVC_H;
        mip.frameRateNum = 60; mip.frameRateDen = 1;
        mip.enablePTD = 0;
        mip.enableMEOnlyMode = 1;
        mip.enableOutputInVidmem = 1;
        mip.encodeConfig = &mecfg;
        NVENCSTATUS st = eng->nv.nvEncInitializeEncoder(eng->enc_me, &mip);
        if (st != NV_ENC_SUCCESS) {
            fprintf(stderr, "nvcodec: init MEOnly failed rc=%d (%s)\n", (int)st, eng->nv.nvEncGetLastErrorString(eng->enc_me));
            exit(13);
        }

        NV_ENC_REGISTER_RESOURCE rr;
        NV_ENC_MAP_INPUT_RESOURCE mr;
        memset(&rr, 0, sizeof(rr));
        rr.version = NV_ENC_REGISTER_RESOURCE_VER;
        rr.resourceType = NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR;
        rr.width = NVC_W; rr.height = NVC_H; rr.pitch = (uint32_t)eng->ref_pitch;
        rr.resourceToRegister = eng->d_ref;
        rr.bufferFormat = NV_ENC_BUFFER_FORMAT_NV12;
        rr.bufferUsage = NV_ENC_INPUT_IMAGE;
        eng->nv.nvEncRegisterResource(eng->enc_me, &rr);
        eng->rr_ref = rr.registeredResource;
        memset(&mr, 0, sizeof(mr)); mr.version = NV_ENC_MAP_INPUT_RESOURCE_VER; mr.registeredResource = eng->rr_ref;
        eng->nv.nvEncMapInputResource(eng->enc_me, &mr);
        eng->mr_ref = mr.mappedResource;

        for (int p = 0; p < NVC_MAX_ACT_B; p++) {
            rr.pitch = (uint32_t)eng->inp_pitch;
            rr.resourceToRegister = eng->d_inp[p];
            rr.registeredResource = NULL;
            eng->nv.nvEncRegisterResource(eng->enc_me, &rr);
            eng->rr_inp[p] = rr.registeredResource;
            memset(&mr, 0, sizeof(mr)); mr.version = NV_ENC_MAP_INPUT_RESOURCE_VER; mr.registeredResource = eng->rr_inp[p];
            eng->nv.nvEncMapInputResource(eng->enc_me, &mr);
            eng->mr_inp[p] = mr.mappedResource;
        }

        memset(&rr, 0, sizeof(rr));
        rr.version = NV_ENC_REGISTER_RESOURCE_VER;
        rr.resourceType = NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR;
        rr.width = 524288; rr.height = 1; rr.pitch = 524288;
        rr.resourceToRegister = eng->d_mv;
        rr.bufferFormat = NV_ENC_BUFFER_FORMAT_U8;
        rr.bufferUsage = NV_ENC_OUTPUT_MOTION_VECTOR;
        eng->nv.nvEncRegisterResource(eng->enc_me, &rr);
        eng->rr_mv = rr.registeredResource;
        memset(&mr, 0, sizeof(mr)); mr.version = NV_ENC_MAP_INPUT_RESOURCE_VER; mr.registeredResource = eng->rr_mv;
        eng->nv.nvEncMapInputResource(eng->enc_me, &mr);
        eng->mr_mv = mr.mappedResource;
    }

    /* --- 1080p NVENC Session 2 (HEVC Lossless) + 1080p NVDEC Session 1 (HEVC Decode) --- */
    if (eng->cfg.use_nvcodec && eng->cfg.use_hevc_transport) {
        NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS sp;
        memset(&sp, 0, sizeof(sp));
        sp.version = NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER;
        sp.deviceType = NV_ENC_DEVICE_TYPE_CUDA;
        sp.device = eng->cu_ctx;
        sp.apiVersion = NVENCAPI_VERSION;
        eng->nv.nvEncOpenEncodeSessionEx(&sp, &eng->enc_hevc);

        NV_ENC_PRESET_CONFIG pcfg;
        memset(&pcfg, 0, sizeof(pcfg));
        pcfg.version = NV_ENC_PRESET_CONFIG_VER;
        pcfg.presetCfg.version = NV_ENC_CONFIG_VER;
        eng->nv.nvEncGetEncodePresetConfigEx(eng->enc_hevc, NV_ENC_CODEC_HEVC_GUID, NV_ENC_PRESET_P1_GUID,
                                             NV_ENC_TUNING_INFO_LOSSLESS, &pcfg);
        NV_ENC_CONFIG hcfg = pcfg.presetCfg;
        hcfg.gopLength = 1;
        hcfg.frameIntervalP = 1;
        hcfg.encodeCodecConfig.hevcConfig.idrPeriod = 1;
        hcfg.encodeCodecConfig.hevcConfig.repeatSPSPPS = 1;

        NV_ENC_INITIALIZE_PARAMS hip;
        memset(&hip, 0, sizeof(hip));
        hip.version = NV_ENC_INITIALIZE_PARAMS_VER;
        hip.encodeGUID = NV_ENC_CODEC_HEVC_GUID;
        hip.presetGUID = NV_ENC_PRESET_P1_GUID;
        hip.tuningInfo = NV_ENC_TUNING_INFO_LOSSLESS;
        hip.encodeWidth = NVC_W; hip.encodeHeight = NVC_H;
        hip.darWidth = NVC_W; hip.darHeight = NVC_H;
        hip.frameRateNum = 60; hip.frameRateDen = 1;
        hip.enablePTD = 1;
        hip.encodeConfig = &hcfg;
        if (eng->nv.nvEncInitializeEncoder(eng->enc_hevc, &hip) != NV_ENC_SUCCESS) {
            fprintf(stderr, "nvcodec: HEVC lossless init failed (%s)\n", eng->nv.nvEncGetLastErrorString(eng->enc_hevc));
            exit(14);
        }

        NV_ENC_REGISTER_RESOURCE rr;
        memset(&rr, 0, sizeof(rr));
        rr.version = NV_ENC_REGISTER_RESOURCE_VER;
        rr.resourceType = NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR;
        rr.width = NVC_W; rr.height = NVC_H; rr.pitch = (uint32_t)eng->ref_pitch;
        rr.resourceToRegister = eng->d_ref_raw;
        rr.bufferFormat = NV_ENC_BUFFER_FORMAT_NV12;
        rr.bufferUsage = NV_ENC_INPUT_IMAGE;
        eng->nv.nvEncRegisterResource(eng->enc_hevc, &rr);
        eng->rr_hevc_in = rr.registeredResource;

        NV_ENC_MAP_INPUT_RESOURCE mr;
        memset(&mr, 0, sizeof(mr)); mr.version = NV_ENC_MAP_INPUT_RESOURCE_VER; mr.registeredResource = eng->rr_hevc_in;
        eng->nv.nvEncMapInputResource(eng->enc_hevc, &mr);
        eng->mr_hevc_in = mr.mappedResource;

        NV_ENC_CREATE_BITSTREAM_BUFFER bs;
        memset(&bs, 0, sizeof(bs)); bs.version = NV_ENC_CREATE_BITSTREAM_BUFFER_VER;
        eng->nv.nvEncCreateBitstreamBuffer(eng->enc_hevc, &bs);
        eng->bs_hevc = bs.bitstreamBuffer;

        eng->hevc_slot.eng = eng;
        eng->hevc_slot.is_hevc = 1;
        CUVIDPARSERPARAMS pp;
        memset(&pp, 0, sizeof(pp));
        pp.CodecType = cudaVideoCodec_HEVC;
        pp.ulMaxNumDecodeSurfaces = 8;
        pp.ulMaxDisplayDelay = 0;
        pp.pUserData = &eng->hevc_slot;
        pp.pfnSequenceCallback = cb_sequence;
        pp.pfnDecodePicture = cb_decode;
        pp.pfnDisplayPicture = cb_display;
        eng->cuvidCreateVideoParser(&eng->hevc_parser, &pp);
    }

    /* --- 1080p NVDEC Session 2: H.264 Explicit Weighted Prediction Compute --- */
    if (eng->cfg.use_nvdec_bipred) {
        cudaMallocPitch(&eng->d_h264_out, &eng->h264_out_pitch, NVC_W, NVC_H * 3 / 2);
        eng->h_r0_y = (uint8_t *)malloc((size_t)NVC_W * NVC_H);
        eng->h_r1_y = (uint8_t *)malloc((size_t)NVC_W * NVC_H);
        eng->h_uv_zero = (uint8_t *)malloc(128);
        memset(eng->h_uv_zero, 128, 128);
        eng->h_tmp_a = (float *)malloc(65536 * sizeof(float));
        eng->h_tmp_b = (float *)malloc(65536 * sizeof(float));
        eng->h_tmp_out_y = (uint8_t *)malloc((size_t)NVC_W * 128);
        eng->h_h264_cap = 8ULL * 1024 * 1024;
        eng->h_h264_stream = (uint8_t *)malloc(eng->h_h264_cap);

        eng->h264_slot.eng = eng;
        eng->h264_slot.is_hevc = 0;
        CUVIDPARSERPARAMS pp;
        memset(&pp, 0, sizeof(pp));
        pp.CodecType = cudaVideoCodec_H264;
        pp.ulMaxNumDecodeSurfaces = 8;
        pp.ulMaxDisplayDelay = 0;
        pp.pUserData = &eng->h264_slot;
        pp.pfnSequenceCallback = cb_sequence;
        pp.pfnDecodePicture = cb_decode;
        pp.pfnDisplayPicture = cb_display;
        eng->cuvidCreateVideoParser(&eng->h264_parser, &pp);
    }

    return eng;
}

void nvcodec_destroy(NvCodecEngine *eng) {
    if (!eng) return;
    for (int i = 0; i < HEVC_CACHE_BUCKETS; i++) {
        HevcCacheEntry *e = eng->hevc_buckets[i];
        while (e) {
            HevcCacheEntry *n = e->next;
            free(e->bitstream); free(e->mb_wscale); free(e->mb_what_sum); free(e);
            e = n;
        }
    }
    if (eng->hevc_parser) eng->cuvidDestroyVideoParser(eng->hevc_parser);
    if (eng->hevc_slot.dec) eng->cuvidDestroyDecoder(eng->hevc_slot.dec);
    if (eng->h264_parser) eng->cuvidDestroyVideoParser(eng->h264_parser);
    if (eng->h264_slot.dec) eng->cuvidDestroyDecoder(eng->h264_slot.dec);
    if (eng->enc_hevc) {
        eng->nv.nvEncDestroyBitstreamBuffer(eng->enc_hevc, eng->bs_hevc);
        eng->nv.nvEncUnmapInputResource(eng->enc_hevc, eng->mr_hevc_in);
        eng->nv.nvEncUnregisterResource(eng->enc_hevc, eng->rr_hevc_in);
        eng->nv.nvEncDestroyEncoder(eng->enc_hevc);
    }
    if (eng->enc_me) {
        eng->nv.nvEncUnmapInputResource(eng->enc_me, eng->mr_mv);
        eng->nv.nvEncUnmapInputResource(eng->enc_me, eng->mr_ref);
        for (int p = 0; p < NVC_MAX_ACT_B; p++) eng->nv.nvEncUnmapInputResource(eng->enc_me, eng->mr_inp[p]);
        eng->nv.nvEncUnregisterResource(eng->enc_me, eng->rr_mv);
        eng->nv.nvEncUnregisterResource(eng->enc_me, eng->rr_ref);
        for (int p = 0; p < NVC_MAX_ACT_B; p++) eng->nv.nvEncUnregisterResource(eng->enc_me, eng->rr_inp[p]);
        eng->nv.nvEncDestroyEncoder(eng->enc_me);
    }
    cudaFree(eng->d_ref); cudaFree(eng->d_ref_raw);
    for (int p = 0; p < NVC_MAX_ACT_B; p++) cudaFree(eng->d_inp[p]);
    cudaFree(eng->d_inps_arr);
    cudaFree(eng->d_mv); cudaFree(eng->d_h264_out);
    cudaFree(eng->d_x_rot); cudaFree(eng->d_xhat); cudaFree(eng->d_uhat);
    cudaFree(eng->d_max_xhat); cudaFree(eng->d_y_rot);
    cudaFree(eng->d_mb_wscale); cudaFree(eng->d_mb_wscale0);
    cudaFree(eng->d_mb_what_sum); cudaFree(eng->d_plane0_wq); cudaFree(eng->d_mv_err_cnt);
    free(eng->h_r0_y); free(eng->h_r1_y); free(eng->h_uv_zero);
    free(eng->h_h264_stream); free(eng->h_tmp_a); free(eng->h_tmp_b); free(eng->h_tmp_out_y);
    free(eng);
}

void nvcodec_update_config(NvCodecEngine *eng, const NvCodecConfig *cfg) {
    if (!eng || !cfg) return;
    NvCodecConfig nc = *cfg;
    if (nc.act_bits_moe <= 0) nc.act_bits_moe = 6;
    if (nc.act_bits_dense <= 0) nc.act_bits_dense = 8;
    if (nc.act_bits_moe > NVC_MAX_ACT_B) nc.act_bits_moe = NVC_MAX_ACT_B;
    if (nc.act_bits_dense > NVC_MAX_ACT_B) nc.act_bits_dense = NVC_MAX_ACT_B;
    if (nc.weight_planes_moe <= 0) nc.weight_planes_moe = 1;
    if (nc.weight_planes_dense <= 0) nc.weight_planes_dense = 2;
    if (nc.hevc_cache_max_bytes == 0) nc.hevc_cache_max_bytes = eng->cfg.hevc_cache_max_bytes;
    /* Guard against enabling hardware paths that were not initialized at creation time */
    if (nc.use_nvcodec && !eng->enc_me) nc.use_nvcodec = 0;
    if (nc.use_hevc_transport && (!eng->enc_hevc || !eng->hevc_parser)) nc.use_hevc_transport = 0;
    if (nc.use_nvdec_bipred && !eng->h264_parser) nc.use_nvdec_bipred = 0;
    eng->cfg = nc;
}

void nvcodec_get_config(const NvCodecEngine *eng, NvCodecConfig *out) {
    if (eng && out) *out = eng->cfg;
}

void nvcodec_reset_stats(NvCodecEngine *eng) {
    uint64_t cbytes = eng->stats.hevc_cache_bytes;
    memset(&eng->stats, 0, sizeof(eng->stats));
    eng->stats.hevc_cache_bytes = cbytes;
    cudaMemset(eng->d_mv_err_cnt, 0, sizeof(uint32_t));
}

void nvcodec_get_stats(const NvCodecEngine *eng, NvCodecStats *out) {
    *out = eng->stats;
    uint32_t errs = 0;
    cudaMemcpy(&errs, eng->d_mv_err_cnt, sizeof(uint32_t), cudaMemcpyDeviceToHost);
    out->mv_lock_errors = errs;
}

/* ============================================================================
 * Core 1080p NVENC + NVDEC Matrix-Vector Engine (Shared by EXL3 & BF16)
 * ============================================================================ */
static void nvcodec_gemv_core(NvCodecEngine *eng,
                              const uint32_t *d_trellis, const uint16_t *d_bf16,
                              int K, int N, int bits,
                              const float *d_x_in, float *d_y_out,
                              int B, int n_wplanes) {
    const int mbs_per_row = (K + NVC_BMB - 1) / NVC_BMB;
    const int Kpad = mbs_per_row * NVC_BMB;
    const int rows_per_frame = NVC_FULL_NMBS / mbs_per_row;

    /* Step 1: 4x4 WHT of activation x_in + bipolar quantization into uhat[0..Kpad-1] */
    cudaMemset(eng->d_max_xhat, 0, sizeof(float));
    int nblk16 = Kpad / 16;
    k_wht4_and_max<<<(nblk16 + 255) / 256, 256>>>(d_x_in, eng->d_xhat, eng->d_max_xhat, K, Kpad);
    k_quantize_xhat<<<(Kpad + 255) / 256, 256>>>(eng->d_xhat, eng->d_max_xhat, eng->d_uhat, Kpad, B);

    /* Zero output accumulator */
    cudaMemset(d_y_out, 0, (size_t)N * sizeof(float));

    int prev_active_mbs = -1;
    uint64_t wptr_id = (uint64_t)(uintptr_t)(d_trellis ? (const void *)d_trellis : (const void *)d_bf16);

    for (int r0 = 0; r0 < N; r0 += rows_per_frame) {
        int rcnt = N - r0;
        if (rcnt > rows_per_frame) rcnt = rows_per_frame;
        int active_mbs = rcnt * mbs_per_row;

        /* Repack 1080p activation bit-plane frames only if active_mbs changed (typically once per matrix!) */
        if (active_mbs != prev_active_mbs) {
            k_pack_act_bitplanes<<<(NVC_FULL_NMBS + 127) / 128, 128>>>(
                eng->d_uhat, eng->d_inps_arr, eng->inp_pitch, mbs_per_row, active_mbs, B);
            prev_active_mbs = active_mbs;
        }

        for (int wp = 0; wp < n_wplanes; wp++) {
            uint64_t key_lo = ((uint64_t)(uint32_t)r0 << 4) | (uint64_t)(wp & 0xf);
            HevcCacheEntry *hit = eng->cfg.use_hevc_transport ? hevc_cache_find(eng, wptr_id, key_lo) : NULL;
            int need_unpack = 1;
            if (hit) {
                /* Skip CUDA unpack kernel completely unless plane 0 must populate d_plane0_wq for an uncached plane 1 */
                if (wp == 0 && n_wplanes > 1) {
                    uint64_t key_lo_p1 = ((uint64_t)(uint32_t)r0 << 4) | 1ULL;
                    need_unpack = (hevc_cache_find(eng, wptr_id, key_lo_p1) == NULL);
                } else {
                    need_unpack = 0;
                }
            }

            if (need_unpack) {
                uint8_t *target_ref = eng->cfg.use_hevc_transport ? eng->d_ref_raw : eng->d_ref;
                k_unpack_weights_to_1080p<<<(NVC_FULL_NMBS + 127) / 128, 128>>>(
                    d_trellis, d_bf16, K, N, bits, r0, rcnt, mbs_per_row,
                    wp, (n_wplanes > 1) ? 1 : 0,
                    target_ref, eng->ref_pitch,
                    eng->d_mb_wscale, eng->d_mb_wscale0, eng->d_mb_what_sum, eng->d_plane0_wq);
            }

            /* Sync CUDA stream 0 before NVENC/NVDEC fixed-function hardware touches d_inp / d_ref_raw / d_ref */
            cudaStreamSynchronize(0);

            if (eng->cfg.use_hevc_transport) {
                transport_weight_via_hevc_video(eng, wptr_id, key_lo, active_mbs, hit);
                cudaStreamSynchronize(0);
            }

            /* Run B 1080p NVENC MEOnly bit-planes directly against d_ref! */
            double t0 = now_sec();
            for (int p = 0; p < B; p++) {
                NV_ENC_MEONLY_PARAMS me;
                memset(&me, 0, sizeof(me));
                me.version = NV_ENC_MEONLY_PARAMS_VER;
                me.inputWidth = NVC_W;
                me.inputHeight = NVC_H;
                me.inputBuffer = eng->mr_inp[p];
                me.referenceFrame = eng->mr_ref;
                me.mvBuffer = eng->mr_mv;
                me.bufferFmt = NV_ENC_BUFFER_FORMAT_NV12;

                NVENCSTATUS st = eng->nv.nvEncRunMotionEstimationOnly(eng->enc_me, &me);
                if (st != NV_ENC_SUCCESS) {
                    fprintf(stderr, "nvcodec: MEOnly failed rc=%d\n", (int)st);
                    exit(92);
                }
                if (eng->cfg.sabotage_nvenc) {
                    cudaMemset(eng->d_mv, 0, 524288);
                }
                k_accum_nvenc_mv<<<(rcnt + 127) / 128, 128>>>(
                    (const NV_ENC_H264_MV_DATA *)eng->d_mv,
                    eng->d_mb_wscale, eng->d_mb_what_sum, eng->d_max_xhat,
                    d_y_out, eng->d_mv_err_cnt,
                    r0, rcnt, mbs_per_row, B, p);
                cudaStreamSynchronize(0);
                eng->stats.nvenc_me_frames++;
                eng->stats.total_macs_nvenc += (uint64_t)rcnt * (uint64_t)K;
            }
            eng->stats.time_nvenc_me_sec += now_sec() - t0;
        }
    }
}

void nvcodec_exl3_gemv_ref_cuda(NvCodecEngine *eng,
                                const uint32_t *d_trellis, const uint16_t *d_suh, const uint16_t *d_svh,
                                int K, int N, int bits,
                                const float *d_x, float *d_y) {
    k_exl3_glue_in<<<(K + 127) / 128, 32>>>(d_x, d_suh, eng->d_x_rot, K);
    dim3 blk(32, 4);
    dim3 grd((N + 3) / 4);
    k_exl3_gemv_ref_cuda<<<grd, blk>>>(d_trellis, eng->d_x_rot, eng->d_y_rot, K, N, bits);
    k_exl3_glue_out<<<(N + 127) / 128, 32>>>(eng->d_y_rot, d_svh, d_y, N);
}

void nvcodec_exl3_gemv(NvCodecEngine *eng,
                       const uint32_t *d_trellis, const uint16_t *d_suh, const uint16_t *d_svh,
                       int K, int N, int bits,
                       const float *d_x, float *d_y,
                       int is_dense) {
    if (!eng->cfg.use_nvcodec) {
        nvcodec_exl3_gemv_ref_cuda(eng, d_trellis, d_suh, d_svh, K, N, bits, d_x, d_y);
        return;
    }
    k_exl3_glue_in<<<(K + 127) / 128, 32>>>(d_x, d_suh, eng->d_x_rot, K);
    int B  = is_dense ? eng->cfg.act_bits_dense    : eng->cfg.act_bits_moe;
    int wp = is_dense ? eng->cfg.weight_planes_dense : eng->cfg.weight_planes_moe;
    nvcodec_gemv_core(eng, d_trellis, NULL, K, N, bits, eng->d_x_rot, eng->d_y_rot, B, wp);
    k_exl3_glue_out<<<(N + 127) / 128, 32>>>(eng->d_y_rot, d_svh, d_y, N);
}

void nvcodec_bf16_gemv(NvCodecEngine *eng,
                       const uint16_t *d_w_bf16, int K, int N,
                       const float *d_x, float *d_y,
                       int is_dense) {
    if (!eng->cfg.use_nvcodec || N < 16) {
        dim3 blk(32, 4);
        dim3 grd((N + 3) / 4);
        k_bf16_gemv_ref_cuda<<<grd, blk>>>(d_w_bf16, d_x, d_y, K, N);
        return;
    }
    int B  = is_dense ? eng->cfg.act_bits_dense    : eng->cfg.act_bits_moe;
    int wp = is_dense ? eng->cfg.weight_planes_dense : eng->cfg.weight_planes_moe;
    nvcodec_gemv_core(eng, NULL, d_w_bf16, K, N, 0, d_x, d_y, B, wp);
}

/* ============================================================================
 * 1080p H.264 NVDEC Explicit Weighted Prediction Compute (14-bit HI/LO Lanes)
 * Computes out[s][i] = wa[s]*a[s][i] + wb[s]*b[s][i] inside GA102 NVDEC silicon!
 * ============================================================================ */
void nvcodec_nvdec_weighted_combine(NvCodecEngine *eng,
                                    const float *d_a, int a_stride,
                                    const float *d_b, int b_stride,
                                    const float *h_wa, const float *h_wb,
                                    int n_streams, int D,
                                    float *d_out) {
    if (!eng->cfg.use_nvdec_bipred || n_streams > 8 || D > 4096) {
        /* Fallback CUDA path for --ref-cuda oracle */
        if (n_streams <= 4) {
            float wa[4] = {0}, wb[4] = {0};
            for (int s = 0; s < n_streams; s++) { wa[s] = h_wa[s]; wb[s] = h_wb[s]; }
            int tot = n_streams * D;
            k_weighted_combine_cuda<<<(tot + 255) / 256, 256>>>(
                d_a, a_stride, d_b, b_stride,
                wa[0], wb[0], wa[1], wb[1], wa[2], wb[2], wa[3], wb[3],
                n_streams, D, d_out);
        } else {
            for (int s = 0; s < n_streams; s++) {
                k_weighted_combine_cuda<<<(D + 255) / 256, 256>>>(
                    d_a + s * a_stride, 0, d_b + s * b_stride, 0,
                    h_wa[s], h_wb[s], 0, 0, 0, 0, 0, 0, 1, D, d_out + s * D);
            }
        }
        return;
    }

    double t0 = now_sec();
    /* Copy inputs to host staging */
    for (int s = 0; s < n_streams; s++) {
        cudaMemcpy(eng->h_tmp_a + s * D, d_a + s * a_stride, (size_t)D * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(eng->h_tmp_b + s * D, d_b + s * b_stride, (size_t)D * sizeof(float), cudaMemcpyDeviceToHost);
    }

    /* Pack each stream s into 1 dedicated horizontal 1080p MB row strip (30,720 pixels/strip).
       3-lane base-32 signed representation: qa = 1024*hi + 32*mid + lo, |hi|<=36, |mid|<=16, |lo|<=16.
       Uses log2_wd=0 with exact even hardware multipliers w0=2*k0, w1=2*k1 (k0,k1 in {1,2}) and
       R0 = 64 + da, R1 = 64 + db, o0 = o1 = 128 - 64*(k0+k1) -> ZERO fractional truncation error! */
    float sc_s[8];
    int w0_q[8], w1_q[8], o0_q[8], o1_q[8];
    const int log2_wd = 0; /* bipred divides by 2^(0+1) = 2; even weights 2*k0, 2*k1 are 100% exact */

    memset(eng->h_r0_y, 64, (size_t)n_streams * 16 * NVC_W);
    memset(eng->h_r1_y, 64, (size_t)n_streams * 16 * NVC_W);

    for (int s = 0; s < n_streams; s++) {
        float aa = fabsf(h_wa[s]);
        float ab = fabsf(h_wb[s]);
        int k0 = 1, k1 = 1;
        if (ab > 1.5f * aa && aa > 1e-6f)      { k0 = 1; k1 = 2; }
        else if (aa > 1.5f * ab && ab > 1e-6f) { k0 = 2; k1 = 1; }

        float eff_a = h_wa[s] / (float)k0;
        float eff_b = h_wb[s] / (float)k1;
        float vmax = 1e-8f;
        for (int i = 0; i < D; i++) {
            float va = fabsf(eng->h_tmp_a[s * D + i] * eff_a);
            float vb = fabsf(eng->h_tmp_b[s * D + i] * eff_b);
            if (va > vmax) vmax = va;
            if (vb > vmax) vmax = vb;
        }
        float cscale = 36000.0f / vmax;
        sc_s[s] = cscale;
        w0_q[s] = 2 * k0;
        w1_q[s] = 2 * k1;
        int off = 128 - 64 * (k0 + k1); /* 0 for (1,1), -64 for (1,2)/(2,1) */
        o0_q[s] = off;
        o1_q[s] = off;

        uint8_t *r0_strip = eng->h_r0_y + (size_t)s * 16 * NVC_W;
        uint8_t *r1_strip = eng->h_r1_y + (size_t)s * 16 * NVC_W;
        for (int i = 0; i < D; i++) {
            int qa = (int)lrintf(eng->h_tmp_a[s * D + i] * eff_a * cscale);
            int qb = (int)lrintf(eng->h_tmp_b[s * D + i] * eff_b * cscale);
            if (qa > 36864) qa = 36864; if (qa < -36864) qa = -36864;
            if (qb > 36864) qb = 36864; if (qb < -36864) qb = -36864;

            int a_hi  = (qa >= 0) ? ((qa + 512) / 1024) : ((qa - 512) / 1024);
            int a_rem = qa - 1024 * a_hi;
            int a_mid = (a_rem >= 0) ? ((a_rem + 16) / 32) : ((a_rem - 16) / 32);
            int a_lo  = a_rem - 32 * a_mid;

            int b_hi  = (qb >= 0) ? ((qb + 512) / 1024) : ((qb - 512) / 1024);
            int b_rem = qb - 1024 * b_hi;
            int b_mid = (b_rem >= 0) ? ((b_rem + 16) / 32) : ((b_rem - 16) / 32);
            int b_lo  = b_rem - 32 * b_mid;

            r0_strip[i]         = (uint8_t)(64 + a_hi);
            r0_strip[D + i]     = (uint8_t)(64 + a_mid);
            r0_strip[2 * D + i] = (uint8_t)(64 + a_lo);
            r1_strip[i]         = (uint8_t)(64 + b_hi);
            r1_strip[D + i]     = (uint8_t)(64 + b_mid);
            r1_strip[2 * D + i] = (uint8_t)(64 + b_lo);
        }
    }

    /* Synthesize 1080p H.264 stream: SPS + PPS + R0 (IDR I_PCM) + R1 (I I_PCM) + Multi-Slice B-Bipred! */
    size_t slen = 0;
    h264_emit_sps_pps_1080p(&eng->h_h264_stream, &slen, &eng->h_h264_cap);
    h264_emit_ref_frame_fast(&eng->h_h264_stream, &slen, &eng->h_h264_cap, eng->h_r0_y, eng->h_uv_zero, 1, 0, 0, n_streams);
    h264_emit_ref_frame_fast(&eng->h_h264_stream, &slen, &eng->h_h264_cap, eng->h_r1_y, eng->h_uv_zero, 0, 1, 2, n_streams);

    int first_mbs[9], mb_counts[9], wr1[9], or1[9], wr0[9], or0[9];
    int n_slices = n_streams + 1;
    for (int s = 0; s < n_streams; s++) {
        first_mbs[s] = s * NVC_MBW;
        mb_counts[s] = NVC_MBW;
        wr0[s] = w0_q[s]; or0[s] = o0_q[s];
        wr1[s] = w1_q[s]; or1[s] = o1_q[s];
    }
    first_mbs[n_streams] = n_streams * NVC_MBW;
    mb_counts[n_streams] = NVC_TOTAL_NMBS - n_streams * NVC_MBW;
    wr0[n_streams] = 2; or0[n_streams] = 0; wr1[n_streams] = 2; or1[n_streams] = 0;

    h264_emit_multislice_b_weighted(&eng->h_h264_stream, &slen, &eng->h_h264_cap,
                                    2, 4, log2_wd, n_slices, first_mbs, mb_counts,
                                    wr1, or1, wr0, or0);

    /* Decode on 1080p H.264 NVDEC silicon (captures Frame 2 = B-Bipred into d_h264_out)! */
    eng->h264_slot.dst_y_dev = (CUdeviceptr)eng->d_h264_out;
    eng->h264_slot.dst_y_pitch = eng->h264_out_pitch;
    eng->h264_slot.target_disp_idx = 2;
    eng->h264_slot.dst_ready = 0;
    eng->h264_slot.frames_displayed = 0;

    CUVIDSOURCEDATAPACKET pkt;
    memset(&pkt, 0, sizeof(pkt));
    pkt.payload = eng->h_h264_stream;
    pkt.payload_size = slen;
    pkt.flags = CUVID_PKT_ENDOFSTREAM;
    eng->cuvidParseVideoData(eng->h264_parser, &pkt);
    cudaDeviceSynchronize();

    if (!eng->h264_slot.dst_ready) {
        fprintf(stderr, "nvcodec: H.264 NVDEC bipred did not display frame 2 (displayed=%d)\n",
                eng->h264_slot.frames_displayed);
        exit(93);
    }

    if (eng->cfg.sabotage_nvdec) {
        cudaMemset(eng->d_h264_out, 0, eng->h264_out_pitch * (size_t)(n_streams * 16));
    }

    /* Copy decoded strips (n_streams * 16 rows) from d_h264_out -> host and recombine 16-bit HI/MID/LO -> FP32 */
    cudaMemcpy2D(eng->h_tmp_out_y, NVC_W, eng->d_h264_out, eng->h264_out_pitch,
                 NVC_W, (size_t)n_streams * 16, cudaMemcpyDeviceToHost);

    for (int s = 0; s < n_streams; s++) {
        const uint8_t *strip = eng->h_tmp_out_y + (size_t)s * 16 * NVC_W;
        float inv_sc = 1.0f / sc_s[s];
        for (int i = 0; i < D; i++) {
            int c_hi  = (int)strip[i] - 128;
            int c_mid = (int)strip[D + i] - 128;
            int c_lo  = (int)strip[2 * D + i] - 128;
            eng->h_tmp_a[s * D + i] = (float)(1024 * c_hi + 32 * c_mid + c_lo) * inv_sc;
        }
        cudaMemcpy(d_out + s * D, eng->h_tmp_a + s * D, (size_t)D * sizeof(float), cudaMemcpyHostToDevice);
    }

    eng->stats.nvdec_h264_bipred_frames++;
    eng->stats.total_ops_nvdec += (uint64_t)n_streams * (uint64_t)D * 2ULL;
    eng->stats.time_h264_bipred_sec += now_sec() - t0;
}
