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
#include <pthread.h>

#include "ffnvcodec/dynlink_cuda.h"
#include "ffnvcodec/dynlink_cuviddec.h"
#include "ffnvcodec/dynlink_nvcuvid.h"
#include "ffnvcodec/nvEncodeAPI.h"

/* ============================================================================
 * 4K Multi-Tier Async NVENC + NVDEC Video-Coding Compute Architecture (GA102)
 *
 * 4 fixed-width W=4096 (256 MBs/row) codec tiers eliminating dead MB padding:
 *   Tier 0: 4096 x  384 ->  6,144 MBs (MoE down, k/v, router, out_proj tail)
 *   Tier 1: 4096 x 1024 -> 16,384 MBs (HC down/up, GDN/Attn/PLE tails)
 *   Tier 2: 4096 x 2048 -> 32,768 MBs (GDN/Attn out_proj head, PLE val, MoE tail)
 *   Tier 3: 4096 x 4096 -> 65,536 MBs (lm_head, GDN qkv, Attn q, fused 9-12x MoE)
 *
 * Biprediction weighted combine runs on micro-res 512x64 H.264 NVDEC (99 KB,
 * 0.84 ms/call, 96.25 dB SQNR = 27.7x faster than 1080p bipred).
 * ============================================================================ */
#define NVC_W            4096
#define NVC_MBW          256   /* 4096 / 16 */
#define NVC_MAX_H        4096
#define NVC_MAX_MBH      256
#define NVC_MAX_NMBS     (NVC_MBW * NVC_MAX_MBH) /* 65536 */
#define NVC_NUM_TIERS    4

static const int NVC_TIER_H[NVC_NUM_TIERS]    = {  400,  1024,  2048,  4096 };
static const int NVC_TIER_NMBS[NVC_NUM_TIERS] = { 6400, 16384, 32768, 65536 };

#define NVC_DATA_BLKS    14    /* 2 diagonal pilot blocks (b=0, b=15) + 14 data 4x4 blocks */
#define NVC_BMB          (NVC_DATA_BLKS * 16) /* 224 weights/MACs per 16x16 MB */
#define NVC_CSCALE       7     /* B = 128 + 7*(H4*s*H4^T) in [16,240] -> |B_hat| = 112 */
#define NVC_SATD_BASE    ((int64_t)NVC_DATA_BLKS * 128 * NVC_CSCALE) /* 12544 */
#define NVC_MAX_ACT_B    8
#define NVC_MV_BUF_BYTES (2 * 1024 * 1024) /* 2 MiB >= 65536 * sizeof(NV_ENC_H264_MV_DATA) */
#define NVC_MAX_FUSED    32
#define NVC_MAX_BANDS    32
#define EXL3_WHT128_SC   0.08838834764831845f

/* Micro-res 512x64 H.264 NVDEC 3-lane weighted biprediction constants */
#define BP_W             512
#define BP_H             64
#define BP_MBW           32
#define BP_MBH           4
#define BP_TOTAL_NMBS    128

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static inline int pick_tier_for_mbs(int nmbs) {
    for (int t = 0; t < NVC_NUM_TIERS; t++) {
        if (nmbs <= NVC_TIER_NMBS[t]) return t;
    }
    return NVC_NUM_TIERS - 1;
}

/* ============================================================================
 * Dynamic Driver / NVENC / CUVID Function Typedefs
 * ============================================================================ */
typedef CUresult (*p_cuCtxGetCurrent)(CUcontext *);
typedef CUresult (*p_cuCtxSetCurrent)(CUcontext);
typedef CUresult (*p_cuMemcpy2DAsync_v2)(const CUDA_MEMCPY2D *, CUstream);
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
 * Flat-Pilot HEVC Lossless Weight Atlas Cache (Host RAM Annex-B Bitstreams)
 * ============================================================================ */
typedef struct HevcCacheEntry {
    uint64_t key_hi;
    uint64_t key_lo;
    uint8_t *bitstream;
    uint32_t size;
    int      tier;
    int      active_mbs;
    int      copy_h;
    float   *mb_wscale;
    int32_t *mb_what_sum;
    struct HevcCacheEntry *next;
} HevcCacheEntry;

#define HEVC_CACHE_BUCKETS 32768

/* Band descriptor inside a 4096xH ME-Only frame (uploaded to device constant/scratch) */
typedef struct {
    int mb_start;      /* aligned to 256 MBs -> y_px = (mb_start / 256) * 16 */
    int active_mbs;    /* rcnt * mbs_per_row */
    int r0;            /* starting output row inside op's y_rot */
    int rcnt;          /* rows in this band */
    int mbs_per_row;
    int op_idx;        /* index into batch uhat / max_xhat / y_rot */
    int bit_plane;     /* -1 = normal multi-pass (all B planes); >=0 = single-pass spatial plane */
    int y_rot_offset;  /* base offset in d_y_rot_pool for op_idx */
} FrameBand;

/* Async NVDEC Decode Job Item (one sub-tile inside a slot's 4096xH d_ref[slot]) */
typedef struct {
    const uint8_t *bs_ptr;
    uint32_t       bs_size;
    uint8_t       *owned_bs;      /* non-NULL if uncached temp buffer to free after decode */
    const float   *h_wscale;      /* host pointer to mb_wscale[active_mbs] (or NULL if already on GPU) */
    const int32_t *h_what_sum;    /* host pointer to mb_what_sum[active_mbs] */
    float         *owned_wscale;
    int32_t       *owned_what_sum;
    int            tier;
    int            mb_start;      /* destination MB offset in d_ref[slot] (multiple of 256) */
    int            active_mbs;
    int            copy_h;        /* luma rows to copy into d_ref[slot] + (mb_start/256)*16*pitch */
    int            use_nvdec;     /* 1 = decode bs_ptr via NVDEC; 0 = already unpacked into d_ref[slot] */
} DecItem;

typedef struct {
    int     slot;                 /* 0 or 1 -> d_ref[slot] */
    int     me_tier;              /* ME-Only tier height for pilot stamping & sabotage */
    int     n_items;
    DecItem items[NVC_MAX_BANDS];
    int     replicates;           /* >1 for spatial bit-plane or multi-token VRAM replication */
    int     rep_stride_rows;      /* pixel row stride per replicate */
    int     rep_stride_mbs;       /* MB stride per replicate */
    int     rep_src_mbs;          /* active_mbs of source tile 0 */
    int     active;
    int     done;
} DecJob;

typedef struct {
    NvCodecEngine *eng;
    CUvideodecoder dec;
    CUdeviceptr    dst_y_dev;
    size_t         dst_y_pitch;
    int            copy_h;
    int            dst_ready;
    int            target_disp_idx;
    int            width, height;
    int            is_hevc;
    int            frames_displayed;
    cudaStream_t   stream;        /* non-blocking dec_stream for HEVC; NULL (stream 0) for bipred */
} NvDecSlot;

struct NvCodecEngine {
    NvCodecConfig cfg;
    NvCodecStats  stats;

    void *libcuda;
    void *libcuvid;
    void *libnvenc;
    p_cuCtxGetCurrent         cuCtxGetCurrent;
    p_cuCtxSetCurrent         cuCtxSetCurrent;
    p_cuMemcpy2DAsync_v2      cuMemcpy2DAsync;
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

    /* Shared 4096x4096 NV12 surfaces (double-buffered d_ref[2], B activation planes, B MV buffers) */
    uint8_t  *d_ref[2];
    uint8_t  *d_ref_raw[NVC_NUM_TIERS]; /* dedicated per-tier staging with guaranteed UV=128 */
    size_t    ref_pitch;
    size_t    raw_pitch[NVC_NUM_TIERS];
    uint8_t  *d_inp[NVC_MAX_ACT_B];
    uint8_t **d_inps_arr;
    size_t    inp_pitch;
    uint8_t  *d_mv[NVC_MAX_ACT_B];
    uint8_t **d_mvs_arr;

    /* 4 Fixed-Height NVENC H.264 ME-Only Sessions (4096 x {384, 1024, 2048, 4096}) */
    void                 *enc_me[NVC_NUM_TIERS];
    NV_ENC_REGISTERED_PTR rr_ref[NVC_NUM_TIERS][2];
    NV_ENC_INPUT_PTR      mr_ref[NVC_NUM_TIERS][2];
    NV_ENC_REGISTERED_PTR rr_inp[NVC_NUM_TIERS][NVC_MAX_ACT_B];
    NV_ENC_INPUT_PTR      mr_inp[NVC_NUM_TIERS][NVC_MAX_ACT_B];
    NV_ENC_REGISTERED_PTR rr_mv[NVC_NUM_TIERS][NVC_MAX_ACT_B];
    NV_ENC_OUTPUT_PTR     mr_mv[NVC_NUM_TIERS][NVC_MAX_ACT_B];

    /* 4 Fixed-Height NVENC HEVC Lossless Encoders + 4 NVDEC HEVC Decoders */
    void                 *enc_hevc[NVC_NUM_TIERS];
    NV_ENC_REGISTERED_PTR rr_hevc_in[NVC_NUM_TIERS];
    NV_ENC_INPUT_PTR      mr_hevc_in[NVC_NUM_TIERS];
    NV_ENC_OUTPUT_PTR     bs_hevc[NVC_NUM_TIERS];
    CUvideoparser         hevc_parser[NVC_NUM_TIERS];
    NvDecSlot             hevc_slot[NVC_NUM_TIERS];

    /* Dedicated Async NVDEC Worker Thread + Non-Blocking CUDA Stream */
    cudaStream_t    dec_stream;
    pthread_t       dec_thread;
    pthread_mutex_t dec_mu;
    pthread_cond_t  dec_cv_work;
    pthread_cond_t  dec_cv_done;
    int             dec_thread_alive;
    int             dec_shutdown;
    DecJob          dec_job;

    /* Persistent cross-call double-buffer slot + zero-bubble lookahead prefetch state */
    int             cur_slot;
    int             pf_valid;
    int             pf_slot;
    uint64_t        pf_sig;

    /* Micro-Res 512x64 H.264 NVDEC Weighted Biprediction Compute Engine */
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

    /* Host RAM HEVC Weight Video Atlas Cache */
    HevcCacheEntry *hevc_buckets[HEVC_CACHE_BUCKETS];

    /* Persistent GPU Scratch Pools (sized for up to NVC_MAX_FUSED concurrent ops / batch tokens) */
    float     *d_x_rot_pool;       /* [NVC_MAX_FUSED * 16384] */
    float     *d_xhat_pool;        /* [NVC_MAX_FUSED * 16384] */
    int32_t   *d_uhat_pool;        /* [NVC_MAX_FUSED * 16384] */
    float     *d_max_xhat_pool;    /* [NVC_MAX_FUSED] */
    float     *d_y_rot_pool;       /* [524288] (lm_head 248320 OR 32 x 16384 fused outputs) */
    float     *d_mb_wscale[2];     /* [NVC_MAX_NMBS] per double-buffer slot */
    float     *d_mb_wscale0;       /* [NVC_MAX_NMBS] plane-0 scale for 2-plane mode */
    int32_t   *d_mb_what_sum[2];   /* [NVC_MAX_NMBS] per double-buffer slot */
    int8_t    *d_plane0_wq;        /* [NVC_MAX_NMBS * NVC_BMB] for 2-plane residual */
    FrameBand *d_bands;            /* [NVC_MAX_BANDS] device copy */
    uint32_t  *d_mv_err_cnt;       /* scalar [1] atomic counter of mv != (0,0) */
    /* Host staging for uncached wscale/what_sum transfers */
    float     *h_stage_wscale;
    int32_t   *h_stage_what_sum;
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

static __device__ __forceinline__ float dev_exl3_fetch_weight(
        const uint32_t * __restrict__ trellis, int nt_total, int bits, int k, int n) {
    const int kt = k >> 4;
    const int nt = n >> 4;
    const int r  = k & 15;
    const int c  = n & 15;
    const int nw = 8 * bits;
    const int nbits = 256 * bits;
    const uint32_t *tw = trellis + ((size_t)kt * nt_total + nt) * nw;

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
 * CUDA Kernels: EXL3 Glue, Flat-Pilot Weight Unpack, Pilot Stamp, Banded Pack/Accum
 * ============================================================================ */
static __global__ void k_exl3_glue_in(const float * __restrict__ x, const uint16_t * __restrict__ suh,
                                      float * __restrict__ x_rot, int K) {
    const int chunk = blockIdx.x;
    const int lane = threadIdx.x;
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

/* Stamp deterministic dual-corner Gold-code pilots (b=0 and b=15) onto d_ref[slot] AFTER NVDEC decode!
   Keeping pilots flat 128 during HEVC transport saves 21% bitstream size and speeds NVDEC +20.5%. */
static __global__ void k_stamp_pilots(uint8_t * __restrict__ d_ref, size_t pitch, int total_mbs) {
    int mb = blockIdx.x * blockDim.x + threadIdx.x;
    if (mb >= total_mbs) return;
    int mby = mb / NVC_MBW;
    int mbx = mb % NVC_MBW;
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
}

/* Pack activation bit-planes across arbitrary vertical bands inside a 4096xH frame!
   Supports BOTH:
     - Normal multi-pass mode (n_passes = B, band.bit_plane == -1): packs plane p into d_inps[p]
     - Spatial single-pass mode (n_passes = 1, band.bit_plane >= 0): packs band's specific plane into d_inps[0] */
static __global__ void k_pack_act_banded(
        const int32_t * __restrict__ d_uhat_pool,
        const FrameBand * __restrict__ d_bands, int n_bands,
        uint8_t * const * __restrict__ d_inps,
        size_t pitch, int total_mbs, int n_passes) {
    int mb = blockIdx.x * blockDim.x + threadIdx.x;
    if (mb >= total_mbs) return;
    int mby = mb / NVC_MBW;
    int mbx = mb % NVC_MBW;

    /* Find which band owns this MB (n_bands <= 32, tiny linear scan in L1/const) */
    int found = -1;
    for (int i = 0; i < n_bands; i++) {
        int s = d_bands[i].mb_start;
        if (mb >= s && mb < s + d_bands[i].active_mbs) {
            found = i;
            break;
        }
    }

    uint32_t prng = 0x9E3779B9u ^ ((uint32_t)mb * 2654435761u);
    uint8_t pilot0[16], pilot1[16];
#pragma unroll
    for (int i = 0; i < 16; i++) pilot0[i] = (dev_xorshift(prng) & 1u) ? 255 : 0;
#pragma unroll
    for (int i = 0; i < 16; i++) pilot1[i] = (dev_xorshift(prng) & 1u) ? 255 : 0;

    int local_mb = (found >= 0) ? (mb - d_bands[found].mb_start) : 0;
    int g = (found >= 0) ? (local_mb % d_bands[found].mbs_per_row) : 0;
    const int32_t *uhat = (found >= 0) ? (d_uhat_pool + (size_t)d_bands[found].op_idx * 16384) : NULL;
    int fixed_p = (found >= 0) ? d_bands[found].bit_plane : -1;

    for (int pass = 0; pass < n_passes; pass++) {
        uint8_t *frame = d_inps[pass];
        int p = (fixed_p >= 0) ? fixed_p : pass;
#pragma unroll
        for (int y = 0; y < 4; y++) {
            uint8_t *rowp0 = frame + (size_t)(mby * 16 + y) * pitch + (mbx * 16);
            rowp0[0] = pilot0[y*4+0]; rowp0[1] = pilot0[y*4+1];
            rowp0[2] = pilot0[y*4+2]; rowp0[3] = pilot0[y*4+3];
            uint8_t *rowp1 = frame + (size_t)(mby * 16 + 12 + y) * pitch + (mbx * 16 + 12);
            rowp1[0] = pilot1[y*4+0]; rowp1[1] = pilot1[y*4+1];
            rowp1[2] = pilot1[y*4+2]; rowp1[3] = pilot1[y*4+3];
        }
        for (int b = 1; b <= NVC_DATA_BLKS; b++) {
            int by = (b >> 2) * 4;
            int bx = (b & 3) * 4;
            if (found < 0) {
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

/* Unpack EXL3-MCG (or BF16) weight chunk into a 4096xH_tier staging frame.
   If write_pilots == 0 (HEVC lossless transport): writes flat 128 into pilot slots b=0, b=15
   for +20.5% faster NVDEC & -21% RAM!
   wrange_cap: 104 for 8bpw dense (full dynamic range), 48..104 for 4bpw MoE native entropy. */
static __global__ void k_unpack_weights_tier(
        const uint32_t * __restrict__ d_trellis, const uint16_t * __restrict__ d_bf16,
        int K, int N, int bits, int row_start, int rows_in_chunk, int mbs_per_row,
        int plane, int save_for_plane1, int write_pilots, int wrange_cap,
        uint8_t * __restrict__ d_ref, size_t pitch, int dst_mb_off, int tier_total_mbs,
        float * __restrict__ d_mb_wscale, float * __restrict__ d_mb_wscale0,
        int32_t * __restrict__ d_mb_what_sum, int8_t * __restrict__ d_plane0_wq) {
    int local_mb = blockIdx.x * blockDim.x + threadIdx.x;
    if (local_mb >= tier_total_mbs) return;
    int mb = dst_mb_off + local_mb;
    int mby = mb / NVC_MBW;
    int mbx = mb % NVC_MBW;

    if (write_pilots) {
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
    } else {
        /* Flat 128 in pilot corners b=0 and b=15 for maximum HEVC lossless compression */
#pragma unroll
        for (int y = 0; y < 4; y++) {
            uint8_t *r0 = d_ref + (size_t)(mby * 16 + y) * pitch + (mbx * 16);
            r0[0] = 128; r0[1] = 128; r0[2] = 128; r0[3] = 128;
            uint8_t *r1 = d_ref + (size_t)(mby * 16 + 12 + y) * pitch + (mbx * 16 + 12);
            r1[0] = 128; r1[1] = 128; r1[2] = 128; r1[3] = 128;
        }
    }

    int total_active = rows_in_chunk * mbs_per_row;
    if (local_mb >= total_active) {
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

    int local_r = local_mb / mbs_per_row;
    int g = local_mb % mbs_per_row;
    int n_out = row_start + local_r;
    int nt_total = N >> 4;

    float wvals[NVC_BMB];
    float sc0_inv = (plane == 1) ? (1.0f / fmaxf(d_mb_wscale0[local_mb], 1e-8f)) : 0.0f;
    const int8_t *p0_ptr = (plane == 1) ? (d_plane0_wq + (size_t)local_mb * NVC_BMB) : NULL;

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

    float cap_f = (float)wrange_cap;
    float sc = cap_f / max_what;
    int32_t wsum = 0;
    int8_t *p0_save = (plane == 0 && save_for_plane1) ? (d_plane0_wq + (size_t)local_mb * NVC_BMB) : NULL;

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
    if (plane == 0 && save_for_plane1) d_mb_wscale0[local_mb] = sc;
    d_mb_what_sum[mb] = wsum;
}

/* Fused single-launch accumulation across ALL B NVENC MV output buffers AND ALL bands!
   Eliminates B-1 stream syncs and accumulates directly into d_y_rot_pool[band.y_rot_offset + r0 + local_r]. */
static __global__ void k_accum_nvenc_mv_banded(
        uint8_t * const * __restrict__ d_mvs,
        const float * __restrict__ d_mb_wscale,
        const int32_t * __restrict__ d_mb_what_sum,
        const float * __restrict__ d_max_xhat_pool,
        const FrameBand * __restrict__ d_bands,
        float * __restrict__ d_y_rot_pool,
        uint32_t * __restrict__ d_mv_err_cnt,
        int B, int n_passes) {
    int bi = blockIdx.y;
    FrameBand bd = d_bands[bi];
    int local_r = blockIdx.x * blockDim.x + threadIdx.x;
    if (local_r >= bd.rcnt) return;

    float mx = fmaxf(d_max_xhat_pool[bd.op_idx], 1e-8f);
    int qmax = (1 << (B - 1)) - 1;
    float inv_xsc = mx / (float)qmax;

    float sum_r = 0.0f;
    int mb_base = bd.mb_start + local_r * bd.mbs_per_row;

    if (bd.bit_plane >= 0) {
        /* Spatial bit-plane packing: single pass in d_mvs[0], atomicAdd into shared output row */
        const NV_ENC_H264_MV_DATA *mv0 = (const NV_ENC_H264_MV_DATA *)d_mvs[0];
        int p = bd.bit_plane;
        float wt = 0.5f * (float)(1 << p);
        for (int g = 0; g < bd.mbs_per_row; g++) {
            int mb = mb_base + g;
            NV_ENC_H264_MV_DATA m = mv0[mb];
            if (m.mv[0].mvx != 0 || m.mv[0].mvy != 0) atomicAdd(d_mv_err_cnt, 1u);
            int64_t dot_p = 2LL * (NVC_SATD_BASE - (int64_t)m.mbCost);
            float contrib = wt * (float)dot_p;
            if (p == 0) contrib -= 0.5f * (float)d_mb_what_sum[mb];
            sum_r += contrib / (16.0f * d_mb_wscale[mb]) * inv_xsc;
        }
        atomicAdd(&d_y_rot_pool[bd.y_rot_offset + bd.r0 + local_r], sum_r);
    } else {
        /* Standard multi-pass: read all n_passes == B MV buffers in ONE register loop! */
        for (int g = 0; g < bd.mbs_per_row; g++) {
            int mb = mb_base + g;
            float acc_mb = -0.5f * (float)d_mb_what_sum[mb];
            for (int p = 0; p < n_passes; p++) {
                const NV_ENC_H264_MV_DATA *mvp = (const NV_ENC_H264_MV_DATA *)d_mvs[p];
                NV_ENC_H264_MV_DATA m = mvp[mb];
                if (m.mv[0].mvx != 0 || m.mv[0].mvy != 0) atomicAdd(d_mv_err_cnt, 1u);
                int64_t dot_p = 2LL * (NVC_SATD_BASE - (int64_t)m.mbCost);
                acc_mb += (0.5f * (float)(1 << p)) * (float)dot_p;
            }
            sum_r += acc_mb / (16.0f * d_mb_wscale[mb]) * inv_xsc;
        }
        d_y_rot_pool[bd.y_rot_offset + bd.r0 + local_r] += sum_r;
    }
}

/* Replicate tile-0 weights and wscale/what_sum vertically in VRAM (for spatial bit-plane or multi-token packing) */
static __global__ void k_replicate_meta(float * __restrict__ wscale, int32_t * __restrict__ what_sum,
                                        int src_mbs, int stride_mbs, int n_reps) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= src_mbs) return;
    float ws = wscale[idx];
    int32_t wh = what_sum[idx];
    for (int r = 1; r < n_reps; r++) {
        wscale[r * stride_mbs + idx] = ws;
        what_sum[r * stride_mbs + idx] = wh;
    }
}

/* ============================================================================
 * Exact FP32 CUDA Reference Oracle Kernels
 * ============================================================================ */
static __global__ void k_exl3_gemv_ref_cuda(
        const uint32_t * __restrict__ d_trellis, const float * __restrict__ d_x_rot,
        float * __restrict__ d_y_rot, int K, int N, int bits) {
    int n = blockIdx.x * blockDim.y + threadIdx.y;
    int lane = threadIdx.x;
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
 * Minimal H.264 Annex-B Multi-Slice Bitstream Writer for 512x64 NVDEC Bipred
 * ============================================================================ */
typedef struct {
    uint8_t *buf;
    size_t cap, len;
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

static void h264_emit_sps_pps_bp(uint8_t **out, size_t *len, size_t *cap) {
    H264BW bw; h264bw_init(&bw, 256);
    h264bw_bits(&bw, 77, 8); h264bw_bits(&bw, 0, 8); h264bw_bits(&bw, 42, 8);
    h264bw_ue(&bw, 0); h264bw_ue(&bw, 4); h264bw_ue(&bw, 0); h264bw_ue(&bw, 4);
    h264bw_ue(&bw, 4); h264bw_bits(&bw, 0, 1);
    h264bw_ue(&bw, BP_MBW - 1); h264bw_ue(&bw, BP_MBH - 1);
    h264bw_bits(&bw, 1, 1); h264bw_bits(&bw, 1, 1); h264bw_bits(&bw, 0, 1);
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
    h264bw_bits(&bw, 1, 1); h264bw_bits(&bw, 1, 2);
    h264bw_se(&bw, 0); h264bw_se(&bw, 0); h264bw_se(&bw, 0);
    h264bw_bits(&bw, 1, 1); h264bw_bits(&bw, 0, 1); h264bw_bits(&bw, 0, 1);
    h264bw_trail(&bw);
    h264_append_nal(out, len, cap, 0x68, bw.buf, bw.len);
    free(bw.buf);
}

static void h264_emit_ref_bp(uint8_t **out, size_t *len, size_t *cap,
                             const uint8_t *yplane, const uint8_t *uv_zero,
                             int is_idr, int frame_num, int poc_lsb) {
    H264BW bw; h264bw_init(&bw, (size_t)BP_TOTAL_NMBS * 400 + 4096);
    h264bw_ue(&bw, 0); h264bw_ue(&bw, 7); h264bw_ue(&bw, 0);
    h264bw_bits(&bw, (uint32_t)frame_num, 8);
    if (is_idr) h264bw_ue(&bw, 0);
    h264bw_bits(&bw, (uint32_t)poc_lsb, 8);
    if (is_idr) { h264bw_bits(&bw, 0, 1); h264bw_bits(&bw, 0, 1); }
    else        { h264bw_bits(&bw, 0, 1); }
    h264bw_se(&bw, 0); h264bw_ue(&bw, 1);
    for (int mby = 0; mby < BP_MBH; mby++) {
        for (int mbx = 0; mbx < BP_MBW; mbx++) {
            h264bw_ue(&bw, 25);
            h264bw_align(&bw);
            h264bw_ensure(&bw, 384);
            for (int y = 0; y < 16; y++) {
                memcpy(bw.buf + bw.len, yplane + (size_t)(mby * 16 + y) * BP_W + mbx * 16, 16);
                bw.len += 16;
            }
            memcpy(bw.buf + bw.len, uv_zero, 128);
            bw.len += 128;
        }
    }
    h264bw_trail(&bw);
    h264_append_nal(out, len, cap, is_idr ? 0x65 : 0x61, bw.buf, bw.len);
    free(bw.buf);
}

static void h264_emit_multislice_b_weighted(uint8_t **out, size_t *len, size_t *cap,
                                            int frame_num, int poc_lsb, int log2_wd,
                                            int n_slices, const int *first_mbs, const int *mb_counts,
                                            const int *w_r1, const int *o_r1,
                                            const int *w_r0, const int *o_r0) {
    for (int s = 0; s < n_slices; s++) {
        H264BW bw; h264bw_init(&bw, (size_t)mb_counts[s] * 2 + 256);
        h264bw_ue(&bw, (uint32_t)first_mbs[s]);
        h264bw_ue(&bw, 6);
        h264bw_ue(&bw, 0);
        h264bw_bits(&bw, (uint32_t)frame_num, 8);
        h264bw_bits(&bw, (uint32_t)poc_lsb, 8);
        h264bw_bits(&bw, 1, 1); h264bw_bits(&bw, 1, 1);
        h264bw_ue(&bw, 0); h264bw_ue(&bw, 0);
        h264bw_bits(&bw, 0, 1); h264bw_bits(&bw, 1, 1);
        h264bw_ue(&bw, 0); h264bw_ue(&bw, 1); h264bw_ue(&bw, 3);
        h264bw_ue(&bw, (uint32_t)log2_wd); h264bw_ue(&bw, 0);
        h264bw_bits(&bw, 1, 1); h264bw_se(&bw, w_r1[s]); h264bw_se(&bw, o_r1[s]); h264bw_bits(&bw, 0, 1);
        h264bw_bits(&bw, 1, 1); h264bw_se(&bw, w_r0[s]); h264bw_se(&bw, o_r0[s]); h264bw_bits(&bw, 0, 1);
        h264bw_se(&bw, 0); h264bw_ue(&bw, 1);
        for (int m = 0; m < mb_counts[s]; m++) {
            h264bw_ue(&bw, 0); h264bw_ue(&bw, 3);
            h264bw_se(&bw, 0); h264bw_se(&bw, 0);
            h264bw_se(&bw, 0); h264bw_se(&bw, 0);
            h264bw_ue(&bw, 0);
        }
        h264bw_trail(&bw);
        h264_append_nal(out, len, cap, 0x01, bw.buf, bw.len);
        free(bw.buf);
    }
}

/* ============================================================================
 * CUVID Decoder Callbacks (Non-Blocking Stream-Safe for Concurrent Overlap!)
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
        fprintf(stderr, "nvcodec: cuvidCreateDecoder failed rc=%d (%ux%u)\n",
                (int)r, (unsigned)ci.ulTargetWidth, (unsigned)ci.ulTargetHeight);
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
    pp.output_stream = (CUstream)sl->stream;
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
        cp.Height = (size_t)((sl->copy_h > 0 && sl->copy_h < sl->height) ? sl->copy_h : sl->height);
        if (sl->stream) {
            sl->eng->cuMemcpy2DAsync(&cp, (CUstream)sl->stream);
            cudaStreamSynchronize(sl->stream);
        } else {
            sl->eng->cuMemcpy2D(&cp);
        }
        sl->dst_ready = 1;
    }
    sl->eng->cuvidUnmapVideoFrame64(sl->dec, dptr);
    sl->frames_displayed++;
    return 1;
}

/* ============================================================================
 * Persistent Async NVDEC Worker Thread (Overlaps NVDEC Under NVENC ME-Only!)
 * ============================================================================ */
static void execute_dec_job(NvCodecEngine *eng, DecJob *job) {
    int slot = job->slot;
    int H_me = NVC_TIER_H[job->me_tier];
    int total_me_mbs = NVC_TIER_NMBS[job->me_tier];
    double d0 = now_sec();

    for (int i = 0; i < job->n_items; i++) {
        DecItem *it = &job->items[i];
        int y_off = (it->mb_start / NVC_MBW) * 16;

        if (it->h_wscale) {
            cudaMemcpyAsync(eng->d_mb_wscale[slot] + it->mb_start, it->h_wscale,
                            (size_t)it->active_mbs * sizeof(float), cudaMemcpyHostToDevice, eng->dec_stream);
        }
        if (it->h_what_sum) {
            cudaMemcpyAsync(eng->d_mb_what_sum[slot] + it->mb_start, it->h_what_sum,
                            (size_t)it->active_mbs * sizeof(int32_t), cudaMemcpyHostToDevice, eng->dec_stream);
        }

        if (it->use_nvdec) {
            NvDecSlot *sl = &eng->hevc_slot[it->tier];
            sl->dst_y_dev = (CUdeviceptr)(eng->d_ref[slot] + (size_t)y_off * eng->ref_pitch);
            sl->dst_y_pitch = eng->ref_pitch;
            sl->copy_h = it->copy_h;
            sl->target_disp_idx = -1;
            sl->dst_ready = 0;

            CUVIDSOURCEDATAPACKET pkt;
            memset(&pkt, 0, sizeof(pkt));
            pkt.payload = it->bs_ptr;
            pkt.payload_size = it->bs_size;
            pkt.flags = CUVID_PKT_ENDOFPICTURE;
            eng->cuvidParseVideoData(eng->hevc_parser[it->tier], &pkt);
            if (!sl->dst_ready) {
                CUVIDSOURCEDATAPACKET fl;
                memset(&fl, 0, sizeof(fl));
                fl.flags = CUVID_PKT_ENDOFSTREAM;
                eng->cuvidParseVideoData(eng->hevc_parser[it->tier], &fl);
            }
            eng->stats.nvdec_hevc_frames++;
            eng->stats.total_ops_nvdec += (uint64_t)NVC_W * (uint64_t)NVC_TIER_H[it->tier];
        }

        if (it->owned_bs)       { free(it->owned_bs);       it->owned_bs = NULL; }
        if (it->owned_wscale)   { free(it->owned_wscale);   it->owned_wscale = NULL; }
        if (it->owned_what_sum) { free(it->owned_what_sum); it->owned_what_sum = NULL; }
    }

    /* Optional vertical VRAM replication for spatial bit-plane or multi-token batch packing */
    if (job->replicates > 1) {
        for (int r = 1; r < job->replicates; r++) {
            CUDA_MEMCPY2D cp;
            memset(&cp, 0, sizeof(cp));
            cp.srcMemoryType = CU_MEMORYTYPE_DEVICE;
            cp.dstMemoryType = CU_MEMORYTYPE_DEVICE;
            cp.srcDevice = (CUdeviceptr)eng->d_ref[slot];
            cp.srcPitch = eng->ref_pitch;
            cp.dstDevice = (CUdeviceptr)(eng->d_ref[slot] + (size_t)(r * job->rep_stride_rows) * eng->ref_pitch);
            cp.dstPitch = eng->ref_pitch;
            cp.WidthInBytes = NVC_W;
            cp.Height = (size_t)job->rep_stride_rows;
            eng->cuMemcpy2DAsync(&cp, (CUstream)eng->dec_stream);
        }
        k_replicate_meta<<<(job->rep_src_mbs + 255) / 256, 256, 0, eng->dec_stream>>>(
            eng->d_mb_wscale[slot], eng->d_mb_what_sum[slot],
            job->rep_src_mbs, job->rep_stride_mbs, job->replicates);
    }

    /* Stamp deterministic dual-corner Gold-code pilots onto decoded d_ref[slot] */
    k_stamp_pilots<<<(total_me_mbs + 127) / 128, 128, 0, eng->dec_stream>>>(
        eng->d_ref[slot], eng->ref_pitch, total_me_mbs);

    if (eng->cfg.sabotage_nvdec && eng->cfg.use_hevc_transport) {
        cudaMemsetAsync(eng->d_ref[slot], 0, eng->ref_pitch * (size_t)H_me, eng->dec_stream);
    }

    cudaStreamSynchronize(eng->dec_stream);
    if (eng->cfg.use_hevc_transport) {
        eng->stats.time_hevc_dec_sec += now_sec() - d0;
    }
}

static void *dec_worker_thread(void *arg) {
    NvCodecEngine *eng = (NvCodecEngine *)arg;
    eng->cuCtxSetCurrent(eng->cu_ctx);
    pthread_mutex_lock(&eng->dec_mu);
    for (;;) {
        while (!eng->dec_job.active && !eng->dec_shutdown) {
            pthread_cond_wait(&eng->dec_cv_work, &eng->dec_mu);
        }
        if (eng->dec_shutdown) break;
        pthread_mutex_unlock(&eng->dec_mu);

        execute_dec_job(eng, &eng->dec_job);

        pthread_mutex_lock(&eng->dec_mu);
        eng->dec_job.active = 0;
        eng->dec_job.done = 1;
        pthread_cond_broadcast(&eng->dec_cv_done);
    }
    pthread_mutex_unlock(&eng->dec_mu);
    return NULL;
}

static void submit_dec_job(NvCodecEngine *eng, const DecJob *j) {
    if (eng->cfg.async_overlap < 0 || !eng->dec_thread_alive) {
        DecJob local = *j;
        execute_dec_job(eng, &local);
        return;
    }
    pthread_mutex_lock(&eng->dec_mu);
    while (eng->dec_job.active) {
        pthread_cond_wait(&eng->dec_cv_done, &eng->dec_mu);
    }
    eng->dec_job = *j;
    eng->dec_job.active = 1;
    eng->dec_job.done = 0;
    pthread_cond_signal(&eng->dec_cv_work);
    pthread_mutex_unlock(&eng->dec_mu);
}

static void wait_dec_job(NvCodecEngine *eng) {
    if (eng->cfg.async_overlap < 0 || !eng->dec_thread_alive) return;
    pthread_mutex_lock(&eng->dec_mu);
    while (eng->dec_job.active) {
        pthread_cond_wait(&eng->dec_cv_done, &eng->dec_mu);
    }
    pthread_mutex_unlock(&eng->dec_mu);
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

static HevcCacheEntry *hevc_cache_insert(NvCodecEngine *eng, uint64_t hi, uint64_t lo,
                                         const uint8_t *bs, uint32_t sz, int tier,
                                         int active_mbs, int copy_h,
                                         const float *h_ws, const int32_t *h_wh) {
    size_t meta_bytes = (size_t)active_mbs * (sizeof(float) + sizeof(int32_t));
    if (eng->stats.hevc_cache_bytes + sz + meta_bytes > eng->cfg.hevc_cache_max_bytes) return NULL;
    HevcCacheEntry *e = (HevcCacheEntry *)malloc(sizeof(HevcCacheEntry));
    e->key_hi = hi; e->key_lo = lo;
    e->bitstream = (uint8_t *)malloc(sz);
    memcpy(e->bitstream, bs, sz);
    e->size = sz;
    e->tier = tier;
    e->active_mbs = active_mbs;
    e->copy_h = copy_h;
    e->mb_wscale = (float *)malloc((size_t)active_mbs * sizeof(float));
    e->mb_what_sum = (int32_t *)malloc((size_t)active_mbs * sizeof(int32_t));
    memcpy(e->mb_wscale, h_ws, (size_t)active_mbs * sizeof(float));
    memcpy(e->mb_what_sum, h_wh, (size_t)active_mbs * sizeof(int32_t));
    uint32_t b = hevc_cache_hash(hi, lo);
    e->next = eng->hevc_buckets[b];
    eng->hevc_buckets[b] = e;
    eng->stats.hevc_cache_bytes += sz + meta_bytes;
    return e;
}

/* ============================================================================
 * Engine Lifecycle: nvcodec_create / nvcodec_destroy
 * ============================================================================ */
NvCodecEngine *nvcodec_create(const NvCodecConfig *cfg) {
    cudaFree(0);
    NvCodecEngine *eng = (NvCodecEngine *)calloc(1, sizeof(NvCodecEngine));
    eng->cfg = *cfg;
    if (eng->cfg.act_bits_moe <= 0) eng->cfg.act_bits_moe = 5;
    if (eng->cfg.act_bits_dense <= 0) eng->cfg.act_bits_dense = 6;
    if (eng->cfg.act_bits_moe > NVC_MAX_ACT_B) eng->cfg.act_bits_moe = NVC_MAX_ACT_B;
    if (eng->cfg.act_bits_dense > NVC_MAX_ACT_B) eng->cfg.act_bits_dense = NVC_MAX_ACT_B;
    if (eng->cfg.weight_planes_moe <= 0) eng->cfg.weight_planes_moe = 1;
    if (eng->cfg.weight_planes_dense <= 0) eng->cfg.weight_planes_dense = 1;
    if (eng->cfg.moe_wrange <= 0) eng->cfg.moe_wrange = 48;
    if (eng->cfg.moe_wrange > 104) eng->cfg.moe_wrange = 104;
    if (eng->cfg.async_overlap == 0) eng->cfg.async_overlap = 1;
    if (eng->cfg.hevc_cache_max_bytes == 0) eng->cfg.hevc_cache_max_bytes = 12ULL * 1024 * 1024 * 1024;

    /* Allocate persistent GPU scratch pools */
    cudaMalloc(&eng->d_x_rot_pool,    (size_t)NVC_MAX_FUSED * 16384 * sizeof(float));
    cudaMalloc(&eng->d_xhat_pool,     (size_t)NVC_MAX_FUSED * 16384 * sizeof(float));
    cudaMalloc(&eng->d_uhat_pool,     (size_t)NVC_MAX_FUSED * 16384 * sizeof(int32_t));
    cudaMalloc(&eng->d_max_xhat_pool, (size_t)NVC_MAX_FUSED * sizeof(float));
    cudaMalloc(&eng->d_y_rot_pool,    524288 * sizeof(float));
    for (int s = 0; s < 2; s++) {
        cudaMalloc(&eng->d_mb_wscale[s],   NVC_MAX_NMBS * sizeof(float));
        cudaMalloc(&eng->d_mb_what_sum[s], NVC_MAX_NMBS * sizeof(int32_t));
    }
    cudaMalloc(&eng->d_mb_wscale0, NVC_MAX_NMBS * sizeof(float));
    cudaMalloc(&eng->d_plane0_wq,  (size_t)NVC_MAX_NMBS * NVC_BMB);
    cudaMalloc(&eng->d_bands,      NVC_MAX_BANDS * sizeof(FrameBand));
    cudaMalloc(&eng->d_mv_err_cnt, sizeof(uint32_t));
    cudaMemset(eng->d_mv_err_cnt, 0, sizeof(uint32_t));
    eng->h_stage_wscale   = (float *)malloc(NVC_MAX_NMBS * sizeof(float));
    eng->h_stage_what_sum = (int32_t *)malloc(NVC_MAX_NMBS * sizeof(int32_t));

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
    eng->cuCtxSetCurrent         = (p_cuCtxSetCurrent)dlsym(eng->libcuda, "cuCtxSetCurrent");
    eng->cuMemcpy2DAsync         = (p_cuMemcpy2DAsync_v2)dlsym(eng->libcuda, "cuMemcpy2DAsync_v2");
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

    /* Allocate 4096x4096 NV12 double-buffered d_ref[2], B d_inp[8], B d_mv[8], and per-tier d_ref_raw[4] */
    for (int s = 0; s < 2; s++) {
        cudaMallocPitch(&eng->d_ref[s], &eng->ref_pitch, NVC_W, NVC_MAX_H * 3 / 2);
        cudaMemset(eng->d_ref[s], 128, eng->ref_pitch * NVC_MAX_H * 3 / 2);
    }
    for (int t = 0; t < NVC_NUM_TIERS; t++) {
        cudaMallocPitch(&eng->d_ref_raw[t], &eng->raw_pitch[t], NVC_W, (size_t)NVC_TIER_H[t] * 3 / 2);
        cudaMemset(eng->d_ref_raw[t], 128, eng->raw_pitch[t] * (size_t)NVC_TIER_H[t] * 3 / 2);
    }
    for (int p = 0; p < NVC_MAX_ACT_B; p++) {
        cudaMallocPitch(&eng->d_inp[p], &eng->inp_pitch, NVC_W, NVC_MAX_H * 3 / 2);
        cudaMemset(eng->d_inp[p], 128, eng->inp_pitch * NVC_MAX_H * 3 / 2);
        cudaMalloc(&eng->d_mv[p], NVC_MV_BUF_BYTES);
    }
    cudaMalloc(&eng->d_inps_arr, (size_t)NVC_MAX_ACT_B * sizeof(uint8_t *));
    cudaMemcpy(eng->d_inps_arr, eng->d_inp, (size_t)NVC_MAX_ACT_B * sizeof(uint8_t *), cudaMemcpyHostToDevice);
    cudaMalloc(&eng->d_mvs_arr, (size_t)NVC_MAX_ACT_B * sizeof(uint8_t *));
    cudaMemcpy(eng->d_mvs_arr, eng->d_mv, (size_t)NVC_MAX_ACT_B * sizeof(uint8_t *), cudaMemcpyHostToDevice);

    /* Non-blocking CUDA stream for async NVDEC worker */
    cudaStreamCreateWithFlags(&eng->dec_stream, cudaStreamNonBlocking);

    /* --- 4 Fixed-Height NVENC H.264 ME-Only Sessions (4096 x {384, 1024, 2048, 4096}) --- */
    if (eng->cfg.use_nvcodec) {
        for (int t = 0; t < NVC_NUM_TIERS; t++) {
            int Ht = NVC_TIER_H[t];
            NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS sp;
            memset(&sp, 0, sizeof(sp));
            sp.version = NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER;
            sp.deviceType = NV_ENC_DEVICE_TYPE_CUDA;
            sp.device = eng->cu_ctx;
            sp.apiVersion = NVENCAPI_VERSION;
            if (eng->nv.nvEncOpenEncodeSessionEx(&sp, &eng->enc_me[t]) != NV_ENC_SUCCESS) {
                fprintf(stderr, "nvcodec: open MEOnly tier %d (%dx%d) failed\n", t, NVC_W, Ht); exit(12);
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
            mip.encodeWidth = NVC_W; mip.encodeHeight = (uint32_t)Ht;
            mip.darWidth = NVC_W; mip.darHeight = (uint32_t)Ht;
            mip.frameRateNum = 60; mip.frameRateDen = 1;
            mip.enablePTD = 0;
            mip.enableMEOnlyMode = 1;
            mip.enableOutputInVidmem = 1;
            mip.encodeConfig = &mecfg;
            NVENCSTATUS st = eng->nv.nvEncInitializeEncoder(eng->enc_me[t], &mip);
            if (st != NV_ENC_SUCCESS) {
                fprintf(stderr, "nvcodec: init MEOnly tier %d (%dx%d) failed rc=%d (%s)\n",
                        t, NVC_W, Ht, (int)st, eng->nv.nvEncGetLastErrorString(eng->enc_me[t]));
                exit(13);
            }

            NV_ENC_REGISTER_RESOURCE rr;
            NV_ENC_MAP_INPUT_RESOURCE mr;
            for (int s = 0; s < 2; s++) {
                memset(&rr, 0, sizeof(rr));
                rr.version = NV_ENC_REGISTER_RESOURCE_VER;
                rr.resourceType = NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR;
                rr.width = NVC_W; rr.height = (uint32_t)Ht; rr.pitch = (uint32_t)eng->ref_pitch;
                rr.resourceToRegister = eng->d_ref[s];
                rr.bufferFormat = NV_ENC_BUFFER_FORMAT_NV12;
                rr.bufferUsage = NV_ENC_INPUT_IMAGE;
                eng->nv.nvEncRegisterResource(eng->enc_me[t], &rr);
                eng->rr_ref[t][s] = rr.registeredResource;
                memset(&mr, 0, sizeof(mr)); mr.version = NV_ENC_MAP_INPUT_RESOURCE_VER; mr.registeredResource = eng->rr_ref[t][s];
                eng->nv.nvEncMapInputResource(eng->enc_me[t], &mr);
                eng->mr_ref[t][s] = mr.mappedResource;
            }
            for (int p = 0; p < NVC_MAX_ACT_B; p++) {
                memset(&rr, 0, sizeof(rr));
                rr.version = NV_ENC_REGISTER_RESOURCE_VER;
                rr.resourceType = NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR;
                rr.width = NVC_W; rr.height = (uint32_t)Ht; rr.pitch = (uint32_t)eng->inp_pitch;
                rr.resourceToRegister = eng->d_inp[p];
                rr.bufferFormat = NV_ENC_BUFFER_FORMAT_NV12;
                rr.bufferUsage = NV_ENC_INPUT_IMAGE;
                eng->nv.nvEncRegisterResource(eng->enc_me[t], &rr);
                eng->rr_inp[t][p] = rr.registeredResource;
                memset(&mr, 0, sizeof(mr)); mr.version = NV_ENC_MAP_INPUT_RESOURCE_VER; mr.registeredResource = eng->rr_inp[t][p];
                eng->nv.nvEncMapInputResource(eng->enc_me[t], &mr);
                eng->mr_inp[t][p] = mr.mappedResource;

                memset(&rr, 0, sizeof(rr));
                rr.version = NV_ENC_REGISTER_RESOURCE_VER;
                rr.resourceType = NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR;
                rr.width = NVC_MV_BUF_BYTES; rr.height = 1; rr.pitch = NVC_MV_BUF_BYTES;
                rr.resourceToRegister = eng->d_mv[p];
                rr.bufferFormat = NV_ENC_BUFFER_FORMAT_U8;
                rr.bufferUsage = NV_ENC_OUTPUT_MOTION_VECTOR;
                eng->nv.nvEncRegisterResource(eng->enc_me[t], &rr);
                eng->rr_mv[t][p] = rr.registeredResource;
                memset(&mr, 0, sizeof(mr)); mr.version = NV_ENC_MAP_INPUT_RESOURCE_VER; mr.registeredResource = eng->rr_mv[t][p];
                eng->nv.nvEncMapInputResource(eng->enc_me[t], &mr);
                eng->mr_mv[t][p] = mr.mappedResource;
            }
        }
    }

    /* --- 4 Fixed-Height HEVC Lossless Encoders + 4 NVDEC HEVC Decoders --- */
    if (eng->cfg.use_nvcodec && eng->cfg.use_hevc_transport) {
        for (int t = 0; t < NVC_NUM_TIERS; t++) {
            int Ht = NVC_TIER_H[t];
            NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS sp;
            memset(&sp, 0, sizeof(sp));
            sp.version = NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER;
            sp.deviceType = NV_ENC_DEVICE_TYPE_CUDA;
            sp.device = eng->cu_ctx;
            sp.apiVersion = NVENCAPI_VERSION;
            if (eng->nv.nvEncOpenEncodeSessionEx(&sp, &eng->enc_hevc[t]) != NV_ENC_SUCCESS) {
                fprintf(stderr, "nvcodec: open HEVC tier %d failed\n", t); exit(14);
            }

            NV_ENC_PRESET_CONFIG pcfg;
            memset(&pcfg, 0, sizeof(pcfg));
            pcfg.version = NV_ENC_PRESET_CONFIG_VER;
            pcfg.presetCfg.version = NV_ENC_CONFIG_VER;
            eng->nv.nvEncGetEncodePresetConfigEx(eng->enc_hevc[t], NV_ENC_CODEC_HEVC_GUID, NV_ENC_PRESET_P1_GUID,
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
            hip.encodeWidth = NVC_W; hip.encodeHeight = (uint32_t)Ht;
            hip.darWidth = NVC_W; hip.darHeight = (uint32_t)Ht;
            hip.frameRateNum = 60; hip.frameRateDen = 1;
            hip.enablePTD = 1;
            hip.encodeConfig = &hcfg;
            if (eng->nv.nvEncInitializeEncoder(eng->enc_hevc[t], &hip) != NV_ENC_SUCCESS) {
                fprintf(stderr, "nvcodec: HEVC tier %d init failed (%s)\n",
                        t, eng->nv.nvEncGetLastErrorString(eng->enc_hevc[t]));
                exit(15);
            }

            NV_ENC_REGISTER_RESOURCE rr;
            memset(&rr, 0, sizeof(rr));
            rr.version = NV_ENC_REGISTER_RESOURCE_VER;
            rr.resourceType = NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR;
            rr.width = NVC_W; rr.height = (uint32_t)Ht; rr.pitch = (uint32_t)eng->raw_pitch[t];
            rr.resourceToRegister = eng->d_ref_raw[t];
            rr.bufferFormat = NV_ENC_BUFFER_FORMAT_NV12;
            rr.bufferUsage = NV_ENC_INPUT_IMAGE;
            eng->nv.nvEncRegisterResource(eng->enc_hevc[t], &rr);
            eng->rr_hevc_in[t] = rr.registeredResource;

            NV_ENC_MAP_INPUT_RESOURCE mr;
            memset(&mr, 0, sizeof(mr)); mr.version = NV_ENC_MAP_INPUT_RESOURCE_VER; mr.registeredResource = eng->rr_hevc_in[t];
            eng->nv.nvEncMapInputResource(eng->enc_hevc[t], &mr);
            eng->mr_hevc_in[t] = mr.mappedResource;

            NV_ENC_CREATE_BITSTREAM_BUFFER bs;
            memset(&bs, 0, sizeof(bs)); bs.version = NV_ENC_CREATE_BITSTREAM_BUFFER_VER;
            eng->nv.nvEncCreateBitstreamBuffer(eng->enc_hevc[t], &bs);
            eng->bs_hevc[t] = bs.bitstreamBuffer;

            eng->hevc_slot[t].eng = eng;
            eng->hevc_slot[t].is_hevc = 1;
            eng->hevc_slot[t].stream = eng->dec_stream;
            CUVIDPARSERPARAMS pp;
            memset(&pp, 0, sizeof(pp));
            pp.CodecType = cudaVideoCodec_HEVC;
            pp.ulMaxNumDecodeSurfaces = 8;
            pp.ulMaxDisplayDelay = 0;
            pp.pUserData = &eng->hevc_slot[t];
            pp.pfnSequenceCallback = cb_sequence;
            pp.pfnDecodePicture = cb_decode;
            pp.pfnDisplayPicture = cb_display;
            eng->cuvidCreateVideoParser(&eng->hevc_parser[t], &pp);
        }

        /* Start persistent async NVDEC worker thread */
        pthread_mutex_init(&eng->dec_mu, NULL);
        pthread_cond_init(&eng->dec_cv_work, NULL);
        pthread_cond_init(&eng->dec_cv_done, NULL);
        eng->dec_shutdown = 0;
        eng->dec_job.active = 0;
        eng->dec_job.done = 1;
        if (pthread_create(&eng->dec_thread, NULL, dec_worker_thread, eng) == 0) {
            eng->dec_thread_alive = 1;
        }
    }

    /* --- Micro-Res 512x64 H.264 NVDEC Weighted Biprediction Engine --- */
    if (eng->cfg.use_nvdec_bipred) {
        cudaMallocPitch(&eng->d_h264_out, &eng->h264_out_pitch, BP_W, BP_H * 3 / 2);
        eng->h_r0_y = (uint8_t *)malloc((size_t)BP_W * BP_H);
        eng->h_r1_y = (uint8_t *)malloc((size_t)BP_W * BP_H);
        eng->h_uv_zero = (uint8_t *)malloc(128);
        memset(eng->h_uv_zero, 128, 128);
        eng->h_tmp_a = (float *)malloc(65536 * sizeof(float));
        eng->h_tmp_b = (float *)malloc(65536 * sizeof(float));
        eng->h_tmp_out_y = (uint8_t *)malloc((size_t)BP_W * BP_H);
        eng->h_h264_cap = 262144;
        eng->h_h264_stream = (uint8_t *)malloc(eng->h_h264_cap);

        eng->h264_slot.eng = eng;
        eng->h264_slot.is_hevc = 0;
        eng->h264_slot.stream = NULL; /* sync on default stream */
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
    if (eng->dec_thread_alive) {
        pthread_mutex_lock(&eng->dec_mu);
        eng->dec_shutdown = 1;
        pthread_cond_signal(&eng->dec_cv_work);
        pthread_mutex_unlock(&eng->dec_mu);
        pthread_join(eng->dec_thread, NULL);
        pthread_mutex_destroy(&eng->dec_mu);
        pthread_cond_destroy(&eng->dec_cv_work);
        pthread_cond_destroy(&eng->dec_cv_done);
        eng->dec_thread_alive = 0;
    }
    for (int i = 0; i < HEVC_CACHE_BUCKETS; i++) {
        HevcCacheEntry *e = eng->hevc_buckets[i];
        while (e) {
            HevcCacheEntry *n = e->next;
            free(e->bitstream); free(e->mb_wscale); free(e->mb_what_sum); free(e);
            e = n;
        }
    }
    for (int t = 0; t < NVC_NUM_TIERS; t++) {
        if (eng->hevc_parser[t]) eng->cuvidDestroyVideoParser(eng->hevc_parser[t]);
        if (eng->hevc_slot[t].dec) eng->cuvidDestroyDecoder(eng->hevc_slot[t].dec);
        if (eng->enc_hevc[t]) {
            eng->nv.nvEncDestroyBitstreamBuffer(eng->enc_hevc[t], eng->bs_hevc[t]);
            eng->nv.nvEncUnmapInputResource(eng->enc_hevc[t], eng->mr_hevc_in[t]);
            eng->nv.nvEncUnregisterResource(eng->enc_hevc[t], eng->rr_hevc_in[t]);
            eng->nv.nvEncDestroyEncoder(eng->enc_hevc[t]);
        }
        if (eng->enc_me[t]) {
            for (int s = 0; s < 2; s++) {
                eng->nv.nvEncUnmapInputResource(eng->enc_me[t], eng->mr_ref[t][s]);
                eng->nv.nvEncUnregisterResource(eng->enc_me[t], eng->rr_ref[t][s]);
            }
            for (int p = 0; p < NVC_MAX_ACT_B; p++) {
                eng->nv.nvEncUnmapInputResource(eng->enc_me[t], eng->mr_mv[t][p]);
                eng->nv.nvEncUnmapInputResource(eng->enc_me[t], eng->mr_inp[t][p]);
                eng->nv.nvEncUnregisterResource(eng->enc_me[t], eng->rr_mv[t][p]);
                eng->nv.nvEncUnregisterResource(eng->enc_me[t], eng->rr_inp[t][p]);
            }
            eng->nv.nvEncDestroyEncoder(eng->enc_me[t]);
        }
        if (eng->d_ref_raw[t]) cudaFree(eng->d_ref_raw[t]);
    }
    if (eng->h264_parser) eng->cuvidDestroyVideoParser(eng->h264_parser);
    if (eng->h264_slot.dec) eng->cuvidDestroyDecoder(eng->h264_slot.dec);
    if (eng->dec_stream) cudaStreamDestroy(eng->dec_stream);
    for (int s = 0; s < 2; s++) {
        if (eng->d_ref[s]) cudaFree(eng->d_ref[s]);
        if (eng->d_mb_wscale[s]) cudaFree(eng->d_mb_wscale[s]);
        if (eng->d_mb_what_sum[s]) cudaFree(eng->d_mb_what_sum[s]);
    }
    for (int p = 0; p < NVC_MAX_ACT_B; p++) {
        if (eng->d_inp[p]) cudaFree(eng->d_inp[p]);
        if (eng->d_mv[p]) cudaFree(eng->d_mv[p]);
    }
    cudaFree(eng->d_inps_arr); cudaFree(eng->d_mvs_arr);
    cudaFree(eng->d_h264_out);
    cudaFree(eng->d_x_rot_pool); cudaFree(eng->d_xhat_pool); cudaFree(eng->d_uhat_pool);
    cudaFree(eng->d_max_xhat_pool); cudaFree(eng->d_y_rot_pool);
    cudaFree(eng->d_mb_wscale0); cudaFree(eng->d_plane0_wq);
    cudaFree(eng->d_bands); cudaFree(eng->d_mv_err_cnt);
    free(eng->h_stage_wscale); free(eng->h_stage_what_sum);
    free(eng->h_r0_y); free(eng->h_r1_y); free(eng->h_uv_zero);
    free(eng->h_h264_stream); free(eng->h_tmp_a); free(eng->h_tmp_b); free(eng->h_tmp_out_y);
    free(eng);
}

void nvcodec_update_config(NvCodecEngine *eng, const NvCodecConfig *cfg) {
    if (!eng || !cfg) return;
    wait_dec_job(eng);
    eng->pf_valid = 0;
    NvCodecConfig nc = *cfg;
    if (nc.act_bits_moe <= 0) nc.act_bits_moe = 5;
    if (nc.act_bits_dense <= 0) nc.act_bits_dense = 6;
    if (nc.act_bits_moe > NVC_MAX_ACT_B) nc.act_bits_moe = NVC_MAX_ACT_B;
    if (nc.act_bits_dense > NVC_MAX_ACT_B) nc.act_bits_dense = NVC_MAX_ACT_B;
    if (nc.weight_planes_moe <= 0) nc.weight_planes_moe = 1;
    if (nc.weight_planes_dense <= 0) nc.weight_planes_dense = 1;
    if (nc.moe_wrange <= 0) nc.moe_wrange = eng->cfg.moe_wrange;
    if (nc.moe_wrange > 104) nc.moe_wrange = 104;
    if (nc.async_overlap == 0) nc.async_overlap = eng->cfg.async_overlap;
    if (nc.hevc_cache_max_bytes == 0) nc.hevc_cache_max_bytes = eng->cfg.hevc_cache_max_bytes;
    if (nc.use_nvcodec && !eng->enc_me[0]) nc.use_nvcodec = 0;
    if (nc.use_hevc_transport && (!eng->enc_hevc[0] || !eng->hevc_parser[0])) nc.use_hevc_transport = 0;
    if (nc.use_nvdec_bipred && !eng->h264_parser) nc.use_nvdec_bipred = 0;
    eng->cfg = nc;
}

void nvcodec_get_config(const NvCodecEngine *eng, NvCodecConfig *out) {
    if (eng && out) *out = eng->cfg;
}

void nvcodec_reset_stats(NvCodecEngine *eng) {
    wait_dec_job(eng);
    eng->pf_valid = 0;
    uint64_t cbytes = eng->stats.hevc_cache_bytes;
    memset(&eng->stats, 0, sizeof(eng->stats));
    eng->stats.hevc_cache_bytes = cbytes;
    cudaMemset(eng->d_mv_err_cnt, 0, sizeof(uint32_t));
}

void nvcodec_get_stats(const NvCodecEngine *eng, NvCodecStats *out) {
    wait_dec_job((NvCodecEngine *)eng);
    *out = eng->stats;
    uint32_t errs = 0;
    cudaMemcpy(&errs, eng->d_mv_err_cnt, sizeof(uint32_t), cudaMemcpyDeviceToHost);
    out->mv_lock_errors = errs;
    ((NvCodecEngine *)eng)->stats.mv_lock_errors = errs;
}

void nvcodec_get_stats_fast(const NvCodecEngine *eng, NvCodecStats *out) {
    /* Lock-free, zero-CUDA snapshot safe for concurrent HTTP /api/telemetry threads */
    *out = eng->stats;
}

/* ============================================================================
 * Weight Tile Preparation: Cache Lookup OR Cold Flat-Pilot HEVC Lossless Encode
 * ============================================================================ */
static void prepare_weight_tile(NvCodecEngine *eng,
                                const uint32_t *d_trellis, const uint16_t *d_bf16,
                                int K, int N, int bits, int r0, int rcnt, int mbs_per_row,
                                int wp, int n_wplanes, int is_dense,
                                int slot, int dst_mb_start, DecItem *out_item) {
    memset(out_item, 0, sizeof(*out_item));
    int active_mbs = rcnt * mbs_per_row;
    int aligned_mb_rows = (active_mbs + NVC_MBW - 1) / NVC_MBW;
    int copy_h = aligned_mb_rows * 16;
    int tier = pick_tier_for_mbs(aligned_mb_rows * NVC_MBW);
    int wrange = is_dense ? 104 : eng->cfg.moe_wrange;
    if (wp == 1) wrange = 104;

    out_item->tier = tier;
    out_item->mb_start = dst_mb_start;
    out_item->active_mbs = active_mbs;
    out_item->copy_h = copy_h;

    if (!eng->cfg.use_hevc_transport) {
        /* Direct unpack into d_ref[slot] without HEVC encode/decode */
        k_unpack_weights_tier<<<(NVC_TIER_NMBS[tier] + 127) / 128, 128>>>(
            d_trellis, d_bf16, K, N, bits, r0, rcnt, mbs_per_row,
            wp, (n_wplanes > 1) ? 1 : 0, 1, wrange,
            eng->d_ref[slot], eng->ref_pitch, dst_mb_start, aligned_mb_rows * NVC_MBW,
            eng->d_mb_wscale[slot], eng->d_mb_wscale0, eng->d_mb_what_sum[slot], eng->d_plane0_wq);
        cudaStreamSynchronize(0);
        out_item->use_nvdec = 0;
        return;
    }

    uint64_t wptr_id = (uint64_t)(uintptr_t)(d_trellis ? (const void *)d_trellis : (const void *)d_bf16);
    uint64_t key_lo = ((uint64_t)(uint32_t)r0 << 20) | ((uint64_t)(uint32_t)(rcnt & 0xFFFF) << 4)
                    | ((uint64_t)(wp & 0x3) << 2) | (uint64_t)(wrange < 104 ? 1 : 0);
    HevcCacheEntry *hit = hevc_cache_find(eng, wptr_id, key_lo);

    /* Ensure plane-0 residual state is populated if plane-1 is not yet cached */
    int need_p0_for_p1 = 0;
    if (hit && wp == 0 && n_wplanes > 1) {
        uint64_t key_lo_p1 = ((uint64_t)(uint32_t)r0 << 20) | ((uint64_t)(uint32_t)(rcnt & 0xFFFF) << 4)
                           | (1ULL << 2);
        if (!hevc_cache_find(eng, wptr_id, key_lo_p1)) need_p0_for_p1 = 1;
    }

    if (hit && !need_p0_for_p1) {
        eng->stats.hevc_cache_hits++;
        out_item->bs_ptr     = hit->bitstream;
        out_item->bs_size    = hit->size;
        out_item->tier       = hit->tier;
        out_item->copy_h     = hit->copy_h;
        out_item->h_wscale   = hit->mb_wscale;
        out_item->h_what_sum = hit->mb_what_sum;
        out_item->use_nvdec  = 1;
        return;
    }

    /* Cold path: unpack flat-pilot weights into d_ref_raw[tier] and encode via NVENC HEVC Lossless */
    k_unpack_weights_tier<<<(NVC_TIER_NMBS[tier] + 127) / 128, 128>>>(
        d_trellis, d_bf16, K, N, bits, r0, rcnt, mbs_per_row,
        wp, (n_wplanes > 1) ? 1 : 0, 0 /* flat 128 pilots! */, wrange,
        eng->d_ref_raw[tier], eng->raw_pitch[tier], 0, NVC_TIER_NMBS[tier],
        eng->d_mb_wscale[slot], eng->d_mb_wscale0, eng->d_mb_what_sum[slot], eng->d_plane0_wq);
    cudaMemcpy(eng->h_stage_wscale,   eng->d_mb_wscale[slot],   (size_t)active_mbs * sizeof(float),   cudaMemcpyDeviceToHost);
    cudaMemcpy(eng->h_stage_what_sum, eng->d_mb_what_sum[slot], (size_t)active_mbs * sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaStreamSynchronize(0);

    if (hit) {
        /* We only unpacked to regenerate plane-0 residual state; reuse cached bitstream */
        eng->stats.hevc_cache_hits++;
        out_item->bs_ptr     = hit->bitstream;
        out_item->bs_size    = hit->size;
        out_item->tier       = hit->tier;
        out_item->copy_h     = hit->copy_h;
        out_item->h_wscale   = hit->mb_wscale;
        out_item->h_what_sum = hit->mb_what_sum;
        out_item->use_nvdec  = 1;
        return;
    }

    double t0 = now_sec();
    NV_ENC_PIC_PARAMS pic;
    memset(&pic, 0, sizeof(pic));
    pic.version = NV_ENC_PIC_PARAMS_VER;
    pic.inputWidth = NVC_W; pic.inputHeight = (uint32_t)NVC_TIER_H[tier];
    pic.inputPitch = (uint32_t)eng->raw_pitch[tier];
    pic.inputBuffer = eng->mr_hevc_in[tier];
    pic.outputBitstream = eng->bs_hevc[tier];
    pic.bufferFmt = NV_ENC_BUFFER_FORMAT_NV12;
    pic.pictureStruct = NV_ENC_PIC_STRUCT_FRAME;
    pic.pictureType = NV_ENC_PIC_TYPE_IDR;
    NVENCSTATUS st = eng->nv.nvEncEncodePicture(eng->enc_hevc[tier], &pic);
    if (st != NV_ENC_SUCCESS) {
        fprintf(stderr, "nvcodec: HEVC lossless encode tier %d failed rc=%d\n", tier, (int)st);
        exit(91);
    }
    NV_ENC_LOCK_BITSTREAM lb;
    memset(&lb, 0, sizeof(lb));
    lb.version = NV_ENC_LOCK_BITSTREAM_VER;
    lb.outputBitstream = eng->bs_hevc[tier];
    eng->nv.nvEncLockBitstream(eng->enc_hevc[tier], &lb);
    const uint8_t *bs_ptr = (const uint8_t *)lb.bitstreamBufferPtr;
    uint32_t bs_size = lb.bitstreamSizeInBytes;
    eng->stats.nvenc_hevc_frames++;
    eng->stats.time_hevc_enc_sec += now_sec() - t0;

    HevcCacheEntry *ins = hevc_cache_insert(eng, wptr_id, key_lo, bs_ptr, bs_size, tier,
                                            active_mbs, copy_h, eng->h_stage_wscale, eng->h_stage_what_sum);
    if (ins) {
        out_item->bs_ptr     = ins->bitstream;
        out_item->bs_size    = ins->size;
        out_item->h_wscale   = ins->mb_wscale;
        out_item->h_what_sum = ins->mb_what_sum;
    } else {
        /* Cache full: hand temporary owned copy to NVDEC worker */
        out_item->owned_bs = (uint8_t *)malloc(bs_size);
        memcpy(out_item->owned_bs, bs_ptr, bs_size);
        out_item->bs_ptr = out_item->owned_bs;
        out_item->bs_size = bs_size;
        out_item->owned_wscale = (float *)malloc((size_t)active_mbs * sizeof(float));
        out_item->owned_what_sum = (int32_t *)malloc((size_t)active_mbs * sizeof(int32_t));
        memcpy(out_item->owned_wscale, eng->h_stage_wscale, (size_t)active_mbs * sizeof(float));
        memcpy(out_item->owned_what_sum, eng->h_stage_what_sum, (size_t)active_mbs * sizeof(int32_t));
        out_item->h_wscale = out_item->owned_wscale;
        out_item->h_what_sum = out_item->owned_what_sum;
    }
    eng->nv.nvEncUnlockBitstream(eng->enc_hevc[tier], eng->bs_hevc[tier]);
    out_item->use_nvdec = 1;
}

/* ============================================================================
 * Execute One Packed 4096xH Frame on NVENC H.264 ME-Only + Fused Accumulation
 * ============================================================================ */
static void run_me_frame(NvCodecEngine *eng, int slot, int me_tier,
                         const FrameBand *h_bands, int n_bands,
                         int B, int n_passes, uint64_t logical_macs,
                         int skip_act_pack) {
    int Ht = NVC_TIER_H[me_tier];
    int total_mbs = NVC_TIER_NMBS[me_tier];

    cudaMemcpy(eng->d_bands, h_bands, (size_t)n_bands * sizeof(FrameBand), cudaMemcpyHostToDevice);
    if (!skip_act_pack) {
        k_pack_act_banded<<<(total_mbs + 127) / 128, 128>>>(
            eng->d_uhat_pool, eng->d_bands, n_bands, eng->d_inps_arr, eng->inp_pitch, total_mbs, n_passes);
        cudaStreamSynchronize(0);
    }

    double t0 = now_sec();
    for (int pass = 0; pass < n_passes; pass++) {
        NV_ENC_MEONLY_PARAMS me;
        memset(&me, 0, sizeof(me));
        me.version = NV_ENC_MEONLY_PARAMS_VER;
        me.inputWidth = NVC_W;
        me.inputHeight = (uint32_t)Ht;
        me.inputBuffer = eng->mr_inp[me_tier][pass];
        me.referenceFrame = eng->mr_ref[me_tier][slot];
        me.mvBuffer = eng->mr_mv[me_tier][pass];
        me.bufferFmt = NV_ENC_BUFFER_FORMAT_NV12;

        NVENCSTATUS st = eng->nv.nvEncRunMotionEstimationOnly(eng->enc_me[me_tier], &me);
        if (st != NV_ENC_SUCCESS) {
            fprintf(stderr, "nvcodec: MEOnly tier %d failed rc=%d\n", me_tier, (int)st);
            exit(92);
        }
        if (eng->cfg.sabotage_nvenc) {
            cudaMemset(eng->d_mv[pass], 0, NVC_MV_BUF_BYTES);
        }
        eng->stats.nvenc_me_frames++;
        eng->stats.nvenc_me_mbs += (uint64_t)total_mbs;
    }
    eng->stats.total_macs_nvenc += logical_macs;

    int max_rcnt = 1;
    for (int i = 0; i < n_bands; i++) {
        if (h_bands[i].rcnt > max_rcnt) max_rcnt = h_bands[i].rcnt;
    }
    dim3 grd((max_rcnt + 127) / 128, n_bands);
    k_accum_nvenc_mv_banded<<<grd, 128>>>(
        eng->d_mvs_arr, eng->d_mb_wscale[slot], eng->d_mb_what_sum[slot],
        eng->d_max_xhat_pool, eng->d_bands, eng->d_y_rot_pool, eng->d_mv_err_cnt,
        B, n_passes);
    cudaStreamSynchronize(0);
    eng->stats.time_nvenc_me_sec += now_sec() - t0;
}

/* ============================================================================
 * Core Fused Multi-Matrix Pipeline (Global Cross-Call NVDEC || NVENC Overlap!)
 * ============================================================================ */
typedef struct {
    int       me_tier;
    int       n_bands;
    FrameBand bands[NVC_MAX_BANDS];
    DecJob    dec_job;
    int       n_passes;
    uint64_t  logical_macs;
} ScheduledFrame;

static uint64_t compute_frame_sig(const ScheduledFrame *f, const NvCodecGemvOp *ops, int wrange_moe) {
    uint64_t h = 1469598103934665603ULL;
    h ^= (uint64_t)f->me_tier; h *= 1099511628211ULL;
    h ^= (uint64_t)f->dec_job.n_items; h *= 1099511628211ULL;
    h ^= (uint64_t)f->dec_job.replicates; h *= 1099511628211ULL;
    for (int k = 0; k < f->dec_job.n_items; k++) {
        const FrameBand *bd = &f->bands[k];
        const NvCodecGemvOp *op = &ops[bd->op_idx];
        uint64_t wptr = (uint64_t)(uintptr_t)(op->d_trellis ? (const void *)op->d_trellis : (const void *)op->d_bf16);
        int wp = f->dec_job.items[k].tier;
        int wr = (op->is_dense || wp == 1) ? 104 : wrange_moe;
        h ^= wptr; h *= 1099511628211ULL;
        h ^= ((uint64_t)bd->r0 << 32) ^ ((uint64_t)bd->rcnt << 8) ^ (uint64_t)wp ^ ((uint64_t)wr << 20);
        h *= 1099511628211ULL;
        h ^= (uint64_t)bd->mb_start; h *= 1099511628211ULL;
    }
    return h;
}

static int build_schedule(const NvCodecGemvOp *ops, int n_ops, const int *y_offsets,
                          int B, int wp_total, ScheduledFrame **out_frames) {
    int cap_frames = 64;
    ScheduledFrame *frames = (ScheduledFrame *)calloc((size_t)cap_frames, sizeof(ScheduledFrame));
    int n_frames = 0;

#define ENSURE_FRAMES(need) do { \
    while ((need) >= cap_frames) { \
        int old_cap = cap_frames; \
        cap_frames *= 2; \
        frames = (ScheduledFrame *)realloc(frames, (size_t)cap_frames * sizeof(ScheduledFrame)); \
        memset(frames + old_cap, 0, (size_t)(cap_frames - old_cap) * sizeof(ScheduledFrame)); \
    } \
} while (0)

#define EMIT_CUR_FRAME(cur_frame, cur_mbs_used) do { \
    if ((cur_frame).n_bands > 0) { \
        int _aligned = (cur_mbs_used); \
        if ((cur_frame).n_bands == 1 && _aligned * B <= NVC_TIER_NMBS[3] && _aligned <= NVC_TIER_NMBS[1]) { \
            int _src_rows = (_aligned / NVC_MBW) * 16; \
            FrameBand _b0 = (cur_frame).bands[0]; \
            (cur_frame).n_bands = B; \
            for (int _p = 0; _p < B; _p++) { \
                (cur_frame).bands[_p] = _b0; \
                (cur_frame).bands[_p].mb_start  = _p * _aligned; \
                (cur_frame).bands[_p].bit_plane = _p; \
            } \
            (cur_frame).me_tier = pick_tier_for_mbs(_aligned * B); \
            (cur_frame).n_passes = 1; \
            (cur_frame).dec_job.me_tier         = (cur_frame).me_tier; \
            (cur_frame).dec_job.replicates      = B; \
            (cur_frame).dec_job.rep_stride_rows = _src_rows; \
            (cur_frame).dec_job.rep_stride_mbs  = _aligned; \
            (cur_frame).dec_job.rep_src_mbs     = _b0.active_mbs; \
        } else { \
            (cur_frame).me_tier = pick_tier_for_mbs(_aligned); \
            (cur_frame).n_passes = B; \
            (cur_frame).dec_job.me_tier = (cur_frame).me_tier; \
            (cur_frame).dec_job.replicates = 1; \
        } \
        for (int _wp = 0; _wp < wp_total; _wp++) { \
            ENSURE_FRAMES(n_frames + 1); \
            frames[n_frames] = (cur_frame); \
            for (int _k = 0; _k < frames[n_frames].dec_job.n_items; _k++) { \
                frames[n_frames].dec_job.items[_k].tier = _wp; \
            } \
            n_frames++; \
        } \
        memset(&(cur_frame), 0, sizeof(cur_frame)); \
        (cur_mbs_used) = 0; \
    } \
} while (0)

    ScheduledFrame cur;
    memset(&cur, 0, sizeof(cur));
    int cur_mb = 0;
    /* Cap MoE fused packing at T2 (32768 MBs) so 16x gate+up splits 6+6+4 (15ms DEC == 16ms ME!)
       and 8x down splits 4+4 (11ms DEC <= 16ms ME!) for 100% pipeline overlap! */
    int is_moe_pack = (n_ops >= 8 && !ops[0].is_dense);
    int cur_tier_cap = is_moe_pack ? NVC_TIER_NMBS[2] : NVC_TIER_NMBS[3];

    for (int i = 0; i < n_ops; i++) {
        int K = ops[i].K, N = ops[i].N;
        int mbs_per_row = (K + NVC_BMB - 1) / NVC_BMB;
        int max_rows_t3 = NVC_TIER_NMBS[3] / mbs_per_row;
        int max_rows_t2 = NVC_TIER_NMBS[2] / mbs_per_row;

        int r0 = 0;
        while (r0 < N) {
            int rem_rows = N - r0;
            int rem_mbs = rem_rows * mbs_per_row;
            int rcnt;
            int force_flush_after = 0;

            if (cur_mb == 0 && n_ops == 1 && rem_mbs > NVC_TIER_NMBS[2] && rem_mbs <= NVC_TIER_NMBS[2] + NVC_TIER_NMBS[0]) {
                rcnt = max_rows_t2;
                if (rcnt > rem_rows) rcnt = rem_rows;
                force_flush_after = 1;
            } else {
                rcnt = (rem_rows > max_rows_t3) ? max_rows_t3 : rem_rows;
            }

            int active_mbs = rcnt * mbs_per_row;
            int aligned_mbs = ((active_mbs + NVC_MBW - 1) / NVC_MBW) * NVC_MBW;

            if (cur.n_bands > 0 && (wp_total > 1 || cur_mb + aligned_mbs > cur_tier_cap || cur.n_bands >= NVC_MAX_BANDS)) {
                EMIT_CUR_FRAME(cur, cur_mb);
            }

            int b_idx = cur.n_bands++;
            cur.bands[b_idx].mb_start     = cur_mb;
            cur.bands[b_idx].active_mbs   = active_mbs;
            cur.bands[b_idx].r0           = r0;
            cur.bands[b_idx].rcnt         = rcnt;
            cur.bands[b_idx].mbs_per_row  = mbs_per_row;
            cur.bands[b_idx].op_idx       = i;
            cur.bands[b_idx].bit_plane    = -1;
            cur.bands[b_idx].y_rot_offset = y_offsets ? y_offsets[i] : 0;

            cur.dec_job.items[b_idx].mb_start   = cur_mb;
            cur.dec_job.items[b_idx].active_mbs = active_mbs;
            cur.dec_job.n_items = cur.n_bands;
            cur.logical_macs += (uint64_t)rcnt * (uint64_t)K * (uint64_t)B;
            cur_mb += aligned_mbs;
            r0 += rcnt;

            if (force_flush_after || wp_total > 1) {
                EMIT_CUR_FRAME(cur, cur_mb);
            }
        }
    }
    EMIT_CUR_FRAME(cur, cur_mb);
#undef EMIT_CUR_FRAME
#undef ENSURE_FRAMES

    *out_frames = frames;
    return n_frames;
}

/* Attempt lock-free O(1) warm-cache lookahead prefetch of Frame 0 of next_ops into target_slot */
static void try_prefetch_next_ops(NvCodecEngine *eng, const NvCodecGemvOp *next_ops, int n_next, int target_slot) {
    if (!next_ops || n_next <= 0 || n_next > NVC_MAX_FUSED) return;
    if (!eng->cfg.use_hevc_transport || eng->cfg.async_overlap < 0 || !eng->dec_thread_alive) return;
    if (!next_ops[0].d_trellis && next_ops[0].N < 16) return;

    int is_dense = next_ops[0].is_dense;
    int B        = is_dense ? eng->cfg.act_bits_dense      : eng->cfg.act_bits_moe;
    int wp_total = is_dense ? eng->cfg.weight_planes_dense : eng->cfg.weight_planes_moe;
    if (wp_total > 1) return; /* only prefetch wp=1 warm hits to keep plane-0 state spotless */

    ScheduledFrame *nf = NULL;
    int nn = build_schedule(next_ops, n_next, NULL, B, wp_total, &nf);
    if (nn <= 0) { free(nf); return; }

    ScheduledFrame *f0 = &nf[0];
    int n_it = f0->dec_job.n_items;
    DecJob dj = f0->dec_job;
    dj.slot = target_slot;

    int all_hit = 1;
    for (int k = 0; k < n_it; k++) {
        const FrameBand *bd = &f0->bands[k];
        const NvCodecGemvOp *op = &next_ops[bd->op_idx];
        int wp = f0->dec_job.items[k].tier;
        int wrange = op->is_dense ? 104 : eng->cfg.moe_wrange;
        uint64_t wptr_id = (uint64_t)(uintptr_t)(op->d_trellis ? (const void *)op->d_trellis : (const void *)op->d_bf16);
        uint64_t key_lo = ((uint64_t)(uint32_t)bd->r0 << 20) | ((uint64_t)(uint32_t)(bd->rcnt & 0xFFFF) << 4)
                        | ((uint64_t)(wp & 0x3) << 2) | (uint64_t)(wrange < 104 ? 1 : 0);
        HevcCacheEntry *hit = hevc_cache_find(eng, wptr_id, key_lo);
        if (!hit) { all_hit = 0; break; }
        memset(&dj.items[k], 0, sizeof(dj.items[k]));
        dj.items[k].bs_ptr     = hit->bitstream;
        dj.items[k].bs_size    = hit->size;
        dj.items[k].tier       = hit->tier;
        dj.items[k].mb_start   = bd->mb_start;
        dj.items[k].active_mbs = hit->active_mbs;
        dj.items[k].copy_h     = hit->copy_h;
        dj.items[k].h_wscale   = hit->mb_wscale;
        dj.items[k].h_what_sum = hit->mb_what_sum;
        dj.items[k].use_nvdec  = 1;
    }

    if (all_hit) {
        eng->stats.hevc_cache_hits += (uint64_t)n_it;
        eng->pf_sig   = compute_frame_sig(f0, next_ops, eng->cfg.moe_wrange);
        eng->pf_slot  = target_slot;
        eng->pf_valid = 1;
        submit_dec_job(eng, &dj);
    }
    free(nf);
}

static int same_act_layout(const ScheduledFrame *a, const ScheduledFrame *b) {
    if (a->me_tier != b->me_tier || a->n_passes != b->n_passes || a->n_bands != b->n_bands) return 0;
    for (int i = 0; i < a->n_bands; i++) {
        if (a->bands[i].mb_start    != b->bands[i].mb_start ||
            a->bands[i].active_mbs  != b->bands[i].active_mbs ||
            a->bands[i].mbs_per_row != b->bands[i].mbs_per_row ||
            a->bands[i].op_idx      != b->bands[i].op_idx ||
            a->bands[i].bit_plane   != b->bands[i].bit_plane) return 0;
    }
    return 1;
}

void nvcodec_gemv_fused_ex(NvCodecEngine *eng,
                           const NvCodecGemvOp *ops, int n_ops,
                           const NvCodecGemvOp *next_ops, int n_next) {
    if (n_ops <= 0) return;
    if (eng->cu_ctx && eng->cuCtxSetCurrent) {
        CUcontext cur_c = NULL;
        eng->cuCtxGetCurrent(&cur_c);
        if (cur_c != eng->cu_ctx) eng->cuCtxSetCurrent(eng->cu_ctx);
    }

    if (!eng->cfg.use_nvcodec) {
        for (int i = 0; i < n_ops; i++) {
            if (ops[i].d_trellis) {
                nvcodec_exl3_gemv_ref_cuda(eng, ops[i].d_trellis, ops[i].d_suh, ops[i].d_svh,
                                           ops[i].K, ops[i].N, ops[i].bits, ops[i].d_x, ops[i].d_y);
            } else {
                dim3 blk(32, 4);
                dim3 grd((ops[i].N + 3) / 4);
                k_bf16_gemv_ref_cuda<<<grd, blk>>>(ops[i].d_bf16, ops[i].d_x, ops[i].d_y, ops[i].K, ops[i].N);
            }
        }
        return;
    }

    if (n_ops > NVC_MAX_FUSED) {
        for (int off = 0; off < n_ops; off += NVC_MAX_FUSED) {
            int cnt = n_ops - off;
            if (cnt > NVC_MAX_FUSED) cnt = NVC_MAX_FUSED;
            int is_last = (off + cnt >= n_ops);
            nvcodec_gemv_fused_ex(eng, ops + off, cnt,
                                  is_last ? next_ops : (ops + off + cnt),
                                  is_last ? n_next   : ((n_ops - off - cnt > NVC_MAX_FUSED) ? NVC_MAX_FUSED : (n_ops - off - cnt)));
        }
        return;
    }

    int is_dense = ops[0].is_dense;
    int B        = is_dense ? eng->cfg.act_bits_dense      : eng->cfg.act_bits_moe;
    int wp_total = is_dense ? eng->cfg.weight_planes_dense : eng->cfg.weight_planes_moe;

    /* Step 1: Prepare rotated + quantized activations for every op in the batch */
    int y_offsets[NVC_MAX_FUSED];
    int y_cur = 0;
    for (int i = 0; i < n_ops; i++) {
        int K = ops[i].K;
        int mbs_per_row = (K + NVC_BMB - 1) / NVC_BMB;
        int Kpad = mbs_per_row * NVC_BMB;
        float *x_rot = eng->d_x_rot_pool + (size_t)i * 16384;
        float *xhat  = eng->d_xhat_pool  + (size_t)i * 16384;
        int32_t *uhat = eng->d_uhat_pool + (size_t)i * 16384;

        if (ops[i].d_trellis) {
            k_exl3_glue_in<<<(K + 127) / 128, 32>>>(ops[i].d_x, ops[i].d_suh, x_rot, K);
        } else {
            cudaMemcpy(x_rot, ops[i].d_x, (size_t)K * sizeof(float), cudaMemcpyDeviceToDevice);
        }
        cudaMemset(eng->d_max_xhat_pool + i, 0, sizeof(float));
        int nblk16 = Kpad / 16;
        k_wht4_and_max<<<(nblk16 + 255) / 256, 256>>>(x_rot, xhat, eng->d_max_xhat_pool + i, K, Kpad);
        k_quantize_xhat<<<(Kpad + 255) / 256, 256>>>(xhat, eng->d_max_xhat_pool + i, uhat, Kpad, B);

        y_offsets[i] = y_cur;
        y_cur += ops[i].N;
    }
    cudaMemset(eng->d_y_rot_pool, 0, (size_t)y_cur * sizeof(float));

    /* Step 2: Build frame schedule */
    ScheduledFrame *frames = NULL;
    int n_frames = build_schedule(ops, n_ops, y_offsets, B, wp_total, &frames);

    /* Step 3: Double-Buffered Concurrent Execution with Cross-Call Lookahead Prefetch! */
    if (n_frames > 0) {
        uint64_t f0_sig = compute_frame_sig(&frames[0], ops, eng->cfg.moe_wrange);
        int cur_slot;
        if (eng->pf_valid && eng->pf_sig == f0_sig) {
            /* ZERO-BUBBLE PREFETCH HIT! Frame 0 is already decoding/done in pf_slot! */
            cur_slot = eng->pf_slot;
            eng->pf_valid = 0;
        } else {
            /* Prefetch miss or cold start: finish any stale worker job, then launch Frame 0 */
            wait_dec_job(eng);
            eng->pf_valid = 0;
            cur_slot = eng->cur_slot;
            ScheduledFrame *f0 = &frames[0];
            f0->dec_job.slot = cur_slot;
            int n_it = f0->dec_job.n_items;
            for (int k = 0; k < n_it; k++) {
                FrameBand *bd = &f0->bands[k];
                const NvCodecGemvOp *op = &ops[bd->op_idx];
                int wp = f0->dec_job.items[k].tier;
                prepare_weight_tile(eng, op->d_trellis, op->d_bf16, op->K, op->N, op->bits,
                                    bd->r0, bd->rcnt, bd->mbs_per_row, wp, wp_total, op->is_dense,
                                    cur_slot, bd->mb_start, &f0->dec_job.items[k]);
            }
            submit_dec_job(eng, &f0->dec_job);
        }

        for (int fi = 0; fi < n_frames; fi++) {
            wait_dec_job(eng);

            int next_slot = cur_slot ^ 1;
            if (fi + 1 < n_frames) {
                ScheduledFrame *fn = &frames[fi + 1];
                fn->dec_job.slot = next_slot;
                int n_it = fn->dec_job.n_items;
                for (int k = 0; k < n_it; k++) {
                    FrameBand *bd = &fn->bands[k];
                    const NvCodecGemvOp *op = &ops[bd->op_idx];
                    int wp = fn->dec_job.items[k].tier;
                    prepare_weight_tile(eng, op->d_trellis, op->d_bf16, op->K, op->N, op->bits,
                                        bd->r0, bd->rcnt, bd->mbs_per_row, wp, wp_total, op->is_dense,
                                        next_slot, bd->mb_start, &fn->dec_job.items[k]);
                }
                submit_dec_job(eng, &fn->dec_job);
            } else if (next_ops && n_next > 0) {
                /* Launch Frame 0 of next_ops into next_slot CONCURRENTLY while our final frame runs ME! */
                try_prefetch_next_ops(eng, next_ops, n_next, next_slot);
            }

            ScheduledFrame *fc = &frames[fi];
            int skip_pack = (fi > 0) && same_act_layout(&frames[fi - 1], fc);
            run_me_frame(eng, cur_slot, fc->me_tier, fc->bands, fc->n_bands, B, fc->n_passes, fc->logical_macs, skip_pack);

            cur_slot = next_slot;
        }
        eng->cur_slot = cur_slot;
    }

    free(frames);

    /* Step 4: Output EXL3 H128 * svh glue */
    for (int i = 0; i < n_ops; i++) {
        float *y_rot = eng->d_y_rot_pool + y_offsets[i];
        if (ops[i].d_trellis) {
            k_exl3_glue_out<<<(ops[i].N + 127) / 128, 32>>>(y_rot, ops[i].d_svh, ops[i].d_y, ops[i].N);
        } else {
            cudaMemcpy(ops[i].d_y, y_rot, (size_t)ops[i].N * sizeof(float), cudaMemcpyDeviceToDevice);
        }
    }
}

void nvcodec_gemv_fused(NvCodecEngine *eng, const NvCodecGemvOp *ops, int n_ops) {
    nvcodec_gemv_fused_ex(eng, ops, n_ops, NULL, 0);
}

/* ============================================================================
 * Single-Op Wrappers
 * ============================================================================ */
void nvcodec_exl3_gemv_ref_cuda(NvCodecEngine *eng,
                                const uint32_t *d_trellis, const uint16_t *d_suh, const uint16_t *d_svh,
                                int K, int N, int bits,
                                const float *d_x, float *d_y) {
    k_exl3_glue_in<<<(K + 127) / 128, 32>>>(d_x, d_suh, eng->d_x_rot_pool, K);
    dim3 blk(32, 4);
    dim3 grd((N + 3) / 4);
    k_exl3_gemv_ref_cuda<<<grd, blk>>>(d_trellis, eng->d_x_rot_pool, eng->d_y_rot_pool, K, N, bits);
    k_exl3_glue_out<<<(N + 127) / 128, 32>>>(eng->d_y_rot_pool, d_svh, d_y, N);
}

void nvcodec_exl3_gemv(NvCodecEngine *eng,
                       const uint32_t *d_trellis, const uint16_t *d_suh, const uint16_t *d_svh,
                       int K, int N, int bits,
                       const float *d_x, float *d_y,
                       int is_dense) {
    NvCodecGemvOp op;
    op.d_trellis = d_trellis; op.d_suh = d_suh; op.d_svh = d_svh; op.d_bf16 = NULL;
    op.d_x = d_x; op.d_y = d_y; op.K = K; op.N = N; op.bits = bits; op.is_dense = is_dense;
    nvcodec_gemv_fused(eng, &op, 1);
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
    NvCodecGemvOp op;
    op.d_trellis = NULL; op.d_suh = NULL; op.d_svh = NULL; op.d_bf16 = d_w_bf16;
    op.d_x = d_x; op.d_y = d_y; op.K = K; op.N = N; op.bits = 0; op.is_dense = is_dense;
    nvcodec_gemv_fused(eng, &op, 1);
}

/* ============================================================================
 * Batched T-Token Video-Engine GEMM (Decodes Weights ONCE via NVDEC for All T!)
 * ============================================================================ */
static void nvcodec_gemm_batch_core(NvCodecEngine *eng,
                                    const uint32_t *d_trellis, const uint16_t *d_suh, const uint16_t *d_svh,
                                    const uint16_t *d_bf16, int K, int N, int bits,
                                    const float *d_X, int x_stride,
                                    float *d_Y, int y_stride,
                                    int T, int is_dense) {
    if (T <= 0) return;
    if (eng->cu_ctx && eng->cuCtxSetCurrent) {
        CUcontext cur_c = NULL;
        eng->cuCtxGetCurrent(&cur_c);
        if (cur_c != eng->cu_ctx) eng->cuCtxSetCurrent(eng->cu_ctx);
    }
    if (T == 1) {
        if (d_trellis) nvcodec_exl3_gemv(eng, d_trellis, d_suh, d_svh, K, N, bits, d_X, d_Y, is_dense);
        else           nvcodec_bf16_gemv(eng, d_bf16, K, N, d_X, d_Y, is_dense);
        return;
    }
    if (!eng->cfg.use_nvcodec || (!d_trellis && N < 16)) {
        for (int t = 0; t < T; t++) {
            const float *xt = d_X + (size_t)t * x_stride;
            float *yt = d_Y + (size_t)t * y_stride;
            if (d_trellis) nvcodec_exl3_gemv_ref_cuda(eng, d_trellis, d_suh, d_svh, K, N, bits, xt, yt);
            else {
                dim3 blk(32, 4); dim3 grd((N + 3) / 4);
                k_bf16_gemv_ref_cuda<<<grd, blk>>>(d_bf16, xt, yt, K, N);
            }
        }
        return;
    }

    /* Process in slices of up to NVC_MAX_FUSED tokens (with y_rot pool cap 524288) */
    int max_t = NVC_MAX_FUSED;
    if (N > 0 && 524288 / N < max_t) max_t = 524288 / N;
    if (max_t < 1) max_t = 1;
    if (T > max_t) {
        for (int off = 0; off < T; off += max_t) {
            int cnt = T - off;
            if (cnt > max_t) cnt = max_t;
            nvcodec_gemm_batch_core(eng, d_trellis, d_suh, d_svh, d_bf16, K, N, bits,
                                    d_X + (size_t)off * x_stride, x_stride,
                                    d_Y + (size_t)off * y_stride, y_stride, cnt, is_dense);
        }
        return;
    }

    int B  = is_dense ? eng->cfg.act_bits_dense      : eng->cfg.act_bits_moe;
    int wp_total = is_dense ? eng->cfg.weight_planes_dense : eng->cfg.weight_planes_moe;
    int mbs_per_row = (K + NVC_BMB - 1) / NVC_BMB;
    int Kpad = mbs_per_row * NVC_BMB;

    /* 1. Prepare all T activations into pools [0 .. T-1] */
    for (int t = 0; t < T; t++) {
        const float *xt = d_X + (size_t)t * x_stride;
        float *x_rot = eng->d_x_rot_pool + (size_t)t * 16384;
        float *xhat  = eng->d_xhat_pool  + (size_t)t * 16384;
        int32_t *uhat = eng->d_uhat_pool + (size_t)t * 16384;
        if (d_trellis) k_exl3_glue_in<<<(K + 127) / 128, 32>>>(xt, d_suh, x_rot, K);
        else           cudaMemcpy(x_rot, xt, (size_t)K * sizeof(float), cudaMemcpyDeviceToDevice);
        cudaMemset(eng->d_max_xhat_pool + t, 0, sizeof(float));
        k_wht4_and_max<<<(Kpad / 16 + 255) / 256, 256>>>(x_rot, xhat, eng->d_max_xhat_pool + t, K, Kpad);
        k_quantize_xhat<<<(Kpad + 255) / 256, 256>>>(xhat, eng->d_max_xhat_pool + t, uhat, Kpad, B);
    }
    cudaMemset(eng->d_y_rot_pool, 0, (size_t)T * (size_t)N * sizeof(float));

    /* 2. Build chunk schedule over rows of W (each weight chunk decoded ONCE for all T tokens!) */
    int max_rows_t3 = NVC_TIER_NMBS[3] / mbs_per_row;
    int max_rows_t2 = NVC_TIER_NMBS[2] / mbs_per_row;
    typedef struct { int r0, rcnt, wp, reps, stride_mbs, stride_rows, me_tier; } BatchChunk;
    int cap_c = 128, n_c = 0;
    BatchChunk *chunks = (BatchChunk *)malloc((size_t)cap_c * sizeof(BatchChunk));

    for (int r0 = 0; r0 < N; ) {
        int rem_rows = N - r0;
        int rem_mbs = rem_rows * mbs_per_row;
        int rcnt;
        if (rem_mbs > NVC_TIER_NMBS[2] && rem_mbs <= NVC_TIER_NMBS[2] + NVC_TIER_NMBS[0]) {
            rcnt = (rem_rows > max_rows_t2) ? max_rows_t2 : rem_rows;
        } else {
            rcnt = (rem_rows > max_rows_t3) ? max_rows_t3 : rem_rows;
        }
        int active_mbs = rcnt * mbs_per_row;
        int aligned_mbs = ((active_mbs + NVC_MBW - 1) / NVC_MBW) * NVC_MBW;
        int reps = NVC_TIER_NMBS[3] / aligned_mbs;
        if (reps > T) reps = T;
        if (reps > NVC_MAX_BANDS) reps = NVC_MAX_BANDS;
        if (reps < 1) reps = 1;
        int me_tier = pick_tier_for_mbs(aligned_mbs * reps);

        for (int wp = 0; wp < wp_total; wp++) {
            if (n_c >= cap_c) { cap_c *= 2; chunks = (BatchChunk *)realloc(chunks, (size_t)cap_c * sizeof(BatchChunk)); }
            chunks[n_c].r0 = r0; chunks[n_c].rcnt = rcnt; chunks[n_c].wp = wp;
            chunks[n_c].reps = reps; chunks[n_c].stride_mbs = aligned_mbs;
            chunks[n_c].stride_rows = (aligned_mbs / NVC_MBW) * 16;
            chunks[n_c].me_tier = me_tier;
            n_c++;
        }
        r0 += rcnt;
    }

    /* 3. Double-buffered async loop: NVDEC chunk c+1 runs concurrently while NVENC evaluates all T tokens on chunk c! */
    wait_dec_job(eng);
    eng->pf_valid = 0;
    int cur_slot = eng->cur_slot;
    if (n_c > 0) {
        BatchChunk *c0 = &chunks[0];
        DecJob dj; memset(&dj, 0, sizeof(dj));
        dj.slot = cur_slot; dj.me_tier = c0->me_tier; dj.n_items = 1;
        dj.replicates = c0->reps; dj.rep_stride_rows = c0->stride_rows;
        dj.rep_stride_mbs = c0->stride_mbs; dj.rep_src_mbs = c0->rcnt * mbs_per_row;
        prepare_weight_tile(eng, d_trellis, d_bf16, K, N, bits, c0->r0, c0->rcnt, mbs_per_row,
                            c0->wp, wp_total, is_dense, cur_slot, 0, &dj.items[0]);
        submit_dec_job(eng, &dj);
    }

    for (int ci = 0; ci < n_c; ci++) {
        wait_dec_job(eng);

        int next_slot = cur_slot ^ 1;
        if (ci + 1 < n_c) {
            BatchChunk *cn = &chunks[ci + 1];
            DecJob dj; memset(&dj, 0, sizeof(dj));
            dj.slot = next_slot; dj.me_tier = cn->me_tier; dj.n_items = 1;
            dj.replicates = cn->reps; dj.rep_stride_rows = cn->stride_rows;
            dj.rep_stride_mbs = cn->stride_mbs; dj.rep_src_mbs = cn->rcnt * mbs_per_row;
            prepare_weight_tile(eng, d_trellis, d_bf16, K, N, bits, cn->r0, cn->rcnt, mbs_per_row,
                                cn->wp, wp_total, is_dense, next_slot, 0, &dj.items[0]);
            submit_dec_job(eng, &dj);
        }

        /* Evaluate ALL T tokens in groups of c->reps against resident d_ref[cur_slot]! */
        BatchChunk *cc = &chunks[ci];
        for (int t0 = 0; t0 < T; t0 += cc->reps) {
            int tcnt = T - t0;
            if (tcnt > cc->reps) tcnt = cc->reps;
            FrameBand bands[NVC_MAX_BANDS];
            for (int k = 0; k < tcnt; k++) {
                bands[k].mb_start     = k * cc->stride_mbs;
                bands[k].active_mbs   = cc->rcnt * mbs_per_row;
                bands[k].r0           = cc->r0;
                bands[k].rcnt         = cc->rcnt;
                bands[k].mbs_per_row  = mbs_per_row;
                bands[k].op_idx       = t0 + k;
                bands[k].bit_plane    = -1;
                bands[k].y_rot_offset = (t0 + k) * N;
            }
            int call_tier = pick_tier_for_mbs(tcnt * cc->stride_mbs);
            uint64_t macs = (uint64_t)tcnt * (uint64_t)cc->rcnt * (uint64_t)K * (uint64_t)B;
            run_me_frame(eng, cur_slot, call_tier, bands, tcnt, B, B, macs, 0);
        }

        cur_slot = next_slot;
    }
    eng->cur_slot = cur_slot;

    free(chunks);

    /* 4. Output EXL3 H128 * svh glue for all T tokens */
    for (int t = 0; t < T; t++) {
        float *yr = eng->d_y_rot_pool + (size_t)t * N;
        float *yt = d_Y + (size_t)t * y_stride;
        if (d_trellis) k_exl3_glue_out<<<(N + 127) / 128, 32>>>(yr, d_svh, yt, N);
        else           cudaMemcpy(yt, yr, (size_t)N * sizeof(float), cudaMemcpyDeviceToDevice);
    }
}

void nvcodec_exl3_gemm_batch(NvCodecEngine *eng,
                             const uint32_t *d_trellis, const uint16_t *d_suh, const uint16_t *d_svh,
                             int K, int N, int bits,
                             const float *d_X, int x_stride,
                             float *d_Y, int y_stride,
                             int T, int is_dense) {
    nvcodec_gemm_batch_core(eng, d_trellis, d_suh, d_svh, NULL, K, N, bits, d_X, x_stride, d_Y, y_stride, T, is_dense);
}

void nvcodec_bf16_gemm_batch(NvCodecEngine *eng,
                             const uint16_t *d_w_bf16, int K, int N,
                             const float *d_X, int x_stride,
                             float *d_Y, int y_stride,
                             int T, int is_dense) {
    nvcodec_gemm_batch_core(eng, NULL, NULL, NULL, d_w_bf16, K, N, 0, d_X, x_stride, d_Y, y_stride, T, is_dense);
}

/* ============================================================================
 * Micro-Res 512x64 H.264 NVDEC Explicit Weighted Biprediction (96.25 dB SQNR)
 * ============================================================================ */
void nvcodec_nvdec_weighted_combine(NvCodecEngine *eng,
                                    const float *d_a, int a_stride,
                                    const float *d_b, int b_stride,
                                    const float *h_wa, const float *h_wb,
                                    int n_streams, int D,
                                    float *d_out) {
    if (eng->cu_ctx && eng->cuCtxSetCurrent) {
        CUcontext cur_c = NULL;
        eng->cuCtxGetCurrent(&cur_c);
        if (cur_c != eng->cu_ctx) eng->cuCtxSetCurrent(eng->cu_ctx);
    }
    if (!eng->cfg.use_nvdec_bipred || n_streams > BP_MBH || 3 * D > BP_W * 16) {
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
    for (int s = 0; s < n_streams; s++) {
        cudaMemcpy(eng->h_tmp_a + s * D, d_a + s * a_stride, (size_t)D * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(eng->h_tmp_b + s * D, d_b + s * b_stride, (size_t)D * sizeof(float), cudaMemcpyDeviceToHost);
    }

    float sc_s[BP_MBH];
    int w0_q[BP_MBH], w1_q[BP_MBH], o0_q[BP_MBH], o1_q[BP_MBH];
    const int log2_wd = 0;

    memset(eng->h_r0_y, 64, (size_t)BP_W * BP_H);
    memset(eng->h_r1_y, 64, (size_t)BP_W * BP_H);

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
        int off = 128 - 64 * (k0 + k1);
        o0_q[s] = off;
        o1_q[s] = off;

        uint8_t *r0_strip = eng->h_r0_y + (size_t)s * 16 * BP_W;
        uint8_t *r1_strip = eng->h_r1_y + (size_t)s * 16 * BP_W;
        for (int i = 0; i < D; i++) {
            int qa = (int)lrintf(eng->h_tmp_a[s * D + i] * eff_a * cscale);
            int qb = (int)lrintf(eng->h_tmp_b[s * D + i] * eff_b * cscale);
            if (qa >  36864) qa =  36864;
            if (qa < -36864) qa = -36864;
            if (qb >  36864) qb =  36864;
            if (qb < -36864) qb = -36864;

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

    size_t slen = 0;
    h264_emit_sps_pps_bp(&eng->h_h264_stream, &slen, &eng->h_h264_cap);
    h264_emit_ref_bp(&eng->h_h264_stream, &slen, &eng->h_h264_cap, eng->h_r0_y, eng->h_uv_zero, 1, 0, 0);
    h264_emit_ref_bp(&eng->h_h264_stream, &slen, &eng->h_h264_cap, eng->h_r1_y, eng->h_uv_zero, 0, 1, 2);

    int first_mbs[BP_MBH + 1], mb_counts[BP_MBH + 1];
    int wr1[BP_MBH + 1], or1[BP_MBH + 1], wr0[BP_MBH + 1], or0[BP_MBH + 1];
    int n_slices = (n_streams < BP_MBH) ? (n_streams + 1) : n_streams;
    for (int s = 0; s < n_streams; s++) {
        first_mbs[s] = s * BP_MBW;
        mb_counts[s] = BP_MBW;
        wr0[s] = w0_q[s]; or0[s] = o0_q[s];
        wr1[s] = w1_q[s]; or1[s] = o1_q[s];
    }
    if (n_slices > n_streams) {
        first_mbs[n_streams] = n_streams * BP_MBW;
        mb_counts[n_streams] = BP_TOTAL_NMBS - n_streams * BP_MBW;
        wr0[n_streams] = 2; or0[n_streams] = 0; wr1[n_streams] = 2; or1[n_streams] = 0;
    }

    h264_emit_multislice_b_weighted(&eng->h_h264_stream, &slen, &eng->h_h264_cap,
                                    2, 4, log2_wd, n_slices, first_mbs, mb_counts,
                                    wr1, or1, wr0, or0);

    eng->h264_slot.dst_y_dev = (CUdeviceptr)eng->d_h264_out;
    eng->h264_slot.dst_y_pitch = eng->h264_out_pitch;
    eng->h264_slot.copy_h = BP_H;
    eng->h264_slot.target_disp_idx = 2;
    eng->h264_slot.dst_ready = 0;
    eng->h264_slot.frames_displayed = 0;

    CUVIDSOURCEDATAPACKET pkt;
    memset(&pkt, 0, sizeof(pkt));
    pkt.payload = eng->h_h264_stream;
    pkt.payload_size = slen;
    pkt.flags = CUVID_PKT_ENDOFSTREAM;
    eng->cuvidParseVideoData(eng->h264_parser, &pkt);
    cudaStreamSynchronize(0);

    if (!eng->h264_slot.dst_ready) {
        fprintf(stderr, "nvcodec: 512x64 H.264 NVDEC bipred did not display frame 2 (disp=%d)\n",
                eng->h264_slot.frames_displayed);
        exit(93);
    }

    if (eng->cfg.sabotage_nvdec) {
        cudaMemset(eng->d_h264_out, 0, eng->h264_out_pitch * (size_t)(n_streams * 16));
    }

    cudaMemcpy2D(eng->h_tmp_out_y, BP_W, eng->d_h264_out, eng->h264_out_pitch,
                 BP_W, (size_t)n_streams * 16, cudaMemcpyDeviceToHost);

    for (int s = 0; s < n_streams; s++) {
        const uint8_t *strip = eng->h_tmp_out_y + (size_t)s * 16 * BP_W;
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
