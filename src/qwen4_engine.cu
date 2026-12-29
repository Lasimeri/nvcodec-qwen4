#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#include "qwen4_engine.h"
#include "safetensors.h"

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <sys/mman.h>

/* ============================================================================
 * Qwen4-35B-A3B Architectural Constants (Mia-AiLab/Qwen4-35B-A3B-EXL3-24GB)
 * ============================================================================ */
#define Q4_LAYERS        40
#define Q4_HIDDEN        2048
#define Q4_HC            4
#define Q4_HC_DIM        (Q4_HC * Q4_HIDDEN) /* 8192 */
#define Q4_HC_LR         256
#define Q4_VOCAB         248320
#define Q4_EPS           1e-6f

/* Full Attention (il % 4 == 3: 10 layers) */
#define Q4_ATTN_QH       16
#define Q4_ATTN_KVH      2
#define Q4_ATTN_HD       256
#define Q4_ROPE_NROT     64
#define Q4_ROPE_THETA    10000000.0f

/* Gated DeltaNet (il % 4 != 3: 30 layers) */
#define Q4_GDN_KH        16
#define Q4_GDN_VH        32
#define Q4_GDN_HD        128
#define Q4_GDN_QKV_DIM   8192 /* 16*128 + 16*128 + 32*128 */
#define Q4_GDN_Z_DIM     4096 /* 32*128 */
#define Q4_GDN_CONV_K    4

/* Layer-1 Engram PLE */
#define Q4_PLE_LAYER     1
#define Q4_PLE_NGRAM     3
#define Q4_PLE_PER_GRAM  8
#define Q4_PLE_HEADS     16
#define Q4_PLE_HDIM      128
#define Q4_PLE_CONV_K    4
#define Q4_PLE_HIST      ((Q4_PLE_CONV_K - 1) * Q4_PLE_NGRAM) /* 9 */
#define Q4_PLE_EOS       248044
#define Q4_PLE_GGUF_OFF  192ULL

/* MoE (all 40 layers) */
#define Q4_N_EXPERTS     256
#define Q4_TOP_K         8
#define Q4_MOE_FF        512

static double q4_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void check_cuda(cudaError_t err, const char *ctx) {
    if (err != cudaSuccess) {
        fprintf(stderr, "qwen4 CUDA fatal [%s]: %s\n", ctx, cudaGetErrorString(err));
        exit(77);
    }
}

/* ============================================================================
 * Weight Structures (Zero llama.cpp dependency; direct HF safetensors + EXL3)
 * ============================================================================ */
typedef struct {
    uint32_t *d_trellis;
    uint16_t *d_suh;
    uint16_t *d_svh;
    int K, N, bits;
    int is_host_mapped;
} Exl3Linear;

typedef struct {
    uint16_t *d_w; /* BF16 [N, K] */
    int K, N;
} Bf16Linear;

typedef struct {
    float     *d_norm;     /* F32 [8192], 1+w pre-folded */
    Exl3Linear down_exl3;  /* [8192 -> 256] (layers) */
    Exl3Linear up_exl3;    /* [256 -> 8192] (layers) */
    Bf16Linear down_bf16;  /* [8192 -> 256] (final head) */
    Bf16Linear up_bf16;    /* [256 -> 8192] (final head) */
    Bf16Linear inject;     /* [8192 -> 4]   (layers; NULL for head) */
    int is_bf16_mix;
} HcMixerWeights;

typedef struct {
    int is_full_attn;
    int full_attn_idx; /* 0..9 */
    int gdn_idx;       /* 0..29 */

    HcMixerWeights attn_hc;
    HcMixerWeights mlp_hc;

    /* GDN weights (when !is_full_attn) */
    Exl3Linear gdn_qkv;
    Exl3Linear gdn_z;
    Exl3Linear gdn_out;
    Bf16Linear gdn_a;
    Bf16Linear gdn_b;
    float     *d_gdn_neg_exp_A; /* F32 [32] = -exp(A_log) */
    float     *d_gdn_dt_bias;   /* F32 [32] */
    float     *d_gdn_conv_w;    /* F32 [8192, 4] */
    float     *d_gdn_norm;      /* F32 [128] (plain w, NO +1) */

    /* Full Attention weights (when is_full_attn) */
    Exl3Linear attn_q;
    Exl3Linear attn_k;
    Exl3Linear attn_v;
    Exl3Linear attn_o;
    float     *d_q_norm;        /* F32 [256] (1+w) */
    float     *d_k_norm;        /* F32 [256] (1+w) */

    /* MoE weights */
    Bf16Linear router;          /* BF16 [256, 2048] */
    Exl3Linear exp_gate[Q4_N_EXPERTS];
    Exl3Linear exp_up[Q4_N_EXPERTS];
    Exl3Linear exp_down[Q4_N_EXPERTS];
    Exl3Linear sh_gate;
    Exl3Linear sh_up;
    Exl3Linear sh_down;
    Bf16Linear sh_router;       /* BF16 [1, 2048] */
} Qwen4Layer;

typedef struct {
    uint64_t multipliers[Q4_PLE_NGRAM];
    uint64_t offsets[Q4_PLE_HEADS];
    uint64_t vocabs[Q4_PLE_HEADS];
    Exl3Linear key_proj;        /* [2048 -> 8192] */
    Exl3Linear value_proj;      /* [2048 -> 2048] */
    float     *d_norm_key;      /* F32 [8192] (1+w) */
    float     *d_norm_query;    /* F32 [8192] (1+w) */
    float     *d_norm_conv;     /* F32 [8192] (1+w) */
    float     *d_conv_w;        /* F32 [8192, 4] */
    int        gguf_fd;
    size_t     gguf_size;
    const uint16_t *gguf_bf16;  /* mmap base + 192 */
} Qwen4Ple;

/* Arena pool to keep CUDA allocation count small and deterministic */
typedef struct MemChunk {
    void *ptr;
    int is_host_mapped;
    struct MemChunk *next;
} MemChunk;

struct Qwen4Engine {
    Qwen4Config cfg;
    NvCodecEngine *nvc;
    NvCodecConfig nvc_active_cfg;

    StModel stm;
    const uint16_t *h_embed_bf16; /* mmap host pointer [248320, 2048] */

    Qwen4Layer layers[Q4_LAYERS];
    Qwen4Ple   ple;
    HcMixerWeights head_hc;
    Exl3Linear lm_head;

    /* Recurrent & KV state buffers */
    int max_seq_len;
    int32_t *token_history;      /* host [max_seq_len] for PLE n-gram hashing */
    float *d_ple_conv_hist;      /* [Q4_PLE_HIST, Q4_HC_DIM] */
    float *d_gdn_conv_hist[30];  /* [3, Q4_GDN_QKV_DIM] each */
    float *d_gdn_state[30];      /* [32, 128, 128] FP32 each */
    float *d_kv_k[10];           /* [max_seq_len, 2, 256] FP32 each */
    float *d_kv_v[10];           /* [max_seq_len, 2, 256] FP32 each */

    /* Activation scratch buffers (single-token decode/prefill) */
    float *d_res_hc;             /* [4, 2048] */
    float *d_res_hc_tmp;         /* [4, 2048] */
    float *d_xn;                 /* [8192] */
    float *d_hc_lo;              /* [256] */
    float *d_hc_gate;            /* [8192] */
    float *d_cur;                /* [2048] */
    float *d_inject;             /* [4] */
    float *d_block_out;          /* [2048] */

    float *d_ple_emb;            /* [2048] */
    float *d_ple_key;            /* [8192] */
    float *d_ple_val;            /* [2048] */
    float *d_ple_query;          /* [8192] */
    float *d_ple_gated;          /* [8192] */
    float *d_ple_normc;          /* [8192] */
    float *d_ple_conv_out;       /* [8192] */

    float *d_qkv;                /* [8192] */
    float *d_z;                  /* [4096] */
    float *d_a;                  /* [32] */
    float *d_b;                  /* [32] */
    float *d_gdn_out;            /* [4096] */

    float *d_attn_q;             /* [16, 256] */
    float *d_attn_gate;          /* [16, 256] */
    float *d_attn_k;             /* [2, 256] */
    float *d_attn_v;             /* [2, 256] */
    float *d_attn_out;           /* [16, 256] */

    float *d_router_logits;      /* [256] */
    float *d_exp_gate;           /* [Q4_TOP_K * 512] fused 8-expert scratch */
    float *d_exp_up;             /* [Q4_TOP_K * 512] fused 8-expert scratch */
    float *d_exp_down;           /* [Q4_TOP_K * 2048] fused 8-expert scratch */
    float *d_sh_gate_buf;        /* [512] */
    float *d_sh_up_buf;          /* [512] */
    float *d_moe_accum;          /* [2048] */
    float *d_sh_out;             /* [2048] */
    float *d_sh_gate_scalar;     /* [1] */
    float *d_logits;             /* [248320] */
    int32_t *d_argmax_idx;       /* [1] */

    /* Batched T-token prefill scratch (lazily allocated up to Q4_PF_CHUNK=32 tokens) */
    int    pf_cap;
    float *d_pf_res_hc;          /* [T, 8192] */
    float *d_pf_res_tmp;         /* [T, 8192] */
    float *d_pf_xn;              /* [T, 8192] */
    float *d_pf_hc_lo;           /* [T, 256] */
    float *d_pf_hc_gate;         /* [T, 8192] */
    float *d_pf_cur;             /* [T, 2048] */
    float *d_pf_inject;          /* [T, 4] */
    float *d_pf_block_out;       /* [T, 2048] */
    float *d_pf_qkv;             /* [T, 8192] */
    float *d_pf_z;               /* [T, 4096] */
    float *d_pf_a;               /* [T, 32] */
    float *d_pf_b;               /* [T, 32] */
    float *d_pf_gdn_out;         /* [T, 4096] */
    float *d_pf_attn_k;          /* [T, 512] */
    float *d_pf_attn_v;          /* [T, 512] */
    float *d_pf_attn_out;        /* [T, 4096] */
    float *d_pf_router;          /* [T, 256] */
    float *d_pf_sh_gate;         /* [T, 512] */
    float *d_pf_sh_up;           /* [T, 512] */
    float *d_pf_sh_out;          /* [T, 2048] */
    float *d_pf_sh_g;            /* [T] */
    float *d_pf_moe_accum;       /* [T, 2048] */
    float *d_pf_exp_x;           /* [T, 2048] gathered inputs for grouped expert batch */
    float *d_pf_exp_gate;        /* [T, 512] */
    float *d_pf_exp_up;          /* [T, 512] */
    float *d_pf_exp_down;        /* [T, 2048] */
    float *d_pf_ple_emb;         /* [T, 2048] */
    float *d_pf_ple_key;         /* [T, 8192] */
    float *d_pf_ple_val;         /* [T, 2048] */

    MemChunk *allocs;
    Qwen4LoadInfo load_info;
    size_t vram_weights_bytes;
    size_t host_mapped_bytes;
};

/* ============================================================================
 * Device Glue Kernels for Qwen4-35B-A3B
 * ============================================================================ */
static __device__ __forceinline__ float d_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static __device__ __forceinline__ float d_silu(float x) {
    return x / (1.0f + expf(-x));
}

static __device__ __forceinline__ float d_softplus(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

/* Grouped RMSNorm: n_groups rows of width D, weight[n_groups * D] */
static __global__ void k_grouped_rmsnorm(const float *x, const float * __restrict__ w,
                                         float *y, int n_groups, int D, float eps) {
    int g = blockIdx.x;
    if (g >= n_groups) return;
    __shared__ float smem[32];
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;

    const float *xg = x + (size_t)g * D;
    const float *wg = w + (size_t)g * D;
    float *yg = y + (size_t)g * D;

    float ss = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        float v = xg[i];
        ss += v * v;
    }
    for (int m = 16; m > 0; m >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, m);
    if (lane == 0) smem[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        int nwarps = blockDim.x >> 5;
        float val = (lane < nwarps) ? smem[lane] : 0.0f;
        for (int m = 16; m > 0; m >>= 1) val += __shfl_down_sync(0xffffffffu, val, m);
        if (lane == 0) smem[0] = rsqrtf(val / (float)D + eps);
    }
    __syncthreads();
    float inv = smem[0];
    for (int i = tid; i < D; i += blockDim.x) {
        yg[i] = xg[i] * inv * wg[i];
    }
}

/* Scale + SiLU: y[i] = silu(x[i] * scale) */
static __global__ void k_scale_silu(float * __restrict__ x, float scale, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = d_silu(x[i] * scale);
}

/* HC pre-mix collapse: cur[d] = 0.25 * sum_{s=0..3} xn[s*D + d] * sigmoid(gate[s*D + d]) */
static __global__ void k_hc_pre_collapse(const float * __restrict__ xn, const float * __restrict__ gate,
                                         float * __restrict__ cur, int D) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    float sum = 0.0f;
#pragma unroll
    for (int s = 0; s < Q4_HC; s++) {
        int idx = s * D + d;
        sum += xn[idx] * d_sigmoid(gate[idx]);
    }
    cur[d] = 0.25f * sum;
}

/* PLE gate + broadcast value: key[4,D], query[4,D], val[D] -> gated[4,D] */
static __global__ void k_ple_gate_value(const float * __restrict__ key, const float * __restrict__ query,
                                        const float * __restrict__ val, float * __restrict__ gated, int D) {
    int s = blockIdx.x; /* 0..3 */
    __shared__ float smem[32];
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    const float *ks = key + (size_t)s * D;
    const float *qs = query + (size_t)s * D;
    float *gs = gated + (size_t)s * D;

    float dot = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) dot += ks[i] * qs[i];
    for (int m = 16; m > 0; m >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, m);
    if (lane == 0) smem[warp] = dot;
    __syncthreads();
    if (warp == 0) {
        int nwarps = blockDim.x >> 5;
        float v = (lane < nwarps) ? smem[lane] : 0.0f;
        for (int m = 16; m > 0; m >>= 1) v += __shfl_down_sync(0xffffffffu, v, m);
        if (lane == 0) {
            float sc = v * rsqrtf((float)D);
            float mag = sqrtf(fmaxf(fabsf(sc), 1e-6f));
            float sgn = (sc > 0.0f) ? 1.0f : ((sc < 0.0f) ? -1.0f : 0.0f);
            smem[0] = d_sigmoid(sgn * mag);
        }
    }
    __syncthreads();
    float gate = smem[0];
    for (int i = tid; i < D; i += blockDim.x) {
        gs[i] = val[i] * gate;
    }
}

/* PLE dilated causal depthwise conv1d (k=4, dilation=3, hist=9) + SiLU + residual update */
static __global__ void k_ple_dilated_conv_and_add(
        const float * __restrict__ normc, const float * __restrict__ w,
        const float * __restrict__ gated, float * __restrict__ hist,
        float * __restrict__ res_hc, int C) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const float *wc = w + (size_t)c * 4;
    float x0 = hist[0 * C + c]; /* t - 9 */
    float x1 = hist[3 * C + c]; /* t - 6 */
    float x2 = hist[6 * C + c]; /* t - 3 */
    float x3 = normc[c];        /* t - 0 */
    float acc = wc[0] * x0 + wc[1] * x1 + wc[2] * x2 + wc[3] * x3;
    float co = d_silu(acc);
    res_hc[c] += gated[c] + co;

    /* Shift history [0..7] <- [1..8], [8] <- x3 */
#pragma unroll
    for (int t = 0; t < Q4_PLE_HIST - 1; t++) {
        hist[t * C + c] = hist[(t + 1) * C + c];
    }
    hist[(Q4_PLE_HIST - 1) * C + c] = x3;
}

/* GDN causal depthwise conv1d (k=4, d=1, hist=3) + SiLU in-place on qkv[8192] */
static __global__ void k_gdn_conv1d_silu(float * __restrict__ qkv, const float * __restrict__ w,
                                         float * __restrict__ hist, int C) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const float *wc = w + (size_t)c * 4;
    float h0 = hist[0 * C + c];
    float h1 = hist[1 * C + c];
    float h2 = hist[2 * C + c];
    float x3 = qkv[c];
    float acc = wc[0] * h0 + wc[1] * h1 + wc[2] * h2 + wc[3] * x3;
    qkv[c] = d_silu(acc);
    hist[0 * C + c] = h1;
    hist[1 * C + c] = h2;
    hist[2 * C + c] = x3;
}

/* GDN L2 normalization per head (32 heads of 128: Q[0..15] and K[16..31] in qkv[0..4095]) */
static __global__ void k_gdn_l2_norm(float * __restrict__ qk, int n_heads, int HD, float eps) {
    int h = blockIdx.x;
    if (h >= n_heads) return;
    int tid = threadIdx.x; /* 128 threads */
    float *xh = qk + (size_t)h * HD;
    float v = xh[tid];
    float ss = v * v;
    __shared__ float smem[4];
    int lane = tid & 31, warp = tid >> 5;
    for (int m = 16; m > 0; m >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, m);
    if (lane == 0) smem[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float val = (lane < 4) ? smem[lane] : 0.0f;
        for (int m = 2; m > 0; m >>= 1) val += __shfl_down_sync(0xffffffffu, val, m);
        if (lane == 0) smem[0] = rsqrtf(val + eps);
    }
    __syncthreads();
    xh[tid] = v * smem[0];
}

/* GDN FP32 Delta-Rule Recurrence + Output RMSNorm * sigmoid(z)
   One block (128 threads) per V-head (32 blocks). Thread j owns column j of S[vh, 0..127, j]!
   RAW HF LAYOUT: kh = vh >> 1 (ZERO V-head permutation needed!). */
static __global__ void k_gdn_recurrence_and_norm(
        const float * __restrict__ qkv,       /* [8192]: Q[16,128], K[16,128], V[32,128] */
        const float * __restrict__ z,         /* [32, 128] */
        const float * __restrict__ a_proj,    /* [32] */
        const float * __restrict__ b_proj,    /* [32] */
        const float * __restrict__ neg_exp_A, /* [32] */
        const float * __restrict__ dt_bias,   /* [32] */
        const float * __restrict__ norm_w,    /* [128] (plain w, NO +1) */
        float * __restrict__ state,           /* [32, 128, 128] */
        float * __restrict__ out) {           /* [32, 128] */
    const int vh = blockIdx.x; /* 0..31 */
    const int kh = vh >> 1;    /* 0..15 in raw HF layout */
    const int j  = threadIdx.x; /* 0..127 (V dim) */

    __shared__ float sq[128], sk[128], smem[4];
    const float *q_ptr = qkv + (size_t)kh * 128;
    const float *k_ptr = qkv + 2048 + (size_t)kh * 128;
    const float *v_ptr = qkv + 4096 + (size_t)vh * 128;

    sq[j] = q_ptr[j] * 0.08838834764831845f; /* 1 / sqrt(128) */
    sk[j] = k_ptr[j];
    __syncthreads();

    float beta  = d_sigmoid(b_proj[vh]);
    float g     = neg_exp_A[vh] * d_softplus(a_proj[vh] + dt_bias[vh]);
    float decay = expf(g);

    float *Sv = state + (size_t)vh * 128 * 128;
    /* Pass 1: decay S and compute kv_j = sum_i (decay * S[i, j]) * k[i] */
    float kv = 0.0f;
    for (int i = 0; i < 128; i++) {
        float s_val = Sv[i * 128 + j] * decay;
        Sv[i * 128 + j] = s_val;
        kv += s_val * sk[i];
    }
    float delta = (v_ptr[j] - kv) * beta;

    /* Pass 2: rank-1 update S[i,j] += k[i] * delta and compute o_j = sum_i S[i,j] * (q[i]/sqrt(128)) */
    float o = 0.0f;
    for (int i = 0; i < 128; i++) {
        float s_new = Sv[i * 128 + j] + sk[i] * delta;
        Sv[i * 128 + j] = s_new;
        o += s_new * sq[i];
    }

    /* Per-head RMSNorm(o, plain norm_w) * sigmoid(z[vh, j]) */
    float ss = o * o;
    int lane = j & 31, warp = j >> 5;
    for (int m = 16; m > 0; m >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, m);
    if (lane == 0) smem[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float val = (lane < 4) ? smem[lane] : 0.0f;
        for (int m = 2; m > 0; m >>= 1) val += __shfl_down_sync(0xffffffffu, val, m);
        if (lane == 0) smem[0] = rsqrtf(val / 128.0f + Q4_EPS);
    }
    __syncthreads();
    float o_norm = o * smem[0] * norm_w[j];
    out[vh * 128 + j] = o_norm * d_sigmoid(z[vh * 128 + j]);
}

/* Full Attention: split interleaved Q_full[16, 512] into Q[16, 256] and Gate[16, 256] */
static __global__ void k_split_q_gate(const float * __restrict__ q_full,
                                      float * __restrict__ q, float * __restrict__ gate) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= Q4_ATTN_QH * Q4_ATTN_HD) return;
    int h = idx / Q4_ATTN_HD;
    int d = idx % Q4_ATTN_HD;
    q[idx]    = q_full[h * (2 * Q4_ATTN_HD) + d];
    gate[idx] = q_full[h * (2 * Q4_ATTN_HD) + Q4_ATTN_HD + d];
}

/* Per-head RMSNorm with shared weight[HD] (used for attn q_norm and k_norm) */
static __global__ void k_head_rmsnorm(float * __restrict__ x, const float * __restrict__ w,
                                      int n_heads, int HD, float eps) {
    int h = blockIdx.x;
    if (h >= n_heads) return;
    int tid = threadIdx.x; /* 256 threads */
    float *xh = x + (size_t)h * HD;
    float v = xh[tid];
    float ss = v * v;
    __shared__ float smem[8];
    int lane = tid & 31, warp = tid >> 5;
    for (int m = 16; m > 0; m >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, m);
    if (lane == 0) smem[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float val = (lane < 8) ? smem[lane] : 0.0f;
        for (int m = 4; m > 0; m >>= 1) val += __shfl_down_sync(0xffffffffu, val, m);
        if (lane == 0) smem[0] = rsqrtf(val / (float)HD + eps);
    }
    __syncthreads();
    xh[tid] = v * smem[0] * w[tid];
}

/* IMRoPE (NEOX split-half on dims 0..63, dims 64..255 untouched; theta=1e7) */
static __global__ void k_imrope_1d(float * __restrict__ x, int n_heads, int HD, int pos) {
    int h = blockIdx.x;
    int i = threadIdx.x; /* 0..31 */
    if (h >= n_heads || i >= (Q4_ROPE_NROT / 2)) return;
    float freq = powf(Q4_ROPE_THETA, -2.0f * (float)i / (float)Q4_ROPE_NROT);
    float ang  = (float)pos * freq;
    float cs = cosf(ang), sn = sinf(ang);
    float *xh = x + (size_t)h * HD;
    float x0 = xh[i];
    float x1 = xh[i + (Q4_ROPE_NROT / 2)];
    xh[i]                     = x0 * cs - x1 * sn;
    xh[i + (Q4_ROPE_NROT / 2)] = x0 * sn + x1 * cs;
}

/* Full Attention GQA decode + sigmoid gate: 16 Q heads, 2 KV heads, HD=256, causal [0..pos] */
static __global__ void k_gqa_causal_and_gate(
        const float * __restrict__ q,       /* [16, 256] */
        const float * __restrict__ gate,    /* [16, 256] */
        const float * __restrict__ kv_k,    /* [max_seq, 2, 256] */
        const float * __restrict__ kv_v,    /* [max_seq, 2, 256] */
        float * __restrict__ out,           /* [16, 256] */
        int seq_len) {
    int qh = blockIdx.x; /* 0..15 */
    int kvh = qh / (Q4_ATTN_QH / Q4_ATTN_KVH); /* 0..1 */
    int d = threadIdx.x; /* 0..255 */
    __shared__ float smem[8];
    __shared__ float s_score;
    const float scale = 1.0f / sqrtf((float)Q4_ATTN_HD); /* 0.0625 */

    float qv = q[qh * Q4_ATTN_HD + d];
    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc = 0.0f;

    int lane = d & 31, warp = d >> 5;
    for (int t = 0; t < seq_len; t++) {
        const float *kt = kv_k + ((size_t)t * Q4_ATTN_KVH + kvh) * Q4_ATTN_HD;
        const float *vt = kv_v + ((size_t)t * Q4_ATTN_KVH + kvh) * Q4_ATTN_HD;
        float prod = qv * kt[d];
        for (int m = 16; m > 0; m >>= 1) prod += __shfl_down_sync(0xffffffffu, prod, m);
        if (lane == 0) smem[warp] = prod;
        __syncthreads();
        if (warp == 0) {
            float val = (lane < 8) ? smem[lane] : 0.0f;
            for (int m = 4; m > 0; m >>= 1) val += __shfl_down_sync(0xffffffffu, val, m);
            if (lane == 0) s_score = val * scale;
        }
        __syncthreads();
        float sc = s_score;
        float m_new = fmaxf(m_max, sc);
        float alpha = expf(m_max - m_new);
        float beta  = expf(sc - m_new);
        l_sum = l_sum * alpha + beta;
        acc   = acc * alpha + beta * vt[d];
        m_max = m_new;
    }
    float o = acc / fmaxf(l_sum, 1e-30f);
    out[qh * Q4_ATTN_HD + d] = o * d_sigmoid(gate[qh * Q4_ATTN_HD + d]);
}

/* SwiGLU: out[i] = silu(gate[i]) * up[i] */
static __global__ void k_swiglu(float * __restrict__ gate, const float * __restrict__ up, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) gate[i] = d_silu(gate[i]) * up[i];
}

/* Weighted vector accumulate: dst[i] += w * src[i] */
static __global__ void k_axpy(float * __restrict__ dst, const float * __restrict__ src, float w, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += w * src[i];
}

/* Fused 8-expert MoE weighted reduction: out[d] = sum_{k=0..7} w[k] * down[k*D + d] */
static __global__ void k_moe_weighted_sum8(const float * __restrict__ downs,
                                           float w0, float w1, float w2, float w3,
                                           float w4, float w5, float w6, float w7,
                                           float * __restrict__ out, int D) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    out[d] = w0 * downs[0 * D + d] + w1 * downs[1 * D + d]
           + w2 * downs[2 * D + d] + w3 * downs[3 * D + d]
           + w4 * downs[4 * D + d] + w5 * downs[5 * D + d]
           + w6 * downs[6 * D + d] + w7 * downs[7 * D + d];
}

/* Greedy argmax over vocab [248320] */
static __global__ void k_argmax(const float * __restrict__ logits, int n, int32_t * __restrict__ out_idx) {
    __shared__ float s_val[256];
    __shared__ int32_t s_idx[256];
    int tid = threadIdx.x;
    float best_v = -1e30f;
    int32_t best_i = 0;
    for (int i = tid; i < n; i += blockDim.x) {
        float v = logits[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    s_val[tid] = best_v;
    s_idx[tid] = best_i;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && s_val[tid + s] > s_val[tid]) {
            s_val[tid] = s_val[tid + s];
            s_idx[tid] = s_idx[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) *out_idx = s_idx[0];
}

/* ============================================================================
 * Model Loading Helpers
 * ============================================================================ */
static void *q4_alloc(Qwen4Engine *q4, size_t bytes, int host_mapped) {
    void *p = NULL;
    if (host_mapped) {
        check_cuda(cudaHostAlloc(&p, bytes, cudaHostAllocMapped), "cudaHostAlloc");
        q4->host_mapped_bytes += bytes;
    } else {
        check_cuda(cudaMalloc(&p, bytes), "cudaMalloc");
        q4->vram_weights_bytes += bytes;
    }
    MemChunk *mc = (MemChunk *)malloc(sizeof(MemChunk));
    mc->ptr = p; mc->is_host_mapped = host_mapped; mc->next = q4->allocs;
    q4->allocs = mc;
    return p;
}

static float *upload_norm_f32(Qwen4Engine *q4, const char *name, int add_one, size_t expect_n) {
    size_t n = 0;
    float *h = st_load_f32(&q4->stm, name, add_one, &n);
    if (!h || n != expect_n) {
        fprintf(stderr, "qwen4: norm %s load fail (got %zu expected %zu)\n", name, n, expect_n);
        exit(31);
    }
    float *d = (float *)q4_alloc(q4, n * sizeof(float), 0);
    check_cuda(cudaMemcpy(d, h, n * sizeof(float), cudaMemcpyHostToDevice), name);
    free(h);
    return d;
}

static void upload_bf16_linear(Qwen4Engine *q4, const char *name, Bf16Linear *out, int expect_N, int expect_K) {
    const StTensor *t = st_find(&q4->stm, name);
    if (!t || t->dtype != ST_DTYPE_BF16 || t->ndims != 2 || t->shape[0] != expect_N || t->shape[1] != expect_K) {
        fprintf(stderr, "qwen4: bf16 tensor %s mismatch\n", name);
        exit(32);
    }
    out->N = expect_N; out->K = expect_K;
    out->d_w = (uint16_t *)q4_alloc(q4, t->nbytes, 0);
    check_cuda(cudaMemcpy(out->d_w, st_data(&q4->stm, t), t->nbytes, cudaMemcpyHostToDevice), name);
}

static void upload_exl3_linear(Qwen4Engine *q4, const char *prefix, Exl3Linear *out, int host_mapped) {
    char k_tr[256], k_su[256], k_sv[256];
    snprintf(k_tr, sizeof(k_tr), "%s.trellis", prefix);
    snprintf(k_su, sizeof(k_su), "%s.suh", prefix);
    snprintf(k_sv, sizeof(k_sv), "%s.svh", prefix);
    const StTensor *tt = st_find(&q4->stm, k_tr);
    const StTensor *tu = st_find(&q4->stm, k_su);
    const StTensor *tv = st_find(&q4->stm, k_sv);
    if (!tt || !tu || !tv) {
        fprintf(stderr, "qwen4: missing EXL3 tensor %s\n", prefix);
        exit(33);
    }
    out->K = (int)(tt->shape[0] * 16);
    out->N = (int)(tt->shape[1] * 16);
    out->bits = (int)(tt->shape[2] / 16);
    out->is_host_mapped = host_mapped;

    if (host_mapped) {
        void *h_tr = q4_alloc(q4, tt->nbytes, 1);
        void *h_su = q4_alloc(q4, tu->nbytes, 1);
        void *h_sv = q4_alloc(q4, tv->nbytes, 1);
        memcpy(h_tr, st_data(&q4->stm, tt), tt->nbytes);
        memcpy(h_su, st_data(&q4->stm, tu), tu->nbytes);
        memcpy(h_sv, st_data(&q4->stm, tv), tv->nbytes);
        cudaHostGetDevicePointer(&out->d_trellis, h_tr, 0);
        cudaHostGetDevicePointer(&out->d_suh, h_su, 0);
        cudaHostGetDevicePointer(&out->d_svh, h_sv, 0);
    } else {
        out->d_trellis = (uint32_t *)q4_alloc(q4, tt->nbytes, 0);
        out->d_suh     = (uint16_t *)q4_alloc(q4, tu->nbytes, 0);
        out->d_svh     = (uint16_t *)q4_alloc(q4, tv->nbytes, 0);
        check_cuda(cudaMemcpy(out->d_trellis, st_data(&q4->stm, tt), tt->nbytes, cudaMemcpyHostToDevice), k_tr);
        check_cuda(cudaMemcpy(out->d_suh, st_data(&q4->stm, tu), tu->nbytes, cudaMemcpyHostToDevice), k_su);
        check_cuda(cudaMemcpy(out->d_svh, st_data(&q4->stm, tv), tv->nbytes, cudaMemcpyHostToDevice), k_sv);
    }
}

static void load_hc_mixer(Qwen4Engine *q4, const char *prefix, HcMixerWeights *hc, int is_head) {
    char name[256];
    snprintf(name, sizeof(name), "%s.hc_norm.weight", prefix);
    hc->d_norm = upload_norm_f32(q4, name, 1, Q4_HC_DIM);
    hc->is_bf16_mix = is_head;
    if (is_head) {
        snprintf(name, sizeof(name), "%s.input_mix_weight_down.weight", prefix);
        upload_bf16_linear(q4, name, &hc->down_bf16, Q4_HC_LR, Q4_HC_DIM);
        snprintf(name, sizeof(name), "%s.input_mix_weight_up.weight", prefix);
        upload_bf16_linear(q4, name, &hc->up_bf16, Q4_HC_DIM, Q4_HC_LR);
    } else {
        snprintf(name, sizeof(name), "%s.input_mix_weight_down", prefix);
        upload_exl3_linear(q4, name, &hc->down_exl3, 0);
        snprintf(name, sizeof(name), "%s.input_mix_weight_up", prefix);
        upload_exl3_linear(q4, name, &hc->up_exl3, 0);
        snprintf(name, sizeof(name), "%s.block_inject_weight.weight", prefix);
        upload_bf16_linear(q4, name, &hc->inject, Q4_HC, Q4_HC_DIM);
    }
}

/* ============================================================================
 * Engine Lifecycle
 * ============================================================================ */
Qwen4Engine *qwen4_create(const Qwen4Config *cfg, Qwen4LoadInfo *info_out) {
    double t0 = q4_now();
    cudaFree(0);

    Qwen4Engine *q4 = (Qwen4Engine *)calloc(1, sizeof(Qwen4Engine));
    q4->cfg = *cfg;
    q4->max_seq_len = (cfg->max_seq_len > 0) ? cfg->max_seq_len : 2048;
    q4->nvc_active_cfg = cfg->nvc;
    q4->nvc = nvcodec_create(&cfg->nvc);

    if (st_open_dir(&q4->stm, cfg->model_dir) != 0) {
        fprintf(stderr, "qwen4: st_open_dir(%s) failed\n", cfg->model_dir);
        exit(20);
    }

    const StTensor *t_emb = st_find(&q4->stm, "model.language_model.embed_tokens.weight");
    if (!t_emb || t_emb->shape[0] != Q4_VOCAB || t_emb->shape[1] != Q4_HIDDEN) {
        fprintf(stderr, "qwen4: embed_tokens missing or bad shape\n");
        exit(21);
    }
    q4->h_embed_bf16 = (const uint16_t *)st_data(&q4->stm, t_emb);

    /* Open verified 39 GiB BF16 PLE Engram GGUF via host mmap */
    q4->ple.gguf_fd = open(cfg->ple_gguf_path, O_RDONLY);
    if (q4->ple.gguf_fd < 0) {
        perror("qwen4: open ple_engram_bf16.gguf");
        exit(22);
    }
    struct stat st;
    fstat(q4->ple.gguf_fd, &st);
    q4->ple.gguf_size = (size_t)st.st_size;
    void *pmap = mmap(NULL, q4->ple.gguf_size, PROT_READ, MAP_PRIVATE, q4->ple.gguf_fd, 0);
    if (pmap == MAP_FAILED) { perror("mmap ple"); exit(23); }
    q4->ple.gguf_bf16 = (const uint16_t *)((const uint8_t *)pmap + Q4_PLE_GGUF_OFF);

    /* Load PLE metadata & weights */
    {
        const StTensor *tm = st_find(&q4->stm, "model.language_model.layers.1.ple.ple_embedding.layer_multipliers");
        const StTensor *to = st_find(&q4->stm, "model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets");
        const StTensor *tv = st_find(&q4->stm, "model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes");
        if (!tm || !to || !tv) { fprintf(stderr, "qwen4: missing PLE metadata\n"); exit(24); }
        memcpy(q4->ple.multipliers, st_data(&q4->stm, tm), sizeof(q4->ple.multipliers));
        memcpy(q4->ple.offsets,     st_data(&q4->stm, to), sizeof(q4->ple.offsets));
        memcpy(q4->ple.vocabs,      st_data(&q4->stm, tv), sizeof(q4->ple.vocabs));
        upload_exl3_linear(q4, "model.language_model.layers.1.ple.key_proj",   &q4->ple.key_proj,   0);
        upload_exl3_linear(q4, "model.language_model.layers.1.ple.value_proj", &q4->ple.value_proj, 0);
        q4->ple.d_norm_key   = upload_norm_f32(q4, "model.language_model.layers.1.ple.norm_key.weight",   1, Q4_HC_DIM);
        q4->ple.d_norm_query = upload_norm_f32(q4, "model.language_model.layers.1.ple.norm_query.weight", 1, Q4_HC_DIM);
        q4->ple.d_norm_conv  = upload_norm_f32(q4, "model.language_model.layers.1.ple.norm_conv.weight",  1, Q4_HC_DIM);
        q4->ple.d_conv_w     = upload_norm_f32(q4, "model.language_model.layers.1.ple.conv1d.weight",     0, Q4_HC_DIM * Q4_PLE_CONV_K);
    }

    /* Load final head mixer & lm_head */
    load_hc_mixer(q4, "model.language_model.hyper_connection_mixer", &q4->head_hc, 1);
    upload_exl3_linear(q4, "lm_head", &q4->lm_head, 0);

    /* Decide GPU vs pinned-mapped-host split for MoE layers leaving >= 2.5 GiB VRAM free for NVENC/NVDEC */
    size_t vfree = 0, vtotal = 0;
    cudaMemGetInfo(&vfree, &vtotal);
    int gpu_moe = cfg->gpu_moe_layers;
    if (gpu_moe < 0) {
        /* Dense spine + states ~ 2.0 GiB; keep >= 2.5 GiB headroom -> budget = vfree - 4.5 GiB */
        double avail_gb = (double)vfree / (1024.0 * 1024.0 * 1024.0) - 4.5;
        gpu_moe = (int)(avail_gb / 0.388);
        if (gpu_moe < 0) gpu_moe = 0;
        if (gpu_moe > Q4_LAYERS) gpu_moe = Q4_LAYERS;
    }

    int full_idx = 0, gdn_idx = 0;
    for (int il = 0; il < Q4_LAYERS; il++) {
        Qwen4Layer *L = &q4->layers[il];
        char pfx[256];
        L->is_full_attn = ((il % 4) == 3);
        if (L->is_full_attn) L->full_attn_idx = full_idx++;
        else                 L->gdn_idx = gdn_idx++;

        snprintf(pfx, sizeof(pfx), "model.language_model.layers.%d.attn_hyper_connection", il);
        load_hc_mixer(q4, pfx, &L->attn_hc, 0);
        snprintf(pfx, sizeof(pfx), "model.language_model.layers.%d.mlp_hyper_connection", il);
        load_hc_mixer(q4, pfx, &L->mlp_hc, 0);

        if (L->is_full_attn) {
            snprintf(pfx, sizeof(pfx), "model.language_model.layers.%d.self_attn.q_proj", il);
            upload_exl3_linear(q4, pfx, &L->attn_q, 0);
            snprintf(pfx, sizeof(pfx), "model.language_model.layers.%d.self_attn.k_proj", il);
            upload_exl3_linear(q4, pfx, &L->attn_k, 0);
            snprintf(pfx, sizeof(pfx), "model.language_model.layers.%d.self_attn.v_proj", il);
            upload_exl3_linear(q4, pfx, &L->attn_v, 0);
            snprintf(pfx, sizeof(pfx), "model.language_model.layers.%d.self_attn.o_proj", il);
            upload_exl3_linear(q4, pfx, &L->attn_o, 0);
            snprintf(pfx, sizeof(pfx), "model.language_model.layers.%d.self_attn.q_norm.weight", il);
            L->d_q_norm = upload_norm_f32(q4, pfx, 1, Q4_ATTN_HD);
            snprintf(pfx, sizeof(pfx), "model.language_model.layers.%d.self_attn.k_norm.weight", il);
            L->d_k_norm = upload_norm_f32(q4, pfx, 1, Q4_ATTN_HD);
        } else {
            snprintf(pfx, sizeof(pfx), "model.language_model.layers.%d.linear_attn.in_proj_qkv", il);
            upload_exl3_linear(q4, pfx, &L->gdn_qkv, 0);
            snprintf(pfx, sizeof(pfx), "model.language_model.layers.%d.linear_attn.in_proj_z", il);
            upload_exl3_linear(q4, pfx, &L->gdn_z, 0);
            snprintf(pfx, sizeof(pfx), "model.language_model.layers.%d.linear_attn.out_proj", il);
            upload_exl3_linear(q4, pfx, &L->gdn_out, 0);
            snprintf(pfx, sizeof(pfx), "model.language_model.layers.%d.linear_attn.in_proj_a.weight", il);
            upload_bf16_linear(q4, pfx, &L->gdn_a, Q4_GDN_VH, Q4_HIDDEN);
            snprintf(pfx, sizeof(pfx), "model.language_model.layers.%d.linear_attn.in_proj_b.weight", il);
            upload_bf16_linear(q4, pfx, &L->gdn_b, Q4_GDN_VH, Q4_HIDDEN);

            /* Precompute -exp(A_log) on host and upload */
            snprintf(pfx, sizeof(pfx), "model.language_model.layers.%d.linear_attn.A_log", il);
            size_t n_a = 0;
            float *h_alog = st_load_f32(&q4->stm, pfx, 0, &n_a);
            for (size_t i = 0; i < n_a; i++) h_alog[i] = -expf(h_alog[i]);
            L->d_gdn_neg_exp_A = (float *)q4_alloc(q4, Q4_GDN_VH * sizeof(float), 0);
            cudaMemcpy(L->d_gdn_neg_exp_A, h_alog, Q4_GDN_VH * sizeof(float), cudaMemcpyHostToDevice);
            free(h_alog);

            snprintf(pfx, sizeof(pfx), "model.language_model.layers.%d.linear_attn.dt_bias", il);
            L->d_gdn_dt_bias = upload_norm_f32(q4, pfx, 0, Q4_GDN_VH);
            snprintf(pfx, sizeof(pfx), "model.language_model.layers.%d.linear_attn.conv1d.weight", il);
            L->d_gdn_conv_w  = upload_norm_f32(q4, pfx, 0, Q4_GDN_QKV_DIM * Q4_GDN_CONV_K);
            snprintf(pfx, sizeof(pfx), "model.language_model.layers.%d.linear_attn.norm.weight", il);
            L->d_gdn_norm    = upload_norm_f32(q4, pfx, 0, Q4_GDN_HD); /* plain w! NO +1! */
        }

        /* MoE router + shared expert (always GPU) + 256 routed experts (GPU if il < gpu_moe else pinned host) */
        snprintf(pfx, sizeof(pfx), "model.language_model.layers.%d.mlp.gate.weight", il);
        upload_bf16_linear(q4, pfx, &L->router, Q4_N_EXPERTS, Q4_HIDDEN);
        snprintf(pfx, sizeof(pfx), "model.language_model.layers.%d.mlp.shared_expert_gate.weight", il);
        upload_bf16_linear(q4, pfx, &L->sh_router, 1, Q4_HIDDEN);
        snprintf(pfx, sizeof(pfx), "model.language_model.layers.%d.mlp.shared_expert.gate_proj", il);
        upload_exl3_linear(q4, pfx, &L->sh_gate, 0);
        snprintf(pfx, sizeof(pfx), "model.language_model.layers.%d.mlp.shared_expert.up_proj", il);
        upload_exl3_linear(q4, pfx, &L->sh_up, 0);
        snprintf(pfx, sizeof(pfx), "model.language_model.layers.%d.mlp.shared_expert.down_proj", il);
        upload_exl3_linear(q4, pfx, &L->sh_down, 0);

        int moe_host = (il >= gpu_moe) ? 1 : 0;
        for (int e = 0; e < Q4_N_EXPERTS; e++) {
            snprintf(pfx, sizeof(pfx), "model.language_model.layers.%d.mlp.experts.%d.gate_proj", il, e);
            upload_exl3_linear(q4, pfx, &L->exp_gate[e], moe_host);
            snprintf(pfx, sizeof(pfx), "model.language_model.layers.%d.mlp.experts.%d.up_proj", il, e);
            upload_exl3_linear(q4, pfx, &L->exp_up[e], moe_host);
            snprintf(pfx, sizeof(pfx), "model.language_model.layers.%d.mlp.experts.%d.down_proj", il, e);
            upload_exl3_linear(q4, pfx, &L->exp_down[e], moe_host);
        }
    }

    /* Allocate recurrent states, KV caches, and activation scratch */
    q4->token_history = (int32_t *)calloc((size_t)q4->max_seq_len, sizeof(int32_t));
    q4->d_ple_conv_hist = (float *)q4_alloc(q4, (size_t)Q4_PLE_HIST * Q4_HC_DIM * sizeof(float), 0);
    for (int i = 0; i < 30; i++) {
        q4->d_gdn_conv_hist[i] = (float *)q4_alloc(q4, 3ULL * Q4_GDN_QKV_DIM * sizeof(float), 0);
        q4->d_gdn_state[i]     = (float *)q4_alloc(q4, 32ULL * 128 * 128 * sizeof(float), 0);
    }
    for (int i = 0; i < 10; i++) {
        q4->d_kv_k[i] = (float *)q4_alloc(q4, (size_t)q4->max_seq_len * Q4_ATTN_KVH * Q4_ATTN_HD * sizeof(float), 0);
        q4->d_kv_v[i] = (float *)q4_alloc(q4, (size_t)q4->max_seq_len * Q4_ATTN_KVH * Q4_ATTN_HD * sizeof(float), 0);
    }

    q4->d_res_hc       = (float *)q4_alloc(q4, Q4_HC_DIM * sizeof(float), 0);
    q4->d_res_hc_tmp   = (float *)q4_alloc(q4, Q4_HC_DIM * sizeof(float), 0);
    q4->d_xn           = (float *)q4_alloc(q4, Q4_HC_DIM * sizeof(float), 0);
    q4->d_hc_lo        = (float *)q4_alloc(q4, Q4_HC_LR * sizeof(float), 0);
    q4->d_hc_gate      = (float *)q4_alloc(q4, Q4_HC_DIM * sizeof(float), 0);
    q4->d_cur          = (float *)q4_alloc(q4, Q4_HIDDEN * sizeof(float), 0);
    q4->d_inject       = (float *)q4_alloc(q4, Q4_HC * sizeof(float), 0);
    q4->d_block_out    = (float *)q4_alloc(q4, Q4_HIDDEN * sizeof(float), 0);

    q4->d_ple_emb      = (float *)q4_alloc(q4, Q4_HIDDEN * sizeof(float), 0);
    q4->d_ple_key      = (float *)q4_alloc(q4, Q4_HC_DIM * sizeof(float), 0);
    q4->d_ple_val      = (float *)q4_alloc(q4, Q4_HIDDEN * sizeof(float), 0);
    q4->d_ple_query    = (float *)q4_alloc(q4, Q4_HC_DIM * sizeof(float), 0);
    q4->d_ple_gated    = (float *)q4_alloc(q4, Q4_HC_DIM * sizeof(float), 0);
    q4->d_ple_normc    = (float *)q4_alloc(q4, Q4_HC_DIM * sizeof(float), 0);
    q4->d_ple_conv_out = (float *)q4_alloc(q4, Q4_HC_DIM * sizeof(float), 0);

    q4->d_qkv          = (float *)q4_alloc(q4, Q4_GDN_QKV_DIM * sizeof(float), 0);
    q4->d_z            = (float *)q4_alloc(q4, Q4_GDN_Z_DIM * sizeof(float), 0);
    q4->d_a            = (float *)q4_alloc(q4, Q4_GDN_VH * sizeof(float), 0);
    q4->d_b            = (float *)q4_alloc(q4, Q4_GDN_VH * sizeof(float), 0);
    q4->d_gdn_out      = (float *)q4_alloc(q4, Q4_GDN_Z_DIM * sizeof(float), 0);

    q4->d_attn_q       = (float *)q4_alloc(q4, Q4_ATTN_QH * Q4_ATTN_HD * sizeof(float), 0);
    q4->d_attn_gate    = (float *)q4_alloc(q4, Q4_ATTN_QH * Q4_ATTN_HD * sizeof(float), 0);
    q4->d_attn_k       = (float *)q4_alloc(q4, Q4_ATTN_KVH * Q4_ATTN_HD * sizeof(float), 0);
    q4->d_attn_v       = (float *)q4_alloc(q4, Q4_ATTN_KVH * Q4_ATTN_HD * sizeof(float), 0);
    q4->d_attn_out     = (float *)q4_alloc(q4, Q4_ATTN_QH * Q4_ATTN_HD * sizeof(float), 0);

    q4->d_router_logits = (float *)q4_alloc(q4, Q4_N_EXPERTS * sizeof(float), 0);
    q4->d_exp_gate      = (float *)q4_alloc(q4, (size_t)Q4_TOP_K * Q4_MOE_FF * sizeof(float), 0);
    q4->d_exp_up        = (float *)q4_alloc(q4, (size_t)Q4_TOP_K * Q4_MOE_FF * sizeof(float), 0);
    q4->d_exp_down      = (float *)q4_alloc(q4, (size_t)Q4_TOP_K * Q4_HIDDEN * sizeof(float), 0);
    q4->d_sh_gate_buf   = (float *)q4_alloc(q4, Q4_MOE_FF * sizeof(float), 0);
    q4->d_sh_up_buf     = (float *)q4_alloc(q4, Q4_MOE_FF * sizeof(float), 0);
    q4->d_moe_accum     = (float *)q4_alloc(q4, Q4_HIDDEN * sizeof(float), 0);
    q4->d_sh_out        = (float *)q4_alloc(q4, Q4_HIDDEN * sizeof(float), 0);
    q4->d_sh_gate_scalar= (float *)q4_alloc(q4, sizeof(float), 0);
    q4->d_logits        = (float *)q4_alloc(q4, Q4_VOCAB * sizeof(float), 0);
    q4->d_argmax_idx    = (int32_t *)q4_alloc(q4, sizeof(int32_t), 0);

    qwen4_reset_state(q4);

    q4->load_info.n_layers_gpu_moe   = gpu_moe;
    q4->load_info.n_layers_host_moe  = Q4_LAYERS - gpu_moe;
    q4->load_info.vram_weights_bytes = q4->vram_weights_bytes;
    q4->load_info.host_mapped_bytes  = q4->host_mapped_bytes;
    q4->load_info.load_time_sec      = q4_now() - t0;
    if (info_out) {
        *info_out = q4->load_info;
    }
    return q4;
}

void qwen4_destroy(Qwen4Engine *q4) {
    if (!q4) return;
    nvcodec_destroy(q4->nvc);
    MemChunk *mc = q4->allocs;
    while (mc) {
        MemChunk *n = mc->next;
        if (mc->is_host_mapped) cudaFreeHost(mc->ptr);
        else cudaFree(mc->ptr);
        free(mc);
        mc = n;
    }
    if (q4->ple.gguf_bf16) {
        munmap((void *)((const uint8_t *)q4->ple.gguf_bf16 - Q4_PLE_GGUF_OFF), q4->ple.gguf_size);
    }
    if (q4->ple.gguf_fd >= 0) close(q4->ple.gguf_fd);
    st_close(&q4->stm);
    free(q4->token_history);
    free(q4);
}

void qwen4_reset_state(Qwen4Engine *q4) {
    memset(q4->token_history, 0, (size_t)q4->max_seq_len * sizeof(int32_t));
    cudaMemset(q4->d_ple_conv_hist, 0, (size_t)Q4_PLE_HIST * Q4_HC_DIM * sizeof(float));
    for (int i = 0; i < 30; i++) {
        cudaMemset(q4->d_gdn_conv_hist[i], 0, 3ULL * Q4_GDN_QKV_DIM * sizeof(float));
        cudaMemset(q4->d_gdn_state[i],     0, 32ULL * 128 * 128 * sizeof(float));
    }
    for (int i = 0; i < 10; i++) {
        cudaMemset(q4->d_kv_k[i], 0, (size_t)q4->max_seq_len * Q4_ATTN_KVH * Q4_ATTN_HD * sizeof(float));
        cudaMemset(q4->d_kv_v[i], 0, (size_t)q4->max_seq_len * Q4_ATTN_KVH * Q4_ATTN_HD * sizeof(float));
    }
}

/* In-place compute mode toggle: preserves all 4 NVENC/NVDEC sessions AND the warm HEVC video atlas! */
void qwen4_set_compute_mode(Qwen4Engine *q4, int use_nvcodec, int use_hevc_transport, int use_nvdec_bipred) {
    q4->nvc_active_cfg.use_nvcodec        = use_nvcodec;
    q4->nvc_active_cfg.use_hevc_transport = use_hevc_transport;
    q4->nvc_active_cfg.use_nvdec_bipred   = use_nvdec_bipred;
    nvcodec_update_config(q4->nvc, &q4->nvc_active_cfg);
}

void qwen4_update_nvcodec_config(Qwen4Engine *q4, const NvCodecConfig *cfg) {
    if (!q4 || !cfg) return;
    q4->nvc_active_cfg = *cfg;
    nvcodec_update_config(q4->nvc, &q4->nvc_active_cfg);
    nvcodec_get_config(q4->nvc, &q4->nvc_active_cfg);
}

void qwen4_get_nvcodec_config(const Qwen4Engine *q4, NvCodecConfig *out) {
    if (q4 && out) nvcodec_get_config(q4->nvc, out);
}

void qwen4_get_load_info(const Qwen4Engine *q4, Qwen4LoadInfo *out) {
    if (q4 && out) *out = q4->load_info;
}

int qwen4_max_seq_len(const Qwen4Engine *q4) {
    return q4 ? q4->max_seq_len : 0;
}

/* ============================================================================
 * Forward Pass Sub-Blocks
 * ============================================================================ */
static inline void run_bf16(Qwen4Engine *q4, const Bf16Linear *W, const float *d_x, float *d_y, int is_dense) {
    nvcodec_bf16_gemv(q4->nvc, W->d_w, W->K, W->N, d_x, d_y, is_dense);
}

static inline NvCodecGemvOp mk_exl3_op(const Exl3Linear *W, const float *d_x, float *d_y, int is_dense) {
    NvCodecGemvOp op;
    op.d_trellis = W->d_trellis; op.d_suh = W->d_suh; op.d_svh = W->d_svh; op.d_bf16 = NULL;
    op.d_x = d_x; op.d_y = d_y; op.K = W->K; op.N = W->N; op.bits = W->bits; op.is_dense = is_dense;
    return op;
}

static inline NvCodecGemvOp mk_bf16_op(const Bf16Linear *W, const float *d_x, float *d_y, int is_dense) {
    NvCodecGemvOp op;
    op.d_trellis = NULL; op.d_suh = NULL; op.d_svh = NULL; op.d_bf16 = W->d_w;
    op.d_x = d_x; op.d_y = d_y; op.K = W->K; op.N = W->N; op.bits = 0; op.is_dense = is_dense;
    return op;
}

static void run_hc_mix_ex(Qwen4Engine *q4, const HcMixerWeights *hc, const float *d_res_hc,
                          float *d_cur, float *h_inject_out,
                          const NvCodecGemvOp *next_ops, int n_next) {
    k_grouped_rmsnorm<<<Q4_HC, 256>>>(d_res_hc, hc->d_norm, q4->d_xn, Q4_HC, Q4_HIDDEN, Q4_EPS);
    if (hc->is_bf16_mix) {
        NvCodecGemvOp op_d = mk_bf16_op(&hc->down_bf16, q4->d_xn, q4->d_hc_lo, 1);
        NvCodecGemvOp op_u = mk_bf16_op(&hc->up_bf16, q4->d_hc_lo, q4->d_hc_gate, 1);
        nvcodec_gemv_fused_ex(q4->nvc, &op_d, 1, &op_u, 1);
        k_scale_silu<<<(Q4_HC_LR + 127) / 128, 128>>>(q4->d_hc_lo, 0.25f, Q4_HC_LR);
        nvcodec_gemv_fused_ex(q4->nvc, &op_u, 1, next_ops, n_next);
    } else {
        NvCodecGemvOp op_d = mk_exl3_op(&hc->down_exl3, q4->d_xn, q4->d_hc_lo, 1);
        NvCodecGemvOp op_u = mk_exl3_op(&hc->up_exl3, q4->d_hc_lo, q4->d_hc_gate, 1);
        nvcodec_gemv_fused_ex(q4->nvc, &op_d, 1, &op_u, 1);
        k_scale_silu<<<(Q4_HC_LR + 127) / 128, 128>>>(q4->d_hc_lo, 0.25f, Q4_HC_LR);
        nvcodec_gemv_fused_ex(q4->nvc, &op_u, 1, next_ops, n_next);
        if (h_inject_out) {
            run_bf16(q4, &hc->inject, q4->d_xn, q4->d_inject, 1);
            float h_inj[4];
            cudaMemcpy(h_inj, q4->d_inject, 4 * sizeof(float), cudaMemcpyDeviceToHost);
            for (int s = 0; s < Q4_HC; s++) {
                float scaled = 0.25f * h_inj[s];
                h_inject_out[s] = 2.0f / (1.0f + expf(-scaled));
            }
        }
    }
    k_hc_pre_collapse<<<(Q4_HIDDEN + 255) / 256, 256>>>(q4->d_xn, q4->d_hc_gate, d_cur, Q4_HIDDEN);
}

static void run_hc_combine(Qwen4Engine *q4, float *d_res_hc, const float *d_block_out, const float h_w[4]) {
    const float h_wa[4] = { 1.0f, 1.0f, 1.0f, 1.0f };
    nvcodec_nvdec_weighted_combine(q4->nvc,
                                   d_res_hc, Q4_HIDDEN,
                                   d_block_out, 0,
                                   h_wa, h_w,
                                   Q4_HC, Q4_HIDDEN,
                                   q4->d_res_hc_tmp);
    cudaMemcpy(d_res_hc, q4->d_res_hc_tmp, Q4_HC_DIM * sizeof(float), cudaMemcpyDeviceToDevice);
}

static void run_layer1_ple(Qwen4Engine *q4, int pos) {
    /* 1. Compute 16 n-gram hash row indices on host (exact match to qwen4exp.cpp) */
    int64_t ctx[Q4_PLE_NGRAM];
    ctx[0] = q4->token_history[pos];
    int cut = 0;
    for (int s = 1; s < Q4_PLE_NGRAM; s++) {
        int32_t t = (cut || (pos - s < 0)) ? -1 : q4->token_history[pos - s];
        if (t < 0 || t == Q4_PLE_EOS) cut = 1;
        ctx[s] = cut ? Q4_PLE_EOS : t;
    }

    float h_emb[Q4_HIDDEN];
    for (int n = 2; n <= Q4_PLE_NGRAM; n++) {
        uint64_t mixed = (uint64_t)ctx[0] * q4->ple.multipliers[0];
        for (int j = 1; j < n; j++) mixed ^= (uint64_t)ctx[j] * q4->ple.multipliers[j];
        int base = (n - 2) * Q4_PLE_PER_GRAM;
        for (int g = 0; g < Q4_PLE_PER_GRAM; g++) {
            int h = base + g;
            uint64_t row = (mixed % q4->ple.vocabs[h]) + q4->ple.offsets[h];
            const uint16_t *src = q4->ple.gguf_bf16 + row * Q4_PLE_HDIM;
            float *dst = h_emb + h * Q4_PLE_HDIM;
            for (int d = 0; d < Q4_PLE_HDIM; d++) dst[d] = st_bf16_to_f32(src[d]);
        }
    }
    cudaMemcpy(q4->d_ple_emb, h_emb, Q4_HIDDEN * sizeof(float), cudaMemcpyHostToDevice);

    /* 2. Fused EXL3 projections (key_proj + value_proj) with lookahead to layer 1 attn_hc.down */
    {
        NvCodecGemvOp pops[2] = {
            mk_exl3_op(&q4->ple.key_proj,   q4->d_ple_emb, q4->d_ple_key, 1),
            mk_exl3_op(&q4->ple.value_proj, q4->d_ple_emb, q4->d_ple_val, 1)
        };
        NvCodecGemvOp nxt = mk_exl3_op(&q4->layers[Q4_PLE_LAYER].attn_hc.down_exl3, q4->d_xn, q4->d_hc_lo, 1);
        nvcodec_gemv_fused_ex(q4->nvc, pops, 2, &nxt, 1);
    }

    /* 3. Grouped RMSNorm -> signed-sqrt sigmoid gate -> norm_conv -> dilated conv1d -> res_hc add */
    k_grouped_rmsnorm<<<Q4_HC, 256>>>(q4->d_ple_key, q4->ple.d_norm_key,   q4->d_ple_conv_out, Q4_HC, Q4_HIDDEN, Q4_EPS);
    k_grouped_rmsnorm<<<Q4_HC, 256>>>(q4->d_res_hc,  q4->ple.d_norm_query, q4->d_ple_query,    Q4_HC, Q4_HIDDEN, Q4_EPS);
    k_ple_gate_value<<<Q4_HC, 256>>>(q4->d_ple_conv_out, q4->d_ple_query, q4->d_ple_val, q4->d_ple_gated, Q4_HIDDEN);
    k_grouped_rmsnorm<<<Q4_HC, 256>>>(q4->d_ple_gated, q4->ple.d_norm_conv, q4->d_ple_normc, Q4_HC, Q4_HIDDEN, Q4_EPS);
    k_ple_dilated_conv_and_add<<<(Q4_HC_DIM + 255) / 256, 256>>>(
        q4->d_ple_normc, q4->ple.d_conv_w, q4->d_ple_gated, q4->d_ple_conv_hist, q4->d_res_hc, Q4_HC_DIM);
}

static void run_gdn_block(Qwen4Engine *q4, const Qwen4Layer *L) {
    /* Fuse qkv (8192) + z (4096) + a (32) + b (32) with lookahead to gdn_out! */
    NvCodecGemvOp gops[4] = {
        mk_exl3_op(&L->gdn_qkv, q4->d_cur, q4->d_qkv, 1),
        mk_exl3_op(&L->gdn_z,   q4->d_cur, q4->d_z,   1),
        mk_bf16_op(&L->gdn_a,   q4->d_cur, q4->d_a,   1),
        mk_bf16_op(&L->gdn_b,   q4->d_cur, q4->d_b,   1)
    };
    NvCodecGemvOp op_out = mk_exl3_op(&L->gdn_out, q4->d_gdn_out, q4->d_block_out, 1);
    NvCodecGemvOp nxt_hc = mk_exl3_op(&L->mlp_hc.down_exl3, q4->d_xn, q4->d_hc_lo, 1);
    nvcodec_gemv_fused_ex(q4->nvc, gops, 4, &op_out, 1);

    k_gdn_conv1d_silu<<<(Q4_GDN_QKV_DIM + 255) / 256, 256>>>(
        q4->d_qkv, L->d_gdn_conv_w, q4->d_gdn_conv_hist[L->gdn_idx], Q4_GDN_QKV_DIM);
    k_gdn_l2_norm<<<32, 128>>>(q4->d_qkv, 32, Q4_GDN_HD, Q4_EPS);

    k_gdn_recurrence_and_norm<<<Q4_GDN_VH, 128>>>(
        q4->d_qkv, q4->d_z, q4->d_a, q4->d_b,
        L->d_gdn_neg_exp_A, L->d_gdn_dt_bias, L->d_gdn_norm,
        q4->d_gdn_state[L->gdn_idx], q4->d_gdn_out);

    nvcodec_gemv_fused_ex(q4->nvc, &op_out, 1, &nxt_hc, 1);
}

static void run_full_attn_block(Qwen4Engine *q4, const Qwen4Layer *L, int pos) {
    /* Fuse q (8192) + k (512) + v (512) with lookahead to attn_o! */
    NvCodecGemvOp aops[3] = {
        mk_exl3_op(&L->attn_q, q4->d_cur, q4->d_qkv,    1),
        mk_exl3_op(&L->attn_k, q4->d_cur, q4->d_attn_k, 1),
        mk_exl3_op(&L->attn_v, q4->d_cur, q4->d_attn_v, 1)
    };
    NvCodecGemvOp op_o   = mk_exl3_op(&L->attn_o, q4->d_attn_out, q4->d_block_out, 1);
    NvCodecGemvOp nxt_hc = mk_exl3_op(&L->mlp_hc.down_exl3, q4->d_xn, q4->d_hc_lo, 1);
    nvcodec_gemv_fused_ex(q4->nvc, aops, 3, &op_o, 1);

    k_split_q_gate<<<(Q4_ATTN_QH * Q4_ATTN_HD + 255) / 256, 256>>>(q4->d_qkv, q4->d_attn_q, q4->d_attn_gate);
    k_head_rmsnorm<<<Q4_ATTN_QH,  256>>>(q4->d_attn_q, L->d_q_norm, Q4_ATTN_QH,  Q4_ATTN_HD, Q4_EPS);
    k_head_rmsnorm<<<Q4_ATTN_KVH, 256>>>(q4->d_attn_k, L->d_k_norm, Q4_ATTN_KVH, Q4_ATTN_HD, Q4_EPS);

    k_imrope_1d<<<Q4_ATTN_QH,  32>>>(q4->d_attn_q, Q4_ATTN_QH,  Q4_ATTN_HD, pos);
    k_imrope_1d<<<Q4_ATTN_KVH, 32>>>(q4->d_attn_k, Q4_ATTN_KVH, Q4_ATTN_HD, pos);

    size_t kv_step = (size_t)Q4_ATTN_KVH * Q4_ATTN_HD;
    cudaMemcpy(q4->d_kv_k[L->full_attn_idx] + (size_t)pos * kv_step, q4->d_attn_k, kv_step * sizeof(float), cudaMemcpyDeviceToDevice);
    cudaMemcpy(q4->d_kv_v[L->full_attn_idx] + (size_t)pos * kv_step, q4->d_attn_v, kv_step * sizeof(float), cudaMemcpyDeviceToDevice);

    k_gqa_causal_and_gate<<<Q4_ATTN_QH, 256>>>(
        q4->d_attn_q, q4->d_attn_gate,
        q4->d_kv_k[L->full_attn_idx], q4->d_kv_v[L->full_attn_idx],
        q4->d_attn_out, pos + 1);

    nvcodec_gemv_fused_ex(q4->nvc, &op_o, 1, &nxt_hc, 1);
}

static void run_moe_block(Qwen4Engine *q4, const Qwen4Layer *L, const NvCodecGemvOp *next_layer_op) {
    /* 1. Router logits [256] with immediate lookahead to sh_gate+sh_up! */
    NvCodecGemvOp op_rtr = mk_bf16_op(&L->router, q4->d_cur, q4->d_router_logits, 1);
    NvCodecGemvOp sh_ops[2] = {
        mk_exl3_op(&L->sh_gate, q4->d_cur, q4->d_sh_gate_buf, 1),
        mk_exl3_op(&L->sh_up,   q4->d_cur, q4->d_sh_up_buf,   1)
    };
    nvcodec_gemv_fused_ex(q4->nvc, &op_rtr, 1, sh_ops, 2);

    float h_rl[Q4_N_EXPERTS];
    cudaMemcpy(h_rl, q4->d_router_logits, Q4_N_EXPERTS * sizeof(float), cudaMemcpyDeviceToHost);

    float mx = h_rl[0];
    for (int i = 1; i < Q4_N_EXPERTS; i++) if (h_rl[i] > mx) mx = h_rl[i];
    double sum_e = 0.0;
    float probs[Q4_N_EXPERTS];
    for (int i = 0; i < Q4_N_EXPERTS; i++) {
        probs[i] = expf(h_rl[i] - mx);
        sum_e += probs[i];
    }
    int top_idx[Q4_TOP_K];
    float top_w[Q4_TOP_K];
    float top_sum = 0.0f;
    for (int k = 0; k < Q4_TOP_K; k++) {
        int bi = -1; float bv = -1.0f;
        for (int i = 0; i < Q4_N_EXPERTS; i++) {
            int used = 0;
            for (int j = 0; j < k; j++) if (top_idx[j] == i) { used = 1; break; }
            if (!used && probs[i] > bv) { bv = probs[i]; bi = i; }
        }
        top_idx[k] = bi;
        top_w[k] = (float)((double)bv / sum_e);
        top_sum += top_w[k];
    }
    for (int k = 0; k < Q4_TOP_K; k++) top_w[k] /= top_sum;

    /* Prepare all routed expert op arrays right now so every step prefetches the next! */
    NvCodecGemvOp gu_ops[Q4_TOP_K * 2];
    NvCodecGemvOp dn_ops[Q4_TOP_K];
    for (int k = 0; k < Q4_TOP_K; k++) {
        int e = top_idx[k];
        gu_ops[2 * k + 0] = mk_exl3_op(&L->exp_gate[e], q4->d_cur, q4->d_exp_gate + (size_t)k * Q4_MOE_FF, 0);
        gu_ops[2 * k + 1] = mk_exl3_op(&L->exp_up[e],   q4->d_cur, q4->d_exp_up   + (size_t)k * Q4_MOE_FF, 0);
        dn_ops[k]         = mk_exl3_op(&L->exp_down[e], q4->d_exp_gate + (size_t)k * Q4_MOE_FF,
                                       q4->d_exp_down + (size_t)k * Q4_HIDDEN, 0);
    }
    NvCodecGemvOp op_sh_dn = mk_exl3_op(&L->sh_down, q4->d_sh_gate_buf, q4->d_sh_out, 1);

    /* 2. Shared gate+up (prefetched during router!) -> prefetches routed gate+up Frame 0! */
    nvcodec_gemv_fused_ex(q4->nvc, sh_ops, 2, gu_ops, Q4_TOP_K * 2);
    k_swiglu<<<(Q4_MOE_FF + 127) / 128, 128>>>(q4->d_sh_gate_buf, q4->d_sh_up_buf, Q4_MOE_FF);

    /* 3. Routed 16x gate+up (6+6+4 T2 cadence!) -> prefetches routed down Frame 0! */
    nvcodec_gemv_fused_ex(q4->nvc, gu_ops, Q4_TOP_K * 2, dn_ops, Q4_TOP_K);
    k_swiglu<<<(Q4_TOP_K * Q4_MOE_FF + 255) / 256, 256>>>(q4->d_exp_gate, q4->d_exp_up, Q4_TOP_K * Q4_MOE_FF);

    /* 4. Routed 8x down (4+4 T2 cadence!) -> prefetches shared down! */
    nvcodec_gemv_fused_ex(q4->nvc, dn_ops, Q4_TOP_K, &op_sh_dn, 1);
    k_moe_weighted_sum8<<<(Q4_HIDDEN + 255) / 256, 256>>>(
        q4->d_exp_down,
        top_w[0], top_w[1], top_w[2], top_w[3],
        top_w[4], top_w[5], top_w[6], top_w[7],
        q4->d_moe_accum, Q4_HIDDEN);

    /* 5. Shared down -> prefetches next layer's attn_hc.down (or head_hc.down)! */
    nvcodec_gemv_fused_ex(q4->nvc, &op_sh_dn, 1, next_layer_op, next_layer_op ? 1 : 0);

    run_bf16(q4, &L->sh_router, q4->d_cur, q4->d_sh_gate_scalar, 1);
    float sh_g_raw = 0.0f;
    cudaMemcpy(&sh_g_raw, q4->d_sh_gate_scalar, sizeof(float), cudaMemcpyDeviceToHost);
    float sh_g = 1.0f / (1.0f + expf(-sh_g_raw));

    const float wa = 1.0f;
    nvcodec_nvdec_weighted_combine(q4->nvc,
                                   q4->d_moe_accum, Q4_HIDDEN,
                                   q4->d_sh_out,    Q4_HIDDEN,
                                   &wa, &sh_g,
                                   1, Q4_HIDDEN,
                                   q4->d_block_out);
}

int32_t qwen4_forward_token_ex(Qwen4Engine *q4, int32_t token_id, int pos,
                               int compute_logits, float *h_logits_out,
                               volatile int *cancel_flag,
                               Qwen4LayerProgressCb progress_cb, void *cb_ud) {
    if (pos >= q4->max_seq_len) {
        fprintf(stderr, "qwen4: pos %d >= max_seq_len %d\n", pos, q4->max_seq_len);
        return -2;
    }
    if (cancel_flag && *cancel_flag) return -2;
    if (token_id < 0 || token_id >= Q4_VOCAB) token_id = Q4_PLE_EOS;
    q4->token_history[pos] = token_id;

    /* 1. Token embedding -> replicate into 4 identical HC streams [4, 2048] */
    float h_emb[Q4_HC_DIM];
    const uint16_t *row = q4->h_embed_bf16 + (size_t)token_id * Q4_HIDDEN;
    for (int d = 0; d < Q4_HIDDEN; d++) {
        float v = st_bf16_to_f32(row[d]);
        h_emb[0 * Q4_HIDDEN + d] = v;
        h_emb[1 * Q4_HIDDEN + d] = v;
        h_emb[2 * Q4_HIDDEN + d] = v;
        h_emb[3 * Q4_HIDDEN + d] = v;
    }
    cudaMemcpy(q4->d_res_hc, h_emb, Q4_HC_DIM * sizeof(float), cudaMemcpyHostToDevice);

    int total_steps = compute_logits ? (Q4_LAYERS + 1) : Q4_LAYERS;

    /* 2. 40 Transformer Trunk Layers (30 GDN + 10 Full-Attn + Layer-1 PLE + 40 MoE) */
    for (int il = 0; il < Q4_LAYERS; il++) {
        if (cancel_flag && *cancel_flag) return -2;
        if (il == Q4_PLE_LAYER) {
            run_layer1_ple(q4, pos);
        }

        const Qwen4Layer *L = &q4->layers[il];
        float inj_w[Q4_HC];

        /* Attention / GDN block (with full lookahead into qkv+z / q+k+v!) */
        if (L->is_full_attn) {
            NvCodecGemvOp nxt[3] = {
                mk_exl3_op(&L->attn_q, q4->d_cur, q4->d_qkv,    1),
                mk_exl3_op(&L->attn_k, q4->d_cur, q4->d_attn_k, 1),
                mk_exl3_op(&L->attn_v, q4->d_cur, q4->d_attn_v, 1)
            };
            run_hc_mix_ex(q4, &L->attn_hc, q4->d_res_hc, q4->d_cur, inj_w, nxt, 3);
            run_full_attn_block(q4, L, pos);
        } else {
            NvCodecGemvOp nxt[4] = {
                mk_exl3_op(&L->gdn_qkv, q4->d_cur, q4->d_qkv, 1),
                mk_exl3_op(&L->gdn_z,   q4->d_cur, q4->d_z,   1),
                mk_bf16_op(&L->gdn_a,   q4->d_cur, q4->d_a,   1),
                mk_bf16_op(&L->gdn_b,   q4->d_cur, q4->d_b,   1)
            };
            run_hc_mix_ex(q4, &L->attn_hc, q4->d_res_hc, q4->d_cur, inj_w, nxt, 4);
            run_gdn_block(q4, L);
        }
        run_hc_combine(q4, q4->d_res_hc, q4->d_block_out, inj_w);

        /* MoE FFN block (with lookahead into router -> shared -> routed -> next layer HC!) */
        NvCodecGemvOp op_rtr = mk_bf16_op(&L->router, q4->d_cur, q4->d_router_logits, 1);
        run_hc_mix_ex(q4, &L->mlp_hc, q4->d_res_hc, q4->d_cur, inj_w, &op_rtr, 1);

        NvCodecGemvOp next_layer_op;
        const NvCodecGemvOp *next_ptr = NULL;
        if (il + 1 < Q4_LAYERS) {
            if (il + 1 == Q4_PLE_LAYER) {
                next_layer_op = mk_exl3_op(&q4->ple.key_proj, q4->d_ple_emb, q4->d_ple_key, 1);
            } else {
                next_layer_op = mk_exl3_op(&q4->layers[il + 1].attn_hc.down_exl3, q4->d_xn, q4->d_hc_lo, 1);
            }
            next_ptr = &next_layer_op;
        } else if (compute_logits) {
            next_layer_op = mk_bf16_op(&q4->head_hc.down_bf16, q4->d_xn, q4->d_hc_lo, 1);
            next_ptr = &next_layer_op;
        }
        run_moe_block(q4, L, next_ptr);
        run_hc_combine(q4, q4->d_res_hc, q4->d_block_out, inj_w);

        if (progress_cb) {
            const char *st = L->is_full_attn ? "FullAttn+MoE" : ((il == Q4_PLE_LAYER) ? "PLE+GDN+MoE" : "GDN+MoE");
            progress_cb(il + 1, total_steps, st, cb_ud);
        }
    }

    if (!compute_logits) {
        cudaDeviceSynchronize();
        return -1;
    }
    if (cancel_flag && *cancel_flag) return -2;

    /* 3. Final Hyper-Connection Mixer (prefetches lm_head Frame 0!) -> lm_head [248320] (prefetches layer 0 next token!) */
    {
        NvCodecGemvOp op_lm = mk_exl3_op(&q4->lm_head, q4->d_cur, q4->d_logits, 1);
        NvCodecGemvOp op_l0 = mk_exl3_op(&q4->layers[0].attn_hc.down_exl3, q4->d_xn, q4->d_hc_lo, 1);
        run_hc_mix_ex(q4, &q4->head_hc, q4->d_res_hc, q4->d_cur, NULL, &op_lm, 1);
        nvcodec_gemv_fused_ex(q4->nvc, &op_lm, 1, &op_l0, 1);
    }

    if (progress_cb) {
        progress_cb(total_steps, total_steps, "lm_head", cb_ud);
    }

    k_argmax<<<1, 256>>>(q4->d_logits, Q4_VOCAB, q4->d_argmax_idx);
    int32_t best = 0;
    cudaMemcpy(&best, q4->d_argmax_idx, sizeof(int32_t), cudaMemcpyDeviceToHost);
    if (h_logits_out) {
        cudaMemcpy(h_logits_out, q4->d_logits, (size_t)Q4_VOCAB * sizeof(float), cudaMemcpyDeviceToHost);
    }
    return best;
}

int32_t qwen4_forward_token(Qwen4Engine *q4, int32_t token_id, int pos,
                            int compute_logits, float *h_logits_out) {
    return qwen4_forward_token_ex(q4, token_id, pos, compute_logits, h_logits_out, NULL, NULL, NULL);
}

/* ============================================================================
 * Batched T-Token Video-Engine Prefill (Decodes Weights ONCE for All T Tokens!)
 * ============================================================================ */
#define Q4_PF_CHUNK 32

static void q4_ensure_pf_scratch(Qwen4Engine *q4, int T) {
    if (q4->pf_cap >= T) return;
    int C = (T < Q4_PF_CHUNK) ? Q4_PF_CHUNK : T;
    q4->pf_cap          = C;
    q4->d_pf_res_hc     = (float *)q4_alloc(q4, (size_t)C * Q4_HC_DIM * sizeof(float), 0);
    q4->d_pf_res_tmp    = (float *)q4_alloc(q4, (size_t)C * Q4_HC_DIM * sizeof(float), 0);
    q4->d_pf_xn         = (float *)q4_alloc(q4, (size_t)C * Q4_HC_DIM * sizeof(float), 0);
    q4->d_pf_hc_lo      = (float *)q4_alloc(q4, (size_t)C * Q4_HC_LR * sizeof(float), 0);
    q4->d_pf_hc_gate    = (float *)q4_alloc(q4, (size_t)C * Q4_HC_DIM * sizeof(float), 0);
    q4->d_pf_cur        = (float *)q4_alloc(q4, (size_t)C * Q4_HIDDEN * sizeof(float), 0);
    q4->d_pf_inject     = (float *)q4_alloc(q4, (size_t)C * Q4_HC * sizeof(float), 0);
    q4->d_pf_block_out  = (float *)q4_alloc(q4, (size_t)C * Q4_HIDDEN * sizeof(float), 0);
    q4->d_pf_qkv        = (float *)q4_alloc(q4, (size_t)C * Q4_GDN_QKV_DIM * sizeof(float), 0);
    q4->d_pf_z          = (float *)q4_alloc(q4, (size_t)C * Q4_GDN_Z_DIM * sizeof(float), 0);
    q4->d_pf_a          = (float *)q4_alloc(q4, (size_t)C * Q4_GDN_VH * sizeof(float), 0);
    q4->d_pf_b          = (float *)q4_alloc(q4, (size_t)C * Q4_GDN_VH * sizeof(float), 0);
    q4->d_pf_gdn_out    = (float *)q4_alloc(q4, (size_t)C * Q4_GDN_Z_DIM * sizeof(float), 0);
    q4->d_pf_attn_k     = (float *)q4_alloc(q4, (size_t)C * Q4_ATTN_KVH * Q4_ATTN_HD * sizeof(float), 0);
    q4->d_pf_attn_v     = (float *)q4_alloc(q4, (size_t)C * Q4_ATTN_KVH * Q4_ATTN_HD * sizeof(float), 0);
    q4->d_pf_attn_out   = (float *)q4_alloc(q4, (size_t)C * Q4_ATTN_QH * Q4_ATTN_HD * sizeof(float), 0);
    q4->d_pf_router     = (float *)q4_alloc(q4, (size_t)C * Q4_N_EXPERTS * sizeof(float), 0);
    q4->d_pf_sh_gate    = (float *)q4_alloc(q4, (size_t)C * Q4_MOE_FF * sizeof(float), 0);
    q4->d_pf_sh_up      = (float *)q4_alloc(q4, (size_t)C * Q4_MOE_FF * sizeof(float), 0);
    q4->d_pf_sh_out     = (float *)q4_alloc(q4, (size_t)C * Q4_HIDDEN * sizeof(float), 0);
    q4->d_pf_sh_g       = (float *)q4_alloc(q4, (size_t)C * sizeof(float), 0);
    q4->d_pf_moe_accum  = (float *)q4_alloc(q4, (size_t)C * Q4_HIDDEN * sizeof(float), 0);
    q4->d_pf_exp_x      = (float *)q4_alloc(q4, (size_t)C * Q4_HIDDEN * sizeof(float), 0);
    q4->d_pf_exp_gate   = (float *)q4_alloc(q4, (size_t)C * Q4_MOE_FF * sizeof(float), 0);
    q4->d_pf_exp_up     = (float *)q4_alloc(q4, (size_t)C * Q4_MOE_FF * sizeof(float), 0);
    q4->d_pf_exp_down   = (float *)q4_alloc(q4, (size_t)C * Q4_HIDDEN * sizeof(float), 0);
    q4->d_pf_ple_emb    = (float *)q4_alloc(q4, (size_t)C * Q4_HIDDEN * sizeof(float), 0);
    q4->d_pf_ple_key    = (float *)q4_alloc(q4, (size_t)C * Q4_HC_DIM * sizeof(float), 0);
    q4->d_pf_ple_val    = (float *)q4_alloc(q4, (size_t)C * Q4_HIDDEN * sizeof(float), 0);
}

static inline void run_exl3_batch(Qwen4Engine *q4, const Exl3Linear *W,
                                  const float *d_X, int x_stride,
                                  float *d_Y, int y_stride, int T, int is_dense) {
    nvcodec_exl3_gemm_batch(q4->nvc, W->d_trellis, W->d_suh, W->d_svh,
                            W->K, W->N, W->bits, d_X, x_stride, d_Y, y_stride, T, is_dense);
}

static inline void run_bf16_batch(Qwen4Engine *q4, const Bf16Linear *W,
                                  const float *d_X, int x_stride,
                                  float *d_Y, int y_stride, int T, int is_dense) {
    nvcodec_bf16_gemm_batch(q4->nvc, W->d_w, W->K, W->N, d_X, x_stride, d_Y, y_stride, T, is_dense);
}

static void run_hc_mix_batch(Qwen4Engine *q4, const HcMixerWeights *hc, int T, float h_inj_out[][4]) {
    for (int t = 0; t < T; t++) {
        k_grouped_rmsnorm<<<Q4_HC, 256>>>(q4->d_pf_res_hc + (size_t)t * Q4_HC_DIM, hc->d_norm,
                                          q4->d_pf_xn + (size_t)t * Q4_HC_DIM, Q4_HC, Q4_HIDDEN, Q4_EPS);
    }
    run_exl3_batch(q4, &hc->down_exl3, q4->d_pf_xn, Q4_HC_DIM, q4->d_pf_hc_lo, Q4_HC_LR, T, 1);
    k_scale_silu<<<(T * Q4_HC_LR + 255) / 256, 256>>>(q4->d_pf_hc_lo, 0.25f, T * Q4_HC_LR);
    run_exl3_batch(q4, &hc->up_exl3, q4->d_pf_hc_lo, Q4_HC_LR, q4->d_pf_hc_gate, Q4_HC_DIM, T, 1);
    run_bf16_batch(q4, &hc->inject, q4->d_pf_xn, Q4_HC_DIM, q4->d_pf_inject, Q4_HC, T, 1);

    float h_raw[Q4_PF_CHUNK * Q4_HC];
    cudaMemcpy(h_raw, q4->d_pf_inject, (size_t)T * Q4_HC * sizeof(float), cudaMemcpyDeviceToHost);
    for (int t = 0; t < T; t++) {
        for (int s = 0; s < Q4_HC; s++) {
            h_inj_out[t][s] = 2.0f / (1.0f + expf(-0.25f * h_raw[t * Q4_HC + s]));
        }
        k_hc_pre_collapse<<<(Q4_HIDDEN + 255) / 256, 256>>>(
            q4->d_pf_xn + (size_t)t * Q4_HC_DIM,
            q4->d_pf_hc_gate + (size_t)t * Q4_HC_DIM,
            q4->d_pf_cur + (size_t)t * Q4_HIDDEN, Q4_HIDDEN);
    }
}

static void run_layer1_ple_batch(Qwen4Engine *q4, int start_pos, int T) {
    float *h_emb = (float *)malloc((size_t)T * Q4_HIDDEN * sizeof(float));
    for (int t = 0; t < T; t++) {
        int pos = start_pos + t;
        int64_t ctx[Q4_PLE_NGRAM];
        ctx[0] = q4->token_history[pos];
        int cut = 0;
        for (int s = 1; s < Q4_PLE_NGRAM; s++) {
            int32_t tk = (cut || (pos - s < 0)) ? -1 : q4->token_history[pos - s];
            if (tk < 0 || tk == Q4_PLE_EOS) cut = 1;
            ctx[s] = cut ? Q4_PLE_EOS : tk;
        }
        for (int n = 2; n <= Q4_PLE_NGRAM; n++) {
            uint64_t mixed = (uint64_t)ctx[0] * q4->ple.multipliers[0];
            for (int j = 1; j < n; j++) mixed ^= (uint64_t)ctx[j] * q4->ple.multipliers[j];
            int base = (n - 2) * Q4_PLE_PER_GRAM;
            for (int g = 0; g < Q4_PLE_PER_GRAM; g++) {
                int h = base + g;
                uint64_t row = (mixed % q4->ple.vocabs[h]) + q4->ple.offsets[h];
                const uint16_t *src = q4->ple.gguf_bf16 + row * Q4_PLE_HDIM;
                float *dst = h_emb + (size_t)t * Q4_HIDDEN + h * Q4_PLE_HDIM;
                for (int d = 0; d < Q4_PLE_HDIM; d++) dst[d] = st_bf16_to_f32(src[d]);
            }
        }
    }
    cudaMemcpy(q4->d_pf_ple_emb, h_emb, (size_t)T * Q4_HIDDEN * sizeof(float), cudaMemcpyHostToDevice);
    free(h_emb);

    run_exl3_batch(q4, &q4->ple.key_proj,   q4->d_pf_ple_emb, Q4_HIDDEN, q4->d_pf_ple_key, Q4_HC_DIM, T, 1);
    run_exl3_batch(q4, &q4->ple.value_proj, q4->d_pf_ple_emb, Q4_HIDDEN, q4->d_pf_ple_val, Q4_HIDDEN, T, 1);

    for (int t = 0; t < T; t++) {
        float *res_t = q4->d_pf_res_hc + (size_t)t * Q4_HC_DIM;
        k_grouped_rmsnorm<<<Q4_HC, 256>>>(q4->d_pf_ple_key + (size_t)t * Q4_HC_DIM, q4->ple.d_norm_key, q4->d_ple_conv_out, Q4_HC, Q4_HIDDEN, Q4_EPS);
        k_grouped_rmsnorm<<<Q4_HC, 256>>>(res_t, q4->ple.d_norm_query, q4->d_ple_query, Q4_HC, Q4_HIDDEN, Q4_EPS);
        k_ple_gate_value<<<Q4_HC, 256>>>(q4->d_ple_conv_out, q4->d_ple_query, q4->d_pf_ple_val + (size_t)t * Q4_HIDDEN, q4->d_ple_gated, Q4_HIDDEN);
        k_grouped_rmsnorm<<<Q4_HC, 256>>>(q4->d_ple_gated, q4->ple.d_norm_conv, q4->d_ple_normc, Q4_HC, Q4_HIDDEN, Q4_EPS);
        k_ple_dilated_conv_and_add<<<(Q4_HC_DIM + 255) / 256, 256>>>(
            q4->d_ple_normc, q4->ple.d_conv_w, q4->d_ple_gated, q4->d_ple_conv_hist, res_t, Q4_HC_DIM);
    }
}

static void run_gdn_batch(Qwen4Engine *q4, const Qwen4Layer *L, int T) {
    run_exl3_batch(q4, &L->gdn_qkv, q4->d_pf_cur, Q4_HIDDEN, q4->d_pf_qkv, Q4_GDN_QKV_DIM, T, 1);
    run_exl3_batch(q4, &L->gdn_z,   q4->d_pf_cur, Q4_HIDDEN, q4->d_pf_z,   Q4_GDN_Z_DIM,   T, 1);
    run_bf16_batch(q4, &L->gdn_a,   q4->d_pf_cur, Q4_HIDDEN, q4->d_pf_a,   Q4_GDN_VH,      T, 1);
    run_bf16_batch(q4, &L->gdn_b,   q4->d_pf_cur, Q4_HIDDEN, q4->d_pf_b,   Q4_GDN_VH,      T, 1);

    for (int t = 0; t < T; t++) {
        float *qkvt = q4->d_pf_qkv + (size_t)t * Q4_GDN_QKV_DIM;
        k_gdn_conv1d_silu<<<(Q4_GDN_QKV_DIM + 255) / 256, 256>>>(
            qkvt, L->d_gdn_conv_w, q4->d_gdn_conv_hist[L->gdn_idx], Q4_GDN_QKV_DIM);
        k_gdn_l2_norm<<<32, 128>>>(qkvt, 32, Q4_GDN_HD, Q4_EPS);
        k_gdn_recurrence_and_norm<<<Q4_GDN_VH, 128>>>(
            qkvt,
            q4->d_pf_z + (size_t)t * Q4_GDN_Z_DIM,
            q4->d_pf_a + (size_t)t * Q4_GDN_VH,
            q4->d_pf_b + (size_t)t * Q4_GDN_VH,
            L->d_gdn_neg_exp_A, L->d_gdn_dt_bias, L->d_gdn_norm,
            q4->d_gdn_state[L->gdn_idx],
            q4->d_pf_gdn_out + (size_t)t * Q4_GDN_Z_DIM);
    }

    run_exl3_batch(q4, &L->gdn_out, q4->d_pf_gdn_out, Q4_GDN_Z_DIM, q4->d_pf_block_out, Q4_HIDDEN, T, 1);
}

static void run_full_attn_batch(Qwen4Engine *q4, const Qwen4Layer *L, int start_pos, int T) {
    run_exl3_batch(q4, &L->attn_q, q4->d_pf_cur, Q4_HIDDEN, q4->d_pf_qkv,    Q4_GDN_QKV_DIM,            T, 1);
    run_exl3_batch(q4, &L->attn_k, q4->d_pf_cur, Q4_HIDDEN, q4->d_pf_attn_k, Q4_ATTN_KVH * Q4_ATTN_HD,  T, 1);
    run_exl3_batch(q4, &L->attn_v, q4->d_pf_cur, Q4_HIDDEN, q4->d_pf_attn_v, Q4_ATTN_KVH * Q4_ATTN_HD,  T, 1);

    size_t kv_step = (size_t)Q4_ATTN_KVH * Q4_ATTN_HD;
    for (int t = 0; t < T; t++) {
        int pos = start_pos + t;
        float *kt = q4->d_pf_attn_k + (size_t)t * kv_step;
        float *vt = q4->d_pf_attn_v + (size_t)t * kv_step;
        k_split_q_gate<<<(Q4_ATTN_QH * Q4_ATTN_HD + 255) / 256, 256>>>(
            q4->d_pf_qkv + (size_t)t * Q4_GDN_QKV_DIM, q4->d_attn_q, q4->d_attn_gate);
        k_head_rmsnorm<<<Q4_ATTN_QH,  256>>>(q4->d_attn_q, L->d_q_norm, Q4_ATTN_QH,  Q4_ATTN_HD, Q4_EPS);
        k_head_rmsnorm<<<Q4_ATTN_KVH, 256>>>(kt,           L->d_k_norm, Q4_ATTN_KVH, Q4_ATTN_HD, Q4_EPS);
        k_imrope_1d<<<Q4_ATTN_QH,  32>>>(q4->d_attn_q, Q4_ATTN_QH,  Q4_ATTN_HD, pos);
        k_imrope_1d<<<Q4_ATTN_KVH, 32>>>(kt,           Q4_ATTN_KVH, Q4_ATTN_HD, pos);
        cudaMemcpy(q4->d_kv_k[L->full_attn_idx] + (size_t)pos * kv_step, kt, kv_step * sizeof(float), cudaMemcpyDeviceToDevice);
        cudaMemcpy(q4->d_kv_v[L->full_attn_idx] + (size_t)pos * kv_step, vt, kv_step * sizeof(float), cudaMemcpyDeviceToDevice);
        k_gqa_causal_and_gate<<<Q4_ATTN_QH, 256>>>(
            q4->d_attn_q, q4->d_attn_gate,
            q4->d_kv_k[L->full_attn_idx], q4->d_kv_v[L->full_attn_idx],
            q4->d_pf_attn_out + (size_t)t * Q4_ATTN_QH * Q4_ATTN_HD, pos + 1);
    }

    run_exl3_batch(q4, &L->attn_o, q4->d_pf_attn_out, Q4_ATTN_QH * Q4_ATTN_HD, q4->d_pf_block_out, Q4_HIDDEN, T, 1);
}

static void run_moe_batch(Qwen4Engine *q4, const Qwen4Layer *L, int T) {
    /* 1. Batched router across all T tokens (1 NVDEC decode!) */
    run_bf16_batch(q4, &L->router, q4->d_pf_cur, Q4_HIDDEN, q4->d_pf_router, Q4_N_EXPERTS, T, 1);
    float h_rl[Q4_PF_CHUNK * Q4_N_EXPERTS];
    cudaMemcpy(h_rl, q4->d_pf_router, (size_t)T * Q4_N_EXPERTS * sizeof(float), cudaMemcpyDeviceToHost);

    /* Group tokens by selected expert ID (0..255) so shared experts decode ONCE via NVDEC! */
    int   exp_toks[Q4_N_EXPERTS][Q4_PF_CHUNK];
    float exp_w[Q4_N_EXPERTS][Q4_PF_CHUNK];
    int   exp_cnt[Q4_N_EXPERTS];
    memset(exp_cnt, 0, sizeof(exp_cnt));

    for (int t = 0; t < T; t++) {
        const float *rl = h_rl + t * Q4_N_EXPERTS;
        float mx = rl[0];
        for (int i = 1; i < Q4_N_EXPERTS; i++) if (rl[i] > mx) mx = rl[i];
        double sum_e = 0.0;
        float probs[Q4_N_EXPERTS];
        for (int i = 0; i < Q4_N_EXPERTS; i++) { probs[i] = expf(rl[i] - mx); sum_e += probs[i]; }
        int top_idx[Q4_TOP_K]; float top_w[Q4_TOP_K]; float top_sum = 0.0f;
        for (int k = 0; k < Q4_TOP_K; k++) {
            int bi = -1; float bv = -1.0f;
            for (int i = 0; i < Q4_N_EXPERTS; i++) {
                int used = 0;
                for (int j = 0; j < k; j++) if (top_idx[j] == i) { used = 1; break; }
                if (!used && probs[i] > bv) { bv = probs[i]; bi = i; }
            }
            top_idx[k] = bi;
            top_w[k] = (float)((double)bv / sum_e);
            top_sum += top_w[k];
        }
        for (int k = 0; k < Q4_TOP_K; k++) {
            int e = top_idx[k];
            int idx = exp_cnt[e]++;
            exp_toks[e][idx] = t;
            exp_w[e][idx] = top_w[k] / top_sum;
        }
    }

    cudaMemset(q4->d_pf_moe_accum, 0, (size_t)T * Q4_HIDDEN * sizeof(float));

    /* 2a. Multi-token shared experts (cnt >= 2): batched GEMM -> 1 NVDEC decode for all m tokens! */
    int sing_e[Q4_N_EXPERTS], sing_t[Q4_N_EXPERTS];
    float sing_w[Q4_N_EXPERTS];
    int n_sing = 0;

    for (int e = 0; e < Q4_N_EXPERTS; e++) {
        int m = exp_cnt[e];
        if (m == 0) continue;
        if (m == 1) {
            sing_e[n_sing] = e; sing_t[n_sing] = exp_toks[e][0]; sing_w[n_sing] = exp_w[e][0];
            n_sing++;
            continue;
        }
        for (int j = 0; j < m; j++) {
            cudaMemcpy(q4->d_pf_exp_x + (size_t)j * Q4_HIDDEN,
                       q4->d_pf_cur + (size_t)exp_toks[e][j] * Q4_HIDDEN,
                       Q4_HIDDEN * sizeof(float), cudaMemcpyDeviceToDevice);
        }
        run_exl3_batch(q4, &L->exp_gate[e], q4->d_pf_exp_x,    Q4_HIDDEN, q4->d_pf_exp_gate, Q4_MOE_FF, m, 0);
        run_exl3_batch(q4, &L->exp_up[e],   q4->d_pf_exp_x,    Q4_HIDDEN, q4->d_pf_exp_up,   Q4_MOE_FF, m, 0);
        k_swiglu<<<(m * Q4_MOE_FF + 255) / 256, 256>>>(q4->d_pf_exp_gate, q4->d_pf_exp_up, m * Q4_MOE_FF);
        run_exl3_batch(q4, &L->exp_down[e], q4->d_pf_exp_gate, Q4_MOE_FF, q4->d_pf_exp_down, Q4_HIDDEN, m, 0);
        for (int j = 0; j < m; j++) {
            k_axpy<<<(Q4_HIDDEN + 255) / 256, 256>>>(
                q4->d_pf_moe_accum + (size_t)exp_toks[e][j] * Q4_HIDDEN,
                q4->d_pf_exp_down + (size_t)j * Q4_HIDDEN,
                exp_w[e][j], Q4_HIDDEN);
        }
    }

    /* 2b. Singleton experts (cnt == 1): fuse up to 12 experts/batch into full 4096x4096 NVENC frames! */
    for (int off = 0; off < n_sing; off += 10) {
        int cnt = n_sing - off;
        if (cnt > 10) cnt = 10; /* 20 gate+up ops <= NVC_MAX_FUSED(32), 10 down ops = 61,440 MBs <= 65,536! */
        NvCodecGemvOp gu_ops[20], dn_ops[10];
        for (int j = 0; j < cnt; j++) {
            int e = sing_e[off + j], t = sing_t[off + j];
            const float *xt = q4->d_pf_cur + (size_t)t * Q4_HIDDEN;
            gu_ops[2 * j + 0].d_trellis = L->exp_gate[e].d_trellis; gu_ops[2 * j + 0].d_suh = L->exp_gate[e].d_suh;
            gu_ops[2 * j + 0].d_svh     = L->exp_gate[e].d_svh;     gu_ops[2 * j + 0].d_bf16 = NULL;
            gu_ops[2 * j + 0].d_x = xt; gu_ops[2 * j + 0].d_y = q4->d_pf_exp_gate + (size_t)j * Q4_MOE_FF;
            gu_ops[2 * j + 0].K = L->exp_gate[e].K; gu_ops[2 * j + 0].N = L->exp_gate[e].N; gu_ops[2 * j + 0].bits = L->exp_gate[e].bits; gu_ops[2 * j + 0].is_dense = 0;

            gu_ops[2 * j + 1].d_trellis = L->exp_up[e].d_trellis;   gu_ops[2 * j + 1].d_suh = L->exp_up[e].d_suh;
            gu_ops[2 * j + 1].d_svh     = L->exp_up[e].d_svh;       gu_ops[2 * j + 1].d_bf16 = NULL;
            gu_ops[2 * j + 1].d_x = xt; gu_ops[2 * j + 1].d_y = q4->d_pf_exp_up + (size_t)j * Q4_MOE_FF;
            gu_ops[2 * j + 1].K = L->exp_up[e].K; gu_ops[2 * j + 1].N = L->exp_up[e].N; gu_ops[2 * j + 1].bits = L->exp_up[e].bits; gu_ops[2 * j + 1].is_dense = 0;
        }
        nvcodec_gemv_fused(q4->nvc, gu_ops, cnt * 2);
        k_swiglu<<<(cnt * Q4_MOE_FF + 255) / 256, 256>>>(q4->d_pf_exp_gate, q4->d_pf_exp_up, cnt * Q4_MOE_FF);
        for (int j = 0; j < cnt; j++) {
            int e = sing_e[off + j];
            dn_ops[j].d_trellis = L->exp_down[e].d_trellis; dn_ops[j].d_suh = L->exp_down[e].d_suh;
            dn_ops[j].d_svh     = L->exp_down[e].d_svh;     dn_ops[j].d_bf16 = NULL;
            dn_ops[j].d_x = q4->d_pf_exp_gate + (size_t)j * Q4_MOE_FF;
            dn_ops[j].d_y = q4->d_pf_exp_down + (size_t)j * Q4_HIDDEN;
            dn_ops[j].K = L->exp_down[e].K; dn_ops[j].N = L->exp_down[e].N; dn_ops[j].bits = L->exp_down[e].bits; dn_ops[j].is_dense = 0;
        }
        nvcodec_gemv_fused(q4->nvc, dn_ops, cnt);
        for (int j = 0; j < cnt; j++) {
            k_axpy<<<(Q4_HIDDEN + 255) / 256, 256>>>(
                q4->d_pf_moe_accum + (size_t)sing_t[off + j] * Q4_HIDDEN,
                q4->d_pf_exp_down + (size_t)j * Q4_HIDDEN,
                sing_w[off + j], Q4_HIDDEN);
        }
    }

    /* 3. Batched shared expert (1 NVDEC decode for all T tokens!) + micro-res NVDEC bipred combine */
    run_exl3_batch(q4, &L->sh_gate,   q4->d_pf_cur,     Q4_HIDDEN, q4->d_pf_sh_gate, Q4_MOE_FF, T, 1);
    run_exl3_batch(q4, &L->sh_up,     q4->d_pf_cur,     Q4_HIDDEN, q4->d_pf_sh_up,   Q4_MOE_FF, T, 1);
    k_swiglu<<<(T * Q4_MOE_FF + 255) / 256, 256>>>(q4->d_pf_sh_gate, q4->d_pf_sh_up, T * Q4_MOE_FF);
    run_exl3_batch(q4, &L->sh_down,   q4->d_pf_sh_gate, Q4_MOE_FF, q4->d_pf_sh_out,  Q4_HIDDEN, T, 1);
    run_bf16_batch(q4, &L->sh_router, q4->d_pf_cur,     Q4_HIDDEN, q4->d_pf_sh_g,    1,         T, 1);

    float h_shg[Q4_PF_CHUNK];
    cudaMemcpy(h_shg, q4->d_pf_sh_g, (size_t)T * sizeof(float), cudaMemcpyDeviceToHost);
    for (int t = 0; t < T; t++) {
        float wa = 1.0f;
        float sh_g = 1.0f / (1.0f + expf(-h_shg[t]));
        nvcodec_nvdec_weighted_combine(q4->nvc,
                                       q4->d_pf_moe_accum + (size_t)t * Q4_HIDDEN, Q4_HIDDEN,
                                       q4->d_pf_sh_out    + (size_t)t * Q4_HIDDEN, Q4_HIDDEN,
                                       &wa, &sh_g, 1, Q4_HIDDEN,
                                       q4->d_pf_block_out + (size_t)t * Q4_HIDDEN);
    }
}

int qwen4_prefill_batch_ex(Qwen4Engine *q4, const int32_t *token_ids, int n_tokens, int start_pos,
                           volatile int *cancel_flag,
                           Qwen4LayerProgressCb progress_cb, void *cb_ud) {
    if (n_tokens <= 0) return 0;
    if (!q4->nvc_active_cfg.use_nvcodec || n_tokens == 1) {
        int done = 0;
        for (int i = 0; i < n_tokens; i++) {
            if (cancel_flag && *cancel_flag) break;
            int32_t rc = qwen4_forward_token_ex(q4, token_ids[i], start_pos + i, 0, NULL, cancel_flag, progress_cb, cb_ud);
            if (rc == -2) break;
            done++;
        }
        return done;
    }

    int total_done = 0;
    for (int off = 0; off < n_tokens; off += Q4_PF_CHUNK) {
        int T = n_tokens - off;
        if (T > Q4_PF_CHUNK) T = Q4_PF_CHUNK;
        int pos0 = start_pos + off;
        if (pos0 + T > q4->max_seq_len) {
            fprintf(stderr, "qwen4: prefill pos %d + %d > max_seq_len %d\n", pos0, T, q4->max_seq_len);
            break;
        }
        if (cancel_flag && *cancel_flag) break;

        q4_ensure_pf_scratch(q4, T);

        /* Embed all T tokens into d_pf_res_hc [T, 4, 2048] */
        float *h_emb = (float *)malloc((size_t)T * Q4_HC_DIM * sizeof(float));
        for (int t = 0; t < T; t++) {
            int32_t tid = token_ids[off + t];
            if (tid < 0 || tid >= Q4_VOCAB) tid = Q4_PLE_EOS;
            q4->token_history[pos0 + t] = tid;
            const uint16_t *row = q4->h_embed_bf16 + (size_t)tid * Q4_HIDDEN;
            float *dst = h_emb + (size_t)t * Q4_HC_DIM;
            for (int d = 0; d < Q4_HIDDEN; d++) {
                float v = st_bf16_to_f32(row[d]);
                dst[0 * Q4_HIDDEN + d] = v;
                dst[1 * Q4_HIDDEN + d] = v;
                dst[2 * Q4_HIDDEN + d] = v;
                dst[3 * Q4_HIDDEN + d] = v;
            }
        }
        cudaMemcpy(q4->d_pf_res_hc, h_emb, (size_t)T * Q4_HC_DIM * sizeof(float), cudaMemcpyHostToDevice);
        free(h_emb);

        float inj_w[Q4_PF_CHUNK][Q4_HC];
        const float h_wa[4] = { 1.0f, 1.0f, 1.0f, 1.0f };

        for (int il = 0; il < Q4_LAYERS; il++) {
            if (cancel_flag && *cancel_flag) return total_done;
            if (il == Q4_PLE_LAYER) {
                run_layer1_ple_batch(q4, pos0, T);
            }

            const Qwen4Layer *L = &q4->layers[il];

            /* Attention / GDN block across all T tokens */
            run_hc_mix_batch(q4, &L->attn_hc, T, inj_w);
            if (L->is_full_attn) run_full_attn_batch(q4, L, pos0, T);
            else                 run_gdn_batch(q4, L, T);
            for (int t = 0; t < T; t++) {
                nvcodec_nvdec_weighted_combine(q4->nvc,
                                               q4->d_pf_res_hc + (size_t)t * Q4_HC_DIM, Q4_HIDDEN,
                                               q4->d_pf_block_out + (size_t)t * Q4_HIDDEN, 0,
                                               h_wa, inj_w[t], Q4_HC, Q4_HIDDEN,
                                               q4->d_pf_res_tmp + (size_t)t * Q4_HC_DIM);
            }
            cudaMemcpy(q4->d_pf_res_hc, q4->d_pf_res_tmp, (size_t)T * Q4_HC_DIM * sizeof(float), cudaMemcpyDeviceToDevice);

            /* MoE FFN block across all T tokens (expert-grouped!) */
            run_hc_mix_batch(q4, &L->mlp_hc, T, inj_w);
            run_moe_batch(q4, L, T);
            for (int t = 0; t < T; t++) {
                nvcodec_nvdec_weighted_combine(q4->nvc,
                                               q4->d_pf_res_hc + (size_t)t * Q4_HC_DIM, Q4_HIDDEN,
                                               q4->d_pf_block_out + (size_t)t * Q4_HIDDEN, 0,
                                               h_wa, inj_w[t], Q4_HC, Q4_HIDDEN,
                                               q4->d_pf_res_tmp + (size_t)t * Q4_HC_DIM);
            }
            cudaMemcpy(q4->d_pf_res_hc, q4->d_pf_res_tmp, (size_t)T * Q4_HC_DIM * sizeof(float), cudaMemcpyDeviceToDevice);

            if (progress_cb) {
                const char *st = L->is_full_attn ? "BATCH-FullAttn+MoE" : ((il == Q4_PLE_LAYER) ? "BATCH-PLE+GDN+MoE" : "BATCH-GDN+MoE");
                progress_cb(il + 1, Q4_LAYERS, st, cb_ud);
            }
        }
        cudaDeviceSynchronize();
        total_done += T;
    }
    return total_done;
}

int qwen4_prefill_batch(Qwen4Engine *q4, const int32_t *token_ids, int n_tokens, int start_pos) {
    return qwen4_prefill_batch_ex(q4, token_ids, n_tokens, start_pos, NULL, NULL, NULL);
}

void qwen4_reset_stats(Qwen4Engine *q4) { nvcodec_reset_stats(q4->nvc); }
void qwen4_get_stats(const Qwen4Engine *q4, NvCodecStats *out) { nvcodec_get_stats(q4->nvc, out); }
void qwen4_get_stats_fast(const Qwen4Engine *q4, NvCodecStats *out) { nvcodec_get_stats_fast(q4->nvc, out); }
int32_t qwen4_vocab_size(void) { return Q4_VOCAB; }
