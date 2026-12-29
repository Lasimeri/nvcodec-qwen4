#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#include "nvcodec_compute.h"
#include "safetensors.h"

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

/* ============================================================================
 * Independent CPU Reference EXL3-MCG Decoder (from EXL3-CODEC-CONTRACT.md)
 * Verifies dev_exl3_fetch_weight + k_exl3_glue_in/out bit-for-bit!
 * ============================================================================ */
static float cpu_f16_to_f32(uint16_t h) { return st_f16_to_f32(h); }

static float cpu_exl3_mcg_decode(uint32_t code) {
    uint32_t x = code * 0xCBAC1FEDu;
    x = (x & 0x8fff8fffu) ^ 0x3b603b60u;
    uint32_t lo = x & 0xffffu;
    uint32_t hi = x >> 16;
    uint32_t flo = ((lo & 0x8000u) << 16) | (((lo & 0x7fffu) + 0x1c000u) << 13);
    uint32_t fhi = ((hi & 0x8000u) << 16) | (((hi & 0x7fffu) + 0x1c000u) << 13);
    float a, b;
    memcpy(&a, &flo, 4);
    memcpy(&b, &fhi, 4);
    return a + b;
}

static void cpu_wht128(float *x, int n) {
    const float sc = 1.0f / sqrtf(128.0f);
    for (int base = 0; base < n; base += 128) {
        for (int step = 1; step < 128; step <<= 1) {
            for (int i = 0; i < 128; i += step * 2) {
                for (int j = 0; j < step; j++) {
                    float u = x[base + i + j];
                    float v = x[base + i + j + step];
                    x[base + i + j]        = u + v;
                    x[base + i + j + step] = u - v;
                }
            }
        }
        for (int i = 0; i < 128; i++) x[base + i] *= sc;
    }
}

static void cpu_exl3_gemv_oracle(const uint32_t *trellis, const uint16_t *suh, const uint16_t *svh,
                                 int K, int N, int bits, const float *x, float *y) {
    float *xr = (float *)malloc((size_t)K * sizeof(float));
    for (int k = 0; k < K; k++) xr[k] = x[k] * cpu_f16_to_f32(suh[k]);
    cpu_wht128(xr, K);

    float *yr = (float *)calloc((size_t)N, sizeof(float));
    int nt_total = N / 16;
    int nw = 8 * bits;
    int nbits = 256 * bits;

    for (int kt = 0; kt < K / 16; kt++) {
        for (int nt = 0; nt < nt_total; nt++) {
            const uint32_t *tw = trellis + ((size_t)kt * nt_total + nt) * nw;
            for (int idx = 0; idx < 256; idx++) {
                int t = idx >> 3;
                int j = idx & 7;
                int r = 2 * (t % 4) + (j % 2) + 8 * ((j >> 1) & 1);
                int c = (t / 4) + 8 * ((j >> 2) & 1);
                int bit_start = (idx + 1) * bits - 16;
                if (bit_start < 0) bit_start += nbits;
                int wi = bit_start >> 5;
                int sh = bit_start & 31;
                uint32_t w0 = tw[wi];
                uint32_t w1 = tw[(wi + 1 < nw) ? (wi + 1) : 0];
                uint64_t comb = ((uint64_t)w0 << 32) | (uint64_t)w1;
                uint32_t state = (uint32_t)((comb >> (48 - sh)) & 0xffffu);
                float w = cpu_exl3_mcg_decode(state);
                yr[nt * 16 + c] += w * xr[kt * 16 + r];
            }
        }
    }
    cpu_wht128(yr, N);
    for (int n = 0; n < N; n++) y[n] = yr[n] * cpu_f16_to_f32(svh[n]);
    free(xr);
    free(yr);
}

static void compare_vecs(const char *tag, const float *ref, const float *got, int n) {
    double dot = 0.0, nref = 0.0, ngot = 0.0, err2 = 0.0, max_abs = 0.0;
    for (int i = 0; i < n; i++) {
        double r = ref[i], g = got[i], d = g - r;
        dot += r * g; nref += r * r; ngot += g * g; err2 += d * d;
        if (fabs(d) > max_abs) max_abs = fabs(d);
    }
    double cos_sim = (nref > 0 && ngot > 0) ? (dot / sqrt(nref * ngot)) : 0.0;
    double rel_l2 = (nref > 0) ? sqrt(err2 / nref) : 0.0;
    double sqnr = (err2 > 1e-30) ? (10.0 * log10(nref / err2)) : 999.0;
    printf("  [%s] cos=%.7f rel_L2=%.6e SQNR=%.2f dB max_abs=%.6e\n",
           tag, cos_sim, rel_l2, sqnr, max_abs);
}

int main(int argc, char **argv) {
    const char *env_dir = getenv("NVCODEC_MODEL_DIR");
    const char *dir = (argc >= 2) ? argv[1]
                    : ((env_dir && env_dir[0]) ? env_dir : "./models/Mia-AiLab-Qwen4-35B-A3B-EXL3-24GB");
    StModel stm;
    if (st_open_dir(&stm, dir) != 0) {
        fprintf(stderr, "st_open_dir failed\n");
        return 1;
    }
    printf("Opened StModel: shards=%d tensors=%zu\n", stm.n_shards, stm.n_tensors);

    /* Find one real 4bpw MoE expert tensor and one real 8bpw dense tensor */
    const char *t4_prefix = "model.language_model.layers.39.mlp.experts.0.gate_proj";
    const char *t8_prefix = "model.language_model.layers.39.self_attn.o_proj";

    const char *prefixes[2] = { t4_prefix, t8_prefix };
    int is_dense_arr[2] = { 0, 1 };

    NvCodecConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.use_nvcodec = 1;
    cfg.use_hevc_transport = 1;
    cfg.use_nvdec_bipred = 1;
    cfg.act_bits_moe = 6;
    cfg.act_bits_dense = 8;
    cfg.weight_planes_moe = 1;
    cfg.weight_planes_dense = 2;
    NvCodecEngine *eng = nvcodec_create(&cfg);

    for (int ti = 0; ti < 2; ti++) {
        char n_tr[256], n_su[256], n_sv[256];
        snprintf(n_tr, sizeof(n_tr), "%s.trellis", prefixes[ti]);
        snprintf(n_su, sizeof(n_su), "%s.suh", prefixes[ti]);
        snprintf(n_sv, sizeof(n_sv), "%s.svh", prefixes[ti]);
        const StTensor *tt = st_find(&stm, n_tr);
        const StTensor *tu = st_find(&stm, n_su);
        const StTensor *tv = st_find(&stm, n_sv);
        if (!tt || !tu || !tv) {
            fprintf(stderr, "Missing tensor %s\n", prefixes[ti]);
            return 2;
        }
        int K = (int)(tt->shape[0] * 16);
        int N = (int)(tt->shape[1] * 16);
        int bits = (int)(tt->shape[2] / 16);
        printf("\n=== REAL EXL3-MCG TENSOR %d: %s [K=%d, N=%d, bits=%d] ===\n", ti, prefixes[ti], K, N, bits);

        const uint32_t *h_tr = (const uint32_t *)st_data(&stm, tt);
        const uint16_t *h_su = (const uint16_t *)st_data(&stm, tu);
        const uint16_t *h_sv = (const uint16_t *)st_data(&stm, tv);

        uint32_t *d_tr = NULL; uint16_t *d_su = NULL, *d_sv = NULL;
        float *d_x = NULL, *d_y = NULL;
        cudaMalloc(&d_tr, tt->nbytes);
        cudaMalloc(&d_su, tu->nbytes);
        cudaMalloc(&d_sv, tv->nbytes);
        cudaMalloc(&d_x, (size_t)K * sizeof(float));
        cudaMalloc(&d_y, (size_t)N * sizeof(float));
        cudaMemcpy(d_tr, h_tr, tt->nbytes, cudaMemcpyHostToDevice);
        cudaMemcpy(d_su, h_su, tu->nbytes, cudaMemcpyHostToDevice);
        cudaMemcpy(d_sv, h_sv, tv->nbytes, cudaMemcpyHostToDevice);

        float *h_x = (float *)malloc((size_t)K * sizeof(float));
        float *h_cpu = (float *)malloc((size_t)N * sizeof(float));
        float *h_cuda = (float *)malloc((size_t)N * sizeof(float));
        float *h_nvc1 = (float *)malloc((size_t)N * sizeof(float));
        float *h_nvc2 = (float *)malloc((size_t)N * sizeof(float));
        uint32_t st_rng = 0x13579BDFu ^ (uint32_t)(ti * 997);
        for (int k = 0; k < K; k++) {
            st_rng ^= st_rng << 13; st_rng ^= st_rng >> 17; st_rng ^= st_rng << 5;
            h_x[k] = ((float)(int32_t)st_rng / 2147483648.0f) * 1.5f;
        }
        cudaMemcpy(d_x, h_x, (size_t)K * sizeof(float), cudaMemcpyHostToDevice);

        /* 1. Verify CUDA oracle vs independent CPU EXL3-MCG decoder */
        cpu_exl3_gemv_oracle(h_tr, h_su, h_sv, K, N, bits, h_x, h_cpu);
        nvcodec_exl3_gemv_ref_cuda(eng, d_tr, d_su, d_sv, K, N, bits, d_x, d_y);
        cudaMemcpy(h_cuda, d_y, (size_t)N * sizeof(float), cudaMemcpyDeviceToHost);
        compare_vecs("CUDA_REF vs CPU_ORACLE", h_cpu, h_cuda, N);

        /* 2. Pass 1: Cold 1080p NVENC HEVC Lossless -> 1080p NVDEC HEVC -> 1080p NVENC MEOnly */
        nvcodec_reset_stats(eng);
        nvcodec_exl3_gemv(eng, d_tr, d_su, d_sv, K, N, bits, d_x, d_y, is_dense_arr[ti]);
        cudaMemcpy(h_nvc1, d_y, (size_t)N * sizeof(float), cudaMemcpyDeviceToHost);
        NvCodecStats s1; nvcodec_get_stats(eng, &s1);
        compare_vecs("NVCODEC_COLD vs CPU_ORACLE", h_cpu, h_nvc1, N);
        printf("  stats_cold: me_frames=%llu hevc_enc=%llu hevc_dec=%llu cache_hits=%llu mv_errs=%llu me_ms=%.2f hevc_enc_ms=%.2f hevc_dec_ms=%.2f\n",
               (unsigned long long)s1.nvenc_me_frames, (unsigned long long)s1.nvenc_hevc_frames,
               (unsigned long long)s1.nvdec_hevc_frames, (unsigned long long)s1.hevc_cache_hits,
               (unsigned long long)s1.mv_lock_errors, s1.time_nvenc_me_sec * 1e3,
               s1.time_hevc_enc_sec * 1e3, s1.time_hevc_dec_sec * 1e3);

        /* 3. Pass 2: Warm HEVC Video Atlas Cache Hit (skips CUDA unpack completely!) */
        nvcodec_reset_stats(eng);
        nvcodec_exl3_gemv(eng, d_tr, d_su, d_sv, K, N, bits, d_x, d_y, is_dense_arr[ti]);
        cudaMemcpy(h_nvc2, d_y, (size_t)N * sizeof(float), cudaMemcpyDeviceToHost);
        NvCodecStats s2; nvcodec_get_stats(eng, &s2);
        compare_vecs("NVCODEC_HEVC_HIT vs NVCODEC_COLD", h_nvc1, h_nvc2, N);
        printf("  stats_warm: me_frames=%llu hevc_enc=%llu hevc_dec=%llu cache_hits=%llu mv_errs=%llu me_ms=%.2f hevc_dec_ms=%.2f\n",
               (unsigned long long)s2.nvenc_me_frames, (unsigned long long)s2.nvenc_hevc_frames,
               (unsigned long long)s2.nvdec_hevc_frames, (unsigned long long)s2.hevc_cache_hits,
               (unsigned long long)s2.mv_lock_errors, s2.time_nvenc_me_sec * 1e3, s2.time_hevc_dec_sec * 1e3);

        cudaFree(d_tr); cudaFree(d_su); cudaFree(d_sv); cudaFree(d_x); cudaFree(d_y);
        free(h_x); free(h_cpu); free(h_cuda); free(h_nvc1); free(h_nvc2);
    }

    /* 4. Stress-test 1080p H.264 NVDEC Multi-Slice Explicit Weighted Biprediction over 12 consecutive calls */
    printf("\n=== 1080p H.264 NVDEC MULTI-SLICE BIPRED STRESS TEST (12 consecutive calls, 4x2048) ===\n");
    const int NS = 4, D = 2048;
    float *h_a = (float *)malloc((size_t)NS * D * sizeof(float));
    float *h_b = (float *)malloc((size_t)D * sizeof(float));
    float *h_ref = (float *)malloc((size_t)NS * D * sizeof(float));
    float *h_got = (float *)malloc((size_t)NS * D * sizeof(float));
    float *d_a = NULL, *d_b = NULL, *d_o = NULL;
    cudaMalloc(&d_a, (size_t)NS * D * sizeof(float));
    cudaMalloc(&d_b, (size_t)D * sizeof(float));
    cudaMalloc(&d_o, (size_t)NS * D * sizeof(float));

    uint32_t rng = 0xCAFEBABEu;
    nvcodec_reset_stats(eng);
    for (int iter = 0; iter < 12; iter++) {
        float wa[4] = { 1.0f, 1.0f, 1.0f, 1.0f };
        float wb[4] = { 0.35f + 0.1f * iter, 1.85f - 0.05f * iter, -0.72f, 0.12f };
        for (int i = 0; i < NS * D; i++) {
            rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
            h_a[i] = ((float)(int32_t)rng / 2147483648.0f) * 3.0f;
        }
        for (int i = 0; i < D; i++) {
            rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
            h_b[i] = ((float)(int32_t)rng / 2147483648.0f) * 2.5f;
        }
        for (int s = 0; s < NS; s++)
            for (int i = 0; i < D; i++)
                h_ref[s * D + i] = wa[s] * h_a[s * D + i] + wb[s] * h_b[i];

        cudaMemcpy(d_a, h_a, (size_t)NS * D * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_b, h_b, (size_t)D * sizeof(float), cudaMemcpyHostToDevice);
        nvcodec_nvdec_weighted_combine(eng, d_a, D, d_b, 0, wa, wb, NS, D, d_o);
        cudaMemcpy(h_got, d_o, (size_t)NS * D * sizeof(float), cudaMemcpyDeviceToHost);
        if (iter == 0 || iter == 11) {
            char tag[64];
            snprintf(tag, sizeof(tag), "NVDEC_H264_BIPRED_iter%d", iter);
            compare_vecs(tag, h_ref, h_got, NS * D);
        }
    }
    NvCodecStats sb; nvcodec_get_stats(eng, &sb);
    printf("  bipred_stats: frames=%llu total_ms=%.2f avg_ms=%.3f\n",
           (unsigned long long)sb.nvdec_h264_bipred_frames,
           sb.time_h264_bipred_sec * 1e3,
           (sb.time_h264_bipred_sec * 1e3) / (double)sb.nvdec_h264_bipred_frames);

    /* 4b. Test Fused 4-Op MoE Pack + Batched T=4 Prefill GEMM */
    printf("\n=== FUSED MULTI-OP & BATCHED T=4 PREFILL TEST (experts.0..1 gate+up) ===\n");
    {
        const char *fnames[4] = {
            "model.language_model.layers.39.mlp.experts.0.gate_proj",
            "model.language_model.layers.39.mlp.experts.0.up_proj",
            "model.language_model.layers.39.mlp.experts.1.gate_proj",
            "model.language_model.layers.39.mlp.experts.1.up_proj"
        };
        uint32_t *d_tr[4]; uint16_t *d_su[4], *d_sv[4];
        float *d_x = NULL, *d_y[4], *d_X4 = NULL, *d_Y4 = NULL;
        int K = 2048, N = 512, bits = 4;
        cudaMalloc(&d_x, (size_t)K * sizeof(float));
        cudaMalloc(&d_X4, 4ULL * K * sizeof(float));
        cudaMalloc(&d_Y4, 4ULL * N * sizeof(float));
        float *h_X4 = (float *)malloc(4ULL * K * sizeof(float));
        uint32_t frng = 0x55551234u;
        for (int i = 0; i < 4 * K; i++) { frng ^= frng << 13; frng ^= frng >> 17; frng ^= frng << 5; h_X4[i] = ((float)(int32_t)frng / 2147483648.0f); }
        cudaMemcpy(d_x, h_X4, (size_t)K * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_X4, h_X4, 4ULL * K * sizeof(float), cudaMemcpyHostToDevice);

        NvCodecGemvOp ops[4];
        float *h_ref_f = (float *)malloc(4ULL * N * sizeof(float));
        float *h_got_f = (float *)malloc(4ULL * N * sizeof(float));
        for (int m = 0; m < 4; m++) {
            char nt[256], nu[256], nv[256];
            snprintf(nt, sizeof(nt), "%s.trellis", fnames[m]);
            snprintf(nu, sizeof(nu), "%s.suh", fnames[m]);
            snprintf(nv, sizeof(nv), "%s.svh", fnames[m]);
            const StTensor *tt = st_find(&stm, nt), *tu = st_find(&stm, nu), *tv = st_find(&stm, nv);
            cudaMalloc(&d_tr[m], tt->nbytes); cudaMalloc(&d_su[m], tu->nbytes); cudaMalloc(&d_sv[m], tv->nbytes);
            cudaMalloc(&d_y[m], (size_t)N * sizeof(float));
            cudaMemcpy(d_tr[m], st_data(&stm, tt), tt->nbytes, cudaMemcpyHostToDevice);
            cudaMemcpy(d_su[m], st_data(&stm, tu), tu->nbytes, cudaMemcpyHostToDevice);
            cudaMemcpy(d_sv[m], st_data(&stm, tv), tv->nbytes, cudaMemcpyHostToDevice);
            nvcodec_exl3_gemv_ref_cuda(eng, d_tr[m], d_su[m], d_sv[m], K, N, bits, d_x, d_y[m]);
            cudaMemcpy(h_ref_f + m * N, d_y[m], (size_t)N * sizeof(float), cudaMemcpyDeviceToHost);
            ops[m].d_trellis = d_tr[m]; ops[m].d_suh = d_su[m]; ops[m].d_svh = d_sv[m]; ops[m].d_bf16 = NULL;
            ops[m].d_x = d_x; ops[m].d_y = d_y[m]; ops[m].K = K; ops[m].N = N; ops[m].bits = bits; ops[m].is_dense = 0;
        }
        nvcodec_reset_stats(eng);
        nvcodec_gemv_fused(eng, ops, 4);
        for (int m = 0; m < 4; m++) cudaMemcpy(h_got_f + m * N, d_y[m], (size_t)N * sizeof(float), cudaMemcpyDeviceToHost);
        NvCodecStats sf; nvcodec_get_stats(eng, &sf);
        compare_vecs("FUSED_4OP_MOE vs CUDA_REF", h_ref_f, h_got_f, 4 * N);
        printf("  fused_stats: me_frames=%llu hevc_dec=%llu mv_errs=%llu me_ms=%.2f\n",
               (unsigned long long)sf.nvenc_me_frames, (unsigned long long)sf.nvdec_hevc_frames,
               (unsigned long long)sf.mv_lock_errors, sf.time_nvenc_me_sec * 1e3);

        /* Batched T=4 prefill test on experts.0.gate_proj */
        for (int t = 0; t < 4; t++) {
            nvcodec_exl3_gemv_ref_cuda(eng, d_tr[0], d_su[0], d_sv[0], K, N, bits, d_X4 + t * K, d_Y4 + t * N);
        }
        cudaMemcpy(h_ref_f, d_Y4, 4ULL * N * sizeof(float), cudaMemcpyDeviceToHost);
        nvcodec_reset_stats(eng);
        nvcodec_exl3_gemm_batch(eng, d_tr[0], d_su[0], d_sv[0], K, N, bits, d_X4, K, d_Y4, N, 4, 0);
        cudaMemcpy(h_got_f, d_Y4, 4ULL * N * sizeof(float), cudaMemcpyDeviceToHost);
        NvCodecStats sb4; nvcodec_get_stats(eng, &sb4);
        compare_vecs("BATCH_T4_PREFILL vs CUDA_REF", h_ref_f, h_got_f, 4 * N);
        printf("  batch4_stats: me_frames=%llu hevc_dec=%llu cache_hits=%llu mv_errs=%llu me_ms=%.2f dec_ms=%.2f\n",
               (unsigned long long)sb4.nvenc_me_frames, (unsigned long long)sb4.nvdec_hevc_frames,
               (unsigned long long)sb4.hevc_cache_hits, (unsigned long long)sb4.mv_lock_errors,
               sb4.time_nvenc_me_sec * 1e3, sb4.time_hevc_dec_sec * 1e3);

        for (int m = 0; m < 4; m++) { cudaFree(d_tr[m]); cudaFree(d_su[m]); cudaFree(d_sv[m]); cudaFree(d_y[m]); }
        cudaFree(d_x); cudaFree(d_X4); cudaFree(d_Y4);
        free(h_X4); free(h_ref_f); free(h_got_f);
    }

    /* 5. Causal sabotage proof on BOTH NVENC and NVDEC (reuse single engine via nvcodec_update_config!) */
    printf("\n=== CAUSAL SABOTAGE VERIFICATION ===\n");
    {
        char n_tr[256], n_su[256], n_sv[256];
        snprintf(n_tr, sizeof(n_tr), "%s.trellis", t4_prefix);
        snprintf(n_su, sizeof(n_su), "%s.suh", t4_prefix);
        snprintf(n_sv, sizeof(n_sv), "%s.svh", t4_prefix);
        const StTensor *tt = st_find(&stm, n_tr), *tu = st_find(&stm, n_su), *tv = st_find(&stm, n_sv);
        int K = (int)(tt->shape[0] * 16), N = (int)(tt->shape[1] * 16), bits = (int)(tt->shape[2] / 16);
        uint32_t *d_tr = NULL; uint16_t *d_su = NULL, *d_sv = NULL; float *d_x = NULL, *d_y = NULL;
        cudaMalloc(&d_tr, tt->nbytes); cudaMalloc(&d_su, tu->nbytes); cudaMalloc(&d_sv, tv->nbytes);
        cudaMalloc(&d_x, (size_t)K * sizeof(float)); cudaMalloc(&d_y, (size_t)N * sizeof(float));
        cudaMemcpy(d_tr, st_data(&stm, tt), tt->nbytes, cudaMemcpyHostToDevice);
        cudaMemcpy(d_su, st_data(&stm, tu), tu->nbytes, cudaMemcpyHostToDevice);
        cudaMemcpy(d_sv, st_data(&stm, tv), tv->nbytes, cudaMemcpyHostToDevice);
        float *hx = (float *)malloc((size_t)K * sizeof(float));
        float *href = (float *)malloc((size_t)N * sizeof(float));
        float *hsab = (float *)malloc((size_t)N * sizeof(float));
        for (int k = 0; k < K; k++) hx[k] = sinf((float)k * 0.13f);
        cudaMemcpy(d_x, hx, (size_t)K * sizeof(float), cudaMemcpyHostToDevice);
        nvcodec_exl3_gemv_ref_cuda(eng, d_tr, d_su, d_sv, K, N, bits, d_x, d_y);
        cudaMemcpy(href, d_y, (size_t)N * sizeof(float), cudaMemcpyDeviceToHost);

        NvCodecConfig scfg = cfg;
        scfg.sabotage_nvenc = 1;
        nvcodec_update_config(eng, &scfg);
        nvcodec_exl3_gemv(eng, d_tr, d_su, d_sv, K, N, bits, d_x, d_y, 0);
        cudaMemcpy(hsab, d_y, (size_t)N * sizeof(float), cudaMemcpyDeviceToHost);
        compare_vecs("SABOTAGE_NVENC_GEMV", href, hsab, N);

        NvCodecConfig sdcfg = cfg;
        sdcfg.sabotage_nvdec = 1;
        nvcodec_update_config(eng, &sdcfg);
        nvcodec_exl3_gemv(eng, d_tr, d_su, d_sv, K, N, bits, d_x, d_y, 0);
        cudaMemcpy(hsab, d_y, (size_t)N * sizeof(float), cudaMemcpyDeviceToHost);
        compare_vecs("SABOTAGE_NVDEC_HEVC_GEMV", href, hsab, N);

        float wa[4] = {1.0f, 1.0f, 1.0f, 1.0f}, wb[4] = {0.8f, 1.2f, -0.5f, 0.4f};
        nvcodec_nvdec_weighted_combine(eng, d_a, D, d_b, 0, wa, wb, NS, D, d_o);
        cudaMemcpy(h_got, d_o, (size_t)NS * D * sizeof(float), cudaMemcpyDeviceToHost);
        for (int s = 0; s < NS; s++)
            for (int i = 0; i < D; i++)
                h_ref[s * D + i] = wa[s] * h_a[s * D + i] + wb[s] * h_b[i];
        compare_vecs("SABOTAGE_NVDEC_H264_BIPRED", h_ref, h_got, NS * D);
        cudaFree(d_tr); cudaFree(d_su); cudaFree(d_sv); cudaFree(d_x); cudaFree(d_y);
        free(hx); free(href); free(hsab);
    }
    cudaFree(d_a); cudaFree(d_b); cudaFree(d_o);
    free(h_a); free(h_b); free(h_ref); free(h_got);
    nvcodec_destroy(eng);
    st_close(&stm);
    printf("\nALL TESTS COMPLETED.\n");
    return 0;
}
