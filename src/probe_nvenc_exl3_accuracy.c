#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <dlfcn.h>

#include "ffnvcodec/dynlink_cuda.h"
#include "ffnvcodec/nvEncodeAPI.h"

/* Exact EXL3 MCG codebook decoder (from ~/llamaEXL3-cpp/ggml/src/ggml-cuda/exl3.cuh) */
static float exl3_normal_f16bits_to_f32(uint32_t h) {
    uint32_t u = ((h & 0x8000u) << 16) | (((h & 0x7fffu) + 0x1c000u) << 13);
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static float exl3_mcg_decode(uint16_t state) {
    uint32_t x = ((uint32_t)state * 0xCBAC1FEDu);
    x = (x & 0x8fff8fffu) ^ 0x3b603b60u;
    return exl3_normal_f16bits_to_f32(x & 0xffffu) + exl3_normal_f16bits_to_f32(x >> 16);
}

static void wht4x4(const int in[4][4], int out[4][4]) {
    int m[4][4];
    for (int i = 0; i < 4; i++) {
        int a0 = in[i][0] + in[i][3], a1 = in[i][1] + in[i][2];
        int a2 = in[i][1] - in[i][2], a3 = in[i][0] - in[i][3];
        m[i][0] = a0 + a1; m[i][1] = a2 + a3; m[i][2] = a0 - a1; m[i][3] = a3 - a2;
    }
    for (int j = 0; j < 4; j++) {
        int b0 = m[0][j] + m[3][j], b1 = m[1][j] + m[2][j];
        int b2 = m[1][j] - m[2][j], b3 = m[0][j] - m[3][j];
        out[0][j] = b0 + b1; out[1][j] = b2 + b3; out[2][j] = b0 - b1; out[3][j] = b3 - b2;
    }
}

static void wht4x4_f(const float in[4][4], float out[4][4]) {
    float m[4][4];
    for (int i = 0; i < 4; i++) {
        float a0 = in[i][0] + in[i][3], a1 = in[i][1] + in[i][2];
        float a2 = in[i][1] - in[i][2], a3 = in[i][0] - in[i][3];
        m[i][0] = a0 + a1; m[i][1] = a2 + a3; m[i][2] = a0 - a1; m[i][3] = a3 - a2;
    }
    for (int j = 0; j < 4; j++) {
        float b0 = m[0][j] + m[3][j], b1 = m[1][j] + m[2][j];
        float b2 = m[1][j] - m[2][j], b3 = m[0][j] - m[3][j];
        out[0][j] = b0 + b1; out[1][j] = b2 + b3; out[2][j] = b0 - b1; out[3][j] = b3 - b2;
    }
}

static uint32_t xorshift32(uint32_t *st) {
    uint32_t x = *st;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    return (*st = x);
}

typedef CUresult (*p_cuInit)(unsigned int);
typedef CUresult (*p_cuDeviceGet)(CUdevice *, int);
typedef CUresult (*p_cuCtxCreate_v2)(CUcontext *, unsigned int, CUdevice);
typedef CUresult (*p_cuCtxDestroy_v2)(CUcontext);
typedef CUresult (*p_cuMemAllocPitch_v2)(CUdeviceptr *, size_t *, size_t, size_t, unsigned int);
typedef CUresult (*p_cuMemAlloc_v2)(CUdeviceptr *, size_t);
typedef CUresult (*p_cuMemFree_v2)(CUdeviceptr);
typedef CUresult (*p_cuMemcpy2D_v2)(const CUDA_MEMCPY2D *);
typedef CUresult (*p_cuMemcpyDtoH_v2)(void *, CUdeviceptr, size_t);
typedef CUresult (*p_cuCtxSynchronize)(void);
typedef NVENCSTATUS (*p_NvEncodeAPICreateInstance)(NV_ENCODE_API_FUNCTION_LIST *);

/* Test a FULL 512 x 2048 EXL3 MCG GEMV (1,048,576 MACs!) executed 100% on 1080p NVENC MEOnly!
   Layout: K = 2048 = 16 groups of 128 elements (8 blocks of 4x4 = 128 elements per MB!).
   WHOA! Look how clean 128 elements/MB is:
   - Each 16x16 MB has 8 data 4x4 blocks (= 128 weights, EXACTLY 1 EXL3 Hadamard-128 chunk!) + 8 pilot 4x4 blocks!
   - 512 rows x 16 chunks of 128 = 8,192 MBs!
   - Wait: with 2 pilot blocks (14 data blocks = 224 weights/MB) or 4 pilot blocks (12 data blocks = 192 weights/MB)
     or 1 pilot block (15 data blocks = 240 weights/MB), 512 x 2048 = 1,048,576 weights fits in:
       * 128/MB (8 pilots): 8,192 MBs (1.02 frames)
       * 192/MB (4 pilots): 5,462 MBs (0.68 frames -> fits in 1 frame with room for 2578 more MBs!)
       * 224/MB (2 pilots): 4,682 MBs (0.58 frames)
       * 240/MB (1 pilot):  4,370 MBs (0.54 frames)
   Let's test pilots=1,2,4,8 with c_scale=7 and EXL3 MCG weights quantized to |what| <= 112 (6-bit pixel space, ~7-bit Hadamard space)! */

int main(void) {
    /* First measure exact MCG codebook range across all 65,536 states */
    float mcg_min = 1e9f, mcg_max = -1e9f;
    double mcg_sq = 0.0;
    for (int s = 0; s < 65536; s++) {
        float v = exl3_mcg_decode((uint16_t)s);
        if (v < mcg_min) mcg_min = v;
        if (v > mcg_max) mcg_max = v;
        mcg_sq += (double)v * (double)v;
    }
    printf("MCG codebook [65536 states]: min=%.4f max=%.4f rms=%.4f\n",
           mcg_min, mcg_max, sqrt(mcg_sq / 65536.0));

    void *libcuda = dlopen("libcuda.so.1", RTLD_LAZY);
    void *libnvenc = dlopen("libnvidia-encode.so.1", RTLD_LAZY);
    p_cuInit fn_cuInit = (p_cuInit)dlsym(libcuda, "cuInit");
    p_cuDeviceGet fn_cuDeviceGet = (p_cuDeviceGet)dlsym(libcuda, "cuDeviceGet");
    p_cuCtxCreate_v2 fn_cuCtxCreate = (p_cuCtxCreate_v2)dlsym(libcuda, "cuCtxCreate_v2");
    p_cuCtxDestroy_v2 fn_cuCtxDestroy = (p_cuCtxDestroy_v2)dlsym(libcuda, "cuCtxDestroy_v2");
    p_cuMemAllocPitch_v2 fn_cuMemAllocPitch = (p_cuMemAllocPitch_v2)dlsym(libcuda, "cuMemAllocPitch_v2");
    p_cuMemAlloc_v2 fn_cuMemAlloc = (p_cuMemAlloc_v2)dlsym(libcuda, "cuMemAlloc_v2");
    p_cuMemFree_v2 fn_cuMemFree = (p_cuMemFree_v2)dlsym(libcuda, "cuMemFree_v2");
    p_cuMemcpy2D_v2 fn_cuMemcpy2D = (p_cuMemcpy2D_v2)dlsym(libcuda, "cuMemcpy2D_v2");
    p_cuMemcpyDtoH_v2 fn_cuMemcpyDtoH = (p_cuMemcpyDtoH_v2)dlsym(libcuda, "cuMemcpyDtoH_v2");
    p_cuCtxSynchronize fn_cuCtxSynchronize = (p_cuCtxSynchronize)dlsym(libcuda, "cuCtxSynchronize");
    p_NvEncodeAPICreateInstance fn_nvencCreate = (p_NvEncodeAPICreateInstance)dlsym(libnvenc, "NvEncodeAPICreateInstance");

    fn_cuInit(0);
    CUdevice dev = 0; CUcontext ctx = NULL;
    fn_cuDeviceGet(&dev, 0);
    fn_cuCtxCreate(&ctx, 0, dev);

    NV_ENCODE_API_FUNCTION_LIST nv = {0};
    nv.version = NV_ENCODE_API_FUNCTION_LIST_VER;
    fn_nvencCreate(&nv);

    const uint32_t W = 1920, H = 1080, MBW = 120, FULL_MBH = 67, NMBS = MBW * 68, FULL_NMBS = MBW * FULL_MBH;

    NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS sess = {0};
    sess.version = NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER;
    sess.deviceType = NV_ENC_DEVICE_TYPE_CUDA;
    sess.device = ctx;
    sess.apiVersion = NVENCAPI_VERSION;
    void *enc = NULL;
    nv.nvEncOpenEncodeSessionEx(&sess, &enc);

    NV_ENC_CONFIG cfg = {0};
    cfg.version = NV_ENC_CONFIG_VER;
    cfg.encodeCodecConfig.h264MeOnlyConfig.disablePartition8x16 = 1;
    cfg.encodeCodecConfig.h264MeOnlyConfig.disablePartition16x8 = 1;
    cfg.encodeCodecConfig.h264MeOnlyConfig.disablePartition8x8  = 1;
    cfg.encodeCodecConfig.h264MeOnlyConfig.disableIntraSearch   = 1;

    NV_ENC_INITIALIZE_PARAMS ip = {0};
    ip.version = NV_ENC_INITIALIZE_PARAMS_VER;
    ip.encodeGUID = NV_ENC_CODEC_H264_GUID;
    ip.presetGUID = NV_ENC_PRESET_P1_GUID;
    ip.encodeWidth = W; ip.encodeHeight = H;
    ip.darWidth = W; ip.darHeight = H;
    ip.frameRateNum = 60; ip.frameRateDen = 1;
    ip.enablePTD = 0;
    ip.enableMEOnlyMode = 1;
    ip.enableOutputInVidmem = 1;
    ip.encodeConfig = &cfg;
    nv.nvEncInitializeEncoder(enc, &ip);

    CUdeviceptr d_ref = 0, d_inp = 0, d_mv = 0;
    size_t pitch_ref = 0, pitch_inp = 0;
    fn_cuMemAllocPitch(&d_ref, &pitch_ref, W, H * 3 / 2, 16);
    fn_cuMemAllocPitch(&d_inp, &pitch_inp, W, H * 3 / 2, 16);
    fn_cuMemAlloc(&d_mv, 524288);

    NV_ENC_REGISTER_RESOURCE rr_ref = {0}, rr_inp = {0}, rr_mv = {0};
    rr_ref.version = NV_ENC_REGISTER_RESOURCE_VER;
    rr_ref.resourceType = NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR;
    rr_ref.width = W; rr_ref.height = H; rr_ref.pitch = (uint32_t)pitch_ref;
    rr_ref.resourceToRegister = (void *)d_ref;
    rr_ref.bufferFormat = NV_ENC_BUFFER_FORMAT_NV12;
    rr_ref.bufferUsage = NV_ENC_INPUT_IMAGE;
    nv.nvEncRegisterResource(enc, &rr_ref);

    rr_inp = rr_ref; rr_inp.pitch = (uint32_t)pitch_inp; rr_inp.resourceToRegister = (void *)d_inp; rr_inp.registeredResource = NULL;
    nv.nvEncRegisterResource(enc, &rr_inp);

    rr_mv.version = NV_ENC_REGISTER_RESOURCE_VER;
    rr_mv.resourceType = NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR;
    rr_mv.width = 524288; rr_mv.height = 1; rr_mv.pitch = 524288;
    rr_mv.resourceToRegister = (void *)d_mv;
    rr_mv.bufferFormat = NV_ENC_BUFFER_FORMAT_U8;
    rr_mv.bufferUsage = NV_ENC_OUTPUT_MOTION_VECTOR;
    nv.nvEncRegisterResource(enc, &rr_mv);

    NV_ENC_MAP_INPUT_RESOURCE mr_ref = {0}, mr_inp = {0}, mr_mv = {0};
    mr_ref.version = NV_ENC_MAP_INPUT_RESOURCE_VER; mr_ref.registeredResource = rr_ref.registeredResource;
    mr_inp.version = NV_ENC_MAP_INPUT_RESOURCE_VER; mr_inp.registeredResource = rr_inp.registeredResource;
    mr_mv.version  = NV_ENC_MAP_INPUT_RESOURCE_VER; mr_mv.registeredResource  = rr_mv.registeredResource;
    nv.nvEncMapInputResource(enc, &mr_ref);
    nv.nvEncMapInputResource(enc, &mr_inp);
    nv.nvEncMapInputResource(enc, &mr_mv);

    uint8_t *h_ref = calloc(1, (size_t)W * H * 3 / 2);
    uint8_t *h_inp = calloc(1, (size_t)W * H * 3 / 2);
    NV_ENC_H264_MV_DATA *h_mv = calloc(NMBS, sizeof(NV_ENC_H264_MV_DATA));

    /* Test 1: Maximum density sweep (pilots = 1, 2, 3, 4) with c_scale = 7 and real MCG weights scaled to max |what| <= 112 */
    int pilot_list[] = {1, 2, 3, 4};
    for (int pi = 0; pi < 4; pi++) {
        int npilots = pilot_list[pi];
        int ndata = 16 - npilots;
        int c_scale = 7;
        memset(h_ref, 128, (size_t)W * H * 3 / 2);
        memset(h_inp, 128, (size_t)W * H * 3 / 2);
        int64_t *exp_dot = calloc(FULL_NMBS, sizeof(int64_t));
        uint32_t rng = 0x12345678u + (uint32_t)pi;

        for (uint32_t mby = 0; mby < FULL_MBH; mby++) {
            for (uint32_t mbx = 0; mbx < MBW; mbx++) {
                uint32_t mb = mby * MBW + mbx;
                int64_t dot_mb = 0;
                for (int b = 0; b < 16; b++) {
                    int by = (b / 4) * 4, bx = (b % 4) * 4;
                    int is_pilot = 0;
                    if (npilots == 1) is_pilot = (b == 0);
                    else if (npilots == 2) is_pilot = (b == 0 || b == 15);
                    else if (npilots == 3) is_pilot = (b == 0 || b == 5 || b == 15);
                    else if (npilots == 4) is_pilot = (b == 0 || b == 3 || b == 12 || b == 15);

                    if (is_pilot) {
                        for (int y = 0; y < 4; y++)
                            for (int x = 0; x < 4; x++) {
                                uint8_t p = (xorshift32(&rng) & 1) ? 255 : 0;
                                size_t off = (size_t)(mby * 16 + by + y) * W + (mbx * 16 + bx + x);
                                h_ref[off] = p; h_inp[off] = p;
                            }
                    } else {
                        /* Real EXL3 MCG weights! */
                        float wf[4][4], wht_f[4][4];
                        for (int y = 0; y < 4; y++)
                            for (int x = 0; x < 4; x++)
                                wf[y][x] = exl3_mcg_decode((uint16_t)(xorshift32(&rng) & 0xffffu));
                        /* Scale wf into integer pixels W_q such that |wht4x4(W_q)| <= 112 */
                        /* Compute exact max |wht4x4_f(wf)| */
                        wht4x4_f(wf, wht_f);
                        float amax = 1e-6f;
                        for (int y = 0; y < 4; y++)
                            for (int x = 0; x < 4; x++)
                                if (fabsf(wht_f[y][x]) > amax) amax = fabsf(wht_f[y][x]);
                        /* Scale so max |what| <= 104 (headroom for rounding) */
                        float sc = 104.0f / amax;
                        int wq[4][4], what[4][4], s[4][4], bs[4][4];
                        for (;;) {
                            int ok = 1;
                            for (int y = 0; y < 4; y++)
                                for (int x = 0; x < 4; x++) {
                                    int v = (int)lrintf(wf[y][x] * sc);
                                    if (v < -120) v = -120;
                                    if (v > 120) v = 120;
                                    wq[y][x] = v;
                                }
                            wht4x4(wq, what);
                            for (int y = 0; y < 4; y++)
                                for (int x = 0; x < 4; x++)
                                    if (what[y][x] < -112 || what[y][x] > 112) ok = 0;
                            if (ok) break;
                            sc *= 0.9f;
                        }
                        for (int y = 0; y < 4; y++)
                            for (int x = 0; x < 4; x++)
                                s[y][x] = (xorshift32(&rng) & 1) ? 1 : -1;
                        wht4x4(s, bs);
                        for (int y = 0; y < 4; y++)
                            for (int x = 0; x < 4; x++) {
                                size_t off = (size_t)(mby * 16 + by + y) * W + (mbx * 16 + bx + x);
                                h_ref[off] = (uint8_t)(128 + wq[y][x]);
                                h_inp[off] = (uint8_t)(128 + c_scale * bs[y][x]);
                                dot_mb += (int64_t)what[y][x] * (int64_t)s[y][x];
                            }
                    }
                }
                exp_dot[mb] = dot_mb;
            }
        }

        CUDA_MEMCPY2D cp = {0};
        cp.srcMemoryType = CU_MEMORYTYPE_HOST; cp.dstMemoryType = CU_MEMORYTYPE_DEVICE;
        cp.srcPitch = W; cp.WidthInBytes = W; cp.Height = H * 3 / 2;
        cp.srcHost = h_ref; cp.dstDevice = d_ref; cp.dstPitch = pitch_ref; fn_cuMemcpy2D(&cp);
        cp.srcHost = h_inp; cp.dstDevice = d_inp; cp.dstPitch = pitch_inp; fn_cuMemcpy2D(&cp);

        NV_ENC_MEONLY_PARAMS me = {0};
        me.version = NV_ENC_MEONLY_PARAMS_VER;
        me.inputWidth = W; me.inputHeight = H;
        me.inputBuffer = mr_inp.mappedResource; me.referenceFrame = mr_ref.mappedResource;
        me.mvBuffer = mr_mv.mappedResource; me.bufferFmt = NV_ENC_BUFFER_FORMAT_NV12;

        nv.nvEncRunMotionEstimationOnly(enc, &me);
        fn_cuCtxSynchronize();
        fn_cuMemcpyDtoH(h_mv, d_mv, (size_t)NMBS * sizeof(NV_ENC_H264_MV_DATA));

        int mv0 = 0, exact = 0;
        int64_t max_err = 0;
        int64_t base = (int64_t)ndata * 128 * c_scale;
        for (uint32_t mb = 0; mb < FULL_NMBS; mb++) {
            if (h_mv[mb].mv[0].mvx == 0 && h_mv[mb].mv[0].mvy == 0) mv0++;
            int64_t got = 2 * (base - (int64_t)h_mv[mb].mbCost);
            int64_t err = llabs(got - exp_dot[mb]);
            if (err == 0) exact++;
            if (err > max_err) max_err = err;
        }
        printf("MCG c=7 pilots=%d (%3d MACs/MB, %7u MACs/frame): mv0=%u/%u exact=%u/%u max_err=%lld\n",
               npilots, ndata * 16, (unsigned)(FULL_NMBS * ndata * 16), mv0, FULL_NMBS, exact, FULL_NMBS, (long long)max_err);
        free(exp_dot);
    }

    /* Test 2: REAL 512 x 2048 EXL3 MCG GEMV (FP32 reference vs 1080p NVENC MEOnly @ B=4,6,8 activation bit-planes)!
       Each 16x16 MB computes 128 elements (8 blocks of 4x4 = 128 = exact EXL3 Hadamard block; Wait: with pilots=4 we can do 192 or 128;
       let's use pilots=4, 12 data blocks? Even cleaner: 256 elements = 16 blocks -> with pilots=2, 14 blocks = 224 elements,
       or 128 elements/MB (8 data + 8 pilots -> 512*16 = 8192 MBs -> 2 passes of 4096 MBs, OR 256 rows per frame = 4096 MBs? Wait:
       with pilots=2, 14 data blocks = 224 -> ceil(2048/224)=10 MBs/row -> 5120 MBs fits in ONE 1080p frame!!
       Even cleaner power-of-2: 128 elements/MB (8 data blocks, 8 pilots) -> 512*16 = 8192 MBs -> or 192 elements/MB (12 data, 4 pilots) -> 11 MBs/row = 5632 MBs!
       Wait: with 256 = 2 x 128: if pilots=4 -> 12 data blocks -> 12*16=192 -> 512*11=5632 MBs (1 frame!).
       Let's test 128-element uniform-scale per-MB (8 data blocks, 8 pilots, or 16 chunks of 128 -> 256 rows/frame, 2 frames for 512x2048,
       OR 192/MB = 5632 MBs = 1 frame!). Let's test 192/MB (pilots=4, c=7) with ONE shared scale per MB (192 weights) -> ONLY 1 scale float per MB! */
    const int N = 512, K = 2048;
    float *Wmat = malloc((size_t)N * K * sizeof(float));
    float *xvec = malloc((size_t)K * sizeof(float));
    float *yref = calloc((size_t)N, sizeof(float));
    uint32_t rng = 0xCAFEBABEu;
    for (int i = 0; i < N * K; i++) Wmat[i] = exl3_mcg_decode((uint16_t)(xorshift32(&rng) & 0xffffu));
    /* Gaussian-like activations */
    for (int k = 0; k < K; k++) {
        float u = 0.0f;
        for (int t = 0; t < 6; t++) u += (float)(xorshift32(&rng) & 0xffffu) / 65535.0f - 0.5f;
        xvec[k] = u;
    }
    for (int r = 0; r < N; r++) {
        double s = 0.0;
        for (int k = 0; k < K; k++) s += (double)Wmat[(size_t)r * K + k] * (double)xvec[k];
        yref[r] = (float)s;
    }

    /* Notice the Parseval trick!
       NVENC computes <H4 * W_q * H4^T, s> = <W_q, H4 * s * H4^T>!
       We want <W_orig, x>!
       Write W_orig (per 4x4 block) = H4 * W_pix * H4^T / 16 => W_pix = H4 * W_orig * H4^T / 16!
       Then H4 * W_pix * H4^T == W_orig!!
       SO: quantize W_pix = round(sc * H4 * W_orig * H4^T / 16) so that |wht4x4(W_pix)| <= 112 (equivalently |W_orig * sc| <= 112)!
       AND x is directly bit-planed in ORIGINAL coordinates (s = bipolar bits of x)!!
       WAIT A SECOND! Check that!
       If W_pix = round(sc * W_orig_in_H4_basis / 16), then wht4x4(W_pix) approximates sc * W_orig directly!
       Let's verify BOTH:
       (a) Direct basis: W_pix = round(sc_w * W_orig), and x_hat = wht4x4(x) is bit-planed!
           Because <wht4x4(W_pix), x_hat> = <H4 W_pix H4, H4 x H4> = 16 * <W_pix, x>!!
       WAIT A SECOND!! THAT'S EVEN BETTER!!
       Look at that:
         <wht4x4(W_pix), wht4x4(x)> = 16 * <W_pix, x>!!
       NO rounding of W_pix through inverse H4! W_pix is JUST round(sc_w * W_orig) directly!!
       And we simply apply 4x4 WHT to the tiny input vector x (2048 floats!) ONCE before bit-planing x_hat! */

    const int ndata = 12, BMB = ndata * 16; /* 192 weights/MB */
    const int mbs_per_row = (K + BMB - 1) / BMB; /* 11 MBs/row -> 512*11 = 5632 MBs <= 8040 (1 single 1080p frame!) */
    const int total_mbs = N * mbs_per_row;
    const int c_scale = 7;

    float *mb_wscale = calloc((size_t)total_mbs, sizeof(float));
    int64_t *mb_what_sum = calloc((size_t)total_mbs, sizeof(int64_t)); /* sum of what[u][v] for bipolar offset */

    memset(h_ref, 128, (size_t)W * H * 3 / 2);
    /* Pre-fill deterministic pilots & quantized weights in h_ref ONCE! */
    for (int r = 0; r < N; r++) {
        for (int g = 0; g < mbs_per_row; g++) {
            int mb = r * mbs_per_row + g;
            int mby = mb / (int)MBW, mbx = mb % (int)MBW;
            /* Find max |wht4x4(W_orig)| across all 12 data blocks in this MB */
            float max_what = 1e-6f;
            int db_idx = 0;
            for (int b = 0; b < 16; b++) {
                if (b == 0 || b == 3 || b == 12 || b == 15) continue;
                float wf[4][4] = {{0}}, wh[4][4];
                int k0 = g * BMB + db_idx * 16;
                for (int y = 0; y < 4; y++)
                    for (int x = 0; x < 4; x++) {
                        int k = k0 + y * 4 + x;
                        wf[y][x] = (k < K) ? Wmat[(size_t)r * K + k] : 0.0f;
                    }
                wht4x4_f(wf, wh);
                for (int y = 0; y < 4; y++)
                    for (int x = 0; x < 4; x++)
                        if (fabsf(wh[y][x]) > max_what) max_what = fabsf(wh[y][x]);
                db_idx++;
            }
            float sc = 104.0f / max_what;
            int64_t wsum = 0;
            for (;;) {
                int ok = 1;
                wsum = 0;
                db_idx = 0;
                for (int b = 0; b < 16 && ok; b++) {
                    int by = (b / 4) * 4, bx = (b % 4) * 4;
                    if (b == 0 || b == 3 || b == 12 || b == 15) {
                        uint32_t prng = 0x9E3779B9u ^ ((uint32_t)mb * 2654435761u) ^ ((uint32_t)b * 40503u);
                        for (int y = 0; y < 4; y++)
                            for (int x = 0; x < 4; x++)
                                h_ref[(size_t)(mby * 16 + by + y) * W + (mbx * 16 + bx + x)] = (xorshift32(&prng) & 1) ? 255 : 0;
                        continue;
                    }
                    int wq[4][4] = {{0}}, what[4][4];
                    int k0 = g * BMB + db_idx * 16;
                    for (int y = 0; y < 4; y++)
                        for (int x = 0; x < 4; x++) {
                            int k = k0 + y * 4 + x;
                            int v = (k < K) ? (int)lrintf(Wmat[(size_t)r * K + k] * sc) : 0;
                            if (v < -120 || v > 120) ok = 0;
                            wq[y][x] = v;
                        }
                    wht4x4(wq, what);
                    for (int y = 0; y < 4; y++)
                        for (int x = 0; x < 4; x++) {
                            if (what[y][x] < -112 || what[y][x] > 112) ok = 0;
                            wsum += what[y][x];
                            h_ref[(size_t)(mby * 16 + by + y) * W + (mbx * 16 + bx + x)] = (uint8_t)(128 + wq[y][x]);
                        }
                    db_idx++;
                }
                if (ok) break;
                sc *= 0.9f;
            }
            mb_wscale[mb] = sc;
            mb_what_sum[mb] = wsum;
        }
    }

    CUDA_MEMCPY2D cp = {0};
    cp.srcMemoryType = CU_MEMORYTYPE_HOST; cp.dstMemoryType = CU_MEMORYTYPE_DEVICE;
    cp.srcPitch = W; cp.WidthInBytes = W; cp.Height = H * 3 / 2;
    cp.srcHost = h_ref; cp.dstDevice = d_ref; cp.dstPitch = pitch_ref; fn_cuMemcpy2D(&cp);

    /* Transform xvec by 4x4 WHT in groups of 16 -> xhat[0..K_pad-1] */
    int Kpad = mbs_per_row * BMB;
    float *xhat = calloc((size_t)Kpad, sizeof(float));
    float max_xhat = 1e-6f;
    for (int k0 = 0; k0 < Kpad; k0 += 16) {
        float xf[4][4] = {{0}}, xh[4][4];
        for (int y = 0; y < 4; y++)
            for (int x = 0; x < 4; x++)
                xf[y][x] = (k0 + y * 4 + x < K) ? xvec[k0 + y * 4 + x] : 0.0f;
        wht4x4_f(xf, xh);
        for (int y = 0; y < 4; y++)
            for (int x = 0; x < 4; x++) {
                float v = xh[y][x];
                xhat[k0 + y * 4 + x] = v;
                if (fabsf(v) > max_xhat) max_xhat = fabsf(v);
            }
    }

    /* Sweep activation bit-planes B = 4, 6, 8 */
    int bplanes[] = {4, 6, 8};
    for (int bi = 0; bi < 3; bi++) {
        int B = bplanes[bi];
        int qmax = (1 << (B - 1)) - 1; /* e.g., B=6 -> [-31, 31], u = xq + 2^(B-1) in [0, 2^B - 1] */
        int bias = 1 << (B - 1);
        float xsc = (float)qmax / max_xhat;
        int *uhat = calloc((size_t)Kpad, sizeof(int));
        for (int k = 0; k < Kpad; k++) {
            int q = (int)lrintf(xhat[k] * xsc);
            if (q < -qmax) q = -qmax;
            if (q > qmax) q = qmax;
            uhat[k] = q + bias; /* unsigned in [1 .. 2^B - 1] */
        }

        /* Identity: u = sum_{p=0}^{B-1} 2^p * b_p, where b_p = (s_p + 1)/2
           => q = u - bias = -0.5 + 0.5 * sum_{p=0}^{B-1} 2^p * s_p  (since sum_{p=0}^{B-1} 2^p / 2 = (2^B - 1)/2 = bias - 0.5)
           => <what, q> = -0.5 * sum(what) + 0.5 * sum_{p=0}^{B-1} 2^p * <what, s_p> */
        double *mb_acc = calloc((size_t)total_mbs, sizeof(double));
        for (int mb = 0; mb < total_mbs; mb++) mb_acc[mb] = -0.5 * (double)mb_what_sum[mb];

        int total_mv_nonzero = 0;
        for (int p = 0; p < B; p++) {
            memset(h_inp, 128, (size_t)W * H * 3 / 2);
            for (int r = 0; r < N; r++) {
                for (int g = 0; g < mbs_per_row; g++) {
                    int mb = r * mbs_per_row + g;
                    int mby = mb / (int)MBW, mbx = mb % (int)MBW;
                    int db_idx = 0;
                    for (int b = 0; b < 16; b++) {
                        int by = (b / 4) * 4, bx = (b % 4) * 4;
                        if (b == 0 || b == 3 || b == 12 || b == 15) {
                            uint32_t prng = 0x9E3779B9u ^ ((uint32_t)mb * 2654435761u) ^ ((uint32_t)b * 40503u);
                            for (int y = 0; y < 4; y++)
                                for (int x = 0; x < 4; x++)
                                    h_inp[(size_t)(mby * 16 + by + y) * W + (mbx * 16 + bx + x)] = (xorshift32(&prng) & 1) ? 255 : 0;
                            continue;
                        }
                        int s[4][4], bs[4][4];
                        int k0 = g * BMB + db_idx * 16;
                        for (int y = 0; y < 4; y++)
                            for (int x = 0; x < 4; x++)
                                s[y][x] = ((uhat[k0 + y * 4 + x] >> p) & 1) ? 1 : -1;
                        wht4x4(s, bs);
                        for (int y = 0; y < 4; y++)
                            for (int x = 0; x < 4; x++)
                                h_inp[(size_t)(mby * 16 + by + y) * W + (mbx * 16 + bx + x)] = (uint8_t)(128 + c_scale * bs[y][x]);
                        db_idx++;
                    }
                }
            }

            cp.srcHost = h_inp; cp.dstDevice = d_inp; cp.dstPitch = pitch_inp; fn_cuMemcpy2D(&cp);
            NV_ENC_MEONLY_PARAMS me = {0};
            me.version = NV_ENC_MEONLY_PARAMS_VER;
            me.inputWidth = W; me.inputHeight = H;
            me.inputBuffer = mr_inp.mappedResource; me.referenceFrame = mr_ref.mappedResource;
            me.mvBuffer = mr_mv.mappedResource; me.bufferFmt = NV_ENC_BUFFER_FORMAT_NV12;
            nv.nvEncRunMotionEstimationOnly(enc, &me);
            fn_cuCtxSynchronize();
            fn_cuMemcpyDtoH(h_mv, d_mv, (size_t)NMBS * sizeof(NV_ENC_H264_MV_DATA));

            int64_t base = (int64_t)ndata * 128 * c_scale;
            double wt = 0.5 * (double)(1 << p);
            for (int mb = 0; mb < total_mbs; mb++) {
                if (h_mv[mb].mv[0].mvx != 0 || h_mv[mb].mv[0].mvy != 0) total_mv_nonzero++;
                int64_t dot_p = 2 * (base - (int64_t)h_mv[mb].mbCost);
                mb_acc[mb] += wt * (double)dot_p;
            }
        }

        /* Reconstruct y_hw[r] = sum_g mb_acc[r*mbs_per_row + g] / (16.0 * mb_wscale * xsc) */
        double dot_ry = 0.0, norm_r = 0.0, norm_y = 0.0, err_sq = 0.0;
        for (int r = 0; r < N; r++) {
            double yr = 0.0;
            for (int g = 0; g < mbs_per_row; g++) {
                int mb = r * mbs_per_row + g;
                yr += mb_acc[mb] / (16.0 * (double)mb_wscale[mb] * (double)xsc);
            }
            double e = yr - (double)yref[r];
            dot_ry += (double)yref[r] * yr;
            norm_r += (double)yref[r] * (double)yref[r];
            norm_y += yr * yr;
            err_sq += e * e;
        }
        double cos_sim = dot_ry / (sqrt(norm_r) * sqrt(norm_y));
        double rel_l2 = sqrt(err_sq / norm_r);
        double sqnr_db = 10.0 * log10(norm_r / err_sq);
        printf("512x2048 EXL3-MCG GEMV on 1080p NVENC (B=%d bit-planes, %d frames, mv_err=%d): cos=%.6f rel_L2=%.5f SQNR=%.2f dB\n",
               B, B, total_mv_nonzero, cos_sim, rel_l2, sqnr_db);
        free(uhat); free(mb_acc);
    }

    nv.nvEncUnmapInputResource(enc, mr_mv.mappedResource);
    nv.nvEncUnmapInputResource(enc, mr_ref.mappedResource);
    nv.nvEncUnmapInputResource(enc, mr_inp.mappedResource);
    nv.nvEncUnregisterResource(enc, rr_mv.registeredResource);
    nv.nvEncUnregisterResource(enc, rr_ref.registeredResource);
    nv.nvEncUnregisterResource(enc, rr_inp.registeredResource);
    nv.nvEncDestroyEncoder(enc);
    fn_cuMemFree(d_mv); fn_cuMemFree(d_ref); fn_cuMemFree(d_inp);
    free(h_ref); free(h_inp); free(h_mv); free(Wmat); free(xvec); free(yref); free(mb_wscale); free(mb_what_sum); free(xhat);
    fn_cuCtxDestroy(ctx);
    return 0;
}
