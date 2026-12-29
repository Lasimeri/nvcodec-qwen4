#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <dlfcn.h>

#include "ffnvcodec/dynlink_cuda.h"
#include "ffnvcodec/nvEncodeAPI.h"

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* 4x4 Walsh-Hadamard transform: H4 = [[1,1,1,1],[1,1,-1,-1],[1,-1,-1,1],[1,-1,1,-1]] (same as x264/H264 SATD) */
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

/* Note: H4^T != H4 for row ordering [1,1,1,1; 1,1,-1,-1; 1,-1,-1,1; 1,-1,1,-1]?
   Let's check:
   row 0: + + + +  (a0+a1 = x0+x1+x2+x3)
   row 1: + + - -  (a2+a3 = x0+x1-x2-x3)
   row 2: + - - +  (a0-a1 = x0-x1-x2+x3)
   row 3: + - + -  (a3-a2 = x0-x1+x2-x3)
   Check symmetry!
   M[0] = ( 1, 1, 1, 1)
   M[1] = ( 1, 1,-1,-1)
   M[2] = ( 1,-1,-1, 1)
   M[3] = ( 1,-1, 1,-1)
   M is symmetric (M^T == M) and M*M = 4*I! Let's verify M*M in main() as internal control! */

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

static uint32_t xorshift32(uint32_t *st) {
    uint32_t x = *st;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    return (*st = x);
}

int main(void) {
    /* Control check: verify wht4x4(wht4x4(X)) == 16 * X */
    {
        int x[4][4], y[4][4], z[4][4];
        for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) x[i][j] = i * 4 + j - 7;
        wht4x4(x, y); wht4x4(y, z);
        for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) {
            if (z[i][j] != 16 * x[i][j]) { fprintf(stderr, "wht4x4 self-check FAILED!\n"); return 1; }
        }
        printf("[CONTROL] wht4x4(wht4x4(X)) == 16*X verified exact.\n");
    }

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

    NV_ENCODE_API_FUNCTION_LIST nv;
    memset(&nv, 0, sizeof(nv));
    nv.version = NV_ENCODE_API_FUNCTION_LIST_VER;
    fn_nvencCreate(&nv);

    const uint32_t W = 1920, H = 1080;
    const uint32_t MBW = 120, MBH = 68, NMBS = MBW * MBH; /* 8160 */

    /* Prepare 1080p ref & inp frames:
       In each 16x16 MB (16 blocks of 4x4):
       - Use pilot blocks (test with 2 pilot blocks at (0,0) and (3,3), or 4 corners = 12 data blocks, let's test 2 pilots = 14 data blocks = 224 weights/MB!)
       - Wait: let's test BOTH 2 pilot blocks (14 data blocks = 224 MACs/MB) and 4 pilot blocks (12 data blocks = 192 MACs/MB) to find minimum pilots for 100.00% mv=(0,0)!
       Wait: note that 1080 = 67*16 + 8, so row 67 only has y=0..7 valid! Let's check MB rows 0..66 (67*120 = 8040 full MBs) and row 67 separately! */

    uint8_t *h_ref = calloc(1, (size_t)W * H * 3 / 2);
    uint8_t *h_inp = calloc(1, (size_t)W * H * 3 / 2);
    int64_t *expected_dot = calloc(NMBS, sizeof(int64_t));

    CUdeviceptr d_ref = 0, d_inp = 0;
    size_t pitch_ref = 0, pitch_inp = 0;
    fn_cuMemAllocPitch(&d_ref, &pitch_ref, W, H * 3 / 2, 16);
    fn_cuMemAllocPitch(&d_inp, &pitch_inp, W, H * 3 / 2, 16);

    NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS sess;
    memset(&sess, 0, sizeof(sess));
    sess.version = NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER;
    sess.deviceType = NV_ENC_DEVICE_TYPE_CUDA;
    sess.device = ctx;
    sess.apiVersion = NVENCAPI_VERSION;
    void *enc = NULL;
    nv.nvEncOpenEncodeSessionEx(&sess, &enc);

    NV_ENC_CONFIG cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.version = NV_ENC_CONFIG_VER;
    cfg.encodeCodecConfig.h264MeOnlyConfig.disablePartition8x16 = 1;
    cfg.encodeCodecConfig.h264MeOnlyConfig.disablePartition16x8 = 1;
    cfg.encodeCodecConfig.h264MeOnlyConfig.disablePartition8x8  = 1;
    cfg.encodeCodecConfig.h264MeOnlyConfig.disableIntraSearch   = 1;

    NV_ENC_INITIALIZE_PARAMS ip;
    memset(&ip, 0, sizeof(ip));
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

    NVENCSTATUS st = nv.nvEncInitializeEncoder(enc, &ip);
    printf("Init MEOnly vidmem=1 rc=%d\n", (int)st); fflush(stdout);
    if (st != NV_ENC_SUCCESS) {
        fprintf(stderr, "err=%s\n", nv.nvEncGetLastErrorString(enc));
        return 2;
    }

    size_t mv_bytes = (size_t)NMBS * sizeof(NV_ENC_H264_MV_DATA);
    /* Allocate generously (512 KiB as observed in driver) */
    size_t mv_alloc = 524288;
    CUdeviceptr d_mv = 0;
    fn_cuMemAlloc(&d_mv, mv_alloc);

    NV_ENC_REGISTER_RESOURCE rr_ref, rr_inp, rr_mv;
    memset(&rr_ref, 0, sizeof(rr_ref));
    rr_ref.version = NV_ENC_REGISTER_RESOURCE_VER;
    rr_ref.resourceType = NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR;
    rr_ref.width = W; rr_ref.height = H; rr_ref.pitch = (uint32_t)pitch_ref;
    rr_ref.resourceToRegister = (void *)d_ref;
    rr_ref.bufferFormat = NV_ENC_BUFFER_FORMAT_NV12;
    rr_ref.bufferUsage = NV_ENC_INPUT_IMAGE;
    st = nv.nvEncRegisterResource(enc, &rr_ref);
    if (st != NV_ENC_SUCCESS) { fprintf(stderr, "reg ref rc=%d\n", (int)st); return 3; }

    rr_inp = rr_ref;
    rr_inp.pitch = (uint32_t)pitch_inp;
    rr_inp.resourceToRegister = (void *)d_inp;
    rr_inp.registeredResource = NULL;
    st = nv.nvEncRegisterResource(enc, &rr_inp);
    if (st != NV_ENC_SUCCESS) { fprintf(stderr, "reg inp rc=%d\n", (int)st); return 4; }

    memset(&rr_mv, 0, sizeof(rr_mv));
    rr_mv.version = NV_ENC_REGISTER_RESOURCE_VER;
    rr_mv.resourceType = NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR;
    rr_mv.width = (uint32_t)mv_alloc;
    rr_mv.height = 1;
    rr_mv.pitch = (uint32_t)mv_alloc;
    rr_mv.resourceToRegister = (void *)d_mv;
    rr_mv.bufferFormat = NV_ENC_BUFFER_FORMAT_U8;
    rr_mv.bufferUsage = NV_ENC_OUTPUT_MOTION_VECTOR;
    st = nv.nvEncRegisterResource(enc, &rr_mv);
    printf("reg mv vidmem rc=%d (bytes=%zu)\n", (int)st, mv_bytes); fflush(stdout);
    if (st != NV_ENC_SUCCESS) { fprintf(stderr, "reg mv err=%s\n", nv.nvEncGetLastErrorString(enc)); return 5; }

    NV_ENC_MAP_INPUT_RESOURCE mr_ref = {0}, mr_inp = {0}, mr_mv = {0};
    mr_ref.version = NV_ENC_MAP_INPUT_RESOURCE_VER; mr_ref.registeredResource = rr_ref.registeredResource;
    mr_inp.version = NV_ENC_MAP_INPUT_RESOURCE_VER; mr_inp.registeredResource = rr_inp.registeredResource;
    mr_mv.version  = NV_ENC_MAP_INPUT_RESOURCE_VER; mr_mv.registeredResource  = rr_mv.registeredResource;
    nv.nvEncMapInputResource(enc, &mr_ref);
    nv.nvEncMapInputResource(enc, &mr_inp);
    nv.nvEncMapInputResource(enc, &mr_mv);

    NV_ENC_H264_MV_DATA *h_mv = calloc(NMBS, sizeof(NV_ENC_H264_MV_DATA));

    /* Sweep amplitude scale c for inp (c=2, 3, 4, 7) and weight amplitude M (w in [-M, +M], so |w_hat| <= 16*M <= 16*c => M <= c)
       and number of pilot 4x4 blocks (npilots = 2, 4, 6) */
    int configs[][3] = {
        /* {npilots, c_scale, w_max} */
        {2, 2, 2},
        {2, 3, 3},
        {4, 3, 3},
        {4, 4, 4},
        {4, 2, 2},
        {6, 3, 3},
        {6, 4, 4},
        {8, 4, 4},
        {8, 7, 7},
    };
    int ncfg = (int)(sizeof(configs) / sizeof(configs[0]));

    for (int ci = 0; ci < ncfg; ci++) {
        int npilots = configs[ci][0];
        int c_scale = configs[ci][1];
        int w_max   = configs[ci][2];
        int ndata   = 16 - npilots;

        memset(h_ref, 128, (size_t)W * H * 3 / 2);
        memset(h_inp, 128, (size_t)W * H * 3 / 2);
        uint32_t rng = 0xDEADBEEFu + (uint32_t)ci;

        /* Only fill full MB rows 0..66 (8040 full 16x16 MBs; row 67 has height 8 in 1080p) */
        const uint32_t FULL_MBH = 67;
        const uint32_t FULL_NMBS = MBW * FULL_MBH; /* 8040 */

        for (uint32_t mby = 0; mby < FULL_MBH; mby++) {
            for (uint32_t mbx = 0; mbx < MBW; mbx++) {
                uint32_t mb = mby * MBW + mbx;
                int64_t dot_mb = 0;
                for (int b = 0; b < 16; b++) {
                    int by = (b / 4) * 4, bx = (b % 4) * 4;
                    int is_pilot = 0;
                    if (npilots == 2) is_pilot = (b == 0 || b == 15);
                    else if (npilots == 4) is_pilot = (b == 0 || b == 3 || b == 12 || b == 15);
                    else if (npilots == 6) is_pilot = (b == 0 || b == 3 || b == 5 || b == 10 || b == 12 || b == 15);
                    else if (npilots == 8) is_pilot = (((b / 4) + (b % 4)) & 1); /* checkerboard of 4x4 blocks! */

                    if (is_pilot) {
                        /* Unique random high-contrast 0/255 pilot identical in ref and inp */
                        for (int y = 0; y < 4; y++) {
                            for (int x = 0; x < 4; x++) {
                                uint8_t p = (xorshift32(&rng) & 1) ? 255 : 0;
                                size_t off = (size_t)(mby * 16 + by + y) * W + (mbx * 16 + bx + x);
                                h_ref[off] = p;
                                h_inp[off] = p;
                            }
                        }
                    } else {
                        int w[4][4], what[4][4], s[4][4], bs[4][4];
                        for (int y = 0; y < 4; y++) {
                            for (int x = 0; x < 4; x++) {
                                w[y][x] = (int)(xorshift32(&rng) % (uint32_t)(2 * w_max + 1)) - w_max;
                                s[y][x] = (xorshift32(&rng) & 1) ? 1 : -1;
                            }
                        }
                        wht4x4(w, what);
                        wht4x4(s, bs); /* H4 * s * H4 in [-16, 16] */
                        for (int y = 0; y < 4; y++) {
                            for (int x = 0; x < 4; x++) {
                                int aref = 128 + w[y][x];
                                int ainp = 128 + c_scale * bs[y][x];
                                size_t off = (size_t)(mby * 16 + by + y) * W + (mbx * 16 + bx + x);
                                h_ref[off] = (uint8_t)aref;
                                h_inp[off] = (uint8_t)ainp;
                                dot_mb += (int64_t)what[y][x] * (int64_t)s[y][x];
                            }
                        }
                    }
                }
                expected_dot[mb] = dot_mb;
            }
        }

        CUDA_MEMCPY2D cp = {0};
        cp.srcMemoryType = CU_MEMORYTYPE_HOST;
        cp.dstMemoryType = CU_MEMORYTYPE_DEVICE;
        cp.srcPitch = W; cp.WidthInBytes = W; cp.Height = H * 3 / 2;
        cp.srcHost = h_ref; cp.dstDevice = d_ref; cp.dstPitch = pitch_ref;
        fn_cuMemcpy2D(&cp);
        cp.srcHost = h_inp; cp.dstDevice = d_inp; cp.dstPitch = pitch_inp;
        fn_cuMemcpy2D(&cp);

        NV_ENC_MEONLY_PARAMS me = {0};
        me.version = NV_ENC_MEONLY_PARAMS_VER;
        me.inputWidth = W; me.inputHeight = H;
        me.inputBuffer = mr_inp.mappedResource;
        me.referenceFrame = mr_ref.mappedResource;
        me.mvBuffer = mr_mv.mappedResource;
        me.bufferFmt = NV_ENC_BUFFER_FORMAT_NV12;

        st = nv.nvEncRunMotionEstimationOnly(enc, &me);
        fn_cuCtxSynchronize();
        fn_cuMemcpyDtoH(h_mv, d_mv, mv_bytes);

        /* Formula: SATD_mb = sum over ndata 4x4 blocks of (16 * 16 * c_scale / 2) - 0.5 * dot_mb
           = ndata * 128 * c_scale - dot_mb / 2
           => dot_mb = 2 * (ndata * 128 * c_scale - hw_mbCost) */
        int mv_zero = 0, exact = 0;
        int64_t max_err = 0;
        int64_t base = (int64_t)ndata * 128 * c_scale;
        for (uint32_t mb = 0; mb < FULL_NMBS; mb++) {
            if (h_mv[mb].mv[0].mvx == 0 && h_mv[mb].mv[0].mvy == 0) mv_zero++;
            int64_t got = 2 * (base - (int64_t)h_mv[mb].mbCost);
            int64_t err = got - expected_dot[mb];
            if (err < 0) err = -err;
            if (err == 0) exact++;
            if (err > max_err) max_err = err;
        }
        printf("cfg[pilots=%d c=%d w=%d ndata=%2d (%3d MACs/MB)]: mv0=%u/%u exact=%u/%u max_err=%lld (rc=%d)\n",
               npilots, c_scale, w_max, ndata, ndata * 16, mv_zero, FULL_NMBS, exact, FULL_NMBS, (long long)max_err, (int)st);
        if (exact < (int)FULL_NMBS) {
            int shown = 0;
            for (uint32_t mb = 0; mb < FULL_NMBS && shown < 3; mb++) {
                int64_t got = 2 * (base - (int64_t)h_mv[mb].mbCost);
                if (got != expected_dot[mb]) {
                    printf("   mismatch mb=%u mv=(%d,%d) mbT=%u part=%u cost=%u got=%lld exp=%lld\n",
                           mb, h_mv[mb].mv[0].mvx, h_mv[mb].mv[0].mvy,
                           h_mv[mb].mbType, h_mv[mb].partitionType, h_mv[mb].mbCost,
                           (long long)got, (long long)expected_dot[mb]);
                    shown++;
                }
            }
        }
        fflush(stdout);
    }

    /* Benchmark 1000 iterations of vidmem=1 1080p NVENC MEOnly! */
    NV_ENC_MEONLY_PARAMS me = {0};
    me.version = NV_ENC_MEONLY_PARAMS_VER;
    me.inputWidth = W; me.inputHeight = H;
    me.inputBuffer = mr_inp.mappedResource;
    me.referenceFrame = mr_ref.mappedResource;
    me.mvBuffer = mr_mv.mappedResource;
    me.bufferFmt = NV_ENC_BUFFER_FORMAT_NV12;

    const int NITER = 1000;
    /* Warmup */
    for (int i = 0; i < 20; i++) nv.nvEncRunMotionEstimationOnly(enc, &me);
    fn_cuCtxSynchronize();

    double t0 = now_sec();
    for (int i = 0; i < NITER; i++) {
        nv.nvEncRunMotionEstimationOnly(enc, &me);
    }
    fn_cuCtxSynchronize();
    double t1 = now_sec();
    double fps = (double)NITER / (t1 - t0);
    printf("\n=== 1080p NVENC MEONLY (vidmem=1, %d iters) ===\n", NITER);
    printf("elapsed=%.4f s  fps=%.2f  ms/frame=%.3f  Gpix/s=%.3f\n",
           t1 - t0, fps, (t1 - t0) * 1000.0 / NITER, fps * W * H / 1e9);

    nv.nvEncUnmapInputResource(enc, mr_mv.mappedResource);
    nv.nvEncUnmapInputResource(enc, mr_ref.mappedResource);
    nv.nvEncUnmapInputResource(enc, mr_inp.mappedResource);
    nv.nvEncUnregisterResource(enc, rr_mv.registeredResource);
    nv.nvEncUnregisterResource(enc, rr_ref.registeredResource);
    nv.nvEncUnregisterResource(enc, rr_inp.registeredResource);
    nv.nvEncDestroyEncoder(enc);
    fn_cuMemFree(d_mv); fn_cuMemFree(d_ref); fn_cuMemFree(d_inp);
    free(h_ref); free(h_inp); free(expected_dot); free(h_mv);
    fn_cuCtxDestroy(ctx);
    return 0;
}
