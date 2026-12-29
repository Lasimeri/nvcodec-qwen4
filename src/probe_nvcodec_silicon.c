#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <dlfcn.h>

#include "ffnvcodec/dynlink_cuda.h"
#include "ffnvcodec/dynlink_cuviddec.h"
#include "ffnvcodec/nvEncodeAPI.h"

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static uint32_t calc_sad_16x16(const uint8_t *a, const uint8_t *b, int pitch) {
    uint32_t s = 0;
    for (int y = 0; y < 16; y++)
        for (int x = 0; x < 16; x++) {
            int d = (int)a[y * pitch + x] - (int)b[y * pitch + x];
            s += (uint32_t)(d < 0 ? -d : d);
        }
    return s;
}

static uint32_t calc_satd_4x4(const int16_t d[4][4]) {
    int m[4][4], t[4][4];
    for (int i = 0; i < 4; i++) {
        int a0 = d[i][0] + d[i][3], a1 = d[i][1] + d[i][2];
        int a2 = d[i][1] - d[i][2], a3 = d[i][0] - d[i][3];
        m[i][0] = a0 + a1; m[i][1] = a2 + a3; m[i][2] = a0 - a1; m[i][3] = a3 - a2;
    }
    uint32_t satd = 0;
    for (int j = 0; j < 4; j++) {
        int b0 = m[0][j] + m[3][j], b1 = m[1][j] + m[2][j];
        int b2 = m[1][j] - m[2][j], b3 = m[0][j] - m[3][j];
        t[0][j] = b0 + b1; t[1][j] = b2 + b3; t[2][j] = b0 - b1; t[3][j] = b3 - b2;
        for (int i = 0; i < 4; i++) satd += (uint32_t)(t[i][j] < 0 ? -t[i][j] : t[i][j]);
    }
    return (satd + 1) >> 1;
}

static uint32_t calc_satd_16x16(const uint8_t *a, const uint8_t *b, int pitch) {
    uint32_t total = 0;
    for (int by = 0; by < 16; by += 4)
        for (int bx = 0; bx < 16; bx += 4) {
            int16_t d[4][4];
            for (int y = 0; y < 4; y++)
                for (int x = 0; x < 4; x++)
                    d[y][x] = (int16_t)a[(by + y) * pitch + (bx + x)] - (int16_t)b[(by + y) * pitch + (bx + x)];
            total += calc_satd_4x4(d);
        }
    return total;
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
typedef CUresult (*p_cuvidGetDecoderCaps)(CUVIDDECODECAPS *);
typedef NVENCSTATUS (*p_NvEncodeAPIGetMaxSupportedVersion)(uint32_t *);
typedef NVENCSTATUS (*p_NvEncodeAPICreateInstance)(NV_ENCODE_API_FUNCTION_LIST *);

int main(void) {
    void *libcuda = dlopen("libcuda.so.1", RTLD_LAZY);
    void *libcuvid = dlopen("libnvcuvid.so.1", RTLD_LAZY);
    void *libnvenc = dlopen("libnvidia-encode.so.1", RTLD_LAZY);
    if (!libcuda || !libcuvid || !libnvenc) {
        fprintf(stderr, "dlopen failed: cuda=%p cuvid=%p nvenc=%p\n", libcuda, libcuvid, libnvenc);
        return 1;
    }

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
    p_cuvidGetDecoderCaps fn_cuvidGetDecoderCaps = (p_cuvidGetDecoderCaps)dlsym(libcuvid, "cuvidGetDecoderCaps");
    p_NvEncodeAPIGetMaxSupportedVersion fn_nvencMaxVer = (p_NvEncodeAPIGetMaxSupportedVersion)dlsym(libnvenc, "NvEncodeAPIGetMaxSupportedVersion");
    p_NvEncodeAPICreateInstance fn_nvencCreate = (p_NvEncodeAPICreateInstance)dlsym(libnvenc, "NvEncodeAPICreateInstance");

    if (fn_cuInit(0) != CUDA_SUCCESS) { fprintf(stderr, "cuInit failed\n"); return 2; }
    CUdevice dev = 0;
    CUcontext ctx = NULL;
    if (fn_cuDeviceGet(&dev, 0) != CUDA_SUCCESS || fn_cuCtxCreate(&ctx, 0, dev) != CUDA_SUCCESS) {
        fprintf(stderr, "cuCtxCreate failed\n"); return 3;
    }

    printf("=== 1. NVDEC CAPS (GA102 RTX 3090 Ti) ===\n");
    struct { const char *name; cudaVideoCodec c; cudaVideoChromaFormat cf; unsigned int bd; } dtests[] = {
        {"H264 420 8b",  cudaVideoCodec_H264, cudaVideoChromaFormat_420, 0},
        {"H264 444 8b",  cudaVideoCodec_H264, cudaVideoChromaFormat_444, 0},
        {"HEVC 420 8b",  cudaVideoCodec_HEVC, cudaVideoChromaFormat_420, 0},
        {"HEVC 420 10b", cudaVideoCodec_HEVC, cudaVideoChromaFormat_420, 2},
        {"HEVC 420 12b", cudaVideoCodec_HEVC, cudaVideoChromaFormat_420, 4},
        {"HEVC 444 8b",  cudaVideoCodec_HEVC, cudaVideoChromaFormat_444, 0},
        {"HEVC 444 10b", cudaVideoCodec_HEVC, cudaVideoChromaFormat_444, 2},
        {"HEVC 444 12b", cudaVideoCodec_HEVC, cudaVideoChromaFormat_444, 4},
        {"AV1  420 8b",  cudaVideoCodec_AV1,  cudaVideoChromaFormat_420, 0},
        {"AV1  420 10b", cudaVideoCodec_AV1,  cudaVideoChromaFormat_420, 2},
    };
    for (size_t i = 0; i < sizeof(dtests)/sizeof(dtests[0]); i++) {
        CUVIDDECODECAPS caps;
        memset(&caps, 0, sizeof(caps));
        caps.eCodecType = dtests[i].c;
        caps.eChromaFormat = dtests[i].cf;
        caps.nBitDepthMinus8 = dtests[i].bd;
        CUresult r = fn_cuvidGetDecoderCaps(&caps);
        printf("%-14s rc=%d sup=%u nvdecs=%u max=%ux%u fmtMask=0x%04x hist=%u(bits=%u,bins=%u)\n",
               dtests[i].name, (int)r, caps.bIsSupported, caps.nNumNVDECs,
               caps.nMaxWidth, caps.nMaxHeight, caps.nOutputFormatMask,
               caps.bIsHistogramSupported, caps.nCounterBitDepth, caps.nMaxHistogramBins);
    }

    printf("\n=== 2. NVENC API & CAPS ===\n");
    uint32_t maxver = 0;
    fn_nvencMaxVer(&maxver);
    printf("NVENC driver max version: %u.%u (header: %u.%u)\n",
           maxver >> 4, maxver & 0xf, NVENCAPI_MAJOR_VERSION, NVENCAPI_MINOR_VERSION);

    NV_ENCODE_API_FUNCTION_LIST nv;
    memset(&nv, 0, sizeof(nv));
    nv.version = NV_ENCODE_API_FUNCTION_LIST_VER;
    NVENCSTATUS st = fn_nvencCreate(&nv);
    if (st != NV_ENC_SUCCESS) {
        fprintf(stderr, "NvEncodeAPICreateInstance failed: %d\n", (int)st);
        return 4;
    }

    NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS sess;
    memset(&sess, 0, sizeof(sess));
    sess.version = NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER;
    sess.deviceType = NV_ENC_DEVICE_TYPE_CUDA;
    sess.device = ctx;
    sess.apiVersion = NVENCAPI_VERSION;
    void *enc = NULL;
    st = nv.nvEncOpenEncodeSessionEx(&sess, &enc);
    if (st != NV_ENC_SUCCESS) {
        fprintf(stderr, "nvEncOpenEncodeSessionEx failed: %d\n", (int)st);
        return 5;
    }

    struct { const char *name; NV_ENC_CAPS cap; } ctests[] = {
        {"MEONLY_MODE",         NV_ENC_CAPS_SUPPORT_MEONLY_MODE},
        {"LOSSLESS_ENCODE",     NV_ENC_CAPS_SUPPORT_LOSSLESS_ENCODE},
        {"10BIT_ENCODE",        NV_ENC_CAPS_SUPPORT_10BIT_ENCODE},
        {"YUV444_ENCODE",       NV_ENC_CAPS_SUPPORT_YUV444_ENCODE},
        {"WEIGHTED_PREDICTION", NV_ENC_CAPS_SUPPORT_WEIGHTED_PREDICTION},
        {"WIDTH_MAX",           NV_ENC_CAPS_WIDTH_MAX},
        {"HEIGHT_MAX",          NV_ENC_CAPS_HEIGHT_MAX},
        {"NUM_ENCODER_ENGINES", NV_ENC_CAPS_NUM_ENCODER_ENGINES},
    };
    for (int ci = 0; ci < 2; ci++) {
        GUID g = (ci == 0) ? NV_ENC_CODEC_H264_GUID : NV_ENC_CODEC_HEVC_GUID;
        printf("-- Codec: %s --\n", ci == 0 ? "H264" : "HEVC");
        for (size_t i = 0; i < sizeof(ctests)/sizeof(ctests[0]); i++) {
            NV_ENC_CAPS_PARAM cp;
            memset(&cp, 0, sizeof(cp));
            cp.version = NV_ENC_CAPS_PARAM_VER;
            cp.capsToQuery = ctests[i].cap;
            int val = -1;
            NVENCSTATUS r = nv.nvEncGetEncodeCaps(enc, g, &cp, &val);
            printf("  %-22s rc=%d val=%d\n", ctests[i].name, (int)r, val);
        }
    }

    printf("\n=== 3. LIVE 1080p H264 NV_ENC_MEONLY PROBE ===\n");
    const uint32_t W = 1920, H = 1080;
    const uint32_t MBW = (W + 15) / 16; /* 120 */
    const uint32_t MBH = (H + 15) / 16; /* 68 */
    const uint32_t NMBS = MBW * MBH;    /* 8160 */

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
    ip.encodeWidth = W;
    ip.encodeHeight = H;
    ip.darWidth = W;
    ip.darHeight = H;
    ip.frameRateNum = 60;
    ip.frameRateDen = 1;
    ip.enablePTD = 0;
    ip.enableMEOnlyMode = 1;
    ip.enableOutputInVidmem = 0;
    ip.encodeConfig = &cfg;

    st = nv.nvEncInitializeEncoder(enc, &ip);
    printf("nvEncInitializeEncoder(MEOnly, vidmem=0) rc=%d\n", (int)st);
    if (st != NV_ENC_SUCCESS) {
        fprintf(stderr, "err=%s\n", nv.nvEncGetLastErrorString(enc));
        nv.nvEncDestroyEncoder(enc);
        return 6;
    }

    CUdeviceptr d_ref = 0, d_inp = 0;
    size_t pitch_ref = 0, pitch_inp = 0;
    fn_cuMemAllocPitch(&d_ref, &pitch_ref, W, H * 3 / 2, 16);
    fn_cuMemAllocPitch(&d_inp, &pitch_inp, W, H * 3 / 2, 16);
    printf("Allocated NV12 1080p surfaces: pitch_ref=%zu pitch_inp=%zu\n", pitch_ref, pitch_inp);

    uint8_t *h_ref = calloc(1, (size_t)W * H * 3 / 2);
    uint8_t *h_inp = calloc(1, (size_t)W * H * 3 / 2);
    memset(h_ref, 128, (size_t)W * H * 3 / 2);
    memset(h_inp, 128, (size_t)W * H * 3 / 2);

    /* Fill surgical patterns in MBs 0..11 on row 0 (y=0..15, x=mb*16..mb*16+15) */
    /* Also put unique background pattern in row 1..67 so ME doesn't match elsewhere easily? Wait: keep row 0 isolated */
    /* MB 0: identical (128 vs 128) */
    /* MB 1: ref=128, inp=129 (delta=+1) */
    for (int y = 0; y < 16; y++) for (int x = 0; x < 16; x++) h_inp[y * W + 16 + x] = 129;
    /* MB 2: ref=128, inp=138 (delta=+10) */
    for (int y = 0; y < 16; y++) for (int x = 0; x < 16; x++) h_inp[y * W + 32 + x] = 138;
    /* MB 3: checkerboard delta +/-10 */
    for (int y = 0; y < 16; y++) for (int x = 0; x < 16; x++) h_inp[y * W + 48 + x] = (uint8_t)(128 + (((x ^ y) & 1) ? 10 : -10));
    /* MB 4: single pixel delta +10 at (0,0) */
    h_inp[0 * W + 64] = 138;
    /* MB 5: random w in [-40,40] vs inp=128 (constant) */
    srand(1337);
    for (int y = 0; y < 16; y++) for (int x = 0; x < 16; x++) {
        int w = (rand() % 81) - 40;
        h_ref[y * W + 80 + x] = (uint8_t)(128 + w);
        h_inp[y * W + 80 + x] = 128;
    }
    /* MB 6..9: Bipolar dot-product test! Put identical border/anchor or pure random w in [-30,30] and b in {0,1} -> {0,255} */
    int64_t expected_dot[4] = {0};
    int expected_pop[4] = {0};
    for (int k = 0; k < 4; k++) {
        int mb = 6 + k;
        for (int y = 0; y < 16; y++) for (int x = 0; x < 16; x++) {
            int w = (rand() % 61) - 30;
            int b = rand() & 1;
            h_ref[y * W + mb * 16 + x] = (uint8_t)(128 + w);
            h_inp[y * W + mb * 16 + x] = (uint8_t)(b ? 255 : 0);
            expected_dot[k] += (b ? 1 : -1) * w;
            expected_pop[k] += b;
        }
    }
    /* MB 10: Bipolar with small amplitude B_i in {128-S, 128+S} where S=64, w in [-60,60] */
    int64_t exp_dot10 = 0;
    int exp_pop10 = 0;
    for (int y = 0; y < 16; y++) for (int x = 0; x < 16; x++) {
        int w = (rand() % 121) - 60;
        int b = rand() & 1;
        h_ref[y * W + 10 * 16 + x] = (uint8_t)(128 + w);
        h_inp[y * W + 10 * 16 + x] = (uint8_t)(b ? 192 : 64);
        exp_dot10 += (b ? 1 : -1) * w;
        exp_pop10 += b;
    }
    /* MB 11: Ramp delta x+y */
    for (int y = 0; y < 16; y++) for (int x = 0; x < 16; x++) {
        h_ref[y * W + 11 * 16 + x] = 100;
        h_inp[y * W + 11 * 16 + x] = (uint8_t)(100 + x + y);
    }

    CUDA_MEMCPY2D cp;
    memset(&cp, 0, sizeof(cp));
    cp.srcMemoryType = CU_MEMORYTYPE_HOST;
    cp.dstMemoryType = CU_MEMORYTYPE_DEVICE;
    cp.srcPitch = W; cp.WidthInBytes = W; cp.Height = H * 3 / 2;
    cp.srcHost = h_ref; cp.dstDevice = d_ref; cp.dstPitch = pitch_ref;
    fn_cuMemcpy2D(&cp);
    cp.srcHost = h_inp; cp.dstDevice = d_inp; cp.dstPitch = pitch_inp;
    fn_cuMemcpy2D(&cp);

    NV_ENC_REGISTER_RESOURCE rr_ref, rr_inp;
    memset(&rr_ref, 0, sizeof(rr_ref));
    rr_ref.version = NV_ENC_REGISTER_RESOURCE_VER;
    rr_ref.resourceType = NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR;
    rr_ref.width = W; rr_ref.height = H; rr_ref.pitch = (uint32_t)pitch_ref;
    rr_ref.resourceToRegister = (void *)d_ref;
    rr_ref.bufferFormat = NV_ENC_BUFFER_FORMAT_NV12;
    st = nv.nvEncRegisterResource(enc, &rr_ref);
    if (st != NV_ENC_SUCCESS) { fprintf(stderr, "reg ref failed: %d\n", (int)st); return 7; }

    rr_inp = rr_ref;
    rr_inp.pitch = (uint32_t)pitch_inp;
    rr_inp.resourceToRegister = (void *)d_inp;
    rr_inp.registeredResource = NULL;
    st = nv.nvEncRegisterResource(enc, &rr_inp);
    if (st != NV_ENC_SUCCESS) { fprintf(stderr, "reg inp failed: %d\n", (int)st); return 8; }

    NV_ENC_MAP_INPUT_RESOURCE mr_ref, mr_inp;
    memset(&mr_ref, 0, sizeof(mr_ref));
    mr_ref.version = NV_ENC_MAP_INPUT_RESOURCE_VER;
    mr_ref.registeredResource = rr_ref.registeredResource;
    nv.nvEncMapInputResource(enc, &mr_ref);
    memset(&mr_inp, 0, sizeof(mr_inp));
    mr_inp.version = NV_ENC_MAP_INPUT_RESOURCE_VER;
    mr_inp.registeredResource = rr_inp.registeredResource;
    nv.nvEncMapInputResource(enc, &mr_inp);

    NV_ENC_CREATE_MV_BUFFER mvbuf;
    memset(&mvbuf, 0, sizeof(mvbuf));
    mvbuf.version = NV_ENC_CREATE_MV_BUFFER_VER;
    st = nv.nvEncCreateMVBuffer(enc, &mvbuf);
    if (st != NV_ENC_SUCCESS) { fprintf(stderr, "createMVBuf failed: %d\n", (int)st); return 9; }

    NV_ENC_MEONLY_PARAMS me;
    memset(&me, 0, sizeof(me));
    me.version = NV_ENC_MEONLY_PARAMS_VER;
    me.inputWidth = W;
    me.inputHeight = H;
    me.inputBuffer = mr_inp.mappedResource;
    me.referenceFrame = mr_ref.mappedResource;
    me.mvBuffer = mvbuf.mvBuffer;
    me.bufferFmt = NV_ENC_BUFFER_FORMAT_NV12;

    st = nv.nvEncRunMotionEstimationOnly(enc, &me);
    printf("nvEncRunMotionEstimationOnly rc=%d\n", (int)st);
    if (st != NV_ENC_SUCCESS) {
        fprintf(stderr, "MEOnly err=%s\n", nv.nvEncGetLastErrorString(enc));
        return 10;
    }

    NV_ENC_LOCK_BITSTREAM lb;
    memset(&lb, 0, sizeof(lb));
    lb.version = NV_ENC_LOCK_BITSTREAM_VER;
    lb.outputBitstream = mvbuf.mvBuffer;
    st = nv.nvEncLockBitstream(enc, &lb);
    printf("nvEncLockBitstream rc=%d bytes=%u (expected %zu)\n",
           (int)st, lb.bitstreamSizeInBytes, (size_t)NMBS * sizeof(NV_ENC_H264_MV_DATA));

    const NV_ENC_H264_MV_DATA *mvs = (const NV_ENC_H264_MV_DATA *)lb.bitstreamBufferPtr;
    printf("MB  mbT part   mvx   mvy    mbCost      SAD     SATD   ratio(cost/SAD) ratio(cost/SATD)\n");
    for (int mb = 0; mb < 12; mb++) {
        uint32_t sad = calc_sad_16x16(h_inp + mb * 16, h_ref + mb * 16, W);
        uint32_t satd = calc_satd_16x16(h_inp + mb * 16, h_ref + mb * 16, W);
        printf("%2d   %2u   %2u  %4d  %4d  %8u %8u %8u     %8.4f         %8.4f\n",
               mb, mvs[mb].mbType, mvs[mb].partitionType,
               (int)mvs[mb].mv[0].mvx, (int)mvs[mb].mv[0].mvy,
               mvs[mb].mbCost, sad, satd,
               sad ? (double)mvs[mb].mbCost / (double)sad : 0.0,
               satd ? (double)mvs[mb].mbCost / (double)satd : 0.0);
    }
    for (int k = 0; k < 4; k++) {
        int mb = 6 + k;
        int64_t sad_from_formula = (32768 - expected_pop[k]) - expected_dot[k];
        uint32_t sad = calc_sad_16x16(h_inp + mb * 16, h_ref + mb * 16, W);
        printf("  BIPOLAR MB %d: exact_dot=%lld sad_formula=%lld true_sad=%u hw_mbCost=%u\n",
               mb, (long long)expected_dot[k], (long long)sad_from_formula, sad, mvs[mb].mbCost);
    }
    printf("  BIPOLAR10 MB 10: exact_dot=%lld pop=%d true_sad=%u hw_mbCost=%u\n",
           (long long)exp_dot10, exp_pop10,
           calc_sad_16x16(h_inp + 160, h_ref + 160, W), mvs[10].mbCost);

    nv.nvEncUnlockBitstream(enc, mvbuf.mvBuffer);

    /* Benchmark 200 iterations of 1080p MEOnly */
    const int NITER = 200;
    double t0 = now_sec();
    for (int it = 0; it < NITER; it++) {
        nv.nvEncRunMotionEstimationOnly(enc, &me);
        nv.nvEncLockBitstream(enc, &lb);
        nv.nvEncUnlockBitstream(enc, mvbuf.mvBuffer);
    }
    double t1 = now_sec();
    double fps = (double)NITER / (t1 - t0);
    printf("\n=== 4. 1080p NVENC MEONLY BENCHMARK (sync host-lock, %d iters) ===\n", NITER);
    printf("elapsed=%.4f s  fps=%.2f  ms/frame=%.3f  MBs/sec=%.0f  pixels/sec=%.3f Gpix/s\n",
           t1 - t0, fps, (t1 - t0) * 1000.0 / NITER, fps * NMBS, fps * W * H / 1e9);

    nv.nvEncDestroyMVBuffer(enc, mvbuf.mvBuffer);
    nv.nvEncUnmapInputResource(enc, mr_ref.mappedResource);
    nv.nvEncUnmapInputResource(enc, mr_inp.mappedResource);
    nv.nvEncUnregisterResource(enc, rr_ref.registeredResource);
    nv.nvEncUnregisterResource(enc, rr_inp.registeredResource);
    nv.nvEncDestroyEncoder(enc);

    /* Now test enableOutputInVidmem = 1 throughput! */
    st = nv.nvEncOpenEncodeSessionEx(&sess, &enc);
    ip.enableOutputInVidmem = 1;
    st = nv.nvEncInitializeEncoder(enc, &ip);
    printf("\n=== 5. 1080p NVENC MEONLY (enableOutputInVidmem=1) ===\n");
    printf("nvEncInitializeEncoder(vidmem=1) rc=%d\n", (int)st);
    if (st == NV_ENC_SUCCESS) {
        CUdeviceptr d_mv = 0;
        size_t mv_bytes = (size_t)NMBS * sizeof(NV_ENC_H264_MV_DATA);
        fn_cuMemAlloc(&d_mv, mv_bytes);
        rr_ref.registeredResource = NULL; nv.nvEncRegisterResource(enc, &rr_ref);
        rr_inp.registeredResource = NULL; nv.nvEncRegisterResource(enc, &rr_inp);
        NV_ENC_REGISTER_RESOURCE rr_mv;
        memset(&rr_mv, 0, sizeof(rr_mv));
        rr_mv.version = NV_ENC_REGISTER_RESOURCE_VER;
        rr_mv.resourceType = NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR;
        rr_mv.width = (uint32_t)mv_bytes;
        rr_mv.height = 1;
        rr_mv.pitch = (uint32_t)mv_bytes;
        rr_mv.resourceToRegister = (void *)d_mv;
        rr_mv.bufferFormat = NV_ENC_BUFFER_FORMAT_U8;
        rr_mv.bufferUsage = NV_ENC_OUTPUT_MOTION_VECTOR;
        NVENCSTATUS r1 = nv.nvEncRegisterResource(enc, &rr_mv);
        printf("reg mv vidmem rc=%d\n", (int)r1);
        if (r1 == NV_ENC_SUCCESS) {
            mr_ref.registeredResource = rr_ref.registeredResource; nv.nvEncMapInputResource(enc, &mr_ref);
            mr_inp.registeredResource = rr_inp.registeredResource; nv.nvEncMapInputResource(enc, &mr_inp);
            NV_ENC_MAP_INPUT_RESOURCE mr_mv;
            memset(&mr_mv, 0, sizeof(mr_mv));
            mr_mv.version = NV_ENC_MAP_INPUT_RESOURCE_VER;
            mr_mv.registeredResource = rr_mv.registeredResource;
            nv.nvEncMapInputResource(enc, &mr_mv);

            me.inputBuffer = mr_inp.mappedResource;
            me.referenceFrame = mr_ref.mappedResource;
            me.mvBuffer = mr_mv.mappedResource;

            st = nv.nvEncRunMotionEstimationOnly(enc, &me);
            fn_cuCtxSynchronize();
            printf("MEOnly(vidmem=1) first rc=%d\n", (int)st);
            NV_ENC_H264_MV_DATA chk[4];
            fn_cuMemcpyDtoH(chk, d_mv, sizeof(chk));
            printf("vidmem MB0..3 mbCost: %u %u %u %u\n", chk[0].mbCost, chk[1].mbCost, chk[2].mbCost, chk[3].mbCost);

            const int N2 = 500;
            double v0 = now_sec();
            for (int it = 0; it < N2; it++) {
                nv.nvEncRunMotionEstimationOnly(enc, &me);
            }
            fn_cuCtxSynchronize();
            double v1 = now_sec();
            double vfps = (double)N2 / (v1 - v0);
            printf("vidmem=1 (%d iters): elapsed=%.4f s  fps=%.2f  ms/frame=%.3f  pixels/sec=%.3f Gpix/s\n",
                   N2, v1 - v0, vfps, (v1 - v0) * 1000.0 / N2, vfps * W * H / 1e9);

            nv.nvEncUnmapInputResource(enc, mr_mv.mappedResource);
            nv.nvEncUnmapInputResource(enc, mr_ref.mappedResource);
            nv.nvEncUnmapInputResource(enc, mr_inp.mappedResource);
            nv.nvEncUnregisterResource(enc, rr_mv.registeredResource);
        }
        nv.nvEncUnregisterResource(enc, rr_ref.registeredResource);
        nv.nvEncUnregisterResource(enc, rr_inp.registeredResource);
        fn_cuMemFree(d_mv);
    }
    nv.nvEncDestroyEncoder(enc);
    fn_cuMemFree(d_ref);
    fn_cuMemFree(d_inp);
    free(h_ref);
    free(h_inp);
    fn_cuCtxDestroy(ctx);
    return 0;
}
