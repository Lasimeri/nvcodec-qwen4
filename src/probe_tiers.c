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

typedef CUresult (*p_cuInit)(unsigned int);
typedef CUresult (*p_cuDeviceGet)(CUdevice *, int);
typedef CUresult (*p_cuCtxCreate_v2)(CUcontext *, unsigned int, CUdevice);
typedef CUresult (*p_cuCtxDestroy_v2)(CUcontext);
typedef CUresult (*p_cuCtxSynchronize)(void);
typedef CUresult (*p_cuMemAlloc_v2)(CUdeviceptr *, size_t);
typedef CUresult (*p_cuMemAllocPitch_v2)(CUdeviceptr *, size_t *, size_t, size_t, unsigned int);
typedef CUresult (*p_cuMemFree_v2)(CUdeviceptr);
typedef CUresult (*p_cuMemsetD8_v2)(CUdeviceptr, unsigned char, size_t);
typedef NVENCSTATUS (*p_NvEncodeAPICreateInstance)(NV_ENCODE_API_FUNCTION_LIST *);

static double now_s(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC,&ts); return ts.tv_sec + ts.tv_nsec*1e-9; }

int main(void) {
    void *lc=dlopen("libcuda.so.1",RTLD_LAZY), *le=dlopen("libnvidia-encode.so.1",RTLD_LAZY);
    p_cuInit fn_cuInit=(p_cuInit)dlsym(lc,"cuInit");
    p_cuDeviceGet fn_cuDeviceGet=(p_cuDeviceGet)dlsym(lc,"cuDeviceGet");
    p_cuCtxCreate_v2 fn_cuCtxCreate=(p_cuCtxCreate_v2)dlsym(lc,"cuCtxCreate_v2");
    p_cuCtxDestroy_v2 fn_cuCtxDestroy=(p_cuCtxDestroy_v2)dlsym(lc,"cuCtxDestroy_v2");
    p_cuCtxSynchronize fn_cuCtxSynchronize=(p_cuCtxSynchronize)dlsym(lc,"cuCtxSynchronize");
    p_cuMemAlloc_v2 fn_cuMemAlloc=(p_cuMemAlloc_v2)dlsym(lc,"cuMemAlloc_v2");
    p_cuMemAllocPitch_v2 fn_cuMemAllocPitch=(p_cuMemAllocPitch_v2)dlsym(lc,"cuMemAllocPitch_v2");
    p_cuMemFree_v2 fn_cuMemFree=(p_cuMemFree_v2)dlsym(lc,"cuMemFree_v2");
    p_cuMemsetD8_v2 fn_cuMemsetD8=(p_cuMemsetD8_v2)dlsym(lc,"cuMemsetD8_v2");
    p_NvEncodeAPICreateInstance fn_nv=(p_NvEncodeAPICreateInstance)dlsym(le,"NvEncodeAPICreateInstance");

    fn_cuInit(0); CUdevice dev; CUcontext ctx; fn_cuDeviceGet(&dev,0); fn_cuCtxCreate(&ctx,0,dev);
    NV_ENCODE_API_FUNCTION_LIST nv; memset(&nv,0,sizeof(nv)); nv.version=NV_ENCODE_API_FUNCTION_LIST_VER; fn_nv(&nv);

    /* 1. Count max concurrent initialized NVENC sessions */
    void *sess[16] = {0};
    int opened = 0;
    for (int i = 0; i < 16; i++) {
        NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS sp; memset(&sp,0,sizeof(sp));
        sp.version=NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER; sp.deviceType=NV_ENC_DEVICE_TYPE_CUDA;
        sp.device=ctx; sp.apiVersion=NVENCAPI_VERSION;
        if (nv.nvEncOpenEncodeSessionEx(&sp, &sess[i]) != NV_ENC_SUCCESS) break;
        NV_ENC_CONFIG cfg; memset(&cfg,0,sizeof(cfg)); cfg.version=NV_ENC_CONFIG_VER;
        NV_ENC_INITIALIZE_PARAMS ip; memset(&ip,0,sizeof(ip));
        ip.version=NV_ENC_INITIALIZE_PARAMS_VER; ip.encodeGUID=NV_ENC_CODEC_H264_GUID; ip.presetGUID=NV_ENC_PRESET_P1_GUID;
        ip.encodeWidth=1920; ip.encodeHeight=1080; ip.darWidth=1920; ip.darHeight=1080;
        ip.frameRateNum=60; ip.frameRateDen=1; ip.enablePTD=0; ip.enableMEOnlyMode=1; ip.enableOutputInVidmem=1;
        ip.encodeConfig=&cfg;
        NVENCSTATUS st = nv.nvEncInitializeEncoder(sess[i], &ip);
        if (st != NV_ENC_SUCCESS) { nv.nvEncDestroyEncoder(sess[i]); sess[i]=NULL; printf("[SESSIONS] stopped at i=%d rc=%d\n", i, (int)st); break; }
        opened++;
    }
    printf("[SESSIONS] max concurrent initialized NVENC ME-Only sessions = %d\n", opened);
    for (int i = 0; i < opened; i++) nv.nvEncDestroyEncoder(sess[i]);

    /* 2. Test max concurrent HEVC Lossless sessions */
    opened = 0;
    for (int i = 0; i < 12; i++) {
        NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS sp; memset(&sp,0,sizeof(sp));
        sp.version=NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER; sp.deviceType=NV_ENC_DEVICE_TYPE_CUDA;
        sp.device=ctx; sp.apiVersion=NVENCAPI_VERSION;
        if (nv.nvEncOpenEncodeSessionEx(&sp, &sess[i]) != NV_ENC_SUCCESS) break;
        NV_ENC_PRESET_CONFIG pc; memset(&pc,0,sizeof(pc)); pc.version=NV_ENC_PRESET_CONFIG_VER; pc.presetCfg.version=NV_ENC_CONFIG_VER;
        nv.nvEncGetEncodePresetConfigEx(sess[i], NV_ENC_CODEC_HEVC_GUID, NV_ENC_PRESET_P1_GUID, NV_ENC_TUNING_INFO_LOSSLESS, &pc);
        NV_ENC_CONFIG cfg=pc.presetCfg; cfg.gopLength=1; cfg.frameIntervalP=1;
        NV_ENC_INITIALIZE_PARAMS ip; memset(&ip,0,sizeof(ip));
        ip.version=NV_ENC_INITIALIZE_PARAMS_VER; ip.encodeGUID=NV_ENC_CODEC_HEVC_GUID; ip.presetGUID=NV_ENC_PRESET_P1_GUID;
        ip.tuningInfo=NV_ENC_TUNING_INFO_LOSSLESS; ip.encodeWidth=4096; ip.encodeHeight=512;
        ip.darWidth=4096; ip.darHeight=512; ip.frameRateNum=60; ip.frameRateDen=1; ip.enablePTD=1; ip.encodeConfig=&cfg;
        NVENCSTATUS st = nv.nvEncInitializeEncoder(sess[i], &ip);
        if (st != NV_ENC_SUCCESS) { nv.nvEncDestroyEncoder(sess[i]); sess[i]=NULL; printf("[HEVC-SESS] stopped at i=%d rc=%d\n", i, (int)st); break; }
        opened++;
    }
    printf("[HEVC-SESS] max concurrent initialized HEVC Lossless sessions = %d\n", opened);
    for (int i = 0; i < opened; i++) nv.nvEncDestroyEncoder(sess[i]);

    /* 3. Test dynamic inputHeight on a single 4096x4096 ME-Only session */
    void *enc = NULL;
    NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS sp; memset(&sp,0,sizeof(sp));
    sp.version=NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER; sp.deviceType=NV_ENC_DEVICE_TYPE_CUDA;
    sp.device=ctx; sp.apiVersion=NVENCAPI_VERSION;
    nv.nvEncOpenEncodeSessionEx(&sp, &enc);
    NV_ENC_CONFIG cfg; memset(&cfg,0,sizeof(cfg)); cfg.version=NV_ENC_CONFIG_VER;
    cfg.encodeCodecConfig.h264MeOnlyConfig.disablePartition8x16=1;
    cfg.encodeCodecConfig.h264MeOnlyConfig.disablePartition16x8=1;
    cfg.encodeCodecConfig.h264MeOnlyConfig.disablePartition8x8=1;
    cfg.encodeCodecConfig.h264MeOnlyConfig.disableIntraSearch=1;
    NV_ENC_INITIALIZE_PARAMS ip; memset(&ip,0,sizeof(ip));
    ip.version=NV_ENC_INITIALIZE_PARAMS_VER; ip.encodeGUID=NV_ENC_CODEC_H264_GUID; ip.presetGUID=NV_ENC_PRESET_P1_GUID;
    ip.encodeWidth=4096; ip.encodeHeight=4096; ip.maxEncodeWidth=4096; ip.maxEncodeHeight=4096;
    ip.darWidth=4096; ip.darHeight=4096; ip.frameRateNum=60; ip.frameRateDen=1;
    ip.enablePTD=0; ip.enableMEOnlyMode=1; ip.enableOutputInVidmem=1; ip.encodeConfig=&cfg;
    nv.nvEncInitializeEncoder(enc, &ip);

    CUdeviceptr d_r=0, d_i=0, d_m=0; size_t pitch=0;
    fn_cuMemAllocPitch(&d_r, &pitch, 4096, 4096*3/2, 16);
    fn_cuMemAllocPitch(&d_i, &pitch, 4096, 4096*3/2, 16);
    fn_cuMemAlloc(&d_m, 4*1024*1024);
    fn_cuMemsetD8(d_r, 128, pitch*4096*3/2); fn_cuMemsetD8(d_i, 128, pitch*4096*3/2);

    NV_ENC_REGISTER_RESOURCE rr; NV_ENC_MAP_INPUT_RESOURCE mr;
    NV_ENC_REGISTERED_PTR rrr, rri, rrm; NV_ENC_INPUT_PTR mrr, mri; NV_ENC_OUTPUT_PTR mrm;
    memset(&rr,0,sizeof(rr)); rr.version=NV_ENC_REGISTER_RESOURCE_VER; rr.resourceType=NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR;
    rr.width=4096; rr.height=4096; rr.pitch=(uint32_t)pitch; rr.bufferFormat=NV_ENC_BUFFER_FORMAT_NV12; rr.bufferUsage=NV_ENC_INPUT_IMAGE;
    rr.resourceToRegister=(void*)d_r; nv.nvEncRegisterResource(enc,&rr); rrr=rr.registeredResource;
    memset(&mr,0,sizeof(mr)); mr.version=NV_ENC_MAP_INPUT_RESOURCE_VER; mr.registeredResource=rrr; nv.nvEncMapInputResource(enc,&mr); mrr=mr.mappedResource;
    rr.resourceToRegister=(void*)d_i; rr.registeredResource=NULL; nv.nvEncRegisterResource(enc,&rr); rri=rr.registeredResource;
    memset(&mr,0,sizeof(mr)); mr.version=NV_ENC_MAP_INPUT_RESOURCE_VER; mr.registeredResource=rri; nv.nvEncMapInputResource(enc,&mr); mri=mr.mappedResource;
    memset(&rr,0,sizeof(rr)); rr.version=NV_ENC_REGISTER_RESOURCE_VER; rr.resourceType=NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR;
    rr.width=4*1024*1024; rr.height=1; rr.pitch=4*1024*1024; rr.resourceToRegister=(void*)d_m;
    rr.bufferFormat=NV_ENC_BUFFER_FORMAT_U8; rr.bufferUsage=NV_ENC_OUTPUT_MOTION_VECTOR;
    nv.nvEncRegisterResource(enc,&rr); rrm=rr.registeredResource;
    memset(&mr,0,sizeof(mr)); mr.version=NV_ENC_MAP_INPUT_RESOURCE_VER; mr.registeredResource=rrm; nv.nvEncMapInputResource(enc,&mr); mrm=mr.mappedResource;

    int heights[6] = { 256, 384, 640, 1024, 2048, 4096 };
    for (int k = 0; k < 6; k++) {
        int H = heights[k];
        NV_ENC_MEONLY_PARAMS me; memset(&me,0,sizeof(me)); me.version=NV_ENC_MEONLY_PARAMS_VER;
        me.inputWidth=4096; me.inputHeight=(uint32_t)H; me.inputBuffer=mri; me.referenceFrame=mrr; me.mvBuffer=mrm; me.bufferFmt=NV_ENC_BUFFER_FORMAT_NV12;
        NVENCSTATUS st = nv.nvEncRunMotionEstimationOnly(enc, &me);
        if (st != NV_ENC_SUCCESS) {
            printf("[DYN-ME 4096x%-4d] FAIL rc=%d (%s)\n", H, (int)st, nv.nvEncGetLastErrorString(enc));
            continue;
        }
        fn_cuCtxSynchronize();
        int it = 50;
        double t0 = now_s();
        for (int i=0;i<it;i++) nv.nvEncRunMotionEstimationOnly(enc, &me);
        fn_cuCtxSynchronize();
        double dt = (now_s() - t0) * 1e3 / it;
        double gmac = ((double)(256*(H/16)) * 224.0) / (dt * 1e6);
        printf("[DYN-ME 4096x%-4d] OK | %.3f ms/frame | %.1f FPS | %.3f GMAC/s\n", H, dt, 1e3/dt, gmac);
    }

    nv.nvEncUnmapInputResource(enc,mrm); nv.nvEncUnmapInputResource(enc,mrr); nv.nvEncUnmapInputResource(enc,mri);
    nv.nvEncUnregisterResource(enc,rrm); nv.nvEncUnregisterResource(enc,rrr); nv.nvEncUnregisterResource(enc,rri);
    nv.nvEncDestroyEncoder(enc);
    fn_cuMemFree(d_r); fn_cuMemFree(d_i); fn_cuMemFree(d_m);
    fn_cuCtxDestroy(ctx);
    return 0;
}
