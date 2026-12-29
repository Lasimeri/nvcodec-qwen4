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
#include "ffnvcodec/dynlink_nvcuvid.h"
#include "ffnvcodec/nvEncodeAPI.h"

typedef CUresult (*p_cuInit)(unsigned int);
typedef CUresult (*p_cuDeviceGet)(CUdevice *, int);
typedef CUresult (*p_cuCtxCreate_v2)(CUcontext *, unsigned int, CUdevice);
typedef CUresult (*p_cuCtxDestroy_v2)(CUcontext);
typedef CUresult (*p_cuCtxSynchronize)(void);
typedef CUresult (*p_cuMemAllocPitch_v2)(CUdeviceptr *, size_t *, size_t, size_t, unsigned int);
typedef CUresult (*p_cuMemFree_v2)(CUdeviceptr);
typedef CUresult (*p_cuMemcpyHtoD_v2)(CUdeviceptr, const void *, size_t);
typedef CUresult (*p_cuMemcpy2D_v2)(const CUDA_MEMCPY2D *);
typedef CUresult (*p_cuMemsetD8_v2)(CUdeviceptr, unsigned char, size_t);
typedef CUresult (*p_cuvidCreateVideoParser)(CUvideoparser *, CUVIDPARSERPARAMS *);
typedef CUresult (*p_cuvidParseVideoData)(CUvideoparser, CUVIDSOURCEDATAPACKET *);
typedef CUresult (*p_cuvidDestroyVideoParser)(CUvideoparser);
typedef CUresult (*p_cuvidCreateDecoder)(CUvideodecoder *, CUVIDDECODECREATEINFO *);
typedef CUresult (*p_cuvidDecodePicture)(CUvideodecoder, CUVIDPICPARAMS *);
typedef CUresult (*p_cuvidMapVideoFrame64)(CUvideodecoder, int, unsigned long long *, unsigned int *, CUVIDPROCPARAMS *);
typedef CUresult (*p_cuvidUnmapVideoFrame64)(CUvideodecoder, unsigned long long);
typedef CUresult (*p_cuvidDestroyDecoder)(CUvideodecoder);
typedef NVENCSTATUS (*p_NvEncodeAPICreateInstance)(NV_ENCODE_API_FUNCTION_LIST *);

static p_cuInit fn_cuInit; static p_cuDeviceGet fn_cuDeviceGet;
static p_cuCtxCreate_v2 fn_cuCtxCreate; static p_cuCtxDestroy_v2 fn_cuCtxDestroy;
static p_cuCtxSynchronize fn_cuCtxSynchronize; static p_cuMemAllocPitch_v2 fn_cuMemAllocPitch;
static p_cuMemFree_v2 fn_cuMemFree; static p_cuMemcpyHtoD_v2 fn_cuMemcpyHtoD;
static p_cuMemcpy2D_v2 fn_cuMemcpy2D; static p_cuMemsetD8_v2 fn_cuMemsetD8;
static p_cuvidCreateVideoParser fn_cuvidCreateParser; static p_cuvidParseVideoData fn_cuvidParse;
static p_cuvidDestroyVideoParser fn_cuvidDestroyParser; static p_cuvidCreateDecoder fn_cuvidCreateDec;
static p_cuvidDecodePicture fn_cuvidDecode; static p_cuvidMapVideoFrame64 fn_cuvidMap;
static p_cuvidUnmapVideoFrame64 fn_cuvidUnmap; static p_cuvidDestroyDecoder fn_cuvidDestroyDec;
static NV_ENCODE_API_FUNCTION_LIST nv;

static double now_s(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC,&ts); return ts.tv_sec + ts.tv_nsec*1e-9; }
static uint32_t xr32(uint32_t *st) { uint32_t x=*st; x^=x<<13; x^=x>>17; x^=x<<5; *st=x; return x; }

typedef struct { CUvideodecoder dec; CUdeviceptr d_dst; size_t pitch; int W, H; int ready; } DS;
static int CUDAAPI cb_seq(void *ud, CUVIDEOFORMAT *f) {
    DS *s=(DS*)ud; if(s->dec) return 8;
    CUVIDDECODECREATEINFO ci; memset(&ci,0,sizeof(ci));
    ci.ulWidth=f->coded_width; ci.ulHeight=f->coded_height; ci.ulNumDecodeSurfaces=8;
    ci.CodecType=f->codec; ci.ChromaFormat=f->chroma_format; ci.ulCreationFlags=cudaVideoCreate_PreferCUVID;
    ci.ulMaxWidth=f->coded_width; ci.ulMaxHeight=f->coded_height;
    ci.display_area.right=(short)s->W; ci.display_area.bottom=(short)s->H;
    ci.OutputFormat=cudaVideoSurfaceFormat_NV12; ci.DeinterlaceMode=cudaVideoDeinterlaceMode_Weave;
    ci.ulTargetWidth=(tcu_ulong)s->W; ci.ulTargetHeight=(tcu_ulong)s->H; ci.ulNumOutputSurfaces=2;
    return fn_cuvidCreateDec(&s->dec,&ci)==CUDA_SUCCESS ? 8 : 0;
}
static int CUDAAPI cb_dec(void *ud, CUVIDPICPARAMS *pp) { DS *s=(DS*)ud; return fn_cuvidDecode(s->dec,pp)==CUDA_SUCCESS; }
static int CUDAAPI cb_disp(void *ud, CUVIDPARSERDISPINFO *di) {
    DS *s=(DS*)ud; unsigned long long dp=0; unsigned int p=0;
    CUVIDPROCPARAMS pp; memset(&pp,0,sizeof(pp)); pp.progressive_frame=1;
    if(fn_cuvidMap(s->dec,di->picture_index,&dp,&p,&pp)!=CUDA_SUCCESS) return 0;
    CUDA_MEMCPY2D cp; memset(&cp,0,sizeof(cp));
    cp.srcMemoryType=CU_MEMORYTYPE_DEVICE; cp.srcDevice=(CUdeviceptr)dp; cp.srcPitch=p;
    cp.dstMemoryType=CU_MEMORYTYPE_DEVICE; cp.dstDevice=s->d_dst; cp.dstPitch=s->pitch;
    cp.WidthInBytes=(size_t)s->W; cp.Height=(size_t)s->H;
    fn_cuMemcpy2D(&cp); fn_cuvidUnmap(s->dec,dp); s->ready=1; return 1;
}

static void bench_entropy(CUcontext ctx, const char *label, int is_hevc, int W, int H, int with_pilots, float w_std, int iters) {
    CUdeviceptr d_in=0, d_out=0; size_t pitch=0;
    fn_cuMemAllocPitch(&d_in,  &pitch, (size_t)W, (size_t)H*3/2, 16);
    fn_cuMemAllocPitch(&d_out, &pitch, (size_t)W, (size_t)H*3/2, 16);
    fn_cuMemsetD8(d_in, 128, pitch*(size_t)H*3/2);
    uint8_t *hin = (uint8_t*)malloc(pitch*(size_t)H);
    memset(hin, 128, pitch*(size_t)H);
    int mbw=W/16, mbh=H/16, nmbs=mbw*mbh;
    uint32_t rng = 0x12345678u;
    for(int mb=0;mb<nmbs;mb++){
        int mby=mb/mbw, mbx=mb%mbw;
        if (with_pilots) {
            uint32_t pr = 0x9E3779B9u ^ ((uint32_t)mb*2654435761u);
            for(int y=0;y<4;y++) for(int x=0;x<4;x++) hin[(size_t)(mby*16+y)*pitch+mbx*16+x] = (xr32(&pr)&1)?255:0;
            for(int y=0;y<4;y++) for(int x=0;x<4;x++) hin[(size_t)(mby*16+12+y)*pitch+mbx*16+12+x] = (xr32(&pr)&1)?255:0;
        }
        for(int b=1;b<=14;b++){
            int by=(b>>2)*4, bx=(b&3)*4;
            for(int y=0;y<4;y++) for(int x=0;x<4;x++){
                /* Approx Gaussian(0, 1) via sum of 4 uniforms */
                float g = (((int)(xr32(&rng)&255)+(int)(xr32(&rng)&255)+(int)(xr32(&rng)&255)+(int)(xr32(&rng)&255)) - 510.0f) / 147.0f;
                int v = (int)lrintf(g * w_std);
                if (v > 120) v = 120;
                if (v < -120) v = -120;
                hin[(size_t)(mby*16+by+y)*pitch+mbx*16+bx+x] = (uint8_t)(128 + v);
            }
        }
    }
    fn_cuMemcpyHtoD(d_in, hin, pitch*(size_t)H);

    void *enc = NULL;
    NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS sp; memset(&sp,0,sizeof(sp));
    sp.version=NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER; sp.deviceType=NV_ENC_DEVICE_TYPE_CUDA;
    sp.device=ctx; sp.apiVersion=NVENCAPI_VERSION;
    nv.nvEncOpenEncodeSessionEx(&sp,&enc);
    GUID g = is_hevc ? NV_ENC_CODEC_HEVC_GUID : NV_ENC_CODEC_H264_GUID;
    NV_ENC_PRESET_CONFIG pc; memset(&pc,0,sizeof(pc)); pc.version=NV_ENC_PRESET_CONFIG_VER; pc.presetCfg.version=NV_ENC_CONFIG_VER;
    nv.nvEncGetEncodePresetConfigEx(enc, g, NV_ENC_PRESET_P1_GUID, NV_ENC_TUNING_INFO_LOSSLESS, &pc);
    NV_ENC_CONFIG cfg=pc.presetCfg; cfg.gopLength=1; cfg.frameIntervalP=1;
    if (is_hevc) { cfg.encodeCodecConfig.hevcConfig.idrPeriod=1; cfg.encodeCodecConfig.hevcConfig.repeatSPSPPS=1; }
    else { cfg.encodeCodecConfig.h264Config.idrPeriod=1; cfg.encodeCodecConfig.h264Config.repeatSPSPPS=1; cfg.encodeCodecConfig.h264Config.entropyCodingMode=NV_ENC_H264_ENTROPY_CODING_MODE_CAVLC; }
    NV_ENC_INITIALIZE_PARAMS ip; memset(&ip,0,sizeof(ip));
    ip.version=NV_ENC_INITIALIZE_PARAMS_VER; ip.encodeGUID=g; ip.presetGUID=NV_ENC_PRESET_P1_GUID;
    ip.tuningInfo=NV_ENC_TUNING_INFO_LOSSLESS; ip.encodeWidth=(uint32_t)W; ip.encodeHeight=(uint32_t)H;
    ip.darWidth=(uint32_t)W; ip.darHeight=(uint32_t)H; ip.frameRateNum=60; ip.frameRateDen=1; ip.enablePTD=1; ip.encodeConfig=&cfg;
    nv.nvEncInitializeEncoder(enc,&ip);

    NV_ENC_REGISTER_RESOURCE rr; memset(&rr,0,sizeof(rr)); rr.version=NV_ENC_REGISTER_RESOURCE_VER;
    rr.resourceType=NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR; rr.width=(uint32_t)W; rr.height=(uint32_t)H; rr.pitch=(uint32_t)pitch;
    rr.resourceToRegister=(void*)d_in; rr.bufferFormat=NV_ENC_BUFFER_FORMAT_NV12; rr.bufferUsage=NV_ENC_INPUT_IMAGE;
    nv.nvEncRegisterResource(enc,&rr);
    NV_ENC_MAP_INPUT_RESOURCE mr; memset(&mr,0,sizeof(mr)); mr.version=NV_ENC_MAP_INPUT_RESOURCE_VER; mr.registeredResource=rr.registeredResource;
    nv.nvEncMapInputResource(enc,&mr);
    NV_ENC_CREATE_BITSTREAM_BUFFER bb; memset(&bb,0,sizeof(bb)); bb.version=NV_ENC_CREATE_BITSTREAM_BUFFER_VER;
    nv.nvEncCreateBitstreamBuffer(enc,&bb);
    NV_ENC_PIC_PARAMS pic; memset(&pic,0,sizeof(pic)); pic.version=NV_ENC_PIC_PARAMS_VER;
    pic.inputWidth=(uint32_t)W; pic.inputHeight=(uint32_t)H; pic.inputPitch=(uint32_t)pitch;
    pic.inputBuffer=mr.mappedResource; pic.outputBitstream=bb.bitstreamBuffer;
    pic.bufferFmt=NV_ENC_BUFFER_FORMAT_NV12; pic.pictureStruct=NV_ENC_PIC_STRUCT_FRAME; pic.pictureType=NV_ENC_PIC_TYPE_IDR;

    nv.nvEncEncodePicture(enc,&pic);
    NV_ENC_LOCK_BITSTREAM lb; memset(&lb,0,sizeof(lb)); lb.version=NV_ENC_LOCK_BITSTREAM_VER; lb.outputBitstream=bb.bitstreamBuffer;
    nv.nvEncLockBitstream(enc,&lb);
    uint32_t bsz = lb.bitstreamSizeInBytes;
    uint8_t *bs = (uint8_t*)malloc(bsz); memcpy(bs, lb.bitstreamBufferPtr, bsz);
    nv.nvEncUnlockBitstream(enc,bb.bitstreamBuffer);

    double e0 = now_s();
    for(int i=0;i<iters;i++) { nv.nvEncEncodePicture(enc,&pic); nv.nvEncLockBitstream(enc,&lb); nv.nvEncUnlockBitstream(enc,bb.bitstreamBuffer); }
    double enc_fps = iters / (now_s() - e0);

    nv.nvEncDestroyBitstreamBuffer(enc,bb.bitstreamBuffer);
    nv.nvEncUnmapInputResource(enc,mr.mappedResource); nv.nvEncUnregisterResource(enc,rr.registeredResource);
    nv.nvEncDestroyEncoder(enc);

    DS ds; memset(&ds,0,sizeof(ds)); ds.d_dst=d_out; ds.pitch=pitch; ds.W=W; ds.H=H;
    CUvideoparser parser=NULL; CUVIDPARSERPARAMS pp; memset(&pp,0,sizeof(pp));
    pp.CodecType = is_hevc ? cudaVideoCodec_HEVC : cudaVideoCodec_H264;
    pp.ulMaxNumDecodeSurfaces=8; pp.ulMaxDisplayDelay=0; pp.pUserData=&ds;
    pp.pfnSequenceCallback=cb_seq; pp.pfnDecodePicture=cb_dec; pp.pfnDisplayPicture=cb_disp;
    fn_cuvidCreateParser(&parser,&pp);
    CUVIDSOURCEDATAPACKET pkt; memset(&pkt,0,sizeof(pkt)); pkt.payload=bs; pkt.payload_size=bsz; pkt.flags=CUVID_PKT_ENDOFPICTURE;
    CUVIDSOURCEDATAPACKET fl; memset(&fl,0,sizeof(fl)); fl.flags=CUVID_PKT_ENDOFSTREAM;
    ds.ready=0; fn_cuvidParse(parser,&pkt); if(!ds.ready) fn_cuvidParse(parser,&fl);
    fn_cuCtxSynchronize();

    double d0 = now_s();
    for(int i=0;i<iters;i++){ ds.ready=0; fn_cuvidParse(parser,&pkt); if(!ds.ready) fn_cuvidParse(parser,&fl); }
    fn_cuCtxSynchronize();
    double dec_fps = iters / (now_s() - d0);
    double pix = (double)W*(double)H;
    printf("[%-24s %4dx%-4d std=%4.1f pil=%d] bs=%7uB (%4.2f bpp) | enc=%5.1f | dec=%5.1f FPS (%5.2f ms, %.3f Gpx/s, %5.1f MB/s)\n",
           label, W, H, w_std, with_pilots, bsz, 8.0*bsz/pix, enc_fps, dec_fps, 1e3/dec_fps, dec_fps*pix/1e9, dec_fps*bsz/1e6);

    fn_cuvidDestroyParser(parser); if(ds.dec) fn_cuvidDestroyDec(ds.dec);
    fn_cuMemFree(d_in); fn_cuMemFree(d_out); free(hin); free(bs);
}

int main(void) {
    void *lc=dlopen("libcuda.so.1",RTLD_LAZY), *lv=dlopen("libnvcuvid.so.1",RTLD_LAZY), *le=dlopen("libnvidia-encode.so.1",RTLD_LAZY);
    fn_cuInit=(p_cuInit)dlsym(lc,"cuInit"); fn_cuDeviceGet=(p_cuDeviceGet)dlsym(lc,"cuDeviceGet");
    fn_cuCtxCreate=(p_cuCtxCreate_v2)dlsym(lc,"cuCtxCreate_v2"); fn_cuCtxDestroy=(p_cuCtxDestroy_v2)dlsym(lc,"cuCtxDestroy_v2");
    fn_cuCtxSynchronize=(p_cuCtxSynchronize)dlsym(lc,"cuCtxSynchronize"); fn_cuMemAllocPitch=(p_cuMemAllocPitch_v2)dlsym(lc,"cuMemAllocPitch_v2");
    fn_cuMemFree=(p_cuMemFree_v2)dlsym(lc,"cuMemFree_v2"); fn_cuMemcpyHtoD=(p_cuMemcpyHtoD_v2)dlsym(lc,"cuMemcpyHtoD_v2");
    fn_cuMemcpy2D=(p_cuMemcpy2D_v2)dlsym(lc,"cuMemcpy2D_v2"); fn_cuMemsetD8=(p_cuMemsetD8_v2)dlsym(lc,"cuMemsetD8_v2");
    fn_cuvidCreateParser=(p_cuvidCreateVideoParser)dlsym(lv,"cuvidCreateVideoParser");
    fn_cuvidParse=(p_cuvidParseVideoData)dlsym(lv,"cuvidParseVideoData");
    fn_cuvidDestroyParser=(p_cuvidDestroyVideoParser)dlsym(lv,"cuvidDestroyVideoParser");
    fn_cuvidCreateDec=(p_cuvidCreateDecoder)dlsym(lv,"cuvidCreateDecoder");
    fn_cuvidDecode=(p_cuvidDecodePicture)dlsym(lv,"cuvidDecodePicture");
    fn_cuvidMap=(p_cuvidMapVideoFrame64)dlsym(lv,"cuvidMapVideoFrame64");
    fn_cuvidUnmap=(p_cuvidUnmapVideoFrame64)dlsym(lv,"cuvidUnmapVideoFrame64");
    fn_cuvidDestroyDec=(p_cuvidDestroyDecoder)dlsym(lv,"cuvidDestroyDecoder");
    p_NvEncodeAPICreateInstance fn_nv=(p_NvEncodeAPICreateInstance)dlsym(le,"NvEncodeAPICreateInstance");
    fn_cuInit(0); CUdevice dev; CUcontext ctx; fn_cuDeviceGet(&dev,0); fn_cuCtxCreate(&ctx,0,dev);
    nv.version=NV_ENCODE_API_FUNCTION_LIST_VER; fn_nv(&nv);

    printf("=== ENTROPY-DRIVEN NVDEC SPEEDUP SWEEP (4096x2160 & 4096x4096) ===\n");
    bench_entropy(ctx, "HEVC-baseline-2pil",   1, 4096, 2160, 1, 14.0f, 20);
    bench_entropy(ctx, "HEVC-flatpil-std14",   1, 4096, 2160, 0, 14.0f, 20);
    bench_entropy(ctx, "HEVC-flatpil-std7",    1, 4096, 2160, 0,  7.0f, 20);
    bench_entropy(ctx, "HEVC-flatpil-std4",    1, 4096, 2160, 0,  4.0f, 20);
    bench_entropy(ctx, "HEVC-flatpil-std2.5",  1, 4096, 2160, 0,  2.5f, 20);
    bench_entropy(ctx, "CAVLC-baseline-2pil",  0, 4096, 2160, 1, 14.0f, 20);
    bench_entropy(ctx, "CAVLC-flatpil-std14",  0, 4096, 2160, 0, 14.0f, 20);
    bench_entropy(ctx, "CAVLC-flatpil-std7",   0, 4096, 2160, 0,  7.0f, 20);
    bench_entropy(ctx, "CAVLC-flatpil-std4",   0, 4096, 2160, 0,  4.0f, 20);
    bench_entropy(ctx, "CAVLC-flatpil-std2.5", 0, 4096, 2160, 0,  2.5f, 20);
    bench_entropy(ctx, "HEVC-4Kx4K-flat-std14",1, 4096, 4096, 0, 14.0f, 10);
    bench_entropy(ctx, "HEVC-4Kx4K-flat-std4", 1, 4096, 4096, 0,  4.0f, 10);
    bench_entropy(ctx, "HEVC-4Kx4K-flat-std2.5",1,4096, 4096, 0,  2.5f, 10);

    fn_cuCtxDestroy(ctx);
    return 0;
}
