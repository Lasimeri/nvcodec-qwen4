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
typedef CUresult (*p_cuMemAlloc_v2)(CUdeviceptr *, size_t);
typedef CUresult (*p_cuMemAllocPitch_v2)(CUdeviceptr *, size_t *, size_t, size_t, unsigned int);
typedef CUresult (*p_cuMemFree_v2)(CUdeviceptr);
typedef CUresult (*p_cuMemcpyHtoD_v2)(CUdeviceptr, const void *, size_t);
typedef CUresult (*p_cuMemcpyDtoH_v2)(void *, CUdeviceptr, size_t);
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

static p_cuInit fn_cuInit;
static p_cuDeviceGet fn_cuDeviceGet;
static p_cuCtxCreate_v2 fn_cuCtxCreate;
static p_cuCtxDestroy_v2 fn_cuCtxDestroy;
static p_cuCtxSynchronize fn_cuCtxSynchronize;
static p_cuMemAlloc_v2 fn_cuMemAlloc;
static p_cuMemAllocPitch_v2 fn_cuMemAllocPitch;
static p_cuMemFree_v2 fn_cuMemFree;
static p_cuMemcpyHtoD_v2 fn_cuMemcpyHtoD;
static p_cuMemcpyDtoH_v2 fn_cuMemcpyDtoH;
static p_cuMemcpy2D_v2 fn_cuMemcpy2D;
static p_cuMemsetD8_v2 fn_cuMemsetD8;
static p_cuvidCreateVideoParser fn_cuvidCreateParser;
static p_cuvidParseVideoData fn_cuvidParse;
static p_cuvidDestroyVideoParser fn_cuvidDestroyParser;
static p_cuvidCreateDecoder fn_cuvidCreateDec;
static p_cuvidDecodePicture fn_cuvidDecode;
static p_cuvidMapVideoFrame64 fn_cuvidMap;
static p_cuvidUnmapVideoFrame64 fn_cuvidUnmap;
static p_cuvidDestroyDecoder fn_cuvidDestroyDec;
static NV_ENCODE_API_FUNCTION_LIST nv;

static double now_s(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC,&ts); return ts.tv_sec + ts.tv_nsec*1e-9; }
static uint32_t xr32(uint32_t *st) { uint32_t x=*st; x^=x<<13; x^=x>>17; x^=x<<5; *st=x; return x; }

static void wht4(const int in[16], int out[16]) {
    int m[16];
    for (int i=0;i<4;i++){
        int a0=in[i*4]+in[i*4+3], a1=in[i*4+1]+in[i*4+2], a2=in[i*4+1]-in[i*4+2], a3=in[i*4]-in[i*4+3];
        m[i*4]=a0+a1; m[i*4+1]=a2+a3; m[i*4+2]=a0-a1; m[i*4+3]=a3-a2;
    }
    for (int j=0;j<4;j++){
        int b0=m[j]+m[12+j], b1=m[4+j]+m[8+j], b2=m[4+j]-m[8+j], b3=m[j]-m[12+j];
        out[j]=b0+b1; out[4+j]=b2+b3; out[8+j]=b0-b1; out[12+j]=b3-b2;
    }
}

typedef struct {
    CUvideodecoder dec;
    CUdeviceptr d_dst;
    size_t pitch;
    int W, H, is_444;
    int disp_cnt;
    int skip_copy;
} DecCtx;

static int CUDAAPI t_seq(void *ud, CUVIDEOFORMAT *f) {
    DecCtx *s=(DecCtx*)ud; if(s->dec) return 8;
    CUVIDDECODECREATEINFO ci; memset(&ci,0,sizeof(ci));
    ci.ulWidth=f->coded_width; ci.ulHeight=f->coded_height; ci.ulNumDecodeSurfaces=8;
    ci.CodecType=f->codec; ci.ChromaFormat=f->chroma_format; ci.ulCreationFlags=cudaVideoCreate_PreferCUVID;
    ci.ulMaxWidth=f->coded_width; ci.ulMaxHeight=f->coded_height;
    ci.display_area.right=(short)s->W; ci.display_area.bottom=(short)s->H;
    ci.OutputFormat = s->is_444 ? cudaVideoSurfaceFormat_YUV444 : cudaVideoSurfaceFormat_NV12;
    ci.DeinterlaceMode=cudaVideoDeinterlaceMode_Weave;
    ci.ulTargetWidth=(tcu_ulong)s->W; ci.ulTargetHeight=(tcu_ulong)s->H; ci.ulNumOutputSurfaces=2;
    if (fn_cuvidCreateDec(&s->dec,&ci)!=CUDA_SUCCESS) { printf("  cuvidCreateDecoder fail fmt=%d\n", (int)ci.OutputFormat); return 0; }
    return 8;
}
static int CUDAAPI t_dec(void *ud, CUVIDPICPARAMS *pp) { DecCtx *s=(DecCtx*)ud; return fn_cuvidDecode(s->dec,pp)==CUDA_SUCCESS; }
static int CUDAAPI t_disp(void *ud, CUVIDPARSERDISPINFO *di) {
    DecCtx *s=(DecCtx*)ud; unsigned long long dp=0; unsigned int p=0;
    CUVIDPROCPARAMS pp; memset(&pp,0,sizeof(pp)); pp.progressive_frame=1;
    if(fn_cuvidMap(s->dec,di->picture_index,&dp,&p,&pp)!=CUDA_SUCCESS) return 0;
    if (!s->skip_copy && s->d_dst) {
        CUDA_MEMCPY2D cp; memset(&cp,0,sizeof(cp));
        cp.srcMemoryType=CU_MEMORYTYPE_DEVICE; cp.srcDevice=(CUdeviceptr)dp; cp.srcPitch=p;
        cp.dstMemoryType=CU_MEMORYTYPE_DEVICE; cp.dstDevice=s->d_dst; cp.dstPitch=s->pitch;
        cp.WidthInBytes=(size_t)s->W; cp.Height=(size_t)(s->is_444 ? s->H*3 : s->H);
        fn_cuMemcpy2D(&cp);
    }
    fn_cuvidUnmap(s->dec,dp);
    s->disp_cnt++;
    return 1;
}

/* Test QP sweep (HEVC & H.264 CAVLC) + pipelined vs flush decode + end-to-end ME-Only dot SQNR */
static void probe_qp_e2e(CUcontext ctx, const char *label, int is_hevc, int cavlc, int qp, int is_444, int W, int H, int iters, int n_pilots) {
    int mbw=W/16, mbh=H/16, nmbs=mbw*mbh;
    int data_blks = (n_pilots == 1) ? 15 : 14;
    size_t surf_h = is_444 ? (size_t)H*3 : (size_t)H*3/2;
    CUdeviceptr d_in=0, d_out=0, d_inp=0, d_mv=0; size_t pitch=0;
    fn_cuMemAllocPitch(&d_in,  &pitch, (size_t)W, surf_h, 16);
    fn_cuMemAllocPitch(&d_out, &pitch, (size_t)W, surf_h, 16);
    fn_cuMemAllocPitch(&d_inp, &pitch, (size_t)W, (size_t)H*3/2, 16);
    size_t mv_sz = (size_t)nmbs*sizeof(NV_ENC_H264_MV_DATA) + 1048576;
    fn_cuMemAlloc(&d_mv, mv_sz);
    fn_cuMemsetD8(d_in,  128, pitch*surf_h);
    fn_cuMemsetD8(d_out, 128, pitch*surf_h);
    fn_cuMemsetD8(d_inp, 128, pitch*(size_t)H*3/2);

    uint8_t *hin  = (uint8_t*)malloc(pitch*surf_h);
    uint8_t *hout = (uint8_t*)malloc(pitch*surf_h);
    uint8_t *hinp = (uint8_t*)malloc(pitch*(size_t)H);
    memset(hin, 128, pitch*surf_h); memset(hinp, 128, pitch*(size_t)H);

    int32_t *exp_dot = (int32_t*)malloc((size_t)nmbs*sizeof(int32_t));
    uint32_t rng = 0xBEEF1234u;
    int sv[15][16], bsv[15][16];
    for(int db=0;db<data_blks;db++){ for(int i=0;i<16;i++) sv[db][i]=(xr32(&rng)&1)?1:-1; wht4(sv[db],bsv[db]); }

    /* Populate realistic pilot-locked Gaussian weights (std ~ 18, |wh| <= 104) */
    for(int mb=0;mb<nmbs;mb++){
        int mby=mb/mbw, mbx=mb%mbw;
        uint32_t pr = 0x9E3779B9u ^ ((uint32_t)mb*2654435761u);
        for(int y=0;y<4;y++){
            uint8_t *r0=hin+(size_t)(mby*16+y)*pitch+mbx*16, *i0=hinp+(size_t)(mby*16+y)*pitch+mbx*16;
            for(int x=0;x<4;x++){ uint8_t v=(xr32(&pr)&1)?255:0; r0[x]=i0[x]=v; }
        }
        if (n_pilots == 2) {
            for(int y=0;y<4;y++){
                uint8_t *r1=hin+(size_t)(mby*16+12+y)*pitch+mbx*16+12, *i1=hinp+(size_t)(mby*16+12+y)*pitch+mbx*16+12;
                for(int x=0;x<4;x++){ uint8_t v=(xr32(&pr)&1)?255:0; r1[x]=i1[x]=v; }
            }
        }
        int32_t dot = 0;
        for(int db=0;db<data_blks;db++){
            int b = db + 1; int by=(b>>2)*4, bx=(b&3)*4;
            int wq[16], wh[16];
            for(int i=0;i<16;i++) {
                int v = (int)(xr32(&rng)%17) + (int)(xr32(&rng)%17) - 16; /* [-16, 16] Gaussian-like, |wh|<=96 */
                wq[i] = v;
            }
            wht4(wq, wh);
            for(int i=0;i<16;i++) dot += wh[i] * sv[db][i];
            for(int y=0;y<4;y++){
                uint8_t *rp=hin+(size_t)(mby*16+by+y)*pitch+mbx*16+bx;
                uint8_t *ip=hinp+(size_t)(mby*16+by+y)*pitch+mbx*16+bx;
                for(int x=0;x<4;x++){ rp[x]=(uint8_t)(128+wq[y*4+x]); ip[x]=(uint8_t)(128+7*bsv[db][y*4+x]); }
            }
        }
        exp_dot[mb] = dot;
    }
    if (is_444) {
        /* Copy distinct weight frames into U and V planes too */
        memcpy(hin + pitch*(size_t)H,     hin, pitch*(size_t)H);
        memcpy(hin + pitch*(size_t)H*2,   hin, pitch*(size_t)H);
    }
    fn_cuMemcpyHtoD(d_in, hin, pitch*surf_h);
    fn_cuMemcpyHtoD(d_inp, hinp, pitch*(size_t)H);

    /* Encode via NVENC */
    void *enc = NULL;
    NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS sp; memset(&sp,0,sizeof(sp));
    sp.version=NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER; sp.deviceType=NV_ENC_DEVICE_TYPE_CUDA;
    sp.device=ctx; sp.apiVersion=NVENCAPI_VERSION;
    nv.nvEncOpenEncodeSessionEx(&sp,&enc);

    GUID g = is_hevc ? NV_ENC_CODEC_HEVC_GUID : NV_ENC_CODEC_H264_GUID;
    NV_ENC_TUNING_INFO tune = (qp == 0) ? NV_ENC_TUNING_INFO_LOSSLESS : NV_ENC_TUNING_INFO_ULTRA_LOW_LATENCY;
    NV_ENC_PRESET_CONFIG pc; memset(&pc,0,sizeof(pc)); pc.version=NV_ENC_PRESET_CONFIG_VER; pc.presetCfg.version=NV_ENC_CONFIG_VER;
    NVENCSTATUS st = nv.nvEncGetEncodePresetConfigEx(enc, g, NV_ENC_PRESET_P1_GUID, tune, &pc);
    if (st != NV_ENC_SUCCESS) { printf("[%-20s] preset fail rc=%d\n", label, (int)st); nv.nvEncDestroyEncoder(enc); goto out; }
    NV_ENC_CONFIG cfg = pc.presetCfg;
    cfg.gopLength = 1; cfg.frameIntervalP = 1;
    if (qp > 0) {
        cfg.rcParams.rateControlMode = NV_ENC_PARAMS_RC_CONSTQP;
        cfg.rcParams.constQP.qpIntra = (uint32_t)qp;
        cfg.rcParams.constQP.qpInterP = (uint32_t)qp;
        cfg.rcParams.constQP.qpInterB = (uint32_t)qp;
    }
    if (is_hevc) {
        cfg.encodeCodecConfig.hevcConfig.idrPeriod = 1;
        cfg.encodeCodecConfig.hevcConfig.repeatSPSPPS = 1;
        if (is_444) cfg.encodeCodecConfig.hevcConfig.chromaFormatIDC = 3;
    } else {
        cfg.encodeCodecConfig.h264Config.idrPeriod = 1;
        cfg.encodeCodecConfig.h264Config.repeatSPSPPS = 1;
        cfg.encodeCodecConfig.h264Config.entropyCodingMode = cavlc ? NV_ENC_H264_ENTROPY_CODING_MODE_CAVLC : NV_ENC_H264_ENTROPY_CODING_MODE_CABAC;
        if (is_444) cfg.encodeCodecConfig.h264Config.chromaFormatIDC = 3;
    }

    NV_ENC_INITIALIZE_PARAMS ip; memset(&ip,0,sizeof(ip));
    ip.version=NV_ENC_INITIALIZE_PARAMS_VER; ip.encodeGUID=g; ip.presetGUID=NV_ENC_PRESET_P1_GUID;
    ip.tuningInfo=tune; ip.encodeWidth=(uint32_t)W; ip.encodeHeight=(uint32_t)H;
    ip.darWidth=(uint32_t)W; ip.darHeight=(uint32_t)H; ip.frameRateNum=60; ip.frameRateDen=1;
    ip.enablePTD=1; ip.encodeConfig=&cfg;
    st = nv.nvEncInitializeEncoder(enc, &ip);
    if (st != NV_ENC_SUCCESS) { printf("[%-20s] init fail rc=%d (%s)\n", label, (int)st, nv.nvEncGetLastErrorString(enc)); nv.nvEncDestroyEncoder(enc); goto out; }

    NV_ENC_BUFFER_FORMAT bfmt = is_444 ? NV_ENC_BUFFER_FORMAT_YUV444 : NV_ENC_BUFFER_FORMAT_NV12;
    NV_ENC_REGISTER_RESOURCE rr; memset(&rr,0,sizeof(rr)); rr.version=NV_ENC_REGISTER_RESOURCE_VER;
    rr.resourceType=NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR; rr.width=(uint32_t)W; rr.height=(uint32_t)H; rr.pitch=(uint32_t)pitch;
    rr.resourceToRegister=(void*)d_in; rr.bufferFormat=bfmt; rr.bufferUsage=NV_ENC_INPUT_IMAGE;
    st = nv.nvEncRegisterResource(enc,&rr);
    if (st != NV_ENC_SUCCESS) { printf("[%-20s] reg fail rc=%d\n", label, (int)st); nv.nvEncDestroyEncoder(enc); goto out; }
    NV_ENC_MAP_INPUT_RESOURCE mr; memset(&mr,0,sizeof(mr)); mr.version=NV_ENC_MAP_INPUT_RESOURCE_VER; mr.registeredResource=rr.registeredResource;
    nv.nvEncMapInputResource(enc,&mr);
    NV_ENC_CREATE_BITSTREAM_BUFFER bs; memset(&bs,0,sizeof(bs)); bs.version=NV_ENC_CREATE_BITSTREAM_BUFFER_VER;
    nv.nvEncCreateBitstreamBuffer(enc,&bs);

    NV_ENC_PIC_PARAMS pic; memset(&pic,0,sizeof(pic)); pic.version=NV_ENC_PIC_PARAMS_VER;
    pic.inputWidth=(uint32_t)W; pic.inputHeight=(uint32_t)H; pic.inputPitch=(uint32_t)pitch;
    pic.inputBuffer=mr.mappedResource; pic.outputBitstream=bs.bitstreamBuffer;
    pic.bufferFmt=bfmt; pic.pictureStruct=NV_ENC_PIC_STRUCT_FRAME; pic.pictureType=NV_ENC_PIC_TYPE_IDR;

    nv.nvEncEncodePicture(enc,&pic);
    NV_ENC_LOCK_BITSTREAM lb; memset(&lb,0,sizeof(lb)); lb.version=NV_ENC_LOCK_BITSTREAM_VER; lb.outputBitstream=bs.bitstreamBuffer;
    nv.nvEncLockBitstream(enc,&lb);
    uint32_t bsz = lb.bitstreamSizeInBytes;
    uint8_t *bs_copy = (uint8_t*)malloc(bsz);
    memcpy(bs_copy, lb.bitstreamBufferPtr, bsz);
    nv.nvEncUnlockBitstream(enc, bs.bitstreamBuffer);

    double e0 = now_s();
    for(int i=0;i<iters;i++){
        nv.nvEncEncodePicture(enc,&pic);
        nv.nvEncLockBitstream(enc,&lb);
        nv.nvEncUnlockBitstream(enc,bs.bitstreamBuffer);
    }
    double enc_fps = iters / (now_s() - e0);

    nv.nvEncDestroyBitstreamBuffer(enc,bs.bitstreamBuffer);
    nv.nvEncUnmapInputResource(enc,mr.mappedResource);
    nv.nvEncUnregisterResource(enc,rr.registeredResource);
    nv.nvEncDestroyEncoder(enc);

    /* Decode via NVDEC: compare (A) pipelined NO-EOS vs (B) per-frame EOS */
    DecCtx ds; memset(&ds,0,sizeof(ds)); ds.d_dst=d_out; ds.pitch=pitch; ds.W=W; ds.H=H; ds.is_444=is_444;
    CUvideoparser parser=NULL;
    CUVIDPARSERPARAMS pp; memset(&pp,0,sizeof(pp));
    pp.CodecType = is_hevc ? cudaVideoCodec_HEVC : cudaVideoCodec_H264;
    pp.ulMaxNumDecodeSurfaces=8; pp.ulMaxDisplayDelay=0; pp.pUserData=&ds;
    pp.pfnSequenceCallback=t_seq; pp.pfnDecodePicture=t_dec; pp.pfnDisplayPicture=t_disp;
    fn_cuvidCreateParser(&parser,&pp);

    CUVIDSOURCEDATAPACKET pkt; memset(&pkt,0,sizeof(pkt));
    pkt.payload=bs_copy; pkt.payload_size=bsz; pkt.flags=CUVID_PKT_ENDOFPICTURE;
    CUVIDSOURCEDATAPACKET fl; memset(&fl,0,sizeof(fl)); fl.flags=CUVID_PKT_ENDOFSTREAM;

    /* Warmup */
    fn_cuvidParse(parser,&pkt); fn_cuvidParse(parser,&fl);
    fn_cuCtxSynchronize();

    /* Mode A: Pipelined stream (NO ENDOFSTREAM per frame, only 1 flush at end) */
    ds.disp_cnt = 0;
    double d0 = now_s();
    for(int i=0;i<iters;i++) fn_cuvidParse(parser,&pkt);
    fn_cuvidParse(parser,&fl);
    fn_cuCtxSynchronize();
    double dec_pipe_fps = iters / (now_s() - d0);

    /* Mode B: Single-frame latency (with immediate display check) */
    ds.disp_cnt = 0;
    d0 = now_s();
    for(int i=0;i<iters;i++) {
        int before = ds.disp_cnt;
        fn_cuvidParse(parser,&pkt);
        if (ds.disp_cnt == before) fn_cuvidParse(parser,&fl);
    }
    fn_cuCtxSynchronize();
    double dec_sync_fps = iters / (now_s() - d0);

    /* Check pixel RMSE on luma plane */
    fn_cuMemcpyDtoH(hout, d_out, pitch*(size_t)H);
    double pe2 = 0; int perr = 0;
    for(int y=0;y<H;y++) for(int x=0;x<W;x++){
        int d = (int)hout[(size_t)y*pitch+x] - (int)hin[(size_t)y*pitch+x];
        if (d) perr++;
        pe2 += (double)d*d;
    }
    double rmse = sqrt(pe2 / ((double)W*H));

    /* Feed decoded luma d_out straight into H.264 ME-Only to verify MV lock & dot-product SQNR! */
    int mv_err = -1; double dot_sqnr = 0.0;
    {
        void *me_enc = NULL; nv.nvEncOpenEncodeSessionEx(&sp,&me_enc);
        NV_ENC_CONFIG mcfg; memset(&mcfg,0,sizeof(mcfg)); mcfg.version=NV_ENC_CONFIG_VER;
        mcfg.encodeCodecConfig.h264MeOnlyConfig.disablePartition8x16=1;
        mcfg.encodeCodecConfig.h264MeOnlyConfig.disablePartition16x8=1;
        mcfg.encodeCodecConfig.h264MeOnlyConfig.disablePartition8x8=1;
        mcfg.encodeCodecConfig.h264MeOnlyConfig.disableIntraSearch=1;
        NV_ENC_INITIALIZE_PARAMS mip; memset(&mip,0,sizeof(mip));
        mip.version=NV_ENC_INITIALIZE_PARAMS_VER; mip.encodeGUID=NV_ENC_CODEC_H264_GUID; mip.presetGUID=NV_ENC_PRESET_P1_GUID;
        mip.encodeWidth=(uint32_t)W; mip.encodeHeight=(uint32_t)H; mip.darWidth=(uint32_t)W; mip.darHeight=(uint32_t)H;
        mip.frameRateNum=60; mip.frameRateDen=1; mip.enablePTD=0; mip.enableMEOnlyMode=1; mip.enableOutputInVidmem=1; mip.encodeConfig=&mcfg;
        if (nv.nvEncInitializeEncoder(me_enc,&mip) == NV_ENC_SUCCESS) {
            NV_ENC_REGISTER_RESOURCE r1; NV_ENC_MAP_INPUT_RESOURCE m1;
            NV_ENC_REGISTERED_PTR rrr, rri, rrm; NV_ENC_INPUT_PTR mrr, mri; NV_ENC_OUTPUT_PTR mrm;
            memset(&r1,0,sizeof(r1)); r1.version=NV_ENC_REGISTER_RESOURCE_VER; r1.resourceType=NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR;
            r1.width=(uint32_t)W; r1.height=(uint32_t)H; r1.pitch=(uint32_t)pitch; r1.bufferFormat=NV_ENC_BUFFER_FORMAT_NV12; r1.bufferUsage=NV_ENC_INPUT_IMAGE;
            r1.resourceToRegister=(void*)d_out; nv.nvEncRegisterResource(me_enc,&r1); rrr=r1.registeredResource;
            memset(&m1,0,sizeof(m1)); m1.version=NV_ENC_MAP_INPUT_RESOURCE_VER; m1.registeredResource=rrr; nv.nvEncMapInputResource(me_enc,&m1); mrr=m1.mappedResource;
            r1.resourceToRegister=(void*)d_inp; r1.registeredResource=NULL; nv.nvEncRegisterResource(me_enc,&r1); rri=r1.registeredResource;
            memset(&m1,0,sizeof(m1)); m1.version=NV_ENC_MAP_INPUT_RESOURCE_VER; m1.registeredResource=rri; nv.nvEncMapInputResource(me_enc,&m1); mri=m1.mappedResource;
            memset(&r1,0,sizeof(r1)); r1.version=NV_ENC_REGISTER_RESOURCE_VER; r1.resourceType=NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR;
            r1.width=(uint32_t)mv_sz; r1.height=1; r1.pitch=(uint32_t)mv_sz; r1.resourceToRegister=(void*)d_mv;
            r1.bufferFormat=NV_ENC_BUFFER_FORMAT_U8; r1.bufferUsage=NV_ENC_OUTPUT_MOTION_VECTOR;
            nv.nvEncRegisterResource(me_enc,&r1); rrm=r1.registeredResource;
            memset(&m1,0,sizeof(m1)); m1.version=NV_ENC_MAP_INPUT_RESOURCE_VER; m1.registeredResource=rrm; nv.nvEncMapInputResource(me_enc,&m1); mrm=m1.mappedResource;
            NV_ENC_MEONLY_PARAMS me; memset(&me,0,sizeof(me)); me.version=NV_ENC_MEONLY_PARAMS_VER;
            me.inputWidth=(uint32_t)W; me.inputHeight=(uint32_t)H; me.inputBuffer=mri; me.referenceFrame=mrr; me.mvBuffer=mrm; me.bufferFmt=NV_ENC_BUFFER_FORMAT_NV12;
            nv.nvEncRunMotionEstimationOnly(me_enc,&me);
            fn_cuCtxSynchronize();
            NV_ENC_H264_MV_DATA *hm = (NV_ENC_H264_MV_DATA*)malloc((size_t)nmbs*sizeof(NV_ENC_H264_MV_DATA));
            fn_cuMemcpyDtoH(hm, d_mv, (size_t)nmbs*sizeof(NV_ENC_H264_MV_DATA));
            mv_err = 0; double sig=0, err=0;
            int64_t base = (int64_t)data_blks * 128 * 7;
            for(int mb=0;mb<nmbs;mb++){
                if (hm[mb].mv[0].mvx != 0 || hm[mb].mv[0].mvy != 0) mv_err++;
                int64_t got = 2LL * (base - (int64_t)hm[mb].mbCost);
                double d = (double)(got - exp_dot[mb]);
                sig += (double)exp_dot[mb]*(double)exp_dot[mb];
                err += d*d;
            }
            dot_sqnr = (err == 0.0) ? 999.0 : 10.0 * log10(sig / err);
            free(hm);
            nv.nvEncUnmapInputResource(me_enc,mrm); nv.nvEncUnmapInputResource(me_enc,mrr); nv.nvEncUnmapInputResource(me_enc,mri);
            nv.nvEncUnregisterResource(me_enc,rrm); nv.nvEncUnregisterResource(me_enc,rrr); nv.nvEncUnregisterResource(me_enc,rri);
        }
        nv.nvEncDestroyEncoder(me_enc);
    }

    double eff_planes = is_444 ? 3.0 : 1.0;
    double pix = (double)W*(double)H * eff_planes;
    printf("[%-20s %4dx%-4d QP=%2d P=%d] bs=%7uB | enc=%5.1f | dec_pipe=%5.1f (%.3f Gpx/s) | dec_sync=%5.1f (%.3f Gpx/s) | pxerr=%d rmse=%4.2f | mv_err=%d | dotSQNR=%5.1fdB\n",
           label, W, H, qp, n_pilots, bsz, enc_fps, dec_pipe_fps, dec_pipe_fps*pix/1e9, dec_sync_fps, dec_sync_fps*pix/1e9, perr, rmse, mv_err, dot_sqnr);

    fn_cuvidDestroyParser(parser); if(ds.dec) fn_cuvidDestroyDec(ds.dec);
    free(bs_copy);
out:
    fn_cuMemFree(d_in); fn_cuMemFree(d_out); fn_cuMemFree(d_inp); fn_cuMemFree(d_mv);
    free(hin); free(hout); free(hinp); free(exp_dot);
}

int main(void) {
    void *lc=dlopen("libcuda.so.1",RTLD_LAZY), *lv=dlopen("libnvcuvid.so.1",RTLD_LAZY), *le=dlopen("libnvidia-encode.so.1",RTLD_LAZY);
    fn_cuInit=(p_cuInit)dlsym(lc,"cuInit"); fn_cuDeviceGet=(p_cuDeviceGet)dlsym(lc,"cuDeviceGet");
    fn_cuCtxCreate=(p_cuCtxCreate_v2)dlsym(lc,"cuCtxCreate_v2"); fn_cuCtxDestroy=(p_cuCtxDestroy_v2)dlsym(lc,"cuCtxDestroy_v2");
    fn_cuCtxSynchronize=(p_cuCtxSynchronize)dlsym(lc,"cuCtxSynchronize");
    fn_cuMemAlloc=(p_cuMemAlloc_v2)dlsym(lc,"cuMemAlloc_v2"); fn_cuMemAllocPitch=(p_cuMemAllocPitch_v2)dlsym(lc,"cuMemAllocPitch_v2");
    fn_cuMemFree=(p_cuMemFree_v2)dlsym(lc,"cuMemFree_v2"); fn_cuMemcpyHtoD=(p_cuMemcpyHtoD_v2)dlsym(lc,"cuMemcpyHtoD_v2");
    fn_cuMemcpyDtoH=(p_cuMemcpyDtoH_v2)dlsym(lc,"cuMemcpyDtoH_v2"); fn_cuMemcpy2D=(p_cuMemcpy2D_v2)dlsym(lc,"cuMemcpy2D_v2");
    fn_cuMemsetD8=(p_cuMemsetD8_v2)dlsym(lc,"cuMemsetD8_v2");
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

    printf("=== NVDEC TURBO SWEEP: PIPELINED vs SYNC, LOSSLESS vs NEAR-LOSSLESS QP, YUV444, 1-PILOT vs 2-PILOT ===\n");
    probe_qp_e2e(ctx, "HEVC-NV12-LS",     1, 0,  0, 0, 4096, 2160, 20, 2);
    probe_qp_e2e(ctx, "HEVC-NV12-LS-1P",  1, 0,  0, 0, 4096, 2160, 20, 1);
    probe_qp_e2e(ctx, "HEVC-YUV444-LS",   1, 0,  0, 1, 4096, 2160, 10, 2);
    probe_qp_e2e(ctx, "HEVC-NV12-QP4",    1, 0,  4, 0, 4096, 2160, 20, 2);
    probe_qp_e2e(ctx, "HEVC-NV12-QP8",    1, 0,  8, 0, 4096, 2160, 20, 2);
    probe_qp_e2e(ctx, "HEVC-NV12-QP12",   1, 0, 12, 0, 4096, 2160, 20, 2);
    probe_qp_e2e(ctx, "HEVC-NV12-QP16",   1, 0, 16, 0, 4096, 2160, 20, 2);
    probe_qp_e2e(ctx, "H264-CAVLC-LS",    0, 1,  0, 0, 4096, 2160, 20, 2);
    probe_qp_e2e(ctx, "H264-CAVLC-QP4",   0, 1,  4, 0, 4096, 2160, 20, 2);
    probe_qp_e2e(ctx, "H264-CAVLC-QP8",   0, 1,  8, 0, 4096, 2160, 20, 2);
    probe_qp_e2e(ctx, "H264-CAVLC-QP12",  0, 1, 12, 0, 4096, 2160, 20, 2);
    probe_qp_e2e(ctx, "HEVC-4Kx4K-LS",    1, 0,  0, 0, 4096, 4096, 10, 2);
    probe_qp_e2e(ctx, "HEVC-4Kx4K-QP8",   1, 0,  8, 0, 4096, 4096, 10, 2);
    probe_qp_e2e(ctx, "HEVC-4Kx4K-QP12",  1, 0, 12, 0, 4096, 4096, 10, 2);

    fn_cuCtxDestroy(ctx);
    return 0;
}
