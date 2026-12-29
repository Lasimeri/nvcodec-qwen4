#define _POSIX_C_SOURCE 200809L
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

typedef CUresult (*p_cuInit)(unsigned int);
typedef CUresult (*p_cuDeviceGet)(CUdevice *, int);
typedef CUresult (*p_cuCtxCreate_v2)(CUcontext *, unsigned int, CUdevice);
typedef CUresult (*p_cuCtxSetCurrent)(CUcontext);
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
static p_cuCtxSetCurrent fn_cuCtxSetCurrent;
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

static double now_s(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}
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

/* ============================================================================
 * Minimal H.264 Annex-B Bitstream Writer (Arbitrary Resolution)
 * ============================================================================ */
typedef struct { uint8_t *buf; size_t cap, len; uint32_t bb; int bc; } BW;
static void bw_init(BW *b, size_t cap) { b->buf=(uint8_t*)malloc(cap); b->cap=cap; b->len=0; b->bb=0; b->bc=0; }
static void bw_grow(BW *b, size_t ex) { if (b->len+ex+16>b->cap){ b->cap=(b->cap+ex+1024)*2; b->buf=(uint8_t*)realloc(b->buf,b->cap);} }
static void bw_bits(BW *b, uint32_t v, int n) {
    for (int i=n-1;i>=0;i--) {
        b->bb = (b->bb<<1)|((v>>i)&1u); b->bc++;
        if (b->bc==8) { bw_grow(b,1); b->buf[b->len++]=(uint8_t)(b->bb&0xffu); b->bb=0; b->bc=0; }
    }
}
static void bw_ue(BW *b, uint32_t v) {
    uint32_t c=v+1; int bits=0; for(uint32_t t=c;t>1;t>>=1) bits++;
    bw_bits(b,0,bits); bw_bits(b,c,bits+1);
}
static void bw_se(BW *b, int32_t v) { bw_ue(b, (v<=0)?(uint32_t)(-2*v):(uint32_t)(2*v-1)); }
static void bw_align(BW *b) { if (b->bc>0) bw_bits(b,0,8-b->bc); }
static void bw_trail(BW *b) { bw_bits(b,1,1); bw_align(b); }

static void append_nal(uint8_t **out, size_t *len, size_t *cap, uint8_t hdr, const uint8_t *rbsp, size_t rlen) {
    size_t need = *len + 5 + rlen*2;
    if (need > *cap) { *cap = need*2; *out = (uint8_t*)realloc(*out, *cap); }
    uint8_t *p = *out + *len;
    *p++=0; *p++=0; *p++=0; *p++=1; *p++=hdr;
    int z=0;
    for (size_t i=0;i<rlen;i++) {
        uint8_t c=rbsp[i];
        if (z==2 && c<=3) { *p++=3; z=0; }
        *p++=c; z=(c==0)?(z+1):0;
    }
    *len = (size_t)(p - *out);
}

static void emit_sps_pps_res(uint8_t **out, size_t *len, size_t *cap, int W, int H) {
    int mbw = (W+15)/16, mbh = (H+15)/16;
    int crop_b = (mbh*16 - H)/2;
    int level = (W >= 3840 || H >= 2160) ? 52 : 42;
    BW b; bw_init(&b, 256);
    bw_bits(&b, 77, 8); bw_bits(&b, 0, 8); bw_bits(&b, (uint32_t)level, 8);
    bw_ue(&b, 0); bw_ue(&b, 4); bw_ue(&b, 0); bw_ue(&b, 4);
    bw_ue(&b, 4); bw_bits(&b, 0, 1);
    bw_ue(&b, (uint32_t)(mbw-1)); bw_ue(&b, (uint32_t)(mbh-1));
    bw_bits(&b, 1, 1); bw_bits(&b, 1, 1);
    if (crop_b > 0) {
        bw_bits(&b, 1, 1);
        bw_ue(&b, 0); bw_ue(&b, 0); bw_ue(&b, 0); bw_ue(&b, (uint32_t)crop_b);
    } else {
        bw_bits(&b, 0, 1);
    }
    bw_bits(&b, 1, 1);
    for (int i=0;i<8;i++) bw_bits(&b, 0, 1);
    bw_bits(&b, 1, 1); bw_bits(&b, 1, 1);
    bw_ue(&b, 0); bw_ue(&b, 0); bw_ue(&b, 10); bw_ue(&b, 10);
    bw_ue(&b, 0); bw_ue(&b, 4);
    bw_trail(&b);
    append_nal(out, len, cap, 0x67, b.buf, b.len);
    free(b.buf);

    bw_init(&b, 128);
    bw_ue(&b, 0); bw_ue(&b, 0);
    bw_bits(&b, 0, 1); bw_bits(&b, 0, 1); bw_ue(&b, 0);
    bw_ue(&b, 1); bw_ue(&b, 1);
    bw_bits(&b, 1, 1); bw_bits(&b, 1, 2);
    bw_se(&b, 0); bw_se(&b, 0); bw_se(&b, 0);
    bw_bits(&b, 1, 1); bw_bits(&b, 0, 1); bw_bits(&b, 0, 1);
    bw_trail(&b);
    append_nal(out, len, cap, 0x68, b.buf, b.len);
    free(b.buf);
}

static void emit_ipcm_frame(uint8_t **out, size_t *len, size_t *cap,
                            const uint8_t *yplane, size_t ypitch, int W, int H,
                            int is_idr, int frame_num, int poc_lsb) {
    int mbw = (W+15)/16, mbh = (H+15)/16;
    uint8_t uv128[128]; memset(uv128, 128, 128);
    BW b; bw_init(&b, (size_t)mbw * mbh * 400 + 65536);
    bw_ue(&b, 0); bw_ue(&b, 7); bw_ue(&b, 0);
    bw_bits(&b, (uint32_t)frame_num, 8);
    if (is_idr) bw_ue(&b, 0);
    bw_bits(&b, (uint32_t)poc_lsb, 8);
    if (is_idr) { bw_bits(&b, 0, 1); bw_bits(&b, 0, 1); } else { bw_bits(&b, 0, 1); }
    bw_se(&b, 0); bw_ue(&b, 1);
    for (int mby=0; mby<mbh; mby++) {
        for (int mbx=0; mbx<mbw; mbx++) {
            bw_ue(&b, 25); bw_align(&b); bw_grow(&b, 384);
            for (int y=0; y<16; y++) {
                int py = mby*16 + y; if (py >= H) py = H-1;
                memcpy(b.buf + b.len, yplane + (size_t)py*ypitch + mbx*16, 16);
                b.len += 16;
            }
            memcpy(b.buf + b.len, uv128, 128);
            b.len += 128;
        }
    }
    bw_trail(&b);
    append_nal(out, len, cap, is_idr ? 0x65 : 0x61, b.buf, b.len);
    free(b.buf);
}

static void emit_multislice_b(uint8_t **out, size_t *len, size_t *cap,
                              int frame_num, int poc_lsb, int log2_wd,
                              int n_slices, const int *first_mbs, const int *mb_counts,
                              const int *w_r1, const int *o_r1, const int *w_r0, const int *o_r0) {
    for (int s=0; s<n_slices; s++) {
        BW b; bw_init(&b, (size_t)mb_counts[s]*2 + 256);
        bw_ue(&b, (uint32_t)first_mbs[s]); bw_ue(&b, 6); bw_ue(&b, 0);
        bw_bits(&b, (uint32_t)frame_num, 8); bw_bits(&b, (uint32_t)poc_lsb, 8);
        bw_bits(&b, 1, 1); bw_bits(&b, 1, 1);
        bw_ue(&b, 0); bw_ue(&b, 0);
        bw_bits(&b, 0, 1); bw_bits(&b, 1, 1);
        bw_ue(&b, 0); bw_ue(&b, 1); bw_ue(&b, 3);
        bw_ue(&b, (uint32_t)log2_wd); bw_ue(&b, 0);
        bw_bits(&b, 1, 1); bw_se(&b, w_r1[s]); bw_se(&b, o_r1[s]); bw_bits(&b, 0, 1);
        bw_bits(&b, 1, 1); bw_se(&b, w_r0[s]); bw_se(&b, o_r0[s]); bw_bits(&b, 0, 1);
        bw_se(&b, 0); bw_ue(&b, 1);
        for (int m=0; m<mb_counts[s]; m++) {
            bw_ue(&b, 0); bw_ue(&b, 3);
            bw_se(&b, 0); bw_se(&b, 0); bw_se(&b, 0); bw_se(&b, 0);
            bw_ue(&b, 0);
        }
        bw_trail(&b);
        append_nal(out, len, cap, 0x01, b.buf, b.len);
        free(b.buf);
    }
}

/* ============================================================================
 * 1. NVENC ME-Only Codec & Resolution Sweep
 * ============================================================================ */
static void probe_me_codec(CUcontext ctx, const char *label, int is_hevc, int W, int H, int iters) {
    void *enc = NULL;
    NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS sp; memset(&sp, 0, sizeof(sp));
    sp.version = NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER;
    sp.deviceType = NV_ENC_DEVICE_TYPE_CUDA; sp.device = ctx; sp.apiVersion = NVENCAPI_VERSION;
    if (nv.nvEncOpenEncodeSessionEx(&sp, &enc) != NV_ENC_SUCCESS) { printf("[ME %-15s] open fail\n", label); return; }

    NV_ENC_CONFIG cfg; memset(&cfg, 0, sizeof(cfg));
    cfg.version = NV_ENC_CONFIG_VER;
    if (!is_hevc) {
        cfg.encodeCodecConfig.h264MeOnlyConfig.disablePartition8x16 = 1;
        cfg.encodeCodecConfig.h264MeOnlyConfig.disablePartition16x8 = 1;
        cfg.encodeCodecConfig.h264MeOnlyConfig.disablePartition8x8  = 1;
        cfg.encodeCodecConfig.h264MeOnlyConfig.disableIntraSearch   = 1;
    }

    NV_ENC_INITIALIZE_PARAMS ip; memset(&ip, 0, sizeof(ip));
    ip.version = NV_ENC_INITIALIZE_PARAMS_VER;
    ip.encodeGUID = is_hevc ? NV_ENC_CODEC_HEVC_GUID : NV_ENC_CODEC_H264_GUID;
    ip.presetGUID = NV_ENC_PRESET_P1_GUID;
    ip.encodeWidth = (uint32_t)W; ip.encodeHeight = (uint32_t)H;
    ip.darWidth = (uint32_t)W; ip.darHeight = (uint32_t)H;
    ip.frameRateNum = 60; ip.frameRateDen = 1;
    ip.enablePTD = 0; ip.enableMEOnlyMode = 1; ip.enableOutputInVidmem = 1;
    ip.encodeConfig = &cfg;
    NVENCSTATUS st = nv.nvEncInitializeEncoder(enc, &ip);
    if (st != NV_ENC_SUCCESS) {
        printf("[ME %-15s %4dx%-4d] init FAIL rc=%d (%s)\n", label, W, H, (int)st, nv.nvEncGetLastErrorString(enc));
        nv.nvEncDestroyEncoder(enc); return;
    }

    int mbw = W/16, mbh = H/16;
    int nmbs = mbw * mbh;
    size_t mv_sz = is_hevc ? ((size_t)(W/8)*(H/8)*sizeof(NV_ENC_HEVC_MV_DATA) + 1048576)
                           : ((size_t)nmbs*sizeof(NV_ENC_H264_MV_DATA) + 1048576);
    if (mv_sz < 4194304) mv_sz = 4194304;

    CUdeviceptr d_ref=0, d_inp=0, d_mv=0; size_t pitch=0;
    fn_cuMemAllocPitch(&d_ref, &pitch, (size_t)W, (size_t)H*3/2, 16);
    fn_cuMemAllocPitch(&d_inp, &pitch, (size_t)W, (size_t)H*3/2, 16);
    fn_cuMemAlloc(&d_mv, mv_sz);
    fn_cuMemsetD8(d_ref, 128, pitch*(size_t)H*3/2);
    fn_cuMemsetD8(d_inp, 128, pitch*(size_t)H*3/2);

    uint8_t *href = (uint8_t*)malloc(pitch*(size_t)H);
    uint8_t *hinp = (uint8_t*)malloc(pitch*(size_t)H);
    memset(href, 128, pitch*(size_t)H); memset(hinp, 128, pitch*(size_t)H);
    uint32_t rng = 0x55AA1234u;
    int sv[14][16], bsv[14][16];
    for (int db=0;db<14;db++){ for(int i=0;i<16;i++) sv[db][i]=(xr32(&rng)&1)?1:-1; wht4(sv[db],bsv[db]); }
    int32_t exp0 = 0;
    for (int mb=0;mb<nmbs;mb++){
        int mby=mb/mbw, mbx=mb%mbw;
        uint32_t pr = 0x9E3779B9u ^ ((uint32_t)mb*2654435761u);
        for(int y=0;y<4;y++){
            uint8_t *r0=href+(size_t)(mby*16+y)*pitch+mbx*16, *i0=hinp+(size_t)(mby*16+y)*pitch+mbx*16;
            for(int x=0;x<4;x++){ uint8_t v=(xr32(&pr)&1)?255:0; r0[x]=i0[x]=v; }
        }
        for(int y=0;y<4;y++){
            uint8_t *r1=href+(size_t)(mby*16+12+y)*pitch+mbx*16+12, *i1=hinp+(size_t)(mby*16+12+y)*pitch+mbx*16+12;
            for(int x=0;x<4;x++){ uint8_t v=(xr32(&pr)&1)?255:0; r1[x]=i1[x]=v; }
        }
        int32_t dot=0;
        for(int db=0;db<14;db++){
            int b=db+1, by=(b>>2)*4, bx=(b&3)*4;
            int wq[16], wh[16];
            for(int i=0;i<16;i++) wq[i]=(int)(xr32(&rng)%17)-8;
            wht4(wq, wh);
            for(int i=0;i<16;i++) dot += wh[i]*sv[db][i];
            for(int y=0;y<4;y++){
                uint8_t *rp=href+(size_t)(mby*16+by+y)*pitch+mbx*16+bx;
                uint8_t *ip2=hinp+(size_t)(mby*16+by+y)*pitch+mbx*16+bx;
                for(int x=0;x<4;x++){ rp[x]=(uint8_t)(128+wq[y*4+x]); ip2[x]=(uint8_t)(128+7*bsv[db][y*4+x]); }
            }
        }
        if (mb==0) exp0 = dot;
    }
    fn_cuMemcpyHtoD(d_ref, href, pitch*(size_t)H);
    fn_cuMemcpyHtoD(d_inp, hinp, pitch*(size_t)H);

    NV_ENC_REGISTER_RESOURCE rr; NV_ENC_MAP_INPUT_RESOURCE mr;
    NV_ENC_REGISTERED_PTR rr_r, rr_i, rr_m; NV_ENC_INPUT_PTR mr_r, mr_i; NV_ENC_OUTPUT_PTR mr_m;
    memset(&rr,0,sizeof(rr)); rr.version=NV_ENC_REGISTER_RESOURCE_VER;
    rr.resourceType=NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR;
    rr.width=(uint32_t)W; rr.height=(uint32_t)H; rr.pitch=(uint32_t)pitch;
    rr.bufferFormat=NV_ENC_BUFFER_FORMAT_NV12; rr.bufferUsage=NV_ENC_INPUT_IMAGE;
    rr.resourceToRegister=(void*)d_ref; nv.nvEncRegisterResource(enc,&rr); rr_r=rr.registeredResource;
    memset(&mr,0,sizeof(mr)); mr.version=NV_ENC_MAP_INPUT_RESOURCE_VER; mr.registeredResource=rr_r; nv.nvEncMapInputResource(enc,&mr); mr_r=mr.mappedResource;
    rr.resourceToRegister=(void*)d_inp; rr.registeredResource=NULL; nv.nvEncRegisterResource(enc,&rr); rr_i=rr.registeredResource;
    memset(&mr,0,sizeof(mr)); mr.version=NV_ENC_MAP_INPUT_RESOURCE_VER; mr.registeredResource=rr_i; nv.nvEncMapInputResource(enc,&mr); mr_i=mr.mappedResource;
    memset(&rr,0,sizeof(rr)); rr.version=NV_ENC_REGISTER_RESOURCE_VER;
    rr.resourceType=NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR;
    rr.width=(uint32_t)mv_sz; rr.height=1; rr.pitch=(uint32_t)mv_sz;
    rr.resourceToRegister=(void*)d_mv; rr.bufferFormat=NV_ENC_BUFFER_FORMAT_U8; rr.bufferUsage=NV_ENC_OUTPUT_MOTION_VECTOR;
    nv.nvEncRegisterResource(enc,&rr); rr_m=rr.registeredResource;
    memset(&mr,0,sizeof(mr)); mr.version=NV_ENC_MAP_INPUT_RESOURCE_VER; mr.registeredResource=rr_m; nv.nvEncMapInputResource(enc,&mr); mr_m=mr.mappedResource;

    NV_ENC_MEONLY_PARAMS me; memset(&me,0,sizeof(me));
    me.version=NV_ENC_MEONLY_PARAMS_VER; me.inputWidth=(uint32_t)W; me.inputHeight=(uint32_t)H;
    me.inputBuffer=mr_i; me.referenceFrame=mr_r; me.mvBuffer=mr_m; me.bufferFmt=NV_ENC_BUFFER_FORMAT_NV12;

    for(int i=0;i<5;i++) {
        st = nv.nvEncRunMotionEstimationOnly(enc, &me);
        if (st != NV_ENC_SUCCESS) { printf("[ME %-15s] run FAIL rc=%d\n", label, (int)st); goto done; }
    }
    fn_cuCtxSynchronize();
    double t0 = now_s();
    for(int i=0;i<iters;i++) nv.nvEncRunMotionEstimationOnly(enc, &me);
    fn_cuCtxSynchronize();
    double t1 = now_s();
    double fps = iters / (t1 - t0);
    double gmac = (fps * (double)nmbs * 224.0) / 1e9;
    double gpix = (fps * (double)W * (double)H) / 1e9;

    if (!is_hevc) {
        NV_ENC_H264_MV_DATA *hm = (NV_ENC_H264_MV_DATA*)malloc((size_t)nmbs*sizeof(NV_ENC_H264_MV_DATA));
        fn_cuMemcpyDtoH(hm, d_mv, (size_t)nmbs*sizeof(NV_ENC_H264_MV_DATA));
        int mv_err = 0;
        for(int mb=0;mb<nmbs;mb++) if(hm[mb].mv[0].mvx!=0||hm[mb].mv[0].mvy!=0) mv_err++;
        int32_t got0 = 2*(14*128*7 - (int32_t)hm[0].mbCost);
        printf("[ME %-15s %4dx%-4d] MBs=%5d | %6.1f FPS (%5.3f ms) | %5.3f Gpix/s | %5.3f GMAC/s | mv_err=%d dot0_err=%d\n",
               label, W, H, nmbs, fps, 1e3/fps, gpix, gmac, mv_err, abs(got0 - exp0));
        free(hm);
    } else {
        NV_ENC_HEVC_MV_DATA hm[4];
        fn_cuMemcpyDtoH(hm, d_mv, sizeof(hm));
        printf("[ME %-15s %4dx%-4d] %6.1f FPS (%5.3f ms) | %5.3f Gpix/s | NO mbCost in struct (cuType=%u cuSz=%u part=%u)\n",
               label, W, H, fps, 1e3/fps, gpix, hm[0].cuType, hm[0].cuSize, hm[0].partitionMode);
    }

done:
    nv.nvEncUnmapInputResource(enc,mr_m); nv.nvEncUnmapInputResource(enc,mr_r); nv.nvEncUnmapInputResource(enc,mr_i);
    nv.nvEncUnregisterResource(enc,rr_m); nv.nvEncUnregisterResource(enc,rr_r); nv.nvEncUnregisterResource(enc,rr_i);
    nv.nvEncDestroyEncoder(enc);
    fn_cuMemFree(d_ref); fn_cuMemFree(d_inp); fn_cuMemFree(d_mv);
    free(href); free(hinp);
}

/* ============================================================================
 * 2. Lossless Weight Transport Sweep (HEVC-LS, H264-CABAC, H264-CAVLC, H264-IPCM)
 * ============================================================================ */
typedef struct {
    CUvideodecoder dec;
    CUdeviceptr d_dst;
    size_t pitch;
    int W, H;
    int ready;
    int target_disp_idx;
    int frames_disp;
} DecS;

static int CUDAAPI ls_seq(void *ud, CUVIDEOFORMAT *f) {
    DecS *s=(DecS*)ud; if(s->dec) return 8;
    CUVIDDECODECREATEINFO ci; memset(&ci,0,sizeof(ci));
    ci.ulWidth=f->coded_width; ci.ulHeight=f->coded_height; ci.ulNumDecodeSurfaces=8;
    ci.CodecType=f->codec; ci.ChromaFormat=f->chroma_format; ci.ulCreationFlags=cudaVideoCreate_PreferCUVID;
    ci.ulMaxWidth=f->coded_width; ci.ulMaxHeight=f->coded_height;
    ci.display_area.right=(short)s->W; ci.display_area.bottom=(short)s->H;
    ci.OutputFormat=cudaVideoSurfaceFormat_NV12; ci.DeinterlaceMode=cudaVideoDeinterlaceMode_Weave;
    ci.ulTargetWidth=(tcu_ulong)s->W; ci.ulTargetHeight=(tcu_ulong)s->H; ci.ulNumOutputSurfaces=2;
    if (fn_cuvidCreateDec(&s->dec,&ci)!=CUDA_SUCCESS) return 0;
    return 8;
}
static int CUDAAPI ls_dec(void *ud, CUVIDPICPARAMS *pp) { DecS *s=(DecS*)ud; return fn_cuvidDecode(s->dec,pp)==CUDA_SUCCESS; }
static int CUDAAPI ls_disp(void *ud, CUVIDPARSERDISPINFO *di) {
    DecS *s=(DecS*)ud; unsigned long long dp=0; unsigned int p=0;
    CUVIDPROCPARAMS pp; memset(&pp,0,sizeof(pp)); pp.progressive_frame=1;
    if(fn_cuvidMap(s->dec,di->picture_index,&dp,&p,&pp)!=CUDA_SUCCESS) return 0;
    if (s->d_dst && (s->target_disp_idx < 0 || s->frames_disp == s->target_disp_idx)) {
        CUDA_MEMCPY2D cp; memset(&cp,0,sizeof(cp));
        cp.srcMemoryType=CU_MEMORYTYPE_DEVICE; cp.srcDevice=(CUdeviceptr)dp; cp.srcPitch=p;
        cp.dstMemoryType=CU_MEMORYTYPE_DEVICE; cp.dstDevice=s->d_dst; cp.dstPitch=s->pitch;
        cp.WidthInBytes=(size_t)s->W; cp.Height=(size_t)s->H;
        fn_cuMemcpy2D(&cp);
        s->ready=1;
    }
    fn_cuvidUnmap(s->dec,dp);
    s->frames_disp++;
    return 1;
}

static void probe_lossless_transport(CUcontext ctx, const char *label, int mode, int W, int H, int iters) {
    /* mode: 0=HEVC-LS, 1=H264-CABAC-LS, 2=H264-CAVLC-LS, 3=H264-IPCM-RAW */
    CUdeviceptr d_in=0, d_out=0; size_t pitch=0;
    fn_cuMemAllocPitch(&d_in, &pitch, (size_t)W, (size_t)H*3/2, 16);
    fn_cuMemAllocPitch(&d_out, &pitch, (size_t)W, (size_t)H*3/2, 16);
    fn_cuMemsetD8(d_in, 128, pitch*(size_t)H*3/2);
    fn_cuMemsetD8(d_out, 0, pitch*(size_t)H*3/2);

    uint8_t *hin = (uint8_t*)malloc(pitch*(size_t)H);
    uint8_t *hout = (uint8_t*)malloc(pitch*(size_t)H);
    uint32_t rng = 0xCAFE1234u;
    for(int y=0;y<H;y++) for(int x=0;x<W;x++) {
        int s = (int)(xr32(&rng)&31) + (int)(xr32(&rng)&31) - 31;
        hin[(size_t)y*pitch+x] = (uint8_t)(128 + s);
    }
    fn_cuMemcpyHtoD(d_in, hin, pitch*(size_t)H);

    uint8_t *bs_copy = NULL;
    uint32_t bsz = 0;
    double enc_fps = 0.0;

    if (mode == 3) {
        size_t slen=0, scap=(size_t)W*H*2+65536;
        bs_copy = (uint8_t*)malloc(scap);
        double e0 = now_s();
        emit_sps_pps_res(&bs_copy, &slen, &scap, W, H);
        emit_ipcm_frame(&bs_copy, &slen, &scap, hin, pitch, W, H, 1, 0, 0);
        double e1 = now_s();
        bsz = (uint32_t)slen;
        enc_fps = 1.0 / (e1 - e0);
    } else {
        int is_hevc = (mode == 0);
        void *enc = NULL;
        NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS sp; memset(&sp,0,sizeof(sp));
        sp.version=NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER; sp.deviceType=NV_ENC_DEVICE_TYPE_CUDA;
        sp.device=ctx; sp.apiVersion=NVENCAPI_VERSION;
        nv.nvEncOpenEncodeSessionEx(&sp,&enc);

        GUID g = is_hevc ? NV_ENC_CODEC_HEVC_GUID : NV_ENC_CODEC_H264_GUID;
        NV_ENC_PRESET_CONFIG pcfg; memset(&pcfg,0,sizeof(pcfg));
        pcfg.version=NV_ENC_PRESET_CONFIG_VER; pcfg.presetCfg.version=NV_ENC_CONFIG_VER;
        NVENCSTATUS st = nv.nvEncGetEncodePresetConfigEx(enc, g, NV_ENC_PRESET_P1_GUID, NV_ENC_TUNING_INFO_LOSSLESS, &pcfg);
        if (st != NV_ENC_SUCCESS) { printf("[TR %-18s %4dx%-4d] preset fail rc=%d\n", label, W, H, (int)st); nv.nvEncDestroyEncoder(enc); goto cleanup; }
        NV_ENC_CONFIG cfg = pcfg.presetCfg;
        cfg.gopLength = 1; cfg.frameIntervalP = 1;
        if (is_hevc) {
            cfg.encodeCodecConfig.hevcConfig.idrPeriod = 1;
            cfg.encodeCodecConfig.hevcConfig.repeatSPSPPS = 1;
        } else {
            cfg.encodeCodecConfig.h264Config.idrPeriod = 1;
            cfg.encodeCodecConfig.h264Config.repeatSPSPPS = 1;
            cfg.encodeCodecConfig.h264Config.entropyCodingMode = (mode==2) ? NV_ENC_H264_ENTROPY_CODING_MODE_CAVLC : NV_ENC_H264_ENTROPY_CODING_MODE_CABAC;
        }
        NV_ENC_INITIALIZE_PARAMS ip; memset(&ip,0,sizeof(ip));
        ip.version=NV_ENC_INITIALIZE_PARAMS_VER; ip.encodeGUID=g; ip.presetGUID=NV_ENC_PRESET_P1_GUID;
        ip.tuningInfo=NV_ENC_TUNING_INFO_LOSSLESS; ip.encodeWidth=(uint32_t)W; ip.encodeHeight=(uint32_t)H;
        ip.darWidth=(uint32_t)W; ip.darHeight=(uint32_t)H; ip.frameRateNum=60; ip.frameRateDen=1;
        ip.enablePTD=1; ip.encodeConfig=&cfg;
        st = nv.nvEncInitializeEncoder(enc, &ip);
        if (st != NV_ENC_SUCCESS) {
            printf("[TR %-18s %4dx%-4d] init fail rc=%d (%s)\n", label, W, H, (int)st, nv.nvEncGetLastErrorString(enc));
            nv.nvEncDestroyEncoder(enc); goto cleanup;
        }

        NV_ENC_REGISTER_RESOURCE rr; memset(&rr,0,sizeof(rr)); rr.version=NV_ENC_REGISTER_RESOURCE_VER;
        rr.resourceType=NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR; rr.width=(uint32_t)W; rr.height=(uint32_t)H;
        rr.pitch=(uint32_t)pitch; rr.resourceToRegister=(void*)d_in;
        rr.bufferFormat=NV_ENC_BUFFER_FORMAT_NV12; rr.bufferUsage=NV_ENC_INPUT_IMAGE;
        nv.nvEncRegisterResource(enc,&rr);
        NV_ENC_MAP_INPUT_RESOURCE mr; memset(&mr,0,sizeof(mr)); mr.version=NV_ENC_MAP_INPUT_RESOURCE_VER; mr.registeredResource=rr.registeredResource;
        nv.nvEncMapInputResource(enc,&mr);
        NV_ENC_CREATE_BITSTREAM_BUFFER bs; memset(&bs,0,sizeof(bs)); bs.version=NV_ENC_CREATE_BITSTREAM_BUFFER_VER;
        nv.nvEncCreateBitstreamBuffer(enc,&bs);

        NV_ENC_PIC_PARAMS pic; memset(&pic,0,sizeof(pic)); pic.version=NV_ENC_PIC_PARAMS_VER;
        pic.inputWidth=(uint32_t)W; pic.inputHeight=(uint32_t)H; pic.inputPitch=(uint32_t)pitch;
        pic.inputBuffer=mr.mappedResource; pic.outputBitstream=bs.bitstreamBuffer;
        pic.bufferFmt=NV_ENC_BUFFER_FORMAT_NV12; pic.pictureStruct=NV_ENC_PIC_STRUCT_FRAME; pic.pictureType=NV_ENC_PIC_TYPE_IDR;

        nv.nvEncEncodePicture(enc,&pic);
        NV_ENC_LOCK_BITSTREAM lb; memset(&lb,0,sizeof(lb)); lb.version=NV_ENC_LOCK_BITSTREAM_VER; lb.outputBitstream=bs.bitstreamBuffer;
        nv.nvEncLockBitstream(enc,&lb);
        bsz = lb.bitstreamSizeInBytes;
        bs_copy = (uint8_t*)malloc(bsz);
        memcpy(bs_copy, lb.bitstreamBufferPtr, bsz);
        nv.nvEncUnlockBitstream(enc,bs.bitstreamBuffer);

        double e0 = now_s();
        for(int i=0;i<iters;i++){
            nv.nvEncEncodePicture(enc,&pic);
            nv.nvEncLockBitstream(enc,&lb);
            nv.nvEncUnlockBitstream(enc,bs.bitstreamBuffer);
        }
        double e1 = now_s();
        enc_fps = iters/(e1-e0);

        nv.nvEncDestroyBitstreamBuffer(enc,bs.bitstreamBuffer);
        nv.nvEncUnmapInputResource(enc,mr.mappedResource);
        nv.nvEncUnregisterResource(enc,rr.registeredResource);
        nv.nvEncDestroyEncoder(enc);
    }

    {
        DecS ds; memset(&ds,0,sizeof(ds)); ds.d_dst=d_out; ds.pitch=pitch; ds.W=W; ds.H=H; ds.target_disp_idx=-1;
        CUvideoparser parser=NULL;
        CUVIDPARSERPARAMS pp; memset(&pp,0,sizeof(pp));
        pp.CodecType = (mode==0) ? cudaVideoCodec_HEVC : cudaVideoCodec_H264;
        pp.ulMaxNumDecodeSurfaces=8; pp.ulMaxDisplayDelay=0; pp.pUserData=&ds;
        pp.pfnSequenceCallback=ls_seq; pp.pfnDecodePicture=ls_dec; pp.pfnDisplayPicture=ls_disp;
        fn_cuvidCreateParser(&parser,&pp);

        CUVIDSOURCEDATAPACKET pkt; memset(&pkt,0,sizeof(pkt));
        pkt.payload=bs_copy; pkt.payload_size=bsz; pkt.flags=CUVID_PKT_ENDOFPICTURE;
        fn_cuvidParse(parser,&pkt);
        if (!ds.ready) { CUVIDSOURCEDATAPACKET fl; memset(&fl,0,sizeof(fl)); fl.flags=CUVID_PKT_ENDOFSTREAM; fn_cuvidParse(parser,&fl); }

        double d0 = now_s();
        for(int i=0;i<iters;i++){
            ds.ready = 0;
            fn_cuvidParse(parser,&pkt);
            if (!ds.ready) { CUVIDSOURCEDATAPACKET fl; memset(&fl,0,sizeof(fl)); fl.flags=CUVID_PKT_ENDOFSTREAM; fn_cuvidParse(parser,&fl); }
        }
        fn_cuCtxSynchronize();
        double d1 = now_s();

        fn_cuMemcpyDtoH(hout, d_out, pitch*(size_t)H);
        int errs = 0;
        for(int y=0;y<H;y++) for(int x=0;x<W;x++) if(hin[(size_t)y*pitch+x] != hout[(size_t)y*pitch+x]) errs++;

        double dec_fps = iters/(d1-d0);
        double pix = (double)W*(double)H;
        printf("[TR %-18s %4dx%-4d] bs=%8u B | enc=%5.1f FPS (%.3f Gpx/s) | dec=%5.1f FPS (%5.2f ms, %.3f Gpx/s) | px_err=%d\n",
               label, W, H, bsz, enc_fps, enc_fps*pix/1e9, dec_fps, 1e3/dec_fps, dec_fps*pix/1e9, errs);

        fn_cuvidDestroyParser(parser); if(ds.dec) fn_cuvidDestroyDec(ds.dec);
    }

cleanup:
    fn_cuMemFree(d_in); fn_cuMemFree(d_out); free(hin); free(hout); free(bs_copy);
}

/* ============================================================================
 * 3. Micro-Resolution H.264 NVDEC 3-Lane Explicit Weighted Biprediction Sweep
 * ============================================================================ */
static void probe_bipred_res(int W, int H, int n_calls) {
    /* 4 streams x 2048 dim x 3 lanes = 24,576 pixels = 6,144 pixels/stream.
       Each stream uses an integer number of MB rows: rows_per_s = ceil(6144 / (W*16)) */
    const int n_streams = 4, D = 2048;
    int mbw = W / 16, mbh = H / 16;
    int strip_px = W * 16;
    int mb_rows_per_s = (3 * D + strip_px - 1) / strip_px;
    if (mb_rows_per_s * n_streams > mbh) {
        printf("[BIPRED %4dx%-4d] SKIP: needs %d MB rows, only %d\n", W, H, mb_rows_per_s*n_streams, mbh);
        return;
    }

    float a[4*2048], b[4*2048], ref_out[4*2048], got_out[4*2048];
    float h_wa[4] = { 1.0f, 0.72f, -0.45f, 1.35f };
    float h_wb[4] = { 0.85f, -1.10f, 0.90f, 0.25f };
    uint32_t rng = 0x13572468u;
    for (int i=0;i<4*D;i++) {
        a[i] = ((float)(int)(xr32(&rng)%20001) - 10000.0f) * 1e-4f;
        b[i] = ((float)(int)(xr32(&rng)%20001) - 10000.0f) * 1e-4f;
    }
    for (int s=0;s<4;s++) for(int i=0;i<D;i++) ref_out[s*D+i] = h_wa[s]*a[s*D+i] + h_wb[s]*b[s*D+i];

    CUdeviceptr d_out=0; size_t pitch=0;
    fn_cuMemAllocPitch(&d_out, &pitch, (size_t)W, (size_t)H*3/2, 16);
    uint8_t *r0 = (uint8_t*)malloc((size_t)W*H);
    uint8_t *r1 = (uint8_t*)malloc((size_t)W*H);
    uint8_t *out_y = (uint8_t*)malloc((size_t)W*H);
    size_t scap = (size_t)W*H*4 + 65536;
    uint8_t *stream = (uint8_t*)malloc(scap);

    DecS ds; memset(&ds,0,sizeof(ds)); ds.d_dst=d_out; ds.pitch=pitch; ds.W=W; ds.H=H;
    CUvideoparser parser=NULL;
    CUVIDPARSERPARAMS pp; memset(&pp,0,sizeof(pp));
    pp.CodecType=cudaVideoCodec_H264; pp.ulMaxNumDecodeSurfaces=8; pp.ulMaxDisplayDelay=0;
    pp.pUserData=&ds; pp.pfnSequenceCallback=ls_seq; pp.pfnDecodePicture=ls_dec; pp.pfnDisplayPicture=ls_disp;
    fn_cuvidCreateParser(&parser,&pp);

    double t0 = 0.0;
    size_t last_slen = 0;
    for (int call = -2; call < n_calls; call++) {
        if (call == 0) t0 = now_s();
        memset(r0, 64, (size_t)W*H);
        memset(r1, 64, (size_t)W*H);
        float sc_s[4]; int w0q[4], w1q[4], o0q[4], o1q[4];
        for (int s=0; s<n_streams; s++) {
            float aa=fabsf(h_wa[s]), ab=fabsf(h_wb[s]);
            int k0=1, k1=1;
            if (ab > 1.5f*aa && aa > 1e-6f) { k0=1; k1=2; }
            else if (aa > 1.5f*ab && ab > 1e-6f) { k0=2; k1=1; }
            float ea=h_wa[s]/(float)k0, eb=h_wb[s]/(float)k1, vmax=1e-8f;
            for(int i=0;i<D;i++){ float va=fabsf(a[s*D+i]*ea), vb=fabsf(b[s*D+i]*eb); if(va>vmax)vmax=va; if(vb>vmax)vmax=vb; }
            float cs = 36000.0f/vmax; sc_s[s]=cs; w0q[s]=2*k0; w1q[s]=2*k1;
            int off = 128 - 64*(k0+k1); o0q[s]=off; o1q[s]=off;
            uint8_t *p0 = r0 + (size_t)s * mb_rows_per_s * 16 * W;
            uint8_t *p1 = r1 + (size_t)s * mb_rows_per_s * 16 * W;
            for(int i=0;i<D;i++){
                int qa=(int)lrintf(a[s*D+i]*ea*cs), qb=(int)lrintf(b[s*D+i]*eb*cs);
                if (qa >  36864) qa =  36864;
                if (qa < -36864) qa = -36864;
                if (qb >  36864) qb =  36864;
                if (qb < -36864) qb = -36864;
                int ah=(qa>=0)?((qa+512)/1024):((qa-512)/1024), ar=qa-1024*ah;
                int am=(ar>=0)?((ar+16)/32):((ar-16)/32), al=ar-32*am;
                int bh=(qb>=0)?((qb+512)/1024):((qb-512)/1024), br=qb-1024*bh;
                int bm=(br>=0)?((br+16)/32):((br-16)/32), bl=br-32*bm;
                p0[i]=(uint8_t)(64+ah); p0[D+i]=(uint8_t)(64+am); p0[2*D+i]=(uint8_t)(64+al);
                p1[i]=(uint8_t)(64+bh); p1[D+i]=(uint8_t)(64+bm); p1[2*D+i]=(uint8_t)(64+bl);
            }
        }
        size_t slen = 0;
        emit_sps_pps_res(&stream, &slen, &scap, W, H);
        emit_ipcm_frame(&stream, &slen, &scap, r0, (size_t)W, W, H, 1, 0, 0);
        emit_ipcm_frame(&stream, &slen, &scap, r1, (size_t)W, W, H, 0, 1, 2);
        int fm[5], mc[5], wr1[5], or1[5], wr0[5], or0[5];
        int used_mbs = n_streams * mb_rows_per_s * mbw;
        int tot_mbs = mbw * mbh;
        int nslices = (used_mbs < tot_mbs) ? (n_streams + 1) : n_streams;
        for(int s=0;s<n_streams;s++){
            fm[s]=s*mb_rows_per_s*mbw; mc[s]=mb_rows_per_s*mbw;
            wr0[s]=w0q[s]; or0[s]=o0q[s]; wr1[s]=w1q[s]; or1[s]=o1q[s];
        }
        if (nslices > n_streams) {
            fm[n_streams]=used_mbs; mc[n_streams]=tot_mbs-used_mbs;
            wr0[n_streams]=2; or0[n_streams]=0; wr1[n_streams]=2; or1[n_streams]=0;
        }
        emit_multislice_b(&stream, &slen, &scap, 2, 4, 0, nslices, fm, mc, wr1, or1, wr0, or0);
        last_slen = slen;

        ds.target_disp_idx = 2; ds.ready = 0; ds.frames_disp = 0;
        CUVIDSOURCEDATAPACKET pkt; memset(&pkt,0,sizeof(pkt));
        pkt.payload=stream; pkt.payload_size=(unsigned long)slen; pkt.flags=CUVID_PKT_ENDOFSTREAM;
        fn_cuvidParse(parser, &pkt);
        fn_cuCtxSynchronize();
        if (!ds.ready) { printf("[BIPRED %4dx%-4d] FAIL: frame 2 not displayed (disp=%d)\n", W, H, ds.frames_disp); goto end_bp; }

        CUDA_MEMCPY2D cp; memset(&cp,0,sizeof(cp));
        cp.srcMemoryType=CU_MEMORYTYPE_DEVICE; cp.srcDevice=d_out; cp.srcPitch=pitch;
        cp.dstMemoryType=CU_MEMORYTYPE_HOST; cp.dstHost=out_y; cp.dstPitch=(size_t)W;
        cp.WidthInBytes=(size_t)W; cp.Height=(size_t)H;
        fn_cuMemcpy2D(&cp);
        if (call == n_calls - 1) {
            for(int s=0;s<n_streams;s++){
                const uint8_t *p = out_y + (size_t)s * mb_rows_per_s * 16 * W;
                float inv = 1.0f / sc_s[s];
                for(int i=0;i<D;i++){
                    int ch=(int)p[i]-128, cm=(int)p[D+i]-128, cl=(int)p[2*D+i]-128;
                    got_out[s*D+i] = (float)(1024*ch + 32*cm + cl) * inv;
                }
            }
        }
    }
    {
        double dt = now_s() - t0;
        double sig=0, err=0;
        for(int i=0;i<4*D;i++){ sig += (double)ref_out[i]*ref_out[i]; double d=got_out[i]-ref_out[i]; err += d*d; }
        double sqnr = 10.0 * log10(sig / (err + 1e-30));
        printf("[BIPRED %4dx%-4d] bs=%7zu B | %5.3f ms/call | 120 calls = %6.1f ms | SQNR = %5.2f dB\n",
               W, H, last_slen, dt*1e3/n_calls, dt*1e3*(120.0/n_calls), sqnr);
    }
end_bp:
    fn_cuvidDestroyParser(parser); if(ds.dec) fn_cuvidDestroyDec(ds.dec);
    fn_cuMemFree(d_out); free(r0); free(r1); free(out_y); free(stream);
}

/* ============================================================================
 * 4. True 2-Thread Concurrent NVENC ME-Only || NVDEC Weight Decode Overlap
 * ============================================================================ */
typedef struct {
    CUcontext ctx;
    CUvideoparser parser;
    DecS *ds;
    const uint8_t *bs;
    uint32_t bsz;
    int iters;
    double elapsed;
} DecThreadArg;

static void *dec_worker(void *arg) {
    DecThreadArg *a = (DecThreadArg*)arg;
    fn_cuCtxSetCurrent(a->ctx);
    CUVIDSOURCEDATAPACKET pkt; memset(&pkt,0,sizeof(pkt));
    pkt.payload=a->bs; pkt.payload_size=a->bsz; pkt.flags=CUVID_PKT_ENDOFPICTURE;
    CUVIDSOURCEDATAPACKET fl; memset(&fl,0,sizeof(fl)); fl.flags=CUVID_PKT_ENDOFSTREAM;
    double t0 = now_s();
    for(int i=0;i<a->iters;i++){
        a->ds->ready = 0;
        fn_cuvidParse(a->parser, &pkt);
        if (!a->ds->ready) fn_cuvidParse(a->parser, &fl);
    }
    a->elapsed = now_s() - t0;
    return NULL;
}

static void probe_concurrent_overlap(CUcontext ctx, int W, int H, int me_iters, int dec_iters, int use_ipcm) {
    /* Setup H.264 ME-Only on d_ref0 + d_inp, and NVDEC on d_ref1 */
    void *enc = NULL;
    NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS sp; memset(&sp,0,sizeof(sp));
    sp.version=NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER; sp.deviceType=NV_ENC_DEVICE_TYPE_CUDA;
    sp.device=ctx; sp.apiVersion=NVENCAPI_VERSION;
    nv.nvEncOpenEncodeSessionEx(&sp,&enc);
    NV_ENC_CONFIG cfg; memset(&cfg,0,sizeof(cfg)); cfg.version=NV_ENC_CONFIG_VER;
    cfg.encodeCodecConfig.h264MeOnlyConfig.disablePartition8x16=1;
    cfg.encodeCodecConfig.h264MeOnlyConfig.disablePartition16x8=1;
    cfg.encodeCodecConfig.h264MeOnlyConfig.disablePartition8x8=1;
    cfg.encodeCodecConfig.h264MeOnlyConfig.disableIntraSearch=1;
    NV_ENC_INITIALIZE_PARAMS ip; memset(&ip,0,sizeof(ip));
    ip.version=NV_ENC_INITIALIZE_PARAMS_VER; ip.encodeGUID=NV_ENC_CODEC_H264_GUID; ip.presetGUID=NV_ENC_PRESET_P1_GUID;
    ip.encodeWidth=(uint32_t)W; ip.encodeHeight=(uint32_t)H; ip.darWidth=(uint32_t)W; ip.darHeight=(uint32_t)H;
    ip.frameRateNum=60; ip.frameRateDen=1; ip.enablePTD=0; ip.enableMEOnlyMode=1; ip.enableOutputInVidmem=1;
    ip.encodeConfig=&cfg;
    if (nv.nvEncInitializeEncoder(enc,&ip) != NV_ENC_SUCCESS) { nv.nvEncDestroyEncoder(enc); return; }

    size_t mv_sz = (size_t)(W/16)*(H/16)*sizeof(NV_ENC_H264_MV_DATA) + 1048576;
    CUdeviceptr d_ref0=0, d_ref1=0, d_inp=0, d_mv=0; size_t pitch=0;
    fn_cuMemAllocPitch(&d_ref0, &pitch, (size_t)W, (size_t)H*3/2, 16);
    fn_cuMemAllocPitch(&d_ref1, &pitch, (size_t)W, (size_t)H*3/2, 16);
    fn_cuMemAllocPitch(&d_inp,  &pitch, (size_t)W, (size_t)H*3/2, 16);
    fn_cuMemAlloc(&d_mv, mv_sz);
    uint8_t *hin = (uint8_t*)malloc(pitch*(size_t)H);
    uint32_t rng = 0x77771111u;
    for(int y=0;y<H;y++) for(int x=0;x<W;x++) hin[(size_t)y*pitch+x] = (uint8_t)(128 + (int)(xr32(&rng)&31) + (int)(xr32(&rng)&31) - 31);
    fn_cuMemcpyHtoD(d_ref0, hin, pitch*(size_t)H);
    fn_cuMemcpyHtoD(d_inp,  hin, pitch*(size_t)H);

    /* Build bitstream (either HEVC-LS or H264-IPCM) */
    uint8_t *bs = NULL; uint32_t bsz = 0;
    if (use_ipcm) {
        size_t slen=0, scap=(size_t)W*H*2+65536; bs=(uint8_t*)malloc(scap);
        emit_sps_pps_res(&bs, &slen, &scap, W, H);
        emit_ipcm_frame(&bs, &slen, &scap, hin, pitch, W, H, 1, 0, 0);
        bsz=(uint32_t)slen;
    } else {
        void *he = NULL; nv.nvEncOpenEncodeSessionEx(&sp,&he);
        NV_ENC_PRESET_CONFIG pc; memset(&pc,0,sizeof(pc)); pc.version=NV_ENC_PRESET_CONFIG_VER; pc.presetCfg.version=NV_ENC_CONFIG_VER;
        nv.nvEncGetEncodePresetConfigEx(he, NV_ENC_CODEC_HEVC_GUID, NV_ENC_PRESET_P1_GUID, NV_ENC_TUNING_INFO_LOSSLESS, &pc);
        NV_ENC_CONFIG hc=pc.presetCfg; hc.gopLength=1; hc.frameIntervalP=1; hc.encodeCodecConfig.hevcConfig.idrPeriod=1; hc.encodeCodecConfig.hevcConfig.repeatSPSPPS=1;
        NV_ENC_INITIALIZE_PARAMS hip; memset(&hip,0,sizeof(hip));
        hip.version=NV_ENC_INITIALIZE_PARAMS_VER; hip.encodeGUID=NV_ENC_CODEC_HEVC_GUID; hip.presetGUID=NV_ENC_PRESET_P1_GUID;
        hip.tuningInfo=NV_ENC_TUNING_INFO_LOSSLESS; hip.encodeWidth=(uint32_t)W; hip.encodeHeight=(uint32_t)H;
        hip.darWidth=(uint32_t)W; hip.darHeight=(uint32_t)H; hip.frameRateNum=60; hip.frameRateDen=1; hip.enablePTD=1; hip.encodeConfig=&hc;
        nv.nvEncInitializeEncoder(he,&hip);
        NV_ENC_REGISTER_RESOURCE rr; memset(&rr,0,sizeof(rr)); rr.version=NV_ENC_REGISTER_RESOURCE_VER;
        rr.resourceType=NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR; rr.width=(uint32_t)W; rr.height=(uint32_t)H; rr.pitch=(uint32_t)pitch;
        rr.resourceToRegister=(void*)d_ref0; rr.bufferFormat=NV_ENC_BUFFER_FORMAT_NV12; rr.bufferUsage=NV_ENC_INPUT_IMAGE;
        nv.nvEncRegisterResource(he,&rr);
        NV_ENC_MAP_INPUT_RESOURCE mr; memset(&mr,0,sizeof(mr)); mr.version=NV_ENC_MAP_INPUT_RESOURCE_VER; mr.registeredResource=rr.registeredResource;
        nv.nvEncMapInputResource(he,&mr);
        NV_ENC_CREATE_BITSTREAM_BUFFER bb; memset(&bb,0,sizeof(bb)); bb.version=NV_ENC_CREATE_BITSTREAM_BUFFER_VER;
        nv.nvEncCreateBitstreamBuffer(he,&bb);
        NV_ENC_PIC_PARAMS pic; memset(&pic,0,sizeof(pic)); pic.version=NV_ENC_PIC_PARAMS_VER;
        pic.inputWidth=(uint32_t)W; pic.inputHeight=(uint32_t)H; pic.inputPitch=(uint32_t)pitch;
        pic.inputBuffer=mr.mappedResource; pic.outputBitstream=bb.bitstreamBuffer;
        pic.bufferFmt=NV_ENC_BUFFER_FORMAT_NV12; pic.pictureStruct=NV_ENC_PIC_STRUCT_FRAME; pic.pictureType=NV_ENC_PIC_TYPE_IDR;
        nv.nvEncEncodePicture(he,&pic);
        NV_ENC_LOCK_BITSTREAM lb; memset(&lb,0,sizeof(lb)); lb.version=NV_ENC_LOCK_BITSTREAM_VER; lb.outputBitstream=bb.bitstreamBuffer;
        nv.nvEncLockBitstream(he,&lb);
        bsz=lb.bitstreamSizeInBytes; bs=(uint8_t*)malloc(bsz); memcpy(bs, lb.bitstreamBufferPtr, bsz);
        nv.nvEncUnlockBitstream(he,bb.bitstreamBuffer);
        nv.nvEncDestroyBitstreamBuffer(he,bb.bitstreamBuffer);
        nv.nvEncUnmapInputResource(he,mr.mappedResource); nv.nvEncUnregisterResource(he,rr.registeredResource);
        nv.nvEncDestroyEncoder(he);
    }

    NV_ENC_REGISTER_RESOURCE rr; NV_ENC_MAP_INPUT_RESOURCE mr;
    NV_ENC_REGISTERED_PTR rr_r, rr_i, rr_m; NV_ENC_INPUT_PTR mr_r, mr_i; NV_ENC_OUTPUT_PTR mr_m;
    memset(&rr,0,sizeof(rr)); rr.version=NV_ENC_REGISTER_RESOURCE_VER; rr.resourceType=NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR;
    rr.width=(uint32_t)W; rr.height=(uint32_t)H; rr.pitch=(uint32_t)pitch; rr.bufferFormat=NV_ENC_BUFFER_FORMAT_NV12; rr.bufferUsage=NV_ENC_INPUT_IMAGE;
    rr.resourceToRegister=(void*)d_ref0; nv.nvEncRegisterResource(enc,&rr); rr_r=rr.registeredResource;
    memset(&mr,0,sizeof(mr)); mr.version=NV_ENC_MAP_INPUT_RESOURCE_VER; mr.registeredResource=rr_r; nv.nvEncMapInputResource(enc,&mr); mr_r=mr.mappedResource;
    rr.resourceToRegister=(void*)d_inp; rr.registeredResource=NULL; nv.nvEncRegisterResource(enc,&rr); rr_i=rr.registeredResource;
    memset(&mr,0,sizeof(mr)); mr.version=NV_ENC_MAP_INPUT_RESOURCE_VER; mr.registeredResource=rr_i; nv.nvEncMapInputResource(enc,&mr); mr_i=mr.mappedResource;
    memset(&rr,0,sizeof(rr)); rr.version=NV_ENC_REGISTER_RESOURCE_VER; rr.resourceType=NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR;
    rr.width=(uint32_t)mv_sz; rr.height=1; rr.pitch=(uint32_t)mv_sz; rr.resourceToRegister=(void*)d_mv;
    rr.bufferFormat=NV_ENC_BUFFER_FORMAT_U8; rr.bufferUsage=NV_ENC_OUTPUT_MOTION_VECTOR;
    nv.nvEncRegisterResource(enc,&rr); rr_m=rr.registeredResource;
    memset(&mr,0,sizeof(mr)); mr.version=NV_ENC_MAP_INPUT_RESOURCE_VER; mr.registeredResource=rr_m; nv.nvEncMapInputResource(enc,&mr); mr_m=mr.mappedResource;

    NV_ENC_MEONLY_PARAMS me; memset(&me,0,sizeof(me));
    me.version=NV_ENC_MEONLY_PARAMS_VER; me.inputWidth=(uint32_t)W; me.inputHeight=(uint32_t)H;
    me.inputBuffer=mr_i; me.referenceFrame=mr_r; me.mvBuffer=mr_m; me.bufferFmt=NV_ENC_BUFFER_FORMAT_NV12;

    DecS ds; memset(&ds,0,sizeof(ds)); ds.d_dst=d_ref1; ds.pitch=pitch; ds.W=W; ds.H=H; ds.target_disp_idx=-1;
    CUvideoparser parser=NULL;
    CUVIDPARSERPARAMS pp; memset(&pp,0,sizeof(pp));
    pp.CodecType = use_ipcm ? cudaVideoCodec_H264 : cudaVideoCodec_HEVC;
    pp.ulMaxNumDecodeSurfaces=8; pp.ulMaxDisplayDelay=0; pp.pUserData=&ds;
    pp.pfnSequenceCallback=ls_seq; pp.pfnDecodePicture=ls_dec; pp.pfnDisplayPicture=ls_disp;
    fn_cuvidCreateParser(&parser,&pp);
    CUVIDSOURCEDATAPACKET pkt; memset(&pkt,0,sizeof(pkt));
    pkt.payload=bs; pkt.payload_size=bsz; pkt.flags=CUVID_PKT_ENDOFPICTURE;
    CUVIDSOURCEDATAPACKET fl; memset(&fl,0,sizeof(fl)); fl.flags=CUVID_PKT_ENDOFSTREAM;

    /* Warmup both */
    nv.nvEncRunMotionEstimationOnly(enc, &me);
    ds.ready=0; fn_cuvidParse(parser,&pkt); if(!ds.ready) fn_cuvidParse(parser,&fl);
    fn_cuCtxSynchronize();

    /* Serial: ME only */
    double t0 = now_s();
    for(int i=0;i<me_iters;i++) nv.nvEncRunMotionEstimationOnly(enc, &me);
    fn_cuCtxSynchronize();
    double t_me = now_s() - t0;

    /* Serial: DEC only */
    t0 = now_s();
    for(int i=0;i<dec_iters;i++) { ds.ready=0; fn_cuvidParse(parser,&pkt); if(!ds.ready) fn_cuvidParse(parser,&fl); }
    fn_cuCtxSynchronize();
    double t_dec = now_s() - t0;

    /* Concurrent 2-thread overlap */
    DecThreadArg ta = { ctx, parser, &ds, bs, bsz, dec_iters, 0.0 };
    pthread_t th;
    t0 = now_s();
    pthread_create(&th, NULL, dec_worker, &ta);
    for(int i=0;i<me_iters;i++) nv.nvEncRunMotionEstimationOnly(enc, &me);
    pthread_join(th, NULL);
    fn_cuCtxSynchronize();
    double t_par = now_s() - t0;

    double t_ser = t_me + t_dec;
    printf("[OVERLAP %-9s %4dx%-4d] %d ME=%.1fms + %d DEC=%.1fms | serial=%.1fms | parallel=%.1fms | speedup=%.2fx (ideal=%.2fx)\n",
           use_ipcm ? "H264-IPCM" : "HEVC-LS", W, H, me_iters, t_me*1e3, dec_iters, t_dec*1e3,
           t_ser*1e3, t_par*1e3, t_ser/t_par, t_ser/fmax(t_me,t_dec));

    fn_cuvidDestroyParser(parser); if(ds.dec) fn_cuvidDestroyDec(ds.dec);
    nv.nvEncUnmapInputResource(enc,mr_m); nv.nvEncUnmapInputResource(enc,mr_r); nv.nvEncUnmapInputResource(enc,mr_i);
    nv.nvEncUnregisterResource(enc,rr_m); nv.nvEncUnregisterResource(enc,rr_r); nv.nvEncUnregisterResource(enc,rr_i);
    nv.nvEncDestroyEncoder(enc);
    fn_cuMemFree(d_ref0); fn_cuMemFree(d_ref1); fn_cuMemFree(d_inp); fn_cuMemFree(d_mv);
    free(hin); free(bs);
}

int main(void) {
    void *lc=dlopen("libcuda.so.1",RTLD_LAZY), *lv=dlopen("libnvcuvid.so.1",RTLD_LAZY), *le=dlopen("libnvidia-encode.so.1",RTLD_LAZY);
    fn_cuInit=(p_cuInit)dlsym(lc,"cuInit"); fn_cuDeviceGet=(p_cuDeviceGet)dlsym(lc,"cuDeviceGet");
    fn_cuCtxCreate=(p_cuCtxCreate_v2)dlsym(lc,"cuCtxCreate_v2"); fn_cuCtxSetCurrent=(p_cuCtxSetCurrent)dlsym(lc,"cuCtxSetCurrent");
    fn_cuCtxDestroy=(p_cuCtxDestroy_v2)dlsym(lc,"cuCtxDestroy_v2"); fn_cuCtxSynchronize=(p_cuCtxSynchronize)dlsym(lc,"cuCtxSynchronize");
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

    printf("=== 1. NVENC ME-ONLY CODEC & MAX-RESOLUTION SWEEP ===\n");
    probe_me_codec(ctx, "H264-1080p",     0, 1920, 1080, 200);
    probe_me_codec(ctx, "H264-4K-UHD",    0, 3840, 2160, 100);
    probe_me_codec(ctx, "H264-4096x2160", 0, 4096, 2160, 100);
    probe_me_codec(ctx, "H264-4096x2304", 0, 4096, 2304, 100);
    probe_me_codec(ctx, "H264-4096x4096", 0, 4096, 4096, 50);
    probe_me_codec(ctx, "HEVC-1080p",     1, 1920, 1080, 200);
    probe_me_codec(ctx, "HEVC-4K-UHD",    1, 3840, 2160, 100);
    probe_me_codec(ctx, "HEVC-4096x4096", 1, 4096, 4096, 50);
    probe_me_codec(ctx, "HEVC-8192x4096", 1, 8192, 4096, 20);

    printf("\n=== 2. LOSSLESS WEIGHT TRANSPORT CODEC SWEEP (NVENC/IPCM -> NVDEC) ===\n");
    probe_lossless_transport(ctx, "HEVC-LS-1080p",    0, 1920, 1080, 40);
    probe_lossless_transport(ctx, "H264-CABAC-1080p", 1, 1920, 1080, 40);
    probe_lossless_transport(ctx, "H264-CAVLC-1080p", 2, 1920, 1080, 40);
    probe_lossless_transport(ctx, "H264-IPCM-1080p",  3, 1920, 1080, 40);
    probe_lossless_transport(ctx, "HEVC-LS-4096x2160",0, 4096, 2160, 20);
    probe_lossless_transport(ctx, "H264-CABAC-4Kx2K", 1, 4096, 2160, 20);
    probe_lossless_transport(ctx, "H264-CAVLC-4Kx2K", 2, 4096, 2160, 20);
    probe_lossless_transport(ctx, "H264-IPCM-4Kx2K",  3, 4096, 2160, 20);
    probe_lossless_transport(ctx, "HEVC-LS-4096x4096",0, 4096, 4096, 10);
    probe_lossless_transport(ctx, "H264-IPCM-4Kx4K",  3, 4096, 4096, 10);

    printf("\n=== 3. MICRO-RES H.264 NVDEC 3-LANE WEIGHTED BIPRED SWEEP (4 x 2048) ===\n");
    probe_bipred_res(512,  64,  60);
    probe_bipred_res(512,  128, 60);
    probe_bipred_res(1024, 64,  60);
    probe_bipred_res(1920, 1080, 10);

    printf("\n=== 4. CONCURRENT 2-THREAD HARDWARE OVERLAP (NVENC ME || NVDEC DEC) ===\n");
    probe_concurrent_overlap(ctx, 4096, 2160, 60, 20, 0);
    probe_concurrent_overlap(ctx, 4096, 2160, 60, 20, 1);
    probe_concurrent_overlap(ctx, 4096, 4096, 30, 10, 0);
    probe_concurrent_overlap(ctx, 4096, 4096, 30, 10, 1);

    fn_cuCtxDestroy(ctx);
    return 0;
}
