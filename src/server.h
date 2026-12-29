#ifndef NVCODEC_SERVER_H
#define NVCODEC_SERVER_H

#include "qwen4_engine.h"
#include "tokenizer.h"

#ifdef __cplusplus
extern "C" {
#endif

int nvcodec_run_server(Qwen4Engine *q4, const Qwen4Tokenizer *tok,
                       const char *bind_host, int port,
                       const NvCodecConfig *default_nvc_cfg);

#ifdef __cplusplus
}
#endif

#endif
