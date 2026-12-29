#ifndef NVCODEC_QWEN4_ENGINE_H
#define NVCODEC_QWEN4_ENGINE_H

#include "nvcodec_compute.h"
#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    const char *model_dir;
    const char *ple_gguf_path;
    int max_seq_len;          /* default 512 */
    int gpu_moe_layers;       /* -1 = auto fit based on free VRAM (default all 40 if headroom allows) */
    NvCodecConfig nvc;
} Qwen4Config;

typedef struct {
    int n_layers_gpu_moe;
    int n_layers_host_moe;
    size_t vram_weights_bytes;
    size_t host_mapped_bytes;
    double load_time_sec;
} Qwen4LoadInfo;

typedef struct Qwen4Engine Qwen4Engine;

typedef void (*Qwen4LayerProgressCb)(int step_idx, int total_steps, const char *stage, void *userdata);

Qwen4Engine *qwen4_create(const Qwen4Config *cfg, Qwen4LoadInfo *info_out);
void qwen4_destroy(Qwen4Engine *q4);
void qwen4_reset_state(Qwen4Engine *q4);

/* Zero-cost in-place toggle for prefill vs decode video-codec mode (preserves warm HEVC atlas!) */
void qwen4_set_compute_mode(Qwen4Engine *q4, int use_nvcodec, int use_hevc_transport, int use_nvdec_bipred);
void qwen4_update_nvcodec_config(Qwen4Engine *q4, const NvCodecConfig *cfg);
void qwen4_get_nvcodec_config(const Qwen4Engine *q4, NvCodecConfig *out);
void qwen4_get_load_info(const Qwen4Engine *q4, Qwen4LoadInfo *out);
int  qwen4_max_seq_len(const Qwen4Engine *q4);

/* Advance model by 1 token at sequence position pos.
   If compute_logits != 0, computes lm_head logits [248320] and copies them to h_logits_out (if non-NULL).
   Returns greedy argmax token id (or -1 if !compute_logits, or -2 if cancelled). */
int32_t qwen4_forward_token(Qwen4Engine *q4, int32_t token_id, int pos,
                            int compute_logits, float *h_logits_out);

int32_t qwen4_forward_token_ex(Qwen4Engine *q4, int32_t token_id, int pos,
                               int compute_logits, float *h_logits_out,
                               volatile int *cancel_flag,
                               Qwen4LayerProgressCb progress_cb, void *cb_ud);

/* Batched T-token prefill across positions [start_pos .. start_pos + n_tokens - 1]:
   Decodes every weight matrix ONCE via NVDEC for all T tokens (with expert-grouped MoE
   batching) while executing exact causal conv1d, GDN recurrence, IMRoPE, KV cache, and PLE.
   Returns number of tokens prefilled (< n_tokens if cancelled). */
int qwen4_prefill_batch_ex(Qwen4Engine *q4, const int32_t *token_ids, int n_tokens, int start_pos,
                           volatile int *cancel_flag,
                           Qwen4LayerProgressCb progress_cb, void *cb_ud);

int qwen4_prefill_batch(Qwen4Engine *q4, const int32_t *token_ids, int n_tokens, int start_pos);

void qwen4_reset_stats(Qwen4Engine *q4);
void qwen4_get_stats(const Qwen4Engine *q4, NvCodecStats *out);
void qwen4_get_stats_fast(const Qwen4Engine *q4, NvCodecStats *out);
int32_t qwen4_vocab_size(void);

#ifdef __cplusplus
}
#endif

#endif
