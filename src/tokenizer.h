#ifndef NVCODEC_TOKENIZER_H
#define NVCODEC_TOKENIZER_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    char *str;
    int32_t id;
} TokSpecial;

typedef struct {
    char **id_to_raw;       /* decoded raw bytes per token id (NULL-terminated + len) */
    uint16_t *id_to_len;
    int32_t vocab_size;

    /* Hash map: token UTF-8 string (in GPT-2 byte-level unicode) -> token id */
    char **vocab_keys;
    uint32_t *vocab_ht;
    size_t vocab_ht_mask;

    /* Hash map: "a b" merge string -> rank (lower = higher priority) */
    char **merge_keys;
    int32_t *merge_ranks;
    size_t n_merges;
    uint32_t *merge_ht;
    size_t merge_ht_mask;

    /* Special tokens (e.g. <|im_start|>, <|im_end|>, <|endoftext|>) */
    TokSpecial *specials;
    int n_specials;

    int32_t eos_id;
    int32_t im_start_id;
    int32_t im_end_id;
} Qwen4Tokenizer;

int tok_load(Qwen4Tokenizer *tok, const char *tokenizer_json_path);
void tok_free(Qwen4Tokenizer *tok);

/* Encodes UTF-8 text (including <|im_start|>, <|im_end|>, etc.) into token IDs. Returns count. */
int tok_encode(const Qwen4Tokenizer *tok, const char *text, int32_t *out_ids, int max_ids);

/* Decodes a single token ID into raw UTF-8 bytes; returns byte length (written to out, null-terminated). */
int tok_decode_piece(const Qwen4Tokenizer *tok, int32_t id, char *out, size_t out_cap);

#ifdef __cplusplus
}
#endif

#endif
