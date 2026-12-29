#include "safetensors.h"
#include "tokenizer.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
    const char *env_dir = getenv("NVCODEC_MODEL_DIR");
    const char *dir = (argc >= 2) ? argv[1]
                    : ((env_dir && env_dir[0]) ? env_dir : "./models/Mia-AiLab-Qwen4-35B-A3B-EXL3-24GB");
    char tpath[512];
    snprintf(tpath, sizeof(tpath), "%s/tokenizer.json", dir);
    Qwen4Tokenizer tok;
    if (tok_load(&tok, tpath) != 0) { fprintf(stderr, "tok_load failed\n"); return 1; }
    printf("Tokenizer loaded: vocab=%d merges=%zu specials=%d eos=%d im_start=%d im_end=%d\n",
           tok.vocab_size, tok.n_merges, tok.n_specials, tok.eos_id, tok.im_start_id, tok.im_end_id);

    const char *prompt = "<|im_start|>user\nWhat is 2 + 2?<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n";
    int32_t ids[256];
    int n = tok_encode(&tok, prompt, ids, 256);
    printf("Encoded %d tokens:", n);
    char recon[2048] = {0};
    for (int i = 0; i < n; i++) {
        char piece[256];
        tok_decode_piece(&tok, ids[i], piece, sizeof(piece));
        printf(" [%d:%s]", ids[i], piece);
        strncat(recon, piece, sizeof(recon) - strlen(recon) - 1);
    }
    printf("\nRound-trip exact=%d\n", strcmp(prompt, recon) == 0);
    if (strcmp(prompt, recon) != 0) {
        fprintf(stderr, "MISMATCH:\nEXP: %s\nGOT: %s\n", prompt, recon);
        return 2;
    }

    StModel m;
    if (st_open_dir(&m, dir) != 0) { fprintf(stderr, "st_open_dir failed\n"); return 3; }
    printf("Safetensors opened: shards=%d tensors=%zu\n", m.n_shards, m.n_tensors);
    const StTensor *t = st_find(&m, "model.language_model.layers.0.attn_hyper_connection.hc_norm.weight");
    if (t) {
        printf("Found hc_norm.weight: shard=%d dtype=%d shape=[%lld] nbytes=%llu\n",
               t->shard_idx, (int)t->dtype, (long long)t->shape[0], (unsigned long long)t->nbytes);
    }
    st_close(&m);
    tok_free(&tok);
    return 0;
}
