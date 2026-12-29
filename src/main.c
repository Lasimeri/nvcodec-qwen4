#define _POSIX_C_SOURCE 200809L
#include "qwen4_engine.h"
#include "tokenizer.h"
#include "server.h"

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void usage(const char *prog) {
    fprintf(stderr,
        "Usage: %s [options]\n"
        "  --model <dir>            Safetensors model directory (or $NVCODEC_MODEL_DIR)\n"
        "  --ple <gguf>             BF16 PLE Engram GGUF file (default: <model>/ple_engram_bf16.gguf)\n"
        "  --prompt <str>           Raw prompt string (or user text with --chat)\n"
        "  --chat                   Wrap --prompt in Qwen4 <|im_start|> chat template (no-think)\n"
        "  --max-tokens <N>         Number of tokens to generate (default 16)\n"
        "  --mode nvcodec|ref-cuda  Decode compute engine (default nvcodec)\n"
        "  --prefill-mode <m>       Prefill compute engine: nvcodec|ref-cuda (default matches --mode)\n"
        "  --hevc-transport 0|1     4K flat-pilot HEVC Lossless NVENC->NVDEC weights (default 1)\n"
        "  --nvdec-bipred 0|1       512x64 H.264 NVDEC weighted bipred combines (default 1)\n"
        "  --wplanes-dense 1|2      Weight planes for 8bpw dense spine (default 1)\n"
        "  --wplanes-moe 1|2        Weight planes for 4bpw MoE experts (default 1)\n"
        "  --act-bits-dense <B>     Activation bit-planes for dense spine (default 6)\n"
        "  --act-bits-moe <B>       Activation bit-planes for MoE experts (default 5)\n"
        "  --moe-wrange <R>         Max |what| cap for 4bpw MoE (48=native entropy, 104=full, default 48)\n"
        "  --async-overlap 0|1      2-thread concurrent NVDEC-under-NVENC overlap (default 1)\n"
        "  --gpu-moe-layers <N>     MoE layers in VRAM (-1 = auto, default -1)\n"
        "  --hevc-cache-gb <N>      Host RAM cap in GiB for 1080p HEVC weight atlas (default 12)\n"
        "  --serve <port>           Launch embedded HTTP/SSE web chat UI & API on <port>\n"
        "  --host <ip>              Bind address for --serve (default 127.0.0.1)\n"
        "  --sabotage-nvenc         Zero NVENC vidmem MV output after hw call (causal proof)\n"
        "  --sabotage-nvdec         Zero NVDEC mapped frame after hw decode (causal proof)\n"
        "  --dump-logits <path>     Write first generated token's 248320 FP32 logits to file\n",
        prog);
}

int main(int argc, char **argv) {
    const char *env_model = getenv("NVCODEC_MODEL_DIR");
    const char *env_ple   = getenv("NVCODEC_PLE_PATH");
    const char *model_dir = (env_model && env_model[0]) ? env_model : "./models/Mia-AiLab-Qwen4-35B-A3B-EXL3-24GB";
    const char *ple_path  = (env_ple && env_ple[0]) ? env_ple : NULL;
    char ple_default_buf[1024];
    const char *prompt    = "What is 2 + 2? Answer in one short sentence.";
    const char *dump_path = NULL;
    const char *bind_host = "127.0.0.1";
    int serve_port        = 0;
    int chat_wrap         = 1;
    int max_tokens        = 16;
    int mode_nvcodec      = 1;
    int prefill_nvcodec   = -1; /* -1 = same as mode_nvcodec */

    Qwen4Config cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.max_seq_len            = 2048;
    cfg.gpu_moe_layers         = -1;
    cfg.nvc.use_nvcodec        = 1;
    cfg.nvc.use_hevc_transport = 1;
    cfg.nvc.use_nvdec_bipred   = 1;
    cfg.nvc.act_bits_moe       = 5;
    cfg.nvc.act_bits_dense     = 6;
    cfg.nvc.weight_planes_moe  = 1;
    cfg.nvc.weight_planes_dense= 1;
    cfg.nvc.moe_wrange         = 48;
    cfg.nvc.async_overlap      = 1;
    cfg.nvc.hevc_cache_max_bytes = 12ULL * 1024 * 1024 * 1024;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--model") && i + 1 < argc)               model_dir = argv[++i];
        else if (!strcmp(argv[i], "--ple") && i + 1 < argc)            ple_path = argv[++i];
        else if (!strcmp(argv[i], "--prompt") && i + 1 < argc)         prompt = argv[++i];
        else if (!strcmp(argv[i], "--raw-prompt"))                     chat_wrap = 0;
        else if (!strcmp(argv[i], "--chat"))                           chat_wrap = 1;
        else if (!strcmp(argv[i], "--max-tokens") && i + 1 < argc)     max_tokens = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--mode") && i + 1 < argc)           mode_nvcodec = (strcmp(argv[++i], "nvcodec") == 0);
        else if (!strcmp(argv[i], "--prefill-mode") && i + 1 < argc)   prefill_nvcodec = (strcmp(argv[++i], "nvcodec") == 0);
        else if (!strcmp(argv[i], "--hevc-transport") && i + 1 < argc) cfg.nvc.use_hevc_transport = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--nvdec-bipred") && i + 1 < argc)   cfg.nvc.use_nvdec_bipred = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--wplanes-dense") && i + 1 < argc)  cfg.nvc.weight_planes_dense = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--wplanes-moe") && i + 1 < argc)    cfg.nvc.weight_planes_moe = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--act-bits-dense") && i + 1 < argc) cfg.nvc.act_bits_dense = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--act-bits-moe") && i + 1 < argc)   cfg.nvc.act_bits_moe = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--moe-wrange") && i + 1 < argc)     cfg.nvc.moe_wrange = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--async-overlap") && i + 1 < argc)  cfg.nvc.async_overlap = atoi(argv[++i]) ? 1 : -1;
        else if (!strcmp(argv[i], "--gpu-moe-layers") && i + 1 < argc) cfg.gpu_moe_layers = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--hevc-cache-gb") && i + 1 < argc)  cfg.nvc.hevc_cache_max_bytes = (size_t)atoll(argv[++i]) * 1024ULL * 1024ULL * 1024ULL;
        else if (!strcmp(argv[i], "--serve") && i + 1 < argc)          serve_port = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--host") && i + 1 < argc)           bind_host = argv[++i];
        else if (!strcmp(argv[i], "--sabotage-nvenc"))                 cfg.nvc.sabotage_nvenc = 1;
        else if (!strcmp(argv[i], "--sabotage-nvdec"))                 cfg.nvc.sabotage_nvdec = 1;
        else if (!strcmp(argv[i], "--dump-logits") && i + 1 < argc)    dump_path = argv[++i];
        else { usage(argv[0]); return 2; }
    }
    if (prefill_nvcodec < 0) prefill_nvcodec = mode_nvcodec;
    if (!ple_path) {
        snprintf(ple_default_buf, sizeof(ple_default_buf), "%s/ple_engram_bf16.gguf", model_dir);
        ple_path = ple_default_buf;
    }

    cfg.model_dir     = model_dir;
    cfg.ple_gguf_path = ple_path;
    cfg.nvc.use_nvcodec = mode_nvcodec;
    if (!mode_nvcodec) {
        cfg.nvc.use_hevc_transport = 0;
        cfg.nvc.use_nvdec_bipred   = 0;
    }

    /* 1. Load standalone Qwen4 tokenizer */
    char tok_path[512];
    snprintf(tok_path, sizeof(tok_path), "%s/tokenizer.json", model_dir);
    Qwen4Tokenizer tok;
    if (tok_load(&tok, tok_path) != 0) {
        fprintf(stderr, "Failed to load tokenizer: %s\n", tok_path);
        return 1;
    }

    char full_prompt[8192];
    if (chat_wrap) {
        snprintf(full_prompt, sizeof(full_prompt),
                 "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                 prompt);
    } else {
        snprintf(full_prompt, sizeof(full_prompt), "%s", prompt);
    }

    int32_t prompt_ids[512];
    int n_prompt = tok_encode(&tok, full_prompt, prompt_ids, 512);
    fprintf(stderr, "[nvcodec-qwen4] Prompt tokens (%d):", n_prompt);
    for (int i = 0; i < n_prompt; i++) fprintf(stderr, " %d", prompt_ids[i]);
    fprintf(stderr, "\n");

    /* 2. Load standalone Qwen4-35B-A3B EXL3 engine (always init all 4 NVENC/NVDEC sessions if needed) */
    Qwen4Config init_cfg = cfg;
    if (serve_port > 0) {
        init_cfg.nvc.use_nvcodec        = 1;
        init_cfg.nvc.use_hevc_transport = 1;
        init_cfg.nvc.use_nvdec_bipred   = 1;
        fprintf(stderr, "[nvcodec-qwen4] Booting live chat server on http://%s:%d/ (hevc_cache=%llu GiB)...\n",
                bind_host, serve_port, (unsigned long long)(init_cfg.nvc.hevc_cache_max_bytes / (1024ULL * 1024ULL * 1024ULL)));
    } else {
        fprintf(stderr, "[nvcodec-qwen4] Loading Mia-AiLab/Qwen4-35B-A3B-EXL3-24GB (mode=%s, prefill=%s, hevc=%d, bipred=%d, wp=%d/%d, act=%d/%d, sab_enc=%d, sab_dec=%d)...\n",
                mode_nvcodec ? "nvcodec" : "ref-cuda",
                prefill_nvcodec ? "nvcodec" : "ref-cuda",
                cfg.nvc.use_hevc_transport, cfg.nvc.use_nvdec_bipred,
                cfg.nvc.weight_planes_dense, cfg.nvc.weight_planes_moe,
                cfg.nvc.act_bits_dense, cfg.nvc.act_bits_moe,
                cfg.nvc.sabotage_nvenc, cfg.nvc.sabotage_nvdec);
    }

    Qwen4LoadInfo linfo;
    Qwen4Engine *q4 = qwen4_create(&init_cfg, &linfo);
    fprintf(stderr, "[nvcodec-qwen4] Loaded in %.2fs | VRAM=%.2f GiB (MoE GPU=%d) | MappedHost=%.2f GiB (MoE Host=%d)\n",
            linfo.load_time_sec,
            linfo.vram_weights_bytes / (1024.0 * 1024.0 * 1024.0), linfo.n_layers_gpu_moe,
            linfo.host_mapped_bytes  / (1024.0 * 1024.0 * 1024.0), linfo.n_layers_host_moe);

    if (serve_port > 0) {
        int rc = nvcodec_run_server(q4, &tok, bind_host, serve_port, &cfg.nvc);
        qwen4_destroy(q4);
        tok_free(&tok);
        return rc;
    }

    if (!prefill_nvcodec) {
        qwen4_set_compute_mode(q4, 0, 0, 0);
    }

    float *h_logits = dump_path ? (float *)malloc((size_t)qwen4_vocab_size() * sizeof(float)) : NULL;

    /* 3. Batched prefill for prompt tokens [0 .. n_prompt - 2] (no lm_head needed!) */
    double t_pf0 = now_s();
    if (n_prompt > 1) {
        qwen4_prefill_batch(q4, prompt_ids, n_prompt - 1, 0);
    }
    double t_pf1 = now_s();
    fprintf(stderr, "[nvcodec-qwen4] Prefill %d tokens done in %.3fs (%.4f tok/s)\n",
            n_prompt - 1, t_pf1 - t_pf0, (n_prompt > 1) ? ((n_prompt - 1) / (t_pf1 - t_pf0)) : 0.0);

    /* Switch to decode mode (1080p NVENC + 1080p NVDEC) for final prompt token + all generated tokens! */
    if (prefill_nvcodec != mode_nvcodec) {
        qwen4_set_compute_mode(q4, cfg.nvc.use_nvcodec, cfg.nvc.use_hevc_transport, cfg.nvc.use_nvdec_bipred);
    }
    qwen4_reset_stats(q4);

    /* 4. Final prompt token -> first generated token + decode loop */
    int pos = n_prompt - 1;
    int32_t cur_tok = prompt_ids[n_prompt - 1];
    double t_dec0 = now_s();
    int generated = 0;

    printf("=== OUTPUT ===\n");
    fflush(stdout);

    for (int step = 0; step < max_tokens; step++) {
        double ts0 = now_s();
        int32_t next_tok = qwen4_forward_token(q4, cur_tok, pos, 1, (step == 0) ? h_logits : NULL);
        double ts1 = now_s();

        if (step == 0 && dump_path && h_logits) {
            FILE *df = fopen(dump_path, "wb");
            if (df) {
                fwrite(h_logits, sizeof(float), (size_t)qwen4_vocab_size(), df);
                fclose(df);
                fprintf(stderr, "[nvcodec-qwen4] Dumped %d FP32 logits to %s\n", qwen4_vocab_size(), dump_path);
            }
        }

        char piece[256];
        tok_decode_piece(&tok, next_tok, piece, sizeof(piece));
        fputs(piece, stdout);
        fflush(stdout);
        generated++;

        fprintf(stderr, "\n[tok %d/%d] id=%d piece=\"%s\" step_sec=%.3f\n",
                step + 1, max_tokens, next_tok, piece, ts1 - ts0);

        if (next_tok == tok.im_end_id || next_tok == tok.eos_id) {
            break;
        }
        cur_tok = next_tok;
        pos++;
    }
    double t_dec1 = now_s();
    printf("\n=== END ===\n");

    NvCodecStats st;
    qwen4_get_stats(q4, &st);
    fprintf(stderr,
        "[nvcodec-qwen4] STATS: gen_tokens=%d decode_sec=%.3f (%.4f tok/s)\n"
        "  NVENC_ME_4K:        frames=%llu mbs=%llu macs=%llu time=%.3fs (%.2f GMAC/s) mv_lock_errs=%llu\n"
        "  NVENC_HEVC_4K:      frames=%llu time=%.3fs\n"
        "  NVDEC_HEVC_4K:      frames=%llu cache_hits=%llu cache_MB=%.1f time=%.3fs\n"
        "  NVDEC_H264_BIPRED:  frames=%llu time=%.3fs total_nvdec_ops=%llu\n",
        generated, t_dec1 - t_dec0, generated / (t_dec1 - t_dec0),
        (unsigned long long)st.nvenc_me_frames,
        (unsigned long long)st.nvenc_me_mbs,
        (unsigned long long)st.total_macs_nvenc,
        st.time_nvenc_me_sec,
        (st.time_nvenc_me_sec > 0.0) ? ((double)st.nvenc_me_mbs * 224.0 / (st.time_nvenc_me_sec * 1e9)) : 0.0,
        (unsigned long long)st.mv_lock_errors,
        (unsigned long long)st.nvenc_hevc_frames, st.time_hevc_enc_sec,
        (unsigned long long)st.nvdec_hevc_frames,
        (unsigned long long)st.hevc_cache_hits,
        (double)st.hevc_cache_bytes / (1024.0 * 1024.0),
        st.time_hevc_dec_sec,
        (unsigned long long)st.nvdec_h264_bipred_frames,
        st.time_h264_bipred_sec,
        (unsigned long long)st.total_ops_nvdec);

    free(h_logits);
    qwen4_destroy(q4);
    tok_free(&tok);
    return 0;
}
