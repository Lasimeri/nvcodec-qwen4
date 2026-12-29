#define _POSIX_C_SOURCE 200809L
#include "server.h"
#include "web_ui.h"

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <ctype.h>
#include <math.h>
#include <time.h>
#include <errno.h>
#include <signal.h>
#include <unistd.h>
#include <pthread.h>
#include <sys/types.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>

static double srv_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* ============================================================================
 * Live GPU Hardware Telemetry Thread (Persistent nvidia-smi dmon -s up -d 1)
 * Dynamically binds column indices from the dmon header line (zero hardcoding).
 * ============================================================================ */
typedef struct {
    int sm;
    int mem;
    int enc;
    int dec;
    int pwr_w;
    int temp_c;
    double vram_used_mib;
    double vram_total_mib;
} GpuTelemetry;

typedef struct {
    Qwen4Engine *q4;
    const Qwen4Tokenizer *tok;
    NvCodecConfig default_cfg;

    pthread_mutex_t model_mu;
    pthread_mutex_t telem_mu;
    GpuTelemetry gpu;

    volatile int cancel_flag;
    volatile int busy;
    int cur_pos;
    int turn_count;
    int needs_turn_close;

    /* Live layer progress snapshot for /api/telemetry */
    int prog_layer;
    int prog_total;
    char prog_stage[64];

    float *h_logits; /* [248320] */
    uint64_t rng_state;
} ServerState;

static void *telemetry_thread_fn(void *arg) {
    ServerState *S = (ServerState *)arg;

    /* One-shot query for total VRAM + periodic refresh of used VRAM via dmon -s m or nvidia-smi */
    FILE *fp_tot = popen("nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits 2>/dev/null", "r");
    if (fp_tot) {
        double u = 0, t = 0;
        if (fscanf(fp_tot, "%lf , %lf", &u, &t) == 2) {
            pthread_mutex_lock(&S->telem_mu);
            S->gpu.vram_used_mib = u;
            S->gpu.vram_total_mib = t;
            pthread_mutex_unlock(&S->telem_mu);
        }
        pclose(fp_tot);
    }

    FILE *fp = popen("nvidia-smi dmon -s upm -d 1 2>/dev/null", "r");
    if (!fp) return NULL;

    int idx_pwr = -1, idx_temp = -1, idx_sm = -1, idx_mem = -1, idx_enc = -1, idx_dec = -1, idx_fb = -1;
    char line[512];
    while (fgets(line, sizeof(line), fp)) {
        if (line[0] == '#') {
            if (strstr(line, "enc") && strstr(line, "dec")) {
                idx_pwr = idx_temp = idx_sm = idx_mem = idx_enc = idx_dec = idx_fb = -1;
                char copy[512];
                strncpy(copy, line + 1, sizeof(copy) - 1);
                copy[sizeof(copy) - 1] = '\0';
                int col = 0;
                char *savep = NULL;
                for (char *t = strtok_r(copy, " \t\r\n", &savep); t; t = strtok_r(NULL, " \t\r\n", &savep)) {
                    if (!strcmp(t, "pwr"))   idx_pwr = col;
                    else if (!strcmp(t, "gtemp")) idx_temp = col;
                    else if (!strcmp(t, "sm"))    idx_sm = col;
                    else if (!strcmp(t, "mem"))   idx_mem = col;
                    else if (!strcmp(t, "enc"))   idx_enc = col;
                    else if (!strcmp(t, "dec"))   idx_dec = col;
                    else if (!strcmp(t, "fb"))    idx_fb = col;
                    col++;
                }
            }
            continue;
        }
        char copy[512];
        strncpy(copy, line, sizeof(copy) - 1);
        copy[sizeof(copy) - 1] = '\0';
        char *cols[32];
        int nc = 0;
        char *savep = NULL;
        for (char *t = strtok_r(copy, " \t\r\n", &savep); t && nc < 32; t = strtok_r(NULL, " \t\r\n", &savep)) {
            cols[nc++] = t;
        }
        if (nc < 4 || !isdigit((unsigned char)cols[0][0])) continue;

        pthread_mutex_lock(&S->telem_mu);
        if (idx_pwr >= 0 && idx_pwr < nc && cols[idx_pwr][0] != '-')   S->gpu.pwr_w = atoi(cols[idx_pwr]);
        if (idx_temp >= 0 && idx_temp < nc && cols[idx_temp][0] != '-') S->gpu.temp_c = atoi(cols[idx_temp]);
        if (idx_sm >= 0 && idx_sm < nc && cols[idx_sm][0] != '-')      S->gpu.sm = atoi(cols[idx_sm]);
        if (idx_mem >= 0 && idx_mem < nc && cols[idx_mem][0] != '-')   S->gpu.mem = atoi(cols[idx_mem]);
        if (idx_enc >= 0 && idx_enc < nc && cols[idx_enc][0] != '-')   S->gpu.enc = atoi(cols[idx_enc]);
        if (idx_dec >= 0 && idx_dec < nc && cols[idx_dec][0] != '-')   S->gpu.dec = atoi(cols[idx_dec]);
        if (idx_fb >= 0 && idx_fb < nc && cols[idx_fb][0] != '-')      S->gpu.vram_used_mib = atof(cols[idx_fb]);
        pthread_mutex_unlock(&S->telem_mu);
    }
    pclose(fp);
    return NULL;
}

/* ============================================================================
 * Sampling (Exact Greedy at T=0, Top-K + Top-P Nucleus at T>0)
 * ============================================================================ */
typedef struct {
    int32_t id;
    float val;
} Cand;

static int cmp_cand_desc(const void *a, const void *b) {
    float va = ((const Cand *)a)->val;
    float vb = ((const Cand *)b)->val;
    return (va < vb) ? 1 : ((va > vb) ? -1 : 0);
}

static uint64_t xorshift64(uint64_t *st) {
    uint64_t x = *st;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    *st = x;
    return x;
}

static int32_t sample_logits(const float *logits, int vocab, float temp, int top_k, float top_p, uint64_t *rng) {
    if (temp <= 1e-4f) {
        int32_t best = 0;
        float bv = logits[0];
        for (int i = 1; i < vocab; i++) {
            if (logits[i] > bv) { bv = logits[i]; best = i; }
        }
        return best;
    }
    if (top_k <= 0 || top_k > 256) top_k = 40;
    if (top_p <= 0.0f || top_p > 1.0f) top_p = 0.95f;

    /* Fast single-pass top-K extraction */
    Cand cands[256];
    int n_c = 0;
    float min_v = -1e30f;
    int min_i = 0;
    for (int i = 0; i < vocab; i++) {
        float v = logits[i];
        if (n_c < top_k) {
            cands[n_c].id = i; cands[n_c].val = v; n_c++;
            if (n_c == top_k) {
                min_v = cands[0].val; min_i = 0;
                for (int j = 1; j < top_k; j++) {
                    if (cands[j].val < min_v) { min_v = cands[j].val; min_i = j; }
                }
            }
        } else if (v > min_v) {
            cands[min_i].id = i; cands[min_i].val = v;
            min_v = cands[0].val; min_i = 0;
            for (int j = 1; j < top_k; j++) {
                if (cands[j].val < min_v) { min_v = cands[j].val; min_i = j; }
            }
        }
    }
    qsort(cands, (size_t)n_c, sizeof(Cand), cmp_cand_desc);

    float inv_t = 1.0f / temp;
    float max_l = cands[0].val;
    float probs[256];
    double psum = 0.0;
    for (int i = 0; i < n_c; i++) {
        probs[i] = expf((cands[i].val - max_l) * inv_t);
        psum += probs[i];
    }
    double cum = 0.0;
    int cut = n_c;
    for (int i = 0; i < n_c; i++) {
        probs[i] = (float)(probs[i] / psum);
        cum += probs[i];
        if (cum >= (double)top_p) { cut = i + 1; break; }
    }
    double csum = 0.0;
    for (int i = 0; i < cut; i++) csum += probs[i];
    double r = ((double)(xorshift64(rng) >> 11) * (1.0 / 9007199254740992.0)) * csum;
    double acc = 0.0;
    for (int i = 0; i < cut; i++) {
        acc += probs[i];
        if (acc >= r) return cands[i].id;
    }
    return cands[0].id;
}

/* ============================================================================
 * Minimal Pure-C Socket & JSON Helpers
 * ============================================================================ */
static int send_all(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    while (len > 0) {
        ssize_t w = send(fd, p, len, MSG_NOSIGNAL);
        if (w <= 0) {
            if (w < 0 && errno == EINTR) continue;
            return -1;
        }
        p += w;
        len -= (size_t)w;
    }
    return 0;
}

static size_t json_escape(const char *src, char *dst, size_t dst_cap) {
    size_t j = 0;
    for (const unsigned char *p = (const unsigned char *)src; *p && j + 7 < dst_cap; p++) {
        unsigned char c = *p;
        if (c == '"')       { dst[j++] = '\\'; dst[j++] = '"'; }
        else if (c == '\\') { dst[j++] = '\\'; dst[j++] = '\\'; }
        else if (c == '\n') { dst[j++] = '\\'; dst[j++] = 'n'; }
        else if (c == '\r') { dst[j++] = '\\'; dst[j++] = 'r'; }
        else if (c == '\t') { dst[j++] = '\\'; dst[j++] = 't'; }
        else if (c < 0x20)  { j += (size_t)snprintf(dst + j, dst_cap - j, "\\u%04x", c); }
        else                { dst[j++] = (char)c; }
    }
    dst[j] = '\0';
    return j;
}

static const char *json_find_key(const char *json, const char *key) {
    char pat[128];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = json;
    while ((p = strstr(p, pat)) != NULL) {
        const char *q = p + strlen(pat);
        while (*q && (*q == ' ' || *q == '\t' || *q == '\r' || *q == '\n')) q++;
        if (*q == ':') {
            q++;
            while (*q && (*q == ' ' || *q == '\t' || *q == '\r' || *q == '\n')) q++;
            return q;
        }
        p += strlen(pat);
    }
    return NULL;
}

static int json_get_string(const char *json, const char *key, char *out, size_t out_cap) {
    const char *p = json_find_key(json, key);
    if (!p || *p != '"') return 0;
    p++;
    size_t j = 0;
    while (*p && *p != '"' && j + 4 < out_cap) {
        if (*p == '\\' && p[1]) {
            p++;
            if (*p == 'n') out[j++] = '\n';
            else if (*p == 'r') out[j++] = '\r';
            else if (*p == 't') out[j++] = '\t';
            else if (*p == '"' || *p == '\\' || *p == '/') out[j++] = *p;
            else if (*p == 'u' && isxdigit((unsigned char)p[1]) && isxdigit((unsigned char)p[2]) &&
                     isxdigit((unsigned char)p[3]) && isxdigit((unsigned char)p[4])) {
                char hx[5] = { p[1], p[2], p[3], p[4], 0 };
                unsigned int cp = (unsigned int)strtoul(hx, NULL, 16);
                if (cp < 0x80) out[j++] = (char)cp;
                else if (cp < 0x800) {
                    out[j++] = (char)(0xC0 | (cp >> 6));
                    out[j++] = (char)(0x80 | (cp & 0x3F));
                } else {
                    out[j++] = (char)(0xE0 | (cp >> 12));
                    out[j++] = (char)(0x80 | ((cp >> 6) & 0x3F));
                    out[j++] = (char)(0x80 | (cp & 0x3F));
                }
                p += 4;
            }
            p++;
        } else {
            out[j++] = *p++;
        }
    }
    out[j] = '\0';
    return 1;
}

static int json_get_int(const char *json, const char *key, int def_val) {
    const char *p = json_find_key(json, key);
    if (!p) return def_val;
    if (!strncmp(p, "true", 4)) return 1;
    if (!strncmp(p, "false", 5)) return 0;
    return (int)strtol(p, NULL, 10);
}

static float json_get_float(const char *json, const char *key, float def_val) {
    const char *p = json_find_key(json, key);
    if (!p) return def_val;
    return strtof(p, NULL);
}

/* Extract last "content":"..." string from OpenAI messages[] array */
static int json_get_last_content(const char *json, char *out, size_t out_cap) {
    const char *last = NULL;
    const char *p = json;
    while ((p = strstr(p, "\"content\"")) != NULL) {
        const char *q = p + 9;
        while (*q && (*q == ' ' || *q == '\t' || *q == '\r' || *q == '\n')) q++;
        if (*q == ':') {
            q++;
            while (*q && (*q == ' ' || *q == '\t' || *q == '\r' || *q == '\n')) q++;
            if (*q == '"') last = q;
        }
        p += 9;
    }
    if (!last) return 0;
    /* Reuse string parser starting at last */
    const char *s = last + 1;
    size_t j = 0;
    while (*s && *s != '"' && j + 4 < out_cap) {
        if (*s == '\\' && s[1]) {
            s++;
            if (*s == 'n') out[j++] = '\n';
            else if (*s == 'r') out[j++] = '\r';
            else if (*s == 't') out[j++] = '\t';
            else out[j++] = *s;
            s++;
        } else {
            out[j++] = *s++;
        }
    }
    out[j] = '\0';
    return 1;
}

static void send_http_response(int fd, int code, const char *status, const char *ctype,
                               const void *body, size_t len) {
    char hdr[512];
    int hlen = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: %s\r\n"
        "Content-Length: %zu\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Cache-Control: no-cache\r\n"
        "Connection: close\r\n\r\n",
        code, status, ctype, len);
    send_all(fd, hdr, (size_t)hlen);
    if (body && len > 0) send_all(fd, body, len);
}

static void send_sse_event(int fd, const char *ev, const char *json_data) {
    char buf[4096];
    int n = snprintf(buf, sizeof(buf), "event: %s\ndata: %s\n\n", ev, json_data);
    if (n > 0) send_all(fd, buf, (size_t)n);
}

/* ============================================================================
 * Per-Layer SSE Progress Callback
 * ============================================================================ */
typedef struct {
    ServerState *S;
    int fd;
    const char *phase;
    int tok_idx;
    int emit_sse;
} ProgCtx;

static void on_layer_progress(int step_idx, int total_steps, const char *stage, void *ud) {
    ProgCtx *pc = (ProgCtx *)ud;
    ServerState *S = pc->S;
    pthread_mutex_lock(&S->telem_mu);
    S->prog_layer = step_idx;
    S->prog_total = total_steps;
    snprintf(S->prog_stage, sizeof(S->prog_stage), "%s", stage);
    pthread_mutex_unlock(&S->telem_mu);

    if (!pc->emit_sse) return;
    /* Lock-free snapshot safe while cross-call lookahead NVDEC prefetch is in flight */
    NvCodecStats st;
    qwen4_get_stats_fast(S->q4, &st);
    double fps = (st.time_nvenc_me_sec > 0.0) ? ((double)st.nvenc_me_frames / st.time_nvenc_me_sec) : 0.0;
    char msg[512];
    snprintf(msg, sizeof(msg),
        "{\"phase\":\"%s\",\"tok_idx\":%d,\"layer\":%d,\"total\":%d,\"stage\":\"%s\","
        "\"nvenc_me_frames\":%llu,\"nvenc_fps\":%.1f,\"hevc_hits\":%llu,\"hevc_dec\":%llu,\"mv_errs\":%llu}",
        pc->phase, pc->tok_idx, step_idx, total_steps, stage,
        (unsigned long long)st.nvenc_me_frames, fps,
        (unsigned long long)st.hevc_cache_hits,
        (unsigned long long)st.nvdec_hevc_frames,
        (unsigned long long)st.mv_lock_errors);
    send_sse_event(pc->fd, "progress", msg);
}

/* ============================================================================
 * Endpoint Handlers
 * ============================================================================ */
static void handle_telemetry(ServerState *S, int fd) {
    GpuTelemetry g;
    int pl, pt;
    char ps[64];
    pthread_mutex_lock(&S->telem_mu);
    g = S->gpu;
    pl = S->prog_layer;
    pt = S->prog_total;
    snprintf(ps, sizeof(ps), "%s", S->prog_stage);
    pthread_mutex_unlock(&S->telem_mu);

    NvCodecStats st;
    qwen4_get_stats_fast(S->q4, &st);
    double fps = (st.time_nvenc_me_sec > 0.0) ? ((double)st.nvenc_me_frames / st.time_nvenc_me_sec) : 0.0;

    char buf[2048];
    int n = snprintf(buf, sizeof(buf),
        "{\"busy\":%d,\"cur_pos\":%d,\"max_seq_len\":%d,"
        "\"sm\":%d,\"mem\":%d,\"enc\":%d,\"dec\":%d,\"pwr_w\":%d,\"temp_c\":%d,"
        "\"vram_used_mib\":%.1f,\"vram_total_mib\":%.1f,"
        "\"layer\":%d,\"total_layers\":%d,\"stage\":\"%s\","
        "\"stats\":{"
        "\"nvenc_me_frames\":%llu,\"nvenc_me_fps\":%.2f,\"total_macs_nvenc\":%llu,\"mv_lock_errors\":%llu,"
        "\"nvenc_hevc_frames\":%llu,\"nvdec_hevc_frames\":%llu,\"hevc_cache_hits\":%llu,\"hevc_cache_mb\":%.2f,"
        "\"nvdec_h264_bipred_frames\":%llu,\"total_ops_nvdec\":%llu}}",
        (int)S->busy, S->cur_pos, qwen4_max_seq_len(S->q4),
        g.sm, g.mem, g.enc, g.dec, g.pwr_w, g.temp_c,
        g.vram_used_mib, g.vram_total_mib,
        pl, pt, ps,
        (unsigned long long)st.nvenc_me_frames, fps,
        (unsigned long long)st.total_macs_nvenc,
        (unsigned long long)st.mv_lock_errors,
        (unsigned long long)st.nvenc_hevc_frames,
        (unsigned long long)st.nvdec_hevc_frames,
        (unsigned long long)st.hevc_cache_hits,
        (double)st.hevc_cache_bytes / (1024.0 * 1024.0),
        (unsigned long long)st.nvdec_h264_bipred_frames,
        (unsigned long long)st.total_ops_nvdec);
    send_http_response(fd, 200, "OK", "application/json", buf, (size_t)n);
}

static void handle_status(ServerState *S, int fd) {
    Qwen4LoadInfo li;
    qwen4_get_load_info(S->q4, &li);
    NvCodecConfig nc;
    qwen4_get_nvcodec_config(S->q4, &nc);
    char buf[1024];
    int n = snprintf(buf, sizeof(buf),
        "{\"status\":\"ready\",\"model\":\"Mia-AiLab/Qwen4-35B-A3B-EXL3-24GB\","
        "\"vram_gib\":%.2f,\"gpu_moe_layers\":%d,\"host_moe_layers\":%d,"
        "\"load_time_sec\":%.2f,\"cur_pos\":%d,\"max_seq_len\":%d,\"busy\":%d,"
        "\"use_nvcodec\":%d,\"use_hevc_transport\":%d,\"use_nvdec_bipred\":%d}",
        li.vram_weights_bytes / (1024.0 * 1024.0 * 1024.0),
        li.n_layers_gpu_moe, li.n_layers_host_moe, li.load_time_sec,
        S->cur_pos, qwen4_max_seq_len(S->q4), (int)S->busy,
        nc.use_nvcodec, nc.use_hevc_transport, nc.use_nvdec_bipred);
    send_http_response(fd, 200, "OK", "application/json", buf, (size_t)n);
}

static void handle_chat_sse(ServerState *S, int fd, const char *body, int openai_mode) {
    char user_msg[16384];
    user_msg[0] = '\0';
    if (openai_mode) {
        if (!json_get_last_content(body, user_msg, sizeof(user_msg))) {
            send_http_response(fd, 400, "Bad Request", "application/json", "{\"error\":\"missing messages content\"}", 38);
            return;
        }
    } else {
        if (!json_get_string(body, "message", user_msg, sizeof(user_msg))) {
            send_http_response(fd, 400, "Bad Request", "application/json", "{\"error\":\"missing message\"}", 27);
            return;
        }
    }

    char dec_mode_s[32] = "nvcodec", pref_mode_s[32] = "ref-cuda";
    json_get_string(body, "decode_mode", dec_mode_s, sizeof(dec_mode_s));
    json_get_string(body, "prefill_mode", pref_mode_s, sizeof(pref_mode_s));

    int dec_nvc  = (strcmp(dec_mode_s, "nvcodec") == 0);
    int pref_nvc = (strcmp(pref_mode_s, "nvcodec") == 0);
    int hevc_tr  = json_get_int(body, "hevc_transport", S->default_cfg.use_hevc_transport);
    int bipred   = json_get_int(body, "nvdec_bipred", S->default_cfg.use_nvdec_bipred);
    int wp_d     = json_get_int(body, "wplanes_dense", S->default_cfg.weight_planes_dense);
    int wp_m     = json_get_int(body, "wplanes_moe", S->default_cfg.weight_planes_moe);
    int ab_d     = json_get_int(body, "act_bits_dense", S->default_cfg.act_bits_dense);
    int ab_m     = json_get_int(body, "act_bits_moe", S->default_cfg.act_bits_moe);
    int moe_wr   = json_get_int(body, "moe_wrange", S->default_cfg.moe_wrange);
    int sab_enc  = json_get_int(body, "sabotage_nvenc", 0);
    int sab_dec  = json_get_int(body, "sabotage_nvdec", 0);
    int max_tok  = json_get_int(body, "max_tokens", 32);
    int top_k    = json_get_int(body, "top_k", 40);
    float temp   = json_get_float(body, "temperature", 0.0f);
    float top_p  = json_get_float(body, "top_p", 0.95f);
    int think    = json_get_int(body, "think", 0);
    int oai_stream = openai_mode ? json_get_int(body, "stream", 0) : 1;

    if (max_tok < 1) max_tok = 1;
    if (max_tok > 512) max_tok = 512;

    if (pthread_mutex_trylock(&S->model_mu) != 0) {
        send_http_response(fd, 409, "Conflict", "application/json", "{\"error\":\"engine busy\"}", 23);
        return;
    }

    S->busy = 1;
    S->cancel_flag = 0;

    if (oai_stream) {
        const char *sse_hdr =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream\r\n"
            "Cache-Control: no-cache\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Connection: close\r\n\r\n";
        send_all(fd, sse_hdr, strlen(sse_hdr));
    }

    /* Build exact Qwen4 chat turn delta (multi-turn KV + GDN + PLE state preservation!) */
    if (openai_mode) {
        /* OpenAI stateless request resets context cleanly */
        qwen4_reset_state(S->q4);
        S->cur_pos = 0;
        S->turn_count = 0;
        S->needs_turn_close = 0;
    }

    char prompt_buf[24576];
    const char *prefix = (S->turn_count == 0) ? "" : (S->needs_turn_close ? "<|im_end|>\n" : "\n");
    const char *think_tail = think ? "<think>\n" : "<think>\n\n</think>\n\n";
    snprintf(prompt_buf, sizeof(prompt_buf),
             "%s<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n%s",
             prefix, user_msg, think_tail);

    int32_t ids[1024];
    int n_toks = tok_encode(S->tok, prompt_buf, ids, 1024);
    if (n_toks <= 0 || S->cur_pos + n_toks + max_tok >= qwen4_max_seq_len(S->q4)) {
        /* Auto-reset if context would overflow max_seq_len */
        qwen4_reset_state(S->q4);
        S->cur_pos = 0;
        S->turn_count = 0;
        S->needs_turn_close = 0;
        snprintf(prompt_buf, sizeof(prompt_buf),
                 "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n%s",
                 user_msg, think_tail);
        n_toks = tok_encode(S->tok, prompt_buf, ids, 1024);
    }

    /* Configure prefill engine in-place (ZERO HEVC atlas loss!) */
    NvCodecConfig pcfg = S->default_cfg;
    pcfg.use_nvcodec         = pref_nvc;
    pcfg.use_hevc_transport  = pref_nvc ? hevc_tr : 0;
    pcfg.use_nvdec_bipred    = pref_nvc ? bipred : 0;
    pcfg.weight_planes_dense = wp_d;
    pcfg.weight_planes_moe   = wp_m;
    pcfg.act_bits_dense      = ab_d;
    pcfg.act_bits_moe        = ab_m;
    pcfg.moe_wrange          = moe_wr;
    pcfg.async_overlap       = 1;
    pcfg.sabotage_nvenc      = pref_nvc ? sab_enc : 0;
    pcfg.sabotage_nvdec      = pref_nvc ? sab_dec : 0;
    qwen4_update_nvcodec_config(S->q4, &pcfg);

    if (!openai_mode) {
        char st_msg[256];
        snprintf(st_msg, sizeof(st_msg), "{\"phase\":\"prefill\",\"engine\":\"%s\",\"prompt_tokens\":%d,\"pos\":%d}",
                 pref_nvc ? "4K Batched NVENC+NVDEC" : "Fast CUDA", n_toks, S->cur_pos);
        send_sse_event(fd, "status", st_msg);
    }

    double t_pf0 = srv_now();
    if (n_toks > 1 && !S->cancel_flag) {
        ProgCtx pc = { S, fd, "PREFILL", n_toks - 1, (!openai_mode && pref_nvc) };
        int done_pf = qwen4_prefill_batch_ex(S->q4, ids, n_toks - 1, S->cur_pos,
                                             &S->cancel_flag, on_layer_progress, &pc);
        S->cur_pos += done_pf;
    }
    double t_pf1 = srv_now();

    /* Switch to decode engine in-place (preserves warm HEVC atlas!) */
    NvCodecConfig dcfg = pcfg;
    dcfg.use_nvcodec         = dec_nvc;
    dcfg.use_hevc_transport  = dec_nvc ? hevc_tr : 0;
    dcfg.use_nvdec_bipred    = dec_nvc ? bipred : 0;
    dcfg.sabotage_nvenc      = dec_nvc ? sab_enc : 0;
    dcfg.sabotage_nvdec      = dec_nvc ? sab_dec : 0;
    qwen4_update_nvcodec_config(S->q4, &dcfg);

    int32_t cur_tok = ids[n_toks - 1];
    int generated = 0;
    int hit_eos = 0;
    double t_dec0 = srv_now();

    char full_reply[65536];
    size_t full_len = 0;
    full_reply[0] = '\0';

    for (int step = 0; step < max_tok && !S->cancel_flag; step++) {
        if (!openai_mode) {
            char st_msg[256];
            snprintf(st_msg, sizeof(st_msg), "{\"phase\":\"decode\",\"engine\":\"%s\",\"tok_idx\":%d}",
                     dec_nvc ? "4K Async NVENC+NVDEC" : "CUDA FP32", step + 1);
            send_sse_event(fd, "status", st_msg);
        }

        double ts0 = srv_now();
        ProgCtx pc = { S, fd, "DECODE", step + 1, (!openai_mode && dec_nvc) };
        int32_t greedy_tok = qwen4_forward_token_ex(S->q4, cur_tok, S->cur_pos, 1,
                                                    (temp > 1e-4f) ? S->h_logits : NULL,
                                                    &S->cancel_flag, on_layer_progress, &pc);
        double ts1 = srv_now();
        if (greedy_tok == -2 || S->cancel_flag) break;
        S->cur_pos++;

        int32_t next_tok = (temp > 1e-4f)
            ? sample_logits(S->h_logits, qwen4_vocab_size(), temp, top_k, top_p, &S->rng_state)
            : greedy_tok;

        if (next_tok == S->tok->im_end_id || next_tok == S->tok->eos_id) {
            hit_eos = 1;
            /* Feed <|im_end|> on next turn boundary if needed; here we stop cleanly */
            break;
        }

        char piece[512];
        tok_decode_piece(S->tok, next_tok, piece, sizeof(piece));
        size_t plen = strlen(piece);
        if (full_len + plen + 1 < sizeof(full_reply)) {
            memcpy(full_reply + full_len, piece, plen + 1);
            full_len += plen;
        }
        generated++;

        char esc[1024];
        json_escape(piece, esc, sizeof(esc));

        if (!openai_mode) {
            NvCodecStats st;
            qwen4_get_stats_fast(S->q4, &st);
            char ev_buf[2048];
            snprintf(ev_buf, sizeof(ev_buf),
                "{\"id\":%d,\"text\":\"%s\",\"tok_idx\":%d,\"step_sec\":%.3f,\"pos\":%d,\"mv_errs\":%llu}",
                next_tok, esc, generated, ts1 - ts0, S->cur_pos, (unsigned long long)st.mv_lock_errors);
            send_sse_event(fd, "token", ev_buf);
        } else if (oai_stream) {
            char chunk[2048];
            int cn = snprintf(chunk, sizeof(chunk),
                "data: {\"id\":\"nvcodec-qwen4\",\"object\":\"chat.completion.chunk\","
                "\"choices\":[{\"index\":0,\"delta\":{\"content\":\"%s\"},\"finish_reason\":null}]}\n\n",
                esc);
            send_all(fd, chunk, (size_t)cn);
        }

        cur_tok = next_tok;
    }
    double t_dec1 = srv_now();
    S->turn_count++;
    S->needs_turn_close = !hit_eos;

    NvCodecStats st;
    qwen4_get_stats(S->q4, &st);
    double dec_sec = t_dec1 - t_dec0;
    double tps = (dec_sec > 0.0) ? ((double)generated / dec_sec) : 0.0;
    double me_fps = (st.time_nvenc_me_sec > 0.0) ? ((double)st.nvenc_me_frames / st.time_nvenc_me_sec) : 0.0;

    if (!openai_mode) {
        char done_buf[1024];
        snprintf(done_buf, sizeof(done_buf),
            "{\"gen_tokens\":%d,\"prefill_sec\":%.3f,\"decode_sec\":%.3f,\"tok_per_sec\":%.5f,"
            "\"cancelled\":%d,\"nvenc_me_frames\":%llu,\"nvenc_me_fps\":%.1f,\"mv_lock_errors\":%llu,"
            "\"hevc_hits\":%llu,\"hevc_dec\":%llu,\"bipred_frames\":%llu}",
            generated, t_pf1 - t_pf0, dec_sec, tps, (int)S->cancel_flag,
            (unsigned long long)st.nvenc_me_frames, me_fps,
            (unsigned long long)st.mv_lock_errors,
            (unsigned long long)st.hevc_cache_hits,
            (unsigned long long)st.nvdec_hevc_frames,
            (unsigned long long)st.nvdec_h264_bipred_frames);
        send_sse_event(fd, "done", done_buf);
    } else if (oai_stream) {
        const char *fin = "data: {\"id\":\"nvcodec-qwen4\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n";
        send_all(fd, fin, strlen(fin));
    } else {
        char *esc_full = (char *)malloc(full_len * 2 + 64);
        json_escape(full_reply, esc_full, full_len * 2 + 64);
        char *resp = (char *)malloc(full_len * 2 + 1024);
        int rn = snprintf(resp, full_len * 2 + 1024,
            "{\"id\":\"nvcodec-qwen4\",\"object\":\"chat.completion\",\"model\":\"Mia-AiLab/Qwen4-35B-A3B-EXL3-24GB\","
            "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"%s\"},\"finish_reason\":\"stop\"}],"
            "\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d}}",
            esc_full, n_toks, generated, n_toks + generated);
        send_http_response(fd, 200, "OK", "application/json", resp, (size_t)rn);
        free(esc_full);
        free(resp);
    }

    S->busy = 0;
    pthread_mutex_unlock(&S->model_mu);
}

/* ============================================================================
 * Per-Connection HTTP/1.1 Worker Thread
 * ============================================================================ */
typedef struct {
    ServerState *S;
    int fd;
} ConnArg;

static void *conn_thread_fn(void *arg) {
    ConnArg *ca = (ConnArg *)arg;
    ServerState *S = ca->S;
    int fd = ca->fd;
    free(ca);

    size_t cap = 65536, len = 0;
    char *req = (char *)malloc(cap);
    char *hdr_end = NULL;
    size_t content_len = 0;

    while (len + 1 < cap) {
        ssize_t r = recv(fd, req + len, cap - 1 - len, 0);
        if (r <= 0) break;
        len += (size_t)r;
        req[len] = '\0';
        if (!hdr_end) {
            hdr_end = strstr(req, "\r\n\r\n");
            if (hdr_end) {
                const char *cl = strstr(req, "Content-Length:");
                if (!cl) cl = strstr(req, "content-length:");
                if (cl && cl < hdr_end) content_len = (size_t)strtoull(cl + 15, NULL, 10);
            }
        }
        if (hdr_end) {
            size_t body_got = len - (size_t)((hdr_end + 4) - req);
            if (body_got >= content_len) break;
        }
    }

    if (len > 0) {
        char method[16] = {0}, path[256] = {0};
        sscanf(req, "%15s %255s", method, path);
        const char *body = hdr_end ? (hdr_end + 4) : "";

        if (!strcmp(method, "OPTIONS")) {
            const char *opt =
                "HTTP/1.1 204 No Content\r\n"
                "Access-Control-Allow-Origin: *\r\n"
                "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
                "Connection: close\r\n\r\n";
            send_all(fd, opt, strlen(opt));
        } else if (!strcmp(method, "GET") && (!strcmp(path, "/") || !strcmp(path, "/index.html"))) {
            send_http_response(fd, 200, "OK", "text/html; charset=utf-8", WEB_UI_HTML, sizeof(WEB_UI_HTML) - 1);
        } else if (!strcmp(method, "GET") && !strcmp(path, "/api/status")) {
            handle_status(S, fd);
        } else if (!strcmp(method, "GET") && !strcmp(path, "/api/telemetry")) {
            handle_telemetry(S, fd);
        } else if (!strcmp(method, "POST") && !strcmp(path, "/api/stop")) {
            S->cancel_flag = 1;
            send_http_response(fd, 200, "OK", "application/json", "{\"stopped\":true}", 16);
        } else if (!strcmp(method, "POST") && !strcmp(path, "/api/reset")) {
            S->cancel_flag = 1;
            pthread_mutex_lock(&S->model_mu);
            qwen4_reset_state(S->q4);
            S->cur_pos = 0;
            S->turn_count = 0;
            S->needs_turn_close = 0;
            S->cancel_flag = 0;
            pthread_mutex_unlock(&S->model_mu);
            send_http_response(fd, 200, "OK", "application/json", "{\"reset\":true}", 14);
        } else if (!strcmp(method, "POST") && !strcmp(path, "/api/chat")) {
            handle_chat_sse(S, fd, body, 0);
        } else if (!strcmp(method, "POST") && !strcmp(path, "/v1/chat/completions")) {
            handle_chat_sse(S, fd, body, 1);
        } else {
            send_http_response(fd, 404, "Not Found", "application/json", "{\"error\":\"not found\"}", 21);
        }
    }

    free(req);
    close(fd);
    return NULL;
}

int nvcodec_run_server(Qwen4Engine *q4, const Qwen4Tokenizer *tok,
                       const char *bind_host, int port,
                       const NvCodecConfig *default_nvc_cfg) {
    signal(SIGPIPE, SIG_IGN);

    ServerState *S = (ServerState *)calloc(1, sizeof(ServerState));
    S->q4 = q4;
    S->tok = tok;
    S->default_cfg = *default_nvc_cfg;
    pthread_mutex_init(&S->model_mu, NULL);
    pthread_mutex_init(&S->telem_mu, NULL);
    S->h_logits = (float *)malloc((size_t)qwen4_vocab_size() * sizeof(float));
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    S->rng_state = ((uint64_t)ts.tv_sec << 32) ^ (uint64_t)ts.tv_nsec ^ 0x9E3779B97F4A7C15ULL;
    snprintf(S->prog_stage, sizeof(S->prog_stage), "IDLE");

    pthread_t telem_tid;
    pthread_create(&telem_tid, NULL, telemetry_thread_fn, S);
    pthread_detach(telem_tid);

    int lfd = socket(AF_INET, SOCK_STREAM, 0);
    if (lfd < 0) { perror("socket"); return 1; }
    int opt = 1;
    setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    if (inet_pton(AF_INET, bind_host, &addr.sin_addr) <= 0) {
        fprintf(stderr, "Invalid bind host: %s\n", bind_host);
        close(lfd);
        return 1;
    }
    if (bind(lfd, (struct sockaddr *)&addr, sizeof(addr)) < 0) {
        perror("bind");
        close(lfd);
        return 1;
    }
    if (listen(lfd, 32) < 0) {
        perror("listen");
        close(lfd);
        return 1;
    }

    fprintf(stderr, "[nvcodec-qwen4] CHAT SERVER READY at http://%s:%d/ (OpenAI API: /v1/chat/completions)\n",
            bind_host, port);
    fflush(stderr);

    for (;;) {
        int cfd = accept(lfd, NULL, NULL);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            perror("accept");
            break;
        }
        ConnArg *ca = (ConnArg *)malloc(sizeof(ConnArg));
        ca->S = S;
        ca->fd = cfd;
        pthread_t tid;
        pthread_create(&tid, NULL, conn_thread_fn, ca);
        pthread_detach(tid);
    }

    close(lfd);
    free(S->h_logits);
    free(S);
    return 0;
}
