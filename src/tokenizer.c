#define _POSIX_C_SOURCE 200809L
#include "tokenizer.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>

/* GPT-2 / Qwen2 / Qwen4 byte-level BPE unicode mapping */
static uint32_t g_byte_to_cp[256];
static int16_t  g_cp_to_byte[512];
static int      g_b2u_init = 0;

static void init_byte_unicode_tables(void) {
    if (g_b2u_init) return;
    int used[256] = {0};
    for (int i = 0; i < 512; i++) g_cp_to_byte[i] = -1;
    for (int b = 33; b <= 126; b++) used[b] = 1;
    for (int b = 161; b <= 172; b++) used[b] = 1;
    for (int b = 174; b <= 255; b++) used[b] = 1;
    int n = 0;
    for (int b = 0; b < 256; b++) {
        uint32_t cp = used[b] ? (uint32_t)b : (uint32_t)(256 + n++);
        g_byte_to_cp[b] = cp;
        g_cp_to_byte[cp] = (int16_t)b;
    }
    g_b2u_init = 1;
}

static int utf8_encode_cp(uint32_t cp, char *out) {
    if (cp < 0x80) { out[0] = (char)cp; return 1; }
    if (cp < 0x800) {
        out[0] = (char)(0xC0 | (cp >> 6));
        out[1] = (char)(0x80 | (cp & 0x3F));
        return 2;
    }
    if (cp < 0x10000) {
        out[0] = (char)(0xE0 | (cp >> 12));
        out[1] = (char)(0x80 | ((cp >> 6) & 0x3F));
        out[2] = (char)(0x80 | (cp & 0x3F));
        return 3;
    }
    out[0] = (char)(0xF0 | (cp >> 18));
    out[1] = (char)(0x80 | ((cp >> 12) & 0x3F));
    out[2] = (char)(0x80 | ((cp >> 6) & 0x3F));
    out[3] = (char)(0x80 | (cp & 0x3F));
    return 4;
}

static int utf8_decode_cp(const char *s, size_t n, uint32_t *cp) {
    unsigned char c = (unsigned char)s[0];
    if (c < 0x80) { *cp = c; return 1; }
    if ((c & 0xE0) == 0xC0 && n >= 2) {
        *cp = ((uint32_t)(c & 0x1F) << 6) | (uint32_t)((unsigned char)s[1] & 0x3F);
        return 2;
    }
    if ((c & 0xF0) == 0xE0 && n >= 3) {
        *cp = ((uint32_t)(c & 0x0F) << 12) | ((uint32_t)((unsigned char)s[1] & 0x3F) << 6) |
              (uint32_t)((unsigned char)s[2] & 0x3F);
        return 3;
    }
    if ((c & 0xF8) == 0xF0 && n >= 4) {
        *cp = ((uint32_t)(c & 0x07) << 18) | ((uint32_t)((unsigned char)s[1] & 0x3F) << 12) |
              ((uint32_t)((unsigned char)s[2] & 0x3F) << 6) | (uint32_t)((unsigned char)s[3] & 0x3F);
        return 4;
    }
    *cp = c;
    return 1;
}

static uint64_t fnv1a_bytes(const char *s, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; i++) {
        h ^= (unsigned char)s[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static void skip_ws(const char *s, size_t n, size_t *i) {
    while (*i < n && (s[*i] == ' ' || s[*i] == '\n' || s[*i] == '\r' || s[*i] == '\t')) (*i)++;
}

static int hexval(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return 0;
}

/* Parse JSON string with \uXXXX (including surrogate pairs) into UTF-8 */
static int parse_jstr_utf8(const char *s, size_t n, size_t *i, char *out, size_t cap, size_t *out_len) {
    skip_ws(s, n, i);
    if (*i >= n || s[*i] != '"') return -1;
    (*i)++;
    size_t o = 0;
    while (*i < n) {
        char c = s[(*i)++];
        if (c == '"') {
            if (o < cap) out[o] = 0;
            if (out_len) *out_len = o;
            return 0;
        }
        if (c == '\\' && *i < n) {
            char e = s[(*i)++];
            if (e == 'u' && *i + 4 <= n) {
                uint32_t cp = (uint32_t)((hexval(s[*i]) << 12) | (hexval(s[*i + 1]) << 8) |
                                         (hexval(s[*i + 2]) << 4) | hexval(s[*i + 3]));
                *i += 4;
                if (cp >= 0xD800 && cp <= 0xDBFF && *i + 6 <= n && s[*i] == '\\' && s[*i + 1] == 'u') {
                    uint32_t lo = (uint32_t)((hexval(s[*i + 2]) << 12) | (hexval(s[*i + 3]) << 8) |
                                             (hexval(s[*i + 4]) << 4) | hexval(s[*i + 5]));
                    if (lo >= 0xDC00 && lo <= 0xDFFF) {
                        *i += 6;
                        cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                    }
                }
                char tmp[4];
                int k = utf8_encode_cp(cp, tmp);
                if (o + (size_t)k < cap) { memcpy(out + o, tmp, (size_t)k); o += (size_t)k; }
            } else {
                char ch = e;
                if (e == 'n') ch = '\n';
                else if (e == 'r') ch = '\r';
                else if (e == 't') ch = '\t';
                else if (e == 'b') ch = '\b';
                else if (e == 'f') ch = '\f';
                if (o + 1 < cap) out[o++] = ch;
            }
        } else {
            if (o + 1 < cap) out[o++] = c;
        }
    }
    return -1;
}

static int64_t parse_i64(const char *s, size_t n, size_t *i) {
    skip_ws(s, n, i);
    int neg = 0;
    if (*i < n && s[*i] == '-') { neg = 1; (*i)++; }
    int64_t v = 0;
    while (*i < n && s[*i] >= '0' && s[*i] <= '9') v = v * 10 + (s[(*i)++] - '0');
    return neg ? -v : v;
}

static void skip_jval(const char *s, size_t n, size_t *i) {
    skip_ws(s, n, i);
    if (*i >= n) return;
    char c = s[*i];
    if (c == '{' || c == '[') {
        char open = c, close = (c == '{') ? '}' : ']';
        int depth = 0, instr = 0;
        while (*i < n) {
            char ch = s[(*i)++];
            if (instr) {
                if (ch == '\\' && *i < n) (*i)++;
                else if (ch == '"') instr = 0;
            } else {
                if (ch == '"') instr = 1;
                else if (ch == open) depth++;
                else if (ch == close && --depth == 0) return;
            }
        }
    } else if (c == '"') {
        char tmp[16];
        parse_jstr_utf8(s, n, i, tmp, sizeof(tmp), NULL);
    } else {
        while (*i < n && s[*i] != ',' && s[*i] != '}' && s[*i] != ']' &&
               s[*i] != ' ' && s[*i] != '\n' && s[*i] != '\r' && s[*i] != '\t') (*i)++;
    }
}

static int decode_b2u_to_raw(const char *u8, size_t ulen, char *raw, size_t cap) {
    size_t i = 0, o = 0;
    while (i < ulen) {
        uint32_t cp = 0;
        int k = utf8_decode_cp(u8 + i, ulen - i, &cp);
        i += (size_t)k;
        if (cp < 512 && g_cp_to_byte[cp] >= 0) {
            if (o + 1 < cap) raw[o++] = (char)g_cp_to_byte[cp];
        } else {
            char tmp[4];
            int m = utf8_encode_cp(cp, tmp);
            if (o + (size_t)m < cap) { memcpy(raw + o, tmp, (size_t)m); o += (size_t)m; }
        }
    }
    raw[o] = 0;
    return (int)o;
}

static int32_t vocab_lookup(const Qwen4Tokenizer *tok, const char *s, size_t len) {
    size_t slot = (size_t)(fnv1a_bytes(s, len) & tok->vocab_ht_mask);
    while (tok->vocab_ht[slot] != 0) {
        int32_t id = (int32_t)(tok->vocab_ht[slot] - 1);
        const char *k = tok->vocab_keys[id];
        if (k && strlen(k) == len && memcmp(k, s, len) == 0) return id;
        slot = (slot + 1) & tok->vocab_ht_mask;
    }
    return -1;
}

static int32_t merge_lookup(const Qwen4Tokenizer *tok, const char *a, size_t al, const char *b, size_t bl) {
    char pair[1024];
    if (al + 1 + bl >= sizeof(pair)) return -1;
    memcpy(pair, a, al);
    pair[al] = ' ';
    memcpy(pair + al + 1, b, bl);
    size_t pl = al + 1 + bl;
    size_t slot = (size_t)(fnv1a_bytes(pair, pl) & tok->merge_ht_mask);
    while (tok->merge_ht[slot] != 0) {
        uint32_t idx = tok->merge_ht[slot] - 1;
        const char *k = tok->merge_keys[idx];
        if (strlen(k) == pl && memcmp(k, pair, pl) == 0) return tok->merge_ranks[idx];
        slot = (slot + 1) & tok->merge_ht_mask;
    }
    return -1;
}

int tok_load(Qwen4Tokenizer *tok, const char *path) {
    init_byte_unicode_tables();
    memset(tok, 0, sizeof(*tok));
    tok->eos_id = 248044;
    tok->im_start_id = 248045;
    tok->im_end_id = 248046;

    FILE *f = fopen(path, "rb");
    if (!f) { perror("fopen tokenizer.json"); return -1; }
    fseek(f, 0, SEEK_END);
    size_t n = (size_t)ftell(f);
    fseek(f, 0, SEEK_SET);
    char *s = malloc(n + 1);
    if (!s) { fclose(f); return -2; }
    if (fread(s, 1, n, f) != n) { free(s); fclose(f); return -3; }
    s[n] = 0;
    fclose(f);

    /* Allocate generous vocab capacity (Qwen4 = 248320) */
    int32_t cap_v = 262144;
    tok->vocab_keys = calloc((size_t)cap_v, sizeof(char *));
    tok->id_to_raw  = calloc((size_t)cap_v, sizeof(char *));
    tok->id_to_len  = calloc((size_t)cap_v, sizeof(uint16_t));

    size_t cap_m = 262144;
    tok->merge_keys  = calloc(cap_m, sizeof(char *));
    tok->merge_ranks = calloc(cap_m, sizeof(int32_t));

    int cap_sp = 256;
    tok->specials = calloc((size_t)cap_sp, sizeof(TokSpecial));

    size_t i = 0;
    skip_ws(s, n, &i);
    if (i >= n || s[i] != '{') { free(s); return -4; }
    i++;
    char key[1024], val[1024], raw[1024];
    size_t klen = 0, vlen = 0;

    for (;;) {
        skip_ws(s, n, &i);
        if (i >= n || s[i] == '}') break;
        if (parse_jstr_utf8(s, n, &i, key, sizeof(key), &klen) != 0) break;
        skip_ws(s, n, &i);
        if (i < n && s[i] == ':') i++;

        if (strcmp(key, "added_tokens") == 0) {
            skip_ws(s, n, &i);
            if (i < n && s[i] == '[') i++;
            for (;;) {
                skip_ws(s, n, &i);
                if (i >= n || s[i] == ']') { if (i < n) i++; break; }
                if (s[i] == '{') {
                    i++;
                    int32_t tid = -1;
                    char content[256] = {0};
                    for (;;) {
                        skip_ws(s, n, &i);
                        if (i >= n || s[i] == '}') { if (i < n) i++; break; }
                        char fk[64];
                        parse_jstr_utf8(s, n, &i, fk, sizeof(fk), NULL);
                        skip_ws(s, n, &i);
                        if (i < n && s[i] == ':') i++;
                        if (strcmp(fk, "id") == 0) tid = (int32_t)parse_i64(s, n, &i);
                        else if (strcmp(fk, "content") == 0) parse_jstr_utf8(s, n, &i, content, sizeof(content), NULL);
                        else skip_jval(s, n, &i);
                        skip_ws(s, n, &i);
                        if (i < n && s[i] == ',') i++;
                    }
                    if (tid >= 0 && tid < cap_v && content[0]) {
                        if (tok->n_specials == cap_sp) {
                            cap_sp *= 2;
                            tok->specials = realloc(tok->specials, (size_t)cap_sp * sizeof(TokSpecial));
                        }
                        tok->specials[tok->n_specials].str = strdup(content);
                        tok->specials[tok->n_specials].id = tid;
                        tok->n_specials++;
                        if (tid >= tok->vocab_size) tok->vocab_size = tid + 1;
                        if (!tok->id_to_raw[tid]) {
                            tok->id_to_raw[tid] = strdup(content);
                            tok->id_to_len[tid] = (uint16_t)strlen(content);
                        }
                        if (strcmp(content, "<|endoftext|>") == 0) tok->eos_id = tid;
                        else if (strcmp(content, "<|im_start|>") == 0) tok->im_start_id = tid;
                        else if (strcmp(content, "<|im_end|>") == 0) tok->im_end_id = tid;
                    }
                } else {
                    skip_jval(s, n, &i);
                }
                skip_ws(s, n, &i);
                if (i < n && s[i] == ',') i++;
            }
        } else if (strcmp(key, "model") == 0) {
            skip_ws(s, n, &i);
            if (i < n && s[i] == '{') i++;
            for (;;) {
                skip_ws(s, n, &i);
                if (i >= n || s[i] == '}') { if (i < n) i++; break; }
                char mk[64];
                parse_jstr_utf8(s, n, &i, mk, sizeof(mk), NULL);
                skip_ws(s, n, &i);
                if (i < n && s[i] == ':') i++;
                if (strcmp(mk, "vocab") == 0) {
                    skip_ws(s, n, &i);
                    if (i < n && s[i] == '{') i++;
                    for (;;) {
                        skip_ws(s, n, &i);
                        if (i >= n || s[i] == '}') { if (i < n) i++; break; }
                        if (parse_jstr_utf8(s, n, &i, val, sizeof(val), &vlen) != 0) break;
                        skip_ws(s, n, &i);
                        if (i < n && s[i] == ':') i++;
                        int32_t id = (int32_t)parse_i64(s, n, &i);
                        if (id >= 0 && id < cap_v) {
                            if (id >= tok->vocab_size) tok->vocab_size = id + 1;
                            tok->vocab_keys[id] = strdup(val);
                            int rlen = decode_b2u_to_raw(val, vlen, raw, sizeof(raw));
                            tok->id_to_raw[id] = malloc((size_t)rlen + 1);
                            memcpy(tok->id_to_raw[id], raw, (size_t)rlen + 1);
                            tok->id_to_len[id] = (uint16_t)rlen;
                        }
                        skip_ws(s, n, &i);
                        if (i < n && s[i] == ',') i++;
                    }
                } else if (strcmp(mk, "merges") == 0) {
                    skip_ws(s, n, &i);
                    if (i < n && s[i] == '[') i++;
                    int32_t rank = 0;
                    for (;;) {
                        skip_ws(s, n, &i);
                        if (i >= n || s[i] == ']') { if (i < n) i++; break; }
                        if (s[i] == '"') {
                            parse_jstr_utf8(s, n, &i, val, sizeof(val), &vlen);
                        } else if (s[i] == '[') {
                            /* Array form ["a", "b"] */
                            i++;
                            char p1[512], p2[512];
                            parse_jstr_utf8(s, n, &i, p1, sizeof(p1), NULL);
                            skip_ws(s, n, &i); if (i < n && s[i] == ',') i++;
                            parse_jstr_utf8(s, n, &i, p2, sizeof(p2), NULL);
                            skip_ws(s, n, &i); if (i < n && s[i] == ']') i++;
                            snprintf(val, sizeof(val), "%s %s", p1, p2);
                        } else {
                            skip_jval(s, n, &i);
                            val[0] = 0;
                        }
                        if (val[0]) {
                            if (tok->n_merges == cap_m) {
                                cap_m *= 2;
                                tok->merge_keys  = realloc(tok->merge_keys, cap_m * sizeof(char *));
                                tok->merge_ranks = realloc(tok->merge_ranks, cap_m * sizeof(int32_t));
                            }
                            tok->merge_keys[tok->n_merges] = strdup(val);
                            tok->merge_ranks[tok->n_merges] = rank++;
                            tok->n_merges++;
                        }
                        skip_ws(s, n, &i);
                        if (i < n && s[i] == ',') i++;
                    }
                } else {
                    skip_jval(s, n, &i);
                }
                skip_ws(s, n, &i);
                if (i < n && s[i] == ',') i++;
            }
        } else {
            skip_jval(s, n, &i);
        }
        skip_ws(s, n, &i);
        if (i < n && s[i] == ',') i++;
    }
    free(s);

    /* Build vocab hash table */
    size_t vht = 1;
    while (vht < (size_t)tok->vocab_size * 2 + 16) vht <<= 1;
    tok->vocab_ht = calloc(vht, sizeof(uint32_t));
    tok->vocab_ht_mask = vht - 1;
    for (int32_t id = 0; id < tok->vocab_size; id++) {
        if (!tok->vocab_keys[id]) continue;
        size_t sl = strlen(tok->vocab_keys[id]);
        size_t slot = (size_t)(fnv1a_bytes(tok->vocab_keys[id], sl) & tok->vocab_ht_mask);
        while (tok->vocab_ht[slot] != 0) slot = (slot + 1) & tok->vocab_ht_mask;
        tok->vocab_ht[slot] = (uint32_t)(id + 1);
    }

    /* Build merge hash table */
    size_t mht = 1;
    while (mht < tok->n_merges * 2 + 16) mht <<= 1;
    tok->merge_ht = calloc(mht, sizeof(uint32_t));
    tok->merge_ht_mask = mht - 1;
    for (size_t k = 0; k < tok->n_merges; k++) {
        size_t sl = strlen(tok->merge_keys[k]);
        size_t slot = (size_t)(fnv1a_bytes(tok->merge_keys[k], sl) & tok->merge_ht_mask);
        while (tok->merge_ht[slot] != 0) slot = (slot + 1) & tok->merge_ht_mask;
        tok->merge_ht[slot] = (uint32_t)(k + 1);
    }

    return 0;
}

void tok_free(Qwen4Tokenizer *tok) {
    for (int32_t i = 0; i < tok->vocab_size; i++) {
        free(tok->vocab_keys[i]);
        free(tok->id_to_raw[i]);
    }
    free(tok->vocab_keys); free(tok->id_to_raw); free(tok->id_to_len);
    free(tok->vocab_ht);
    for (size_t i = 0; i < tok->n_merges; i++) free(tok->merge_keys[i]);
    free(tok->merge_keys); free(tok->merge_ranks); free(tok->merge_ht);
    for (int i = 0; i < tok->n_specials; i++) free(tok->specials[i].str);
    free(tok->specials);
    memset(tok, 0, sizeof(*tok));
}

static int bpe_encode_chunk(const Qwen4Tokenizer *tok, const char *chunk, size_t len, int32_t *out, int max_out) {
    if (len == 0) return 0;
    /* Convert raw bytes to GPT-2 byte-level UTF-8 symbols */
    char **syms = malloc(len * sizeof(char *));
    size_t *lens = malloc(len * sizeof(size_t));
    size_t nsym = len;
    for (size_t i = 0; i < len; i++) {
        char tmp[8];
        int k = utf8_encode_cp(g_byte_to_cp[(unsigned char)chunk[i]], tmp);
        tmp[k] = 0;
        syms[i] = strdup(tmp);
        lens[i] = (size_t)k;
    }

    while (nsym > 1) {
        int32_t best_rank = 0x7fffffff;
        size_t best_pos = (size_t)-1;
        for (size_t i = 0; i + 1 < nsym; i++) {
            int32_t r = merge_lookup(tok, syms[i], lens[i], syms[i + 1], lens[i + 1]);
            if (r >= 0 && r < best_rank) {
                best_rank = r;
                best_pos = i;
            }
        }
        if (best_pos == (size_t)-1) break;
        size_t nl = lens[best_pos] + lens[best_pos + 1];
        char *merged = malloc(nl + 1);
        memcpy(merged, syms[best_pos], lens[best_pos]);
        memcpy(merged + lens[best_pos], syms[best_pos + 1], lens[best_pos + 1]);
        merged[nl] = 0;
        free(syms[best_pos]);
        free(syms[best_pos + 1]);
        syms[best_pos] = merged;
        lens[best_pos] = nl;
        for (size_t j = best_pos + 1; j + 1 < nsym; j++) {
            syms[j] = syms[j + 1];
            lens[j] = lens[j + 1];
        }
        nsym--;
    }

    int count = 0;
    for (size_t i = 0; i < nsym && count < max_out; i++) {
        int32_t id = vocab_lookup(tok, syms[i], lens[i]);
        if (id >= 0) out[count++] = id;
        free(syms[i]);
    }
    free(syms);
    free(lens);
    return count;
}

/* Simple Qwen pre-tokenizer splitter (handles leading-space words, digits, newlines, punctuation) */
static int encode_plain_segment(const Qwen4Tokenizer *tok, const char *s, size_t n, int32_t *out, int max_out) {
    int count = 0;
    size_t i = 0;
    while (i < n && count < max_out) {
        size_t start = i;
        unsigned char c = (unsigned char)s[i];
        if (c == '\n' || c == '\r') {
            while (i < n && (s[i] == '\n' || s[i] == '\r')) i++;
        } else if (c == ' ' || c == '\t') {
            i++;
            if (i < n && isalpha((unsigned char)s[i])) {
                while (i < n && (isalpha((unsigned char)s[i]) || (unsigned char)s[i] >= 0x80)) i++;
            } else if (i < n && isdigit((unsigned char)s[i])) {
                /* Qwen splits digits 1-by-1; keep leading space separate from digit */
            } else if (i < n && !isspace((unsigned char)s[i])) {
                while (i < n && !isspace((unsigned char)s[i]) && !isalnum((unsigned char)s[i]) && (unsigned char)s[i] < 0x80) i++;
            } else {
                while (i < n && (s[i] == ' ' || s[i] == '\t')) i++;
            }
        } else if (isalpha(c) || c >= 0x80) {
            while (i < n && (isalpha((unsigned char)s[i]) || (unsigned char)s[i] >= 0x80)) i++;
        } else if (isdigit(c)) {
            i++; /* single digit token in Qwen */
        } else {
            while (i < n && !isspace((unsigned char)s[i]) && !isalnum((unsigned char)s[i]) && (unsigned char)s[i] < 0x80) i++;
        }
        count += bpe_encode_chunk(tok, s + start, i - start, out + count, max_out - count);
    }
    return count;
}

int tok_encode(const Qwen4Tokenizer *tok, const char *text, int32_t *out_ids, int max_ids) {
    size_t n = strlen(text);
    size_t i = 0, seg_start = 0;
    int count = 0;
    while (i < n && count < max_ids) {
        int matched = -1;
        size_t mlen = 0;
        if (text[i] == '<') {
            for (int s = 0; s < tok->n_specials; s++) {
                size_t sl = strlen(tok->specials[s].str);
                if (sl > mlen && i + sl <= n && memcmp(text + i, tok->specials[s].str, sl) == 0) {
                    matched = s;
                    mlen = sl;
                }
            }
        }
        if (matched >= 0) {
            if (i > seg_start) {
                count += encode_plain_segment(tok, text + seg_start, i - seg_start, out_ids + count, max_ids - count);
            }
            if (count < max_ids) out_ids[count++] = tok->specials[matched].id;
            i += mlen;
            seg_start = i;
        } else {
            i++;
        }
    }
    if (n > seg_start && count < max_ids) {
        count += encode_plain_segment(tok, text + seg_start, n - seg_start, out_ids + count, max_ids - count);
    }
    return count;
}

int tok_decode_piece(const Qwen4Tokenizer *tok, int32_t id, char *out, size_t out_cap) {
    if (id < 0 || id >= tok->vocab_size || !tok->id_to_raw[id]) {
        if (out_cap > 0) out[0] = 0;
        return 0;
    }
    size_t l = tok->id_to_len[id];
    if (l + 1 > out_cap) l = out_cap - 1;
    memcpy(out, tok->id_to_raw[id], l);
    out[l] = 0;
    return (int)l;
}
