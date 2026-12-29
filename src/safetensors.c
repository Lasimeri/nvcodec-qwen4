#define _POSIX_C_SOURCE 200809L
#include "safetensors.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dirent.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <sys/mman.h>

static uint64_t fnv1a_str(const char *s) {
    uint64_t h = 14695981039346656037ULL;
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        h ^= (uint64_t)(*p);
        h *= 1099511628211ULL;
    }
    return h;
}

float st_bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

float st_f16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1fu;
    uint32_t m = h & 0x03ffu;
    uint32_t f;
    if (e == 0) {
        if (m == 0) {
            f = s;
        } else {
            e = 1;
            while (!(m & 0x0400u)) { m <<= 1; e--; }
            m &= 0x03ffu;
            f = s | ((e + 112u) << 23) | (m << 13);
        }
    } else if (e == 31) {
        f = s | 0x7f800000u | (m << 13);
    } else {
        f = s | ((e + 112u) << 23) | (m << 13);
    }
    float out;
    memcpy(&out, &f, sizeof(out));
    return out;
}

static StDtype parse_dtype(const char *s) {
    if (strcmp(s, "F32") == 0)  return ST_DTYPE_F32;
    if (strcmp(s, "F16") == 0)  return ST_DTYPE_F16;
    if (strcmp(s, "BF16") == 0) return ST_DTYPE_BF16;
    if (strcmp(s, "I16") == 0)  return ST_DTYPE_I16;
    if (strcmp(s, "I32") == 0)  return ST_DTYPE_I32;
    if (strcmp(s, "I64") == 0)  return ST_DTYPE_I64;
    if (strcmp(s, "U8") == 0)   return ST_DTYPE_U8;
    return ST_DTYPE_UNKNOWN;
}

static void skip_ws(const char *s, size_t n, size_t *i) {
    while (*i < n && (s[*i] == ' ' || s[*i] == '\n' || s[*i] == '\r' || s[*i] == '\t')) (*i)++;
}

static int parse_jstr(const char *s, size_t n, size_t *i, char *out, size_t cap) {
    skip_ws(s, n, i);
    if (*i >= n || s[*i] != '"') return -1;
    (*i)++;
    size_t o = 0;
    while (*i < n) {
        char c = s[(*i)++];
        if (c == '\\') {
            if (*i < n) {
                char e = s[(*i)++];
                if (o + 1 < cap) out[o++] = e;
            }
        } else if (c == '"') {
            out[o] = 0;
            return 0;
        } else {
            if (o + 1 < cap) out[o++] = c;
        }
    }
    return -1;
}

static uint64_t parse_u64(const char *s, size_t n, size_t *i) {
    skip_ws(s, n, i);
    uint64_t v = 0;
    while (*i < n && s[*i] >= '0' && s[*i] <= '9') {
        v = v * 10 + (uint64_t)(s[(*i)++] - '0');
    }
    return v;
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
        parse_jstr(s, n, i, tmp, sizeof(tmp));
    } else {
        while (*i < n && s[*i] != ',' && s[*i] != '}' && s[*i] != ']' &&
               s[*i] != ' ' && s[*i] != '\n' && s[*i] != '\r' && s[*i] != '\t') (*i)++;
    }
}

static int parse_shard_header(StModel *m, int shard_idx, const char *hdr, size_t hlen, uint64_t data_base) {
    size_t i = 0;
    skip_ws(hdr, hlen, &i);
    if (i >= hlen || hdr[i] != '{') return -1;
    i++;
    char key[512], field[64], dstr[32];
    for (;;) {
        skip_ws(hdr, hlen, &i);
        if (i >= hlen || hdr[i] == '}') break;
        if (parse_jstr(hdr, hlen, &i, key, sizeof(key)) != 0) return -2;
        skip_ws(hdr, hlen, &i);
        if (i >= hlen || hdr[i] != ':') return -3;
        i++;
        if (strcmp(key, "__metadata__") == 0) {
            skip_jval(hdr, hlen, &i);
        } else {
            skip_ws(hdr, hlen, &i);
            if (i >= hlen || hdr[i] != '{') return -4;
            i++;
            StTensor t;
            memset(&t, 0, sizeof(t));
            t.shard_idx = shard_idx;
            uint64_t off0 = 0, off1 = 0;
            for (;;) {
                skip_ws(hdr, hlen, &i);
                if (i >= hlen || hdr[i] == '}') { if (i < hlen) i++; break; }
                if (parse_jstr(hdr, hlen, &i, field, sizeof(field)) != 0) return -5;
                skip_ws(hdr, hlen, &i);
                if (i < hlen && hdr[i] == ':') i++;
                if (strcmp(field, "dtype") == 0) {
                    parse_jstr(hdr, hlen, &i, dstr, sizeof(dstr));
                    t.dtype = parse_dtype(dstr);
                } else if (strcmp(field, "shape") == 0) {
                    skip_ws(hdr, hlen, &i);
                    if (i < hlen && hdr[i] == '[') i++;
                    for (;;) {
                        skip_ws(hdr, hlen, &i);
                        if (i >= hlen || hdr[i] == ']') { if (i < hlen) i++; break; }
                        int64_t dim = (int64_t)parse_u64(hdr, hlen, &i);
                        if (t.ndims < 6) t.shape[t.ndims++] = dim;
                        skip_ws(hdr, hlen, &i);
                        if (i < hlen && hdr[i] == ',') i++;
                    }
                } else if (strcmp(field, "data_offsets") == 0) {
                    skip_ws(hdr, hlen, &i);
                    if (i < hlen && hdr[i] == '[') i++;
                    off0 = parse_u64(hdr, hlen, &i);
                    skip_ws(hdr, hlen, &i);
                    if (i < hlen && hdr[i] == ',') i++;
                    off1 = parse_u64(hdr, hlen, &i);
                    skip_ws(hdr, hlen, &i);
                    if (i < hlen && hdr[i] == ']') i++;
                } else {
                    skip_jval(hdr, hlen, &i);
                }
                skip_ws(hdr, hlen, &i);
                if (i < hlen && hdr[i] == ',') i++;
            }
            t.name = strdup(key);
            t.offset = data_base + off0;
            t.nbytes = off1 - off0;
            if (m->n_tensors == m->cap_tensors) {
                m->cap_tensors = m->cap_tensors ? m->cap_tensors * 2 : 16384;
                m->tensors = realloc(m->tensors, m->cap_tensors * sizeof(StTensor));
            }
            m->tensors[m->n_tensors++] = t;
        }
        skip_ws(hdr, hlen, &i);
        if (i < hlen && hdr[i] == ',') i++;
    }
    return 0;
}

static int cmp_str_ptr(const void *a, const void *b) {
    return strcmp(*(const char *const *)a, *(const char *const *)b);
}

int st_open_dir(StModel *m, const char *dir_path) {
    memset(m, 0, sizeof(*m));
    DIR *d = opendir(dir_path);
    if (!d) { perror("opendir"); return -1; }
    char *paths[256];
    int np = 0;
    struct dirent *de;
    while ((de = readdir(d)) != NULL) {
        size_t l = strlen(de->d_name);
        if (l > 12 && strcmp(de->d_name + l - 12, ".safetensors") == 0) {
            if (np < 256) {
                char full[512];
                snprintf(full, sizeof(full), "%s/%s", dir_path, de->d_name);
                paths[np++] = strdup(full);
            }
        }
    }
    closedir(d);
    if (np == 0) { fprintf(stderr, "st_open_dir: no .safetensors in %s\n", dir_path); return -2; }
    qsort(paths, (size_t)np, sizeof(char *), cmp_str_ptr);

    m->shards = calloc((size_t)np, sizeof(StShard));
    m->n_shards = np;
    for (int s = 0; s < np; s++) {
        strncpy(m->shards[s].path, paths[s], sizeof(m->shards[s].path) - 1);
        free(paths[s]);
        int fd = open(m->shards[s].path, O_RDONLY);
        if (fd < 0) { perror("open shard"); return -3; }
        struct stat st;
        if (fstat(fd, &st) != 0) { close(fd); return -4; }
        void *base = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_SHARED, fd, 0);
        if (base == MAP_FAILED) { perror("mmap"); close(fd); return -5; }
        m->shards[s].fd = fd;
        m->shards[s].file_size = (size_t)st.st_size;
        m->shards[s].base = (uint8_t *)base;

        uint64_t hlen = 0;
        memcpy(&hlen, m->shards[s].base, 8);
        if (8 + hlen > m->shards[s].file_size) { fprintf(stderr, "corrupt shard header\n"); return -6; }
        int rc = parse_shard_header(m, s, (const char *)(m->shards[s].base + 8), (size_t)hlen, 8 + hlen);
        if (rc != 0) { fprintf(stderr, "parse_shard_header rc=%d on %s\n", rc, m->shards[s].path); return -7; }
    }

    size_t htsz = 1;
    while (htsz < m->n_tensors * 2 + 16) htsz <<= 1;
    m->ht = calloc(htsz, sizeof(uint32_t));
    m->ht_mask = htsz - 1;
    for (size_t i = 0; i < m->n_tensors; i++) {
        size_t slot = (size_t)(fnv1a_str(m->tensors[i].name) & m->ht_mask);
        while (m->ht[slot] != 0) slot = (slot + 1) & m->ht_mask;
        m->ht[slot] = (uint32_t)(i + 1);
    }
    return 0;
}

void st_close(StModel *m) {
    for (size_t i = 0; i < m->n_tensors; i++) free(m->tensors[i].name);
    free(m->tensors);
    free(m->ht);
    for (int s = 0; s < m->n_shards; s++) {
        if (m->shards[s].base) munmap(m->shards[s].base, m->shards[s].file_size);
        if (m->shards[s].fd >= 0) close(m->shards[s].fd);
    }
    free(m->shards);
    memset(m, 0, sizeof(*m));
}

const StTensor *st_find(const StModel *m, const char *name) {
    if (!m->ht) return NULL;
    size_t slot = (size_t)(fnv1a_str(name) & m->ht_mask);
    while (m->ht[slot] != 0) {
        const StTensor *t = &m->tensors[m->ht[slot] - 1];
        if (strcmp(t->name, name) == 0) return t;
        slot = (slot + 1) & m->ht_mask;
    }
    return NULL;
}

const void *st_data(const StModel *m, const StTensor *t) {
    return m->shards[t->shard_idx].base + t->offset;
}

float *st_load_f32(const StModel *m, const char *name, int add_one, size_t *out_nelem) {
    const StTensor *t = st_find(m, name);
    if (!t) { fprintf(stderr, "st_load_f32: missing %s\n", name); return NULL; }
    size_t n = 1;
    for (int d = 0; d < t->ndims; d++) n *= (size_t)t->shape[d];
    if (out_nelem) *out_nelem = n;
    float *out = malloc(n * sizeof(float));
    const void *src = st_data(m, t);
    if (t->dtype == ST_DTYPE_F32) {
        memcpy(out, src, n * sizeof(float));
    } else if (t->dtype == ST_DTYPE_BF16) {
        const uint16_t *p = (const uint16_t *)src;
        for (size_t i = 0; i < n; i++) out[i] = st_bf16_to_f32(p[i]);
    } else if (t->dtype == ST_DTYPE_F16) {
        const uint16_t *p = (const uint16_t *)src;
        for (size_t i = 0; i < n; i++) out[i] = st_f16_to_f32(p[i]);
    } else {
        fprintf(stderr, "st_load_f32: unsupported dtype %d for %s\n", (int)t->dtype, name);
        free(out);
        return NULL;
    }
    if (add_one) {
        for (size_t i = 0; i < n; i++) out[i] += 1.0f;
    }
    return out;
}
