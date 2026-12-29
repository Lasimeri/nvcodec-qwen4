#ifndef NVCODEC_SAFETENSORS_H
#define NVCODEC_SAFETENSORS_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    ST_DTYPE_UNKNOWN = 0,
    ST_DTYPE_F32,
    ST_DTYPE_F16,
    ST_DTYPE_BF16,
    ST_DTYPE_I16,
    ST_DTYPE_I32,
    ST_DTYPE_I64,
    ST_DTYPE_U8
} StDtype;

typedef struct {
    char *name;
    int shard_idx;
    StDtype dtype;
    int ndims;
    int64_t shape[6];
    uint64_t offset; /* relative to shard mmap base */
    uint64_t nbytes;
} StTensor;

typedef struct {
    char path[512];
    int fd;
    size_t file_size;
    uint8_t *base;
} StShard;

typedef struct {
    StShard *shards;
    int n_shards;
    StTensor *tensors;
    size_t n_tensors;
    size_t cap_tensors;
    /* Open-addressed hash table storing index+1 (0 = empty) */
    uint32_t *ht;
    size_t ht_mask;
} StModel;

int st_open_dir(StModel *m, const char *dir_path);
void st_close(StModel *m);
const StTensor *st_find(const StModel *m, const char *name);
const void *st_data(const StModel *m, const StTensor *t);

/* Helpers for BF16/F16 -> F32 host conversion */
float st_bf16_to_f32(uint16_t b);
float st_f16_to_f32(uint16_t h);
float *st_load_f32(const StModel *m, const char *name, int add_one, size_t *out_nelem);

#ifdef __cplusplus
}
#endif

#endif
