// Converts the PLE n-gram table of a Qwen4 weight file to 4-bit Q4_0 codes.
// The other tensors are copied as they are.
//
//   clang -O3 -march=native scripts/convert_ple4.c -lm -lpthread -o scripts/convert_ple4
//   scripts/convert_ple4 in.vxw out.vxw

#include <fcntl.h>
#include <immintrin.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static float e4m3_lut[256];

static void init_e4m3_lut(void) {
  for (int code = 0; code < 256; code++) {
    int exp = (code >> 3) & 15;
    int mant = code & 7;
    float v = (exp == 0) ? ((float)mant / 8.0f * (1.0f / 64.0f))
                         : ((1.0f + (float)mant / 8.0f) * ldexpf(1.0f, exp - 7));
    if (code & 128) v = -v;
    e4m3_lut[code] = v;
  }
}

static inline float bf16_to_f32(uint16_t b) {
  uint32_t u = (uint32_t)b << 16;
  float f;
  memcpy(&f, &u, 4);
  return f;
}

static inline void quantize_block_32(const float *v, uint8_t *dst) {
  float amax = 0.0f, maxv = 0.0f;
  for (int i = 0; i < 32; i++) {
    float a = fabsf(v[i]);
    if (a > amax) { amax = a; maxv = v[i]; }
  }
  float d = maxv / -8.0f;
  float inv = (d != 0.0f) ? (1.0f / d) : 0.0f;
  uint16_t h = _cvtss_sh(d, _MM_FROUND_TO_NEAREST_INT);
  memcpy(dst, &h, 2);
  for (int j = 0; j < 16; j++) {
    int q0 = (int)floorf(v[2 * j] * inv + 8.5f);
    int q1 = (int)floorf(v[2 * j + 1] * inv + 8.5f);
    if (q0 < 0) q0 = 0; else if (q0 > 15) q0 = 15;
    if (q1 < 0) q1 = 0; else if (q1 > 15) q1 = 15;
    dst[2 + j] = (uint8_t)(q0 | (q1 << 4));
  }
}

struct ChunkJob {
  const uint8_t *in_buf;
  uint8_t *out_buf;
  int64_t n_rows;
  int64_t cols;
  int64_t src_dtype; // 2=f8e4m3, 1=bf16
  int tid;
  int nthreads;
};

static void *quant_worker(void *arg) {
  struct ChunkJob *j = (struct ChunkJob *)arg;
  int64_t r0 = (j->n_rows * j->tid) / j->nthreads;
  int64_t r1 = (j->n_rows * (j->tid + 1)) / j->nthreads;
  int64_t nblocks = j->cols / 32;
  int64_t out_row_bytes = nblocks * 18;
  float v[32];
  for (int64_t r = r0; r < r1; r++) {
    uint8_t *dst = j->out_buf + r * out_row_bytes;
    if (j->src_dtype == 2) {
      const uint8_t *src = j->in_buf + r * j->cols;
      for (int64_t b = 0; b < nblocks; b++) {
        for (int i = 0; i < 32; i++) v[i] = e4m3_lut[src[b * 32 + i]];
        quantize_block_32(v, dst + b * 18);
      }
    } else {
      const uint16_t *src = (const uint16_t *)(j->in_buf + r * j->cols * 2);
      for (int64_t b = 0; b < nblocks; b++) {
        for (int i = 0; i < 32; i++) v[i] = bf16_to_f32(src[b * 32 + i]);
        quantize_block_32(v, dst + b * 18);
      }
    }
  }
  return NULL;
}

static void write_all(int fd, const void *buf, size_t len) {
  const uint8_t *p = (const uint8_t *)buf;
  while (len > 0) {
    ssize_t w = write(fd, p, len);
    if (w <= 0) { perror("write"); exit(1); }
    p += w; len -= (size_t)w;
  }
}

static void pread_all(int fd, void *buf, size_t len, off_t off) {
  uint8_t *p = (uint8_t *)buf;
  while (len > 0) {
    ssize_t r = pread(fd, p, len, off);
    if (r <= 0) { perror("pread"); exit(1); }
    p += r; len -= (size_t)r; off += r;
  }
}

int main(int argc, char **argv) {
  if (argc != 3) { fprintf(stderr, "usage: %s in.vxw out.vxw\n", argv[0]); return 1; }
  init_e4m3_lut();
  int in_fd = open(argv[1], O_RDONLY);
  if (in_fd < 0) { perror("open in"); return 1; }
  int out_fd = open(argv[2], O_CREAT | O_WRONLY | O_TRUNC, 0664);
  if (out_fd < 0) { perror("open out"); return 1; }

  int64_t hdr5[5];
  pread_all(in_fd, hdr5, sizeof(hdr5), 0);
  int64_t count = hdr5[2], align = hdr5[3], table_off = hdr5[4];
  int64_t data_start = ((table_off + count * 128 + align - 1) / align) * align;

  uint8_t *header = calloc(1, (size_t)data_start);
  pread_all(in_fd, header, (size_t)data_start, 0);
  write_all(out_fd, header, (size_t)data_start);

  uint8_t *pad = calloc(1, (size_t)align);
  size_t copy_buf_sz = 64ULL * 1024 * 1024;
  uint8_t *copy_buf = aligned_alloc(4096, copy_buf_sz);

  int64_t out_off = data_start;
  struct timespec t0, t1;
  clock_gettime(CLOCK_MONOTONIC, &t0);

  for (int64_t idx = 0; idx < count; idx++) {
    uint8_t *ent = header + table_off + idx * 128;
    char name[65]; memcpy(name, ent, 64); name[64] = 0;
    int64_t meta[8]; memcpy(meta, ent + 64, 64);
    int64_t dt = meta[0], rank = meta[1], rows = meta[2], cols = meta[3], in_off = meta[6], in_bytes = meta[7];

    int is_ple = (strlen(name) >= 10 && strcmp(name + strlen(name) - 10, ".ple.ngram") == 0);
    if (is_ple && (dt == 1 || dt == 2) && rank == 2 && (cols % 32 == 0)) {
      int64_t in_row_bytes = cols * (dt == 2 ? 1 : 2);
      int64_t out_row_bytes = (cols / 32) * 18;
      int64_t out_bytes = rows * out_row_bytes;
      printf("Quantizing %s (%lldx%lld, dt=%lld -> q4_block: %.2f GiB -> %.2f GiB)...\n",
        name, (long long)rows, (long long)cols, (long long)dt,
        (double)in_bytes / (1024.0*1024.0*1024.0), (double)out_bytes / (1024.0*1024.0*1024.0));
      fflush(stdout);

      int64_t chunk_rows = 262144;
      if (chunk_rows > rows) chunk_rows = rows;
      uint8_t *in_chunk = aligned_alloc(4096, (size_t)(chunk_rows * in_row_bytes));
      uint8_t *out_chunk = aligned_alloc(4096, (size_t)(chunk_rows * out_row_bytes));
      int nthreads = 16;
      for (int64_t r = 0; r < rows; r += chunk_rows) {
        int64_t nr = (rows - r < chunk_rows) ? (rows - r) : chunk_rows;
        pread_all(in_fd, in_chunk, (size_t)(nr * in_row_bytes), (off_t)(in_off + r * in_row_bytes));
        pthread_t th[16];
        struct ChunkJob jobs[16];
        for (int t = 0; t < nthreads; t++) {
          jobs[t] = (struct ChunkJob){ in_chunk, out_chunk, nr, cols, dt, t, nthreads };
          pthread_create(&th[t], NULL, quant_worker, &jobs[t]);
        }
        for (int t = 0; t < nthreads; t++) pthread_join(th[t], NULL);
        write_all(out_fd, out_chunk, (size_t)(nr * out_row_bytes));
      }
      free(in_chunk); free(out_chunk);

      meta[0] = 8; // Q4_BLOCK
      meta[6] = out_off;
      meta[7] = out_bytes;
      memcpy(ent + 64, meta, 64);

      int64_t aligned = ((out_bytes + align - 1) / align) * align;
      if (aligned > out_bytes) write_all(out_fd, pad, (size_t)(aligned - out_bytes));
      out_off += aligned;
    } else {
      int64_t rem = in_bytes, cur = in_off;
      while (rem > 0) {
        size_t step = ((size_t)rem < copy_buf_sz) ? (size_t)rem : copy_buf_sz;
        pread_all(in_fd, copy_buf, step, (off_t)cur);
        write_all(out_fd, copy_buf, step);
        rem -= (int64_t)step; cur += (int64_t)step;
      }
      meta[6] = out_off;
      memcpy(ent + 64, meta, 64);
      int64_t aligned = ((in_bytes + align - 1) / align) * align;
      if (aligned > in_bytes) write_all(out_fd, pad, (size_t)(aligned - in_bytes));
      out_off += aligned;
    }
  }

  if (pwrite(out_fd, header, (size_t)data_start, 0) != data_start) { perror("pwrite hdr"); return 1; }
  close(in_fd); close(out_fd);
  clock_gettime(CLOCK_MONOTONIC, &t1);
  double sec = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) * 1e-9;
  printf("Done in %.2f s -> %.2f GiB\n", sec, (double)out_off / (1024.0*1024.0*1024.0));
  return 0;
}
