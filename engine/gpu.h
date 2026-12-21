// GPU value evaluation for plenty (gpu.cu): batches of positions, each given as an accumulator stored on the GPU
// (a slot) plus rows to add/remove per view, or a full feature list; returns the value and the head's a1, a2.
#pragma once
#include <cstddef>
#include <cstdint>

constexpr int GPU_MAXROWS = 32;

struct GpuReq {
    int32_t src[2];                       // per view (0 white, 1 black): source slot, -1 = start from the bias
    int32_t dst;                          // store the resulting accumulator in this slot (-1: don't)
    uint8_t stm, head, want_a, flags;     // flags bit 0: only store the accumulator (no value)
    uint8_t nadd[2], nrem[2];
    int32_t rows[2][GPU_MAXROWS];         // per view: nadd added rows, then nrem removed rows
};

struct GpuOut { float v; float a[64]; };

struct GpuSmall { float hb1[16][16], hw2[16][32][32], hb2[16][32], hw3[16][64], hb3[16]; };

struct GpuBatch;

// tw [NF][1792] int16, tb [1792], w1q [16][448][16][4] int8; slots: accumulators kept on the GPU
bool gpu_init(const int16_t* tw, const int16_t* tb, const int8_t* w1q, const GpuSmall& small, size_t slots);
void gpu_upload_acc(int slot, const int16_t* acc /* [2][1792] */);
GpuBatch* gpu_batch(int max_items);
GpuReq* gpu_reqs(GpuBatch* b);
GpuOut* gpu_outs(GpuBatch* b);
void gpu_run(GpuBatch* b, int n);         // synchronous: requests in, outputs back
void gpu_launch(GpuBatch* b, int n);      // asynchronous; gpu_wait before reading the outputs
void gpu_launch_range(GpuBatch* b, int first, int n);   // requests first .. first+n-1 (launches run in order)
void gpu_wait(GpuBatch* b);
const char* gpu_name();
