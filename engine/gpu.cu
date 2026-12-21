// GPU value evaluation for plenty: one block (224 threads, 8 accumulator lanes each) per position.
// Integer arithmetic is the same as the CPU path (int16 wrapping accumulators, the pairwise product, an exact int32
// first layer via dp4a u8 x s8); the float layers differ only in summation order.
#include <cstdio>
#include <cstring>
#include <cuda_runtime.h>
#include "gpu.h"

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)

namespace {
constexpr int L1 = 1792, HALF = 896, NF = 12 * 768, NT = 224;
constexpr float SCALE1 = 1024.0f / (362.0f * 362.0f);

int16_t *d_tw, *d_tb, *d_store;
int8_t* d_w1q;
GpuSmall* d_small;
size_t n_slots;
cudaDeviceProp prop;
}

struct GpuBatch {
    int max;
    GpuReq *h_req, *d_req;
    GpuOut *h_out, *d_out;
    cudaStream_t stream;
};

__device__ __forceinline__ int dp4a_us(unsigned a, int b, int c) {
    int d;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

__global__ void __launch_bounds__(NT) eval_kernel(const GpuReq* __restrict__ reqs, GpuOut* __restrict__ outs,
                                                  int16_t* __restrict__ store, const int16_t* __restrict__ tw,
                                                  const int16_t* __restrict__ tb, const int8_t* __restrict__ w1q,
                                                  const GpuSmall* __restrict__ sm) {
    __shared__ __align__(16) int16_t acc[2][L1];      // [0] = side to move's view
    __shared__ __align__(16) uint8_t h[L1];
    __shared__ int red[NT / 32][16];
    __shared__ float a1[32], a2[32];
    __shared__ __align__(16) GpuReq r;            // the request, read once from (mapped) host memory
    const int t = threadIdx.x;
    static_assert(sizeof(GpuReq) % 4 == 0 && sizeof(GpuReq) / 4 <= NT, "request size");
    if (t < (int)(sizeof(GpuReq) / 4)) ((int*)&r)[t] = ((const int*)(reqs + blockIdx.x))[t];
    __syncthreads();
    for (int c = 0; c < 2; ++c) {
        union { int4 v; short s[8]; } x;
        const int src = r.src[c];
        x.v = src >= 0 ? *(const int4*)(store + ((size_t)src * 2 + c) * L1 + 8 * t) : *(const int4*)(tb + 8 * t);
        int v[8];
        for (int e = 0; e < 8; ++e) v[e] = x.s[e];
        const int na = r.nadd[c], nr = r.nrem[c];
        for (int k = 0; k < na + nr; ++k) {
            union { int4 v; short s[8]; } y;
            y.v = __ldg((const int4*)(tw + (size_t)r.rows[c][k] * L1 + 8 * t));
            if (k < na) for (int e = 0; e < 8; ++e) v[e] = (short)(v[e] + y.s[e]);
            else for (int e = 0; e < 8; ++e) v[e] = (short)(v[e] - y.s[e]);
        }
        for (int e = 0; e < 8; ++e) x.s[e] = (short)v[e];
        if (r.dst >= 0) *(int4*)(store + ((size_t)r.dst * 2 + c) * L1 + 8 * t) = x.v;
        *(int4*)(&acc[c == r.stm ? 0 : 1][8 * t]) = x.v;
    }
    if (r.flags & 1) return;                    // accumulator only (r is shared: the whole block returns)
    __syncthreads();
    {   // pairwise product: thread t covers 8 of the 1792 outputs
        const int p = t / 112, j0 = (t % 112) * 8;
        union { uint2 v; uint8_t b[8]; } o;
        for (int e = 0; e < 8; ++e) {
            const int xx = min(max((int)acc[p][j0 + e], 0), 362), yy = min((int)acc[p][j0 + e + HALF], 362);
            const int z = xx * 64 * yy;
            o.b[e] = (uint8_t)(z <= 0 ? 0 : min(z >> 16, 255));
        }
        *(uint2*)(&h[p * HALF + j0]) = o.v;
    }
    __syncthreads();
    // first head layer: thread t takes inputs 8t .. 8t+7 (two groups of 4) for all 16 outputs
    int s[16];
    {
        const unsigned h0 = *(const unsigned*)(&h[8 * t]), h1 = *(const unsigned*)(&h[8 * t + 4]);
        const int4* W = (const int4*)(w1q + ((size_t)r.head * (L1 / 4) + 2 * t) * 64);
        for (int o = 0; o < 16; ++o) s[o] = 0;
        if (h0) for (int q = 0; q < 4; ++q) {
            const int4 w = __ldg(W + q);
            s[4 * q] = dp4a_us(h0, w.x, s[4 * q]); s[4 * q + 1] = dp4a_us(h0, w.y, s[4 * q + 1]);
            s[4 * q + 2] = dp4a_us(h0, w.z, s[4 * q + 2]); s[4 * q + 3] = dp4a_us(h0, w.w, s[4 * q + 3]);
        }
        if (h1) for (int q = 0; q < 4; ++q) {
            const int4 w = __ldg(W + 4 + q);
            s[4 * q] = dp4a_us(h1, w.x, s[4 * q]); s[4 * q + 1] = dp4a_us(h1, w.y, s[4 * q + 1]);
            s[4 * q + 2] = dp4a_us(h1, w.z, s[4 * q + 2]); s[4 * q + 3] = dp4a_us(h1, w.w, s[4 * q + 3]);
        }
    }
    const int lane = t & 31, warp = t >> 5;
    for (int o = 0; o < 16; ++o) {
        int v = s[o];
        for (int off = 16; off; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0) red[warp][o] = v;
    }
    __syncthreads();
    const int hd = r.head;
    if (warp == 0) {
        if (lane < 16) {
            int tot = 0;
            for (int w = 0; w < NT / 32; ++w) tot += red[w][lane];
            const float z = tot / 64.0f * SCALE1 + sm->hb1[hd][lane];
            a1[lane] = fminf(fmaxf(z, 0.0f), 1.0f);
            a1[16 + lane] = fminf(z * z, 1.0f);
        }
        __syncwarp();
        float z2 = sm->hb2[hd][lane];
        for (int i = 0; i < 32; ++i) z2 += a1[i] * sm->hw2[hd][i][lane];
        z2 = fminf(fmaxf(z2, 0.0f), 1.0f);
        a2[lane] = z2 * z2;
        __syncwarp();
        float part = a2[lane] * sm->hw3[hd][lane] + a1[lane] * sm->hw3[hd][32 + lane];
        for (int off = 16; off; off >>= 1) part += __shfl_down_sync(0xffffffffu, part, off);
        GpuOut& out = outs[blockIdx.x];
        if (lane == 0) out.v = (sm->hb3[hd] + part) * 287.0f;
        if (r.want_a) { out.a[lane] = a1[lane]; out.a[32 + lane] = a2[lane]; }
    }
}

bool gpu_init(const int16_t* tw, const int16_t* tb, const int8_t* w1q, const GpuSmall& small, size_t slots) {
    int dev = 0;
    if (cudaGetDeviceCount(&dev) != cudaSuccess || dev == 0) { fprintf(stderr, "no CUDA device\n"); return false; }
    CK(cudaGetDeviceProperties(&prop, 0));
    CK(cudaSetDeviceFlags(cudaDeviceMapHost));
    CK(cudaMalloc(&d_tw, (size_t)NF * L1 * 2));
    CK(cudaMemcpy(d_tw, tw, (size_t)NF * L1 * 2, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_tb, L1 * 2));
    CK(cudaMemcpy(d_tb, tb, L1 * 2, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_w1q, (size_t)16 * L1 * 16));
    CK(cudaMemcpy(d_w1q, w1q, (size_t)16 * L1 * 16, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_small, sizeof(GpuSmall)));
    CK(cudaMemcpy(d_small, &small, sizeof(GpuSmall), cudaMemcpyHostToDevice));
    n_slots = slots;
    CK(cudaMalloc(&d_store, n_slots * 2 * L1 * 2));
    return true;
}

void gpu_upload_acc(int slot, const int16_t* acc) {
    CK(cudaMemcpy(d_store + (size_t)slot * 2 * L1, acc, 2 * L1 * 2, cudaMemcpyHostToDevice));
}

GpuBatch* gpu_batch(int max_items) {
    GpuBatch* b = new GpuBatch;
    b->max = max_items;
    // zero-copy: the kernel reads requests from and writes outputs to pinned host memory (no copies per batch)
    CK(cudaHostAlloc(&b->h_req, sizeof(GpuReq) * max_items, cudaHostAllocMapped | cudaHostAllocWriteCombined));
    CK(cudaHostAlloc(&b->h_out, sizeof(GpuOut) * max_items, cudaHostAllocMapped));
    CK(cudaHostGetDevicePointer(&b->d_req, b->h_req, 0));
    CK(cudaHostGetDevicePointer(&b->d_out, b->h_out, 0));
    CK(cudaStreamCreateWithFlags(&b->stream, cudaStreamNonBlocking));
    return b;
}

GpuReq* gpu_reqs(GpuBatch* b) { return b->h_req; }
GpuOut* gpu_outs(GpuBatch* b) { return b->h_out; }

void gpu_launch(GpuBatch* b, int n) {
    if (n > 0) eval_kernel<<<n, NT, 0, b->stream>>>(b->d_req, b->d_out, d_store, d_tw, d_tb, d_w1q, d_small);
}
void gpu_launch_range(GpuBatch* b, int first, int n) {
    if (n > 0) eval_kernel<<<n, NT, 0, b->stream>>>(b->d_req + first, b->d_out + first, d_store, d_tw, d_tb, d_w1q, d_small);
}
void gpu_wait(GpuBatch* b) { CK(cudaStreamSynchronize(b->stream)); }
void gpu_run(GpuBatch* b, int n) { gpu_launch(b, n); gpu_wait(b); }

const char* gpu_name() { return prop.name; }
