#include <cuda_runtime.h>
#include <cub/device/device_scan.cuh>

#define KC_CUDA
#include "king_capture.c"

constexpr int WARP = 32;
constexpr int BLOCK = 128;

__global__ void generate_batch(const int32_t *fen_offsets, const char *fens, int rows,
                               uint16_t *moves, int capacity, int *counts, int *status) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) {
        return;
    }
    kc_board board;
    int first = fen_offsets[row];
    if (!kc_parse(fens + first, fen_offsets[row + 1] - first, &board)) {
        counts[row + 1] = 0;
        atomicCAS(status + 1, 0, row + 1);
        return;
    }
    // Interleave move slots across neighboring threads for coalesced writes.
    uint16_t *slots = moves + (row / WARP) * WARP * capacity + row % WARP;
    int count = generate_moves(&board, slots, capacity, WARP);
    counts[row + 1] = count;
    if (count > capacity) {
        atomicMax(status, count);
    }
}

__global__ void pack_moves(const uint16_t *moves, const int *offsets, int rows,
                           int capacity, const int *status, uint16_t *packed) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows || status[0] || status[1]) {
        return;
    }
    int start = offsets[row];
    int count = offsets[row + 1] - start;
    const uint16_t *slots = moves + (row / WARP) * WARP * capacity + row % WARP;
    for (int i = 0; i < count; ++i) {
        packed[start + i] = slots[i * WARP];
    }
}

template <typename T> struct Buffer {
    T *data = nullptr;
    size_t size = 0;

    ~Buffer() { cudaFree(data); }

    cudaError_t reserve(size_t count) {
        if (count <= size) {
            return cudaSuccess;
        }
        cudaFree(data);
        data = nullptr;
        size = 0;
        cudaError_t error = cudaMalloc(&data, count * sizeof(T));
        if (error == cudaSuccess) {
            size = count;
        }
        return error;
    }
};

struct Workspace {
    Buffer<int> fen_offsets, counts, offsets, status;
    Buffer<char> fens;
    Buffer<uint16_t> moves, packed;
    Buffer<unsigned char> scan;
    cudaEvent_t begin = nullptr, end = nullptr;
    int capacity = 128;

    ~Workspace() {
        if (begin) cudaEventDestroy(begin);
        if (end) cudaEventDestroy(end);
    }
};

#define CUDA(call) do { cudaError_t error = (call); if (error != cudaSuccess) return error; } while (0)

extern "C" int kc_cuda_create(Workspace **workspace) {
    *workspace = new Workspace;
    CUDA(cudaEventCreate(&(*workspace)->begin));
    CUDA(cudaEventCreate(&(*workspace)->end));
    return cudaSuccess;
}

extern "C" void kc_cuda_destroy(Workspace *workspace) { delete workspace; }

extern "C" const char *kc_cuda_error(int code) { return cudaGetErrorString(static_cast<cudaError_t>(code)); }

extern "C" int kc_cuda_batch(Workspace *work, const int32_t *fen_offsets, const char *fens,
                             int rows, int fen_bytes, int32_t *offsets, uint16_t *moves,
                             int host_capacity, int *total, int *bad_row, float *kernel_ms) {
    CUDA(work->fen_offsets.reserve(rows + 1));
    CUDA(work->fens.reserve(fen_bytes));
    CUDA(work->counts.reserve(rows + 1));
    CUDA(work->offsets.reserve(rows + 1));
    CUDA(work->status.reserve(2));
    size_t scan_bytes = 0;
    CUDA(cub::DeviceScan::InclusiveSum(nullptr, scan_bytes, work->counts.data, work->offsets.data, rows + 1));
    CUDA(work->scan.reserve(scan_bytes));
    CUDA(cudaMemset(work->counts.data, 0, sizeof(int)));
    CUDA(cudaMemcpy(work->fen_offsets.data, fen_offsets, (rows + 1) * sizeof(int), cudaMemcpyHostToDevice));
    CUDA(cudaMemcpy(work->fens.data, fens, fen_bytes, cudaMemcpyHostToDevice));

    int padded_rows = ((rows + WARP - 1) / WARP) * WARP;
    *kernel_ms = 0;
    for (;;) {
        size_t slots = (size_t)padded_rows * work->capacity;
        CUDA(work->moves.reserve(slots));
        CUDA(work->packed.reserve(slots));
        CUDA(cudaMemset(work->status.data, 0, 2 * sizeof(int)));
        CUDA(cudaEventRecord(work->begin));
        generate_batch<<<(rows + BLOCK - 1) / BLOCK, BLOCK>>>(work->fen_offsets.data, work->fens.data,
                    rows, work->moves.data, work->capacity, work->counts.data, work->status.data);
        CUDA(cudaGetLastError());
        CUDA(cub::DeviceScan::InclusiveSum(work->scan.data, scan_bytes, work->counts.data,
                                            work->offsets.data, rows + 1));
        pack_moves<<<(rows + BLOCK - 1) / BLOCK, BLOCK>>>(work->moves.data, work->offsets.data, rows,
                                                   work->capacity, work->status.data, work->packed.data);
        CUDA(cudaGetLastError());
        CUDA(cudaEventRecord(work->end));
        int status[2];
        CUDA(cudaMemcpy(status, work->status.data, sizeof(status), cudaMemcpyDeviceToHost));
        if (status[1]) {
            *bad_row = status[1];
            return cudaSuccess;
        }
        if (status[0]) {
            work->capacity = status[0];
            continue;
        }
        CUDA(cudaMemcpy(offsets, work->offsets.data, (rows + 1) * sizeof(int), cudaMemcpyDeviceToHost));
        *total = offsets[rows];
        if (*total <= host_capacity) {
            CUDA(cudaMemcpy(moves, work->packed.data, *total * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        }
        CUDA(cudaEventElapsedTime(kernel_ms, work->begin, work->end));
        return cudaSuccess;
    }
}
