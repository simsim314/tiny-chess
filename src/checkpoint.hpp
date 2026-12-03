// Reads a PyTorch checkpoint (.pt, torch.save zip format) without Python or libtorch: the zip's stored entries
// and a minimal unpickler for the pickled dict, enough for float32 state dicts.
#pragma once

#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace hybrid {

struct Tensor {
    std::vector<int64_t> shape;
    std::vector<float> data;  // contiguous, row-major

    int64_t numel() const {
        int64_t count = 1;
        for (int64_t size : shape) count *= size;
        return count;
    }
};

struct CheckpointError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// The tensors of the dict stored under `key` at the top level of the checkpoint (our checkpoints keep the
// state dict under "model"), by parameter name.
std::map<std::string, Tensor> read_state_dict(const std::string& path, const std::string& key = "model");

}  // namespace hybrid
