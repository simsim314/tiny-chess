# sfgpu: lazy PUCT on the GPU.   make            engine (build/sfgpu)
#                                make test       perft, CPU reference vs PyTorch, GPU vs CPU, incremental check
# ARCH: your GPU's compute capability (sm_61 GTX 10xx, sm_75 RTX 20xx, sm_86 RTX 30xx, sm_89 RTX 40xx)
ARCH ?= sm_61
CUDA ?= /usr/local/cuda
NET ?= $(abspath net)
NVCC = $(CUDA)/bin/nvcc -O3 -arch=$(ARCH) -std=c++20 -Wno-deprecated-gpu-targets
CXX = g++ -O2 -std=c++20 -Wall -I$(CUDA)/include
LIBS = -L$(CUDA)/lib64 -lcudart -pthread -Wl,-rpath,$(CUDA)/lib64
HEADERS = $(wildcard engine/*.h engine/*.cuh engine/search/*.cuh)

all: build/sfgpu

build/search.o: engine/search.cu $(HEADERS) | build
	$(NVCC) -c $< -o $@
build/search_check.o: engine/search.cu $(HEADERS) | build
	$(NVCC) -DSFGPU_CHECK -c $< -o $@
build/uci.o: engine/uci.cpp $(HEADERS) | build
	$(CXX) -DDEFAULT_NET='"$(NET)"' -c $< -o $@
build/sfgpu: build/uci.o build/search.o
	g++ $^ $(LIBS) -o $@
build/sfgpu_check: build/uci.o build/search_check.o
	g++ $^ $(LIBS) -o $@
build/perft: tests/perft.cu $(HEADERS) | build
	$(NVCC) $< -o $@
build/test_ref: tests/test_ref.cpp $(HEADERS) | build
	$(CXX) $< -o $@
build/test_eval: tests/test_eval.cpp build/search.o $(HEADERS) | build
	$(CXX) tests/test_eval.cpp build/search.o $(LIBS) -o $@
build:
	mkdir -p build

test: build/perft build/test_ref build/test_eval build/sfgpu_check
	./build/perft
	./build/test_ref $(NET) < tests/ref500.jsonl
	./build/test_eval $(NET) < tests/ref500.jsonl
	./build/sfgpu_check bench 300000 $(NET) < tests/bench.fens | tail -2

clean:
	rm -rf build

.PHONY: all test clean
