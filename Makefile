# C++17 / CUDA engine. Targets land in build/.
CXX ?= g++
CC ?= gcc
NVCC ?= /usr/local/cuda/bin/nvcc
ARCH ?= sm_61
CXXFLAGS ?= -O3 -march=native -std=c++17 -Wall -Wextra -Wno-unused-parameter -fopenmp
CFLAGS ?= -O2 -std=c11 -w
NVCCFLAGS ?= -O3 -std=c++17 -arch=$(ARCH) -Wno-deprecated-gpu-targets -Xcompiler -march=native,-fopenmp
HEADERS := $(wildcard src/*.hpp) third_party/chess.hpp
REFERENCE := tests/reference/expert_pairs.c
NET := src/checkpoint.cpp src/net_cpu.cpp
SEARCH := src/search.cpp src/tree.cpp

all: build/tiny-chess build/bench test

# The training's C encoder, the ground truth for the token tests.
build/reference_encoder.o: $(REFERENCE) $(wildcard tests/reference/*.c)
	@mkdir -p build
	$(CC) $(CFLAGS) -c -o $@ $(REFERENCE)

build/net_cuda.o: src/net_cuda.cu src/net_cuda.hpp src/net.hpp
	@mkdir -p build
	$(NVCC) $(NVCCFLAGS) -c -o $@ src/net_cuda.cu

build/test_encode: tests/test_encode.cpp build/reference_encoder.o $(NET) $(HEADERS)
	$(CXX) $(CXXFLAGS) -o $@ tests/test_encode.cpp build/reference_encoder.o $(NET)

build/test_net: tests/test_net.cpp tests/fixture.hpp $(NET) $(HEADERS)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -o $@ tests/test_net.cpp $(NET)

build/test_net_cuda: tests/test_net_cuda.cpp tests/fixture.hpp build/net_cuda.o $(NET) $(HEADERS)
	$(NVCC) $(NVCCFLAGS) -o $@ tests/test_net_cuda.cpp build/net_cuda.o $(NET)

build/test_search: tests/test_search.cpp $(SEARCH) $(NET) $(HEADERS)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -o $@ tests/test_search.cpp $(SEARCH) $(NET)

# The engine and the benchmark: search on the CPU, network on the GPU.
build/tiny-chess: src/uci.cpp src/playouts.cpp src/minimax.cpp build/net_cuda.o $(SEARCH) $(NET) $(HEADERS)
	$(NVCC) $(NVCCFLAGS) -o $@ src/uci.cpp src/playouts.cpp src/minimax.cpp build/net_cuda.o $(SEARCH) $(NET)

build/bench: tools/bench.cpp build/net_cuda.o $(SEARCH) $(NET) $(HEADERS)
	$(NVCC) $(NVCCFLAGS) -o $@ tools/bench.cpp build/net_cuda.o $(SEARCH) $(NET)

test: build/test_encode build/test_net build/test_net_cuda build/test_search
	./build/test_encode
	./build/test_net
	./build/test_net_cuda
	./build/test_search

clean:
	rm -rf build

.PHONY: all test clean
