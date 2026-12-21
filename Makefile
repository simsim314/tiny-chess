# plenty (CPU: AVX2, threads) and plenty-gpu (the same search, values evaluated on an NVIDIA GPU).
#   make            both
#   make cpu        build/plenty only (no CUDA needed)
#   make test       tablebase check + a short search
CXX ?= g++
NVCC ?= nvcc
ARCH ?= sm_61
CUDA ?= /usr/local/cuda
NET ?= $(abspath net/net-j1.bin)
SYZYGY ?= $(abspath syzygy/3-4)
CXXFLAGS = -O3 -march=native -std=c++20 -pthread -Iengine -Iengine/lib \
           -DDEFAULT_NET='"$(NET)"' -DDEFAULT_SYZYGY='"$(SYZYGY)"'
SRC = engine/plenty.cpp engine/net.h engine/syzygy.h

all: build/plenty build/plenty-gpu
cpu: build/plenty

build/syzygy.o: engine/syzygy.cpp engine/syzygy.h
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -c $< -o $@

build/plenty: $(SRC) build/syzygy.o
	$(CXX) $(CXXFLAGS) engine/plenty.cpp build/syzygy.o -o $@

build/gpu.o: engine/gpu.cu engine/gpu.h
	@mkdir -p build
	$(NVCC) -O3 -arch=$(ARCH) -std=c++17 -c $< -o $@

build/plenty-gpu: $(SRC) build/syzygy.o build/gpu.o
	$(CXX) $(CXXFLAGS) -DPLENTY_GPU -I$(CUDA)/include engine/plenty.cpp build/syzygy.o build/gpu.o \
	  -L$(CUDA)/lib64 -lcudart -Wl,-rpath,$(CUDA)/lib64 -o $@

build/tbtest: tests/tbtest.cpp build/syzygy.o
	$(CXX) $(CXXFLAGS) $< build/syzygy.o -o $@

test: build/plenty build/tbtest
	./build/tbtest $(SYZYGY)
	head -8 tests/p40.txt | ./build/plenty search --nodes 200000 --threads 6

clean:
	rm -rf build

.PHONY: all cpu test clean
