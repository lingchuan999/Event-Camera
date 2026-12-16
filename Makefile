CXX := g++
NVCC := $(shell if [ -x /usr/local/cuda/bin/nvcc ]; then echo /usr/local/cuda/bin/nvcc; else which nvcc 2>/dev/null; fi)
HAS_TRT := $(shell if [ -f /usr/include/aarch64-linux-gnu/NvInfer.h ]; then echo 1; else echo 0; fi)

CXXFLAGS := -O3 -std=c++17 -Wall -Wextra -pthread -I/usr/include/opencv4 $(shell pkg-config --cflags opencv4 2>/dev/null)
LDFLAGS := -pthread $(shell pkg-config --libs opencv4 2>/dev/null)

TARGET := build/event_sim
LAPTOP_TARGET := build/laptop_cam_sender

ifneq ($(NVCC),)
  CXXFLAGS += -DUSE_CUDA -I/usr/local/cuda/include
  CUDA_OBJ := build/event_cuda.o
  CUDA_LDFLAGS := -L/usr/local/cuda/lib64 -lcudart
else
  CUDA_OBJ :=
  CUDA_LDFLAGS :=
endif

ifeq ($(HAS_TRT),1)
  CXXFLAGS += -DUSE_TRT
  TRT_LDFLAGS := -lnvinfer
else
  TRT_LDFLAGS :=
endif

all: $(TARGET)

build/event_cuda.o: src/event_cuda.cu src/event_cuda.h
	@mkdir -p build
	$(NVCC) -O3 -std=c++17 -arch=sm_87 -c src/event_cuda.cu -o $@

build/trt_detector.o: src/trt_detector.cpp src/trt_detector.h
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -c src/trt_detector.cpp -o $@

$(TARGET): src/event_sim.cpp $(CUDA_OBJ) build/trt_detector.o
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -o $@ src/event_sim.cpp $(CUDA_OBJ) build/trt_detector.o $(LDFLAGS) $(CUDA_LDFLAGS) $(TRT_LDFLAGS)

laptop: $(LAPTOP_TARGET)

$(LAPTOP_TARGET): src/laptop_cam_sender.cpp
	@mkdir -p build
	$(CXX) -O2 -std=c++17 -Wall -Wextra -o $@ $<

clean:
	rm -rf build

.PHONY: all laptop clean
