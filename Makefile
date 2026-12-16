CXX := g++
CXXFLAGS := -O3 -std=c++17 -Wall -Wextra -pthread -I/usr/include/opencv4 $(shell pkg-config --cflags opencv4 2>/dev/null)
LDFLAGS := -pthread $(shell pkg-config --libs opencv4 2>/dev/null)

TARGET := build/event_sim
LAPTOP_TARGET := build/laptop_cam_sender

all: $(TARGET)

$(TARGET): src/event_sim.cpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -o $@ $< $(LDFLAGS)

laptop: $(LAPTOP_TARGET)

$(LAPTOP_TARGET): src/laptop_cam_sender.cpp
	@mkdir -p build
	$(CXX) -O2 -std=c++17 -Wall -Wextra -o $@ $<

clean:
	rm -rf build

.PHONY: all laptop clean
