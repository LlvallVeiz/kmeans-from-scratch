CXX ?= g++
CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra -Iinclude

CORE = src/kmeans.cpp src/dataset.cpp

all: build/demo build/elbow_demo build/test_kmeans

build:
	mkdir -p build

build/demo: src/main.cpp $(CORE) include/kmeans.hpp include/dataset.hpp | build
	$(CXX) $(CXXFLAGS) src/main.cpp $(CORE) -o $@

build/elbow_demo: examples/elbow_demo.cpp $(CORE) include/kmeans.hpp include/dataset.hpp | build
	$(CXX) $(CXXFLAGS) examples/elbow_demo.cpp $(CORE) -o $@

build/test_kmeans: tests/test_kmeans.cpp $(CORE) include/kmeans.hpp include/dataset.hpp | build
	$(CXX) $(CXXFLAGS) tests/test_kmeans.cpp $(CORE) -o $@

test: build/test_kmeans
	./build/test_kmeans

clean:
	rm -rf build

.PHONY: all test clean
