# simple alternative to CMake: `make` builds ./build/metro_cpp
CXX ?= g++
CXXFLAGS ?= -std=c++17 -O3 -march=native -fopenmp -Wall -Wextra

build/metro_cpp: metro.cpp
	mkdir -p build
	$(CXX) $(CXXFLAGS) -o $@ $<

clean:
	rm -rf build
.PHONY: clean
