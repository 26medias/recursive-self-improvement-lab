CXX ?= g++
libseed.so: seed.cpp
	$(CXX) -O3 -std=c++17 -fopenmp -fPIC -shared -ffp-contract=off -Wall -Wextra $< -o $@
