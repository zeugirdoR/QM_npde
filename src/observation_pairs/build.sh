#!/bin/sh
set -eu
g++ -std=c++17 -O3 -march=native -fopenmp-simd -fPIC -shared pair_core.cpp -o libpair.so
