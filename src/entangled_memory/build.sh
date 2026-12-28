#!/bin/sh
set -eu
g++ -std=c++17 -O3 -march=native -fPIC -shared spin.cpp -o spin.so
