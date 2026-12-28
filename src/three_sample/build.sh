#!/usr/bin/env bash
set -eu
g++ -std=c++17 -O3 -march=native -fPIC -shared butterfly.cpp -o libtri.so
