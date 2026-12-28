#!/usr/bin/env bash
set -eu
g++ -O3 -march=native -fPIC -shared -std=c++17 twin.cpp -o libtwin.so
