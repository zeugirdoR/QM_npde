#!/bin/sh
set -eu
g++ -O3 -march=native -std=c++17 -fPIC -shared group.cpp -o group.so
