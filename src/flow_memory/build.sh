#!/usr/bin/env bash
set -eu
g++ -std=c++17 -O3 -march=native -fPIC -shared merge.cpp -o libflow.so
