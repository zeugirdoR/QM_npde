#!/usr/bin/env bash
set -eu
g++ -O3 -std=c++17 -fPIC -march=native -shared machine.cpp -o libhyper.so
