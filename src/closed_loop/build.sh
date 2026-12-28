#!/usr/bin/env bash
set -eu
g++ -O3 -march=native -ffp-contract=fast -fPIC -shared -std=c++17 loop.cpp -o loop.so
