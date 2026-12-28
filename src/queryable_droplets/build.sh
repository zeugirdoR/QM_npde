#!/bin/sh
set -eu
g++ -std=c++17 -O3 -fPIC -shared stream.cpp -o stream.so
