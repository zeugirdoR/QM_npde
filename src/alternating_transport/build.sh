#!/bin/sh
set -eu
g++ -O3 -march=native -std=c++17 -fPIC -shared alternate.cpp -o alternate.so
g++ -O3 -march=native -std=c++17 -fPIC -shared tabulate.cpp -o tabulate.so
