#!/bin/sh
set -eu
g++ -std=c++17 -O3 -DNDEBUG -DEIGEN_DONT_PARALLELIZE -fPIC -shared -I/usr/include/eigen3 engine.cpp -o engine.so
