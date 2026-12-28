#!/bin/sh
set -eu
g++ -O3 -march=native -std=c++17 -fPIC -fopenmp-simd -shared transport.cpp -o libxc.so
g++ -O3 -march=native -std=c++17 -fPIC -shared window.cpp -o window.so
g++ -O3 -march=native -std=c++17 -fPIC -shared xc_dense.cpp -o xc_dense.so
g++ -O3 -march=native -std=c++17 -fPIC -fopenmp -shared transport.cpp -o libbig.so
g++ -O3 -march=native -std=c++17 -fPIC -shared ip_window.cpp -o ip_window.so
