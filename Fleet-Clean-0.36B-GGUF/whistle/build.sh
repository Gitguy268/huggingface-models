#!/bin/sh
# Build whistle-cli. macOS uses Accelerate; on Linux it uses OpenBLAS when found, plain loops otherwise.
set -e
cd "$(dirname "$0")"
CXX=${CXX:-c++}
if [ "$(uname)" = "Darwin" ]; then
  $CXX -O3 -std=c++17 -DACCELERATE_NEW_LAPACK whistle.cpp -o whistle-cli -framework Accelerate
elif pkg-config --exists openblas 2>/dev/null; then
  $CXX -O3 -std=c++17 -DWHISTLE_CBLAS $(pkg-config --cflags openblas) whistle.cpp -o whistle-cli $(pkg-config --libs openblas)
else
  $CXX -O3 -march=native -std=c++17 whistle.cpp -o whistle-cli
fi
echo "built $(pwd)/whistle-cli"
