#!/bin/bash
#
# Compile the RawHash wrapper as a shared library for ctypes.
#

set -e

echo "Building rawhash_wrapper.so..."

gcc -shared -fPIC -O3 -Wall -o rawhash_wrapper.so rawhash_wrapper.c -lm

echo "Done! Created rawhash_wrapper.so"
echo ""
echo "Test the library:"
python3 -c "
import ctypes
lib = ctypes.CDLL('./rawhash_wrapper.so')
lib.dynamic_quantize.argtypes = [ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_uint32]
lib.dynamic_quantize.restype = ctypes.c_uint32
result = lib.dynamic_quantize(0.5, -2.0, 2.0, 0.4, 64)
print(f'Test: dynamic_quantize(0.5, -2.0, 2.0, 0.4, 64) = {result}')
print('Library loaded successfully!')
"
