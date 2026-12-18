#pragma once

#include "cuda/memory/buffer.h"

namespace cuda::algo {

    void matrixMultiply(const memory::Buffer<float>& a, const memory::Buffer<float>& b, memory::Buffer<float>& c, int m, int n, int k);

    void matrixMultiply(const memory::Buffer<double>& a, const memory::Buffer<double>& b, memory::Buffer<double>& c, int m, int n, int k);

}  // namespace cuda::algo
