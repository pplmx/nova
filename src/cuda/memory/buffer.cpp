#include "cuda/memory/buffer.h"
#include "cuda/memory/buffer-inl.h"

namespace cuda::memory {

    template class Buffer<char>;
    template class Buffer<unsigned char>;
    template class Buffer<int>;
    template class Buffer<unsigned int>;
    template class Buffer<float>;
    template class Buffer<double>;

    // Buffer<void> is explicitly specialized in buffer-inl.h, so it is not instantiated here.

}  // namespace cuda::memory
