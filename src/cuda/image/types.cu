#include "cuda/image/types.h"

namespace cuda::image {

    template class ImageBuffer<PixelFormat::UCHAR3>;
    template class ImageBuffer<PixelFormat::FLOAT3>;

}  // namespace cuda::image
