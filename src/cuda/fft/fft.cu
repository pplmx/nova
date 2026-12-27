#include "cuda/fft/fft.h"

#include <limits>
#include <type_traits>

#include "cuda/device/error.h"

namespace {

#define CUFFT_CHECK(call)                                                                                                                                \
    do {                                                                                                                                                 \
        cufftResult err = call;                                                                                                                          \
        if (err != CUFFT_SUCCESS) {                                                                                                                      \
            throw std::runtime_error(std::string("cuFFT error: ") + ::cuda::fft::result_name(err) + " (" + std::to_string(static_cast<int>(err)) + ")"); \
        }                                                                                                                                                \
    } while (0)

    size_t checked_product(size_t left, size_t right, const char* label) {
        if (left != 0 && right > std::numeric_limits<size_t>::max() / left) {
            throw std::invalid_argument(std::string("FFTPlan: ") + label + " element count overflows size_t");
        }
        return left * right;
    }

    size_t checked_product_3d(size_t nx, size_t ny, size_t nz, const char* label) {
        return checked_product(checked_product(nx, ny, label), nz, label);
    }

    int checked_grid_size(size_t n, int block_size) {
        if (n > std::numeric_limits<size_t>::max() - static_cast<size_t>(block_size - 1)) {
            throw ::cuda::device::CudaException(cudaErrorInvalidConfiguration, __FILE__, __LINE__);
        }
        const size_t grid = (n + static_cast<size_t>(block_size - 1)) / static_cast<size_t>(block_size);
        if (grid > static_cast<size_t>(std::numeric_limits<int>::max())) {
            throw ::cuda::device::CudaException(cudaErrorInvalidConfiguration, __FILE__, __LINE__);
        }
        return static_cast<int>(grid);
    }

}  // anonymous namespace

namespace cuda::fft {

    FFTPlan::FFTPlan(size_t size, Direction direction, TransformType type)
        : size_(size),
          nx_(size),
          ny_(1),
          nz_(1),
          direction_(direction),
          type_(type) {
        create_plan_1d(size, type);
    }

    FFTPlan::FFTPlan(size_t nx, size_t ny, Direction direction, TransformType type)
        : size_(checked_product(nx, ny, "2D")),
          nx_(nx),
          ny_(ny),
          nz_(1),
          direction_(direction),
          type_(type) {
        create_plan_2d(nx, ny, type);
    }

    FFTPlan::FFTPlan(size_t nx, size_t ny, size_t nz, Direction direction, TransformType type)
        : size_(checked_product_3d(nx, ny, nz, "3D")),
          nx_(nx),
          ny_(ny),
          nz_(nz),
          direction_(direction),
          type_(type) {
        create_plan_3d(nx, ny, nz, type);
    }

    void FFTPlan::create_plan_1d(size_t size, TransformType type) {
        // Validate before narrowing size_t to cufft's int length.
        if (size == 0) {
            throw std::invalid_argument("FFTPlan: transform size must be positive, got 0");
        }
        if (size > static_cast<size_t>(std::numeric_limits<int>::max())) {
            throw std::invalid_argument("FFTPlan: transform size " + std::to_string(size) + " exceeds the cuFFT limit of " + std::to_string(std::numeric_limits<int>::max()));
        }
        const int n = static_cast<int>(size);
        cufftType cufft_type;

        switch (type) {
            case TransformType::RealToComplex:
                cufft_type = CUFFT_R2C;
                break;
            case TransformType::DoubleRealToComplex:
                cufft_type = CUFFT_D2Z;
                break;
            case TransformType::ComplexToReal:
                cufft_type = CUFFT_C2R;
                break;
            case TransformType::ComplexToComplex:
                cufft_type = CUFFT_C2C;
                break;
            default:
                throw std::invalid_argument("Unsupported transform type");
        }

        CUFFT_CHECK(cufftPlan1d(&plan_, n, cufft_type, 1));
    }

    void FFTPlan::create_plan_2d(size_t nx, size_t ny, TransformType type) {
        if (nx == 0 || ny == 0) {
            throw std::invalid_argument("FFTPlan: 2D dimensions must be positive, got " + std::to_string(nx) + " x " + std::to_string(ny));
        }
        if (nx > static_cast<size_t>(std::numeric_limits<int>::max()) || ny > static_cast<size_t>(std::numeric_limits<int>::max())) {
            throw std::invalid_argument("FFTPlan: 2D dimensions exceed the cuFFT int limit, got " + std::to_string(nx) + " x " + std::to_string(ny));
        }
        cufftType cufft_type;

        switch (type) {
            case TransformType::RealToComplex:
                cufft_type = CUFFT_R2C;
                break;
            case TransformType::DoubleRealToComplex:
                cufft_type = CUFFT_D2Z;
                break;
            case TransformType::ComplexToReal:
                cufft_type = CUFFT_C2R;
                break;
            case TransformType::ComplexToComplex:
                cufft_type = CUFFT_C2C;
                break;
            default:
                throw std::invalid_argument("Unsupported transform type for 2D");
        }

        CUFFT_CHECK(cufftPlan2d(&plan_, nx, ny, cufft_type));
    }

    void FFTPlan::create_plan_3d(size_t nx, size_t ny, size_t nz, TransformType type) {
        if (nx == 0 || ny == 0 || nz == 0) {
            throw std::invalid_argument("FFTPlan: 3D dimensions must be positive, got " + std::to_string(nx) + " x " + std::to_string(ny) + " x " + std::to_string(nz));
        }
        if (nx > static_cast<size_t>(std::numeric_limits<int>::max()) || ny > static_cast<size_t>(std::numeric_limits<int>::max())
            || nz > static_cast<size_t>(std::numeric_limits<int>::max())) {
            throw std::invalid_argument("FFTPlan: 3D dimensions exceed the cuFFT int limit, got " + std::to_string(nx) + " x " + std::to_string(ny) + " x " + std::to_string(nz));
        }
        cufftType cufft_type;

        switch (type) {
            case TransformType::RealToComplex:
                cufft_type = CUFFT_R2C;
                break;
            case TransformType::DoubleRealToComplex:
                cufft_type = CUFFT_D2Z;
                break;
            case TransformType::ComplexToReal:
                cufft_type = CUFFT_C2R;
                break;
            case TransformType::ComplexToComplex:
                cufft_type = CUFFT_C2C;
                break;
            default:
                throw std::invalid_argument("Unsupported transform type for 3D");
        }

        CUFFT_CHECK(cufftPlan3d(&plan_, nx, ny, nz, cufft_type));
    }

    void FFTPlan::destroy_plan() {
        if (plan_ != 0 && owns_plan_) {
            cufftDestroy(plan_);
            plan_ = 0;
        }
    }

    void FFTPlan::forward(const float* input, cuComplex* output, cudaStream_t stream) {
        CUFFT_CHECK(cufftSetStream(plan_, stream));
        CUFFT_CHECK(cufftExecR2C(plan_, const_cast<float*>(input), output));
    }

    void FFTPlan::forward(const double* input, cuDoubleComplex* output, cudaStream_t stream) {
        CUFFT_CHECK(cufftSetStream(plan_, stream));
        CUFFT_CHECK(cufftExecD2Z(plan_, const_cast<double*>(input), output));
    }

    void FFTPlan::inverse(const cuComplex* input, float* output, cudaStream_t stream) {
        CUFFT_CHECK(cufftSetStream(plan_, stream));
        CUFFT_CHECK(cufftExecC2R(plan_, const_cast<cuComplex*>(input), output));
    }

    void FFTPlan::inverse(const cuDoubleComplex* input, double* output, cudaStream_t stream) {
        CUFFT_CHECK(cufftSetStream(plan_, stream));
        CUFFT_CHECK(cufftExecZ2D(plan_, const_cast<cuDoubleComplex*>(input), output));
    }

    void FFTPlan::transform(Direction direction, const cuComplex* input, cuComplex* output, cudaStream_t stream) {
        CUFFT_CHECK(cufftSetStream(plan_, stream));
        auto dir = (direction == Direction::Forward) ? CUFFT_FORWARD : CUFFT_INVERSE;
        CUFFT_CHECK(cufftExecC2C(plan_, const_cast<cuComplex*>(input), output, dir));
    }

    void FFTPlan::transform(Direction direction, const cuDoubleComplex* input, cuDoubleComplex* output, cudaStream_t stream) {
        CUFFT_CHECK(cufftSetStream(plan_, stream));
        auto dir = (direction == Direction::Forward) ? CUFFT_FORWARD : CUFFT_INVERSE;
        CUFFT_CHECK(cufftExecZ2Z(plan_, const_cast<cuDoubleComplex*>(input), output, dir));
    }

    void forward_inplace(FFTPlan& plan, cuComplex* data, cudaStream_t stream) {
        plan.transform(Direction::Forward, data, data, stream);
    }

    void inverse_inplace(FFTPlan& plan, cuComplex* data, cudaStream_t stream) {
        plan.transform(Direction::Inverse, data, data, stream);
    }

    __global__ void magnitude_kernel(const cuComplex* input, float* output, size_t n) {
        const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (idx < n) {
            output[idx] = hypotf(input[idx].x, input[idx].y);
        }
    }

    __global__ void power_kernel(const cuComplex* input, float* output, size_t n) {
        const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (idx < n) {
            output[idx] = input[idx].x * input[idx].x + input[idx].y * input[idx].y;
        }
    }

    __global__ void scale_kernel(float* data, size_t n, float scale) {
        const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (idx < n) {
            data[idx] *= scale;
        }
    }

    void magnitude(const cuComplex* input, float* output, size_t n, cudaStream_t stream) {
        // Zero bins is a no-op; a zero-sized grid would be rejected by CUDA.
        if (n == 0) {
            return;
        }
        constexpr int block_size = 256;
        const int grid_size = checked_grid_size(n, block_size);
        if (input == nullptr || output == nullptr) {
            throw std::invalid_argument("magnitude: input and output must not be null when n > 0");
        }
        magnitude_kernel<<<grid_size, block_size, 0, stream>>>(input, output, n);
        CUDA_CHECK(cudaGetLastError());
    }

    void power_spectrum(const cuComplex* input, float* output, size_t n, cudaStream_t stream) {
        if (n == 0) {
            return;
        }
        constexpr int block_size = 256;
        const int grid_size = checked_grid_size(n, block_size);
        if (input == nullptr || output == nullptr) {
            throw std::invalid_argument("power_spectrum: input and output must not be null when n > 0");
        }
        power_kernel<<<grid_size, block_size, 0, stream>>>(input, output, n);
        CUDA_CHECK(cudaGetLastError());
    }

    template FFTPlan make_fft_plan<float>(size_t size, Direction dir);
    template FFTPlan make_fft_plan<double>(size_t size, Direction dir);

    template <typename T>
    FFTPlan make_fft_plan(size_t size, Direction dir) {
        // T selects the transform precision: float -> RealToComplex, double -> DoubleRealToComplex.
        if constexpr (std::is_same_v<T, double>) {
            return FFTPlan(size, dir, TransformType::DoubleRealToComplex);
        } else {
            static_assert(std::is_same_v<T, float>, "make_fft_plan supports float and double only");
            return FFTPlan(size, dir, TransformType::RealToComplex);
        }
    }

}  // namespace cuda::fft
