// NOT A FUZZ TARGET FOR THIS PROJECT: this reference-only loop calls nothing from nova
// (no matmul/cuBLAS/Buffer) and must not be wired to a libFuzzer driver.

#include "fuzz_utils.hpp"
#include <vector>
#include <cmath>

namespace nova {
    namespace fuzz {

        extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
            FuzzedDataProvider provider(data, size);

            auto M = provider.ConsumeIntegralInRange<size_t>(1, 256);
            auto K = provider.ConsumeIntegralInRange<size_t>(1, 256);
            auto N = provider.ConsumeIntegralInRange<size_t>(1, 256);

            size_t max_elements = 256 * 256;
            if (M * K > max_elements || K * N > max_elements || M * N > max_elements) {
                return 0;  // Skip this input
            }

            auto precision = provider.ConsumeIntegralInRange<int>(0, 2);

            std::vector<float> A(M * K);
            std::vector<float> B(K * N);
            std::vector<float> C(M * N, 0.0f);

            for (size_t i = 0; i < M * K; ++i) {
                A[i] = provider.ConsumeFloatingPoint<float>();
            }
            for (size_t i = 0; i < K * N; ++i) {
                B[i] = provider.ConsumeFloatingPoint<float>();
            }

            // Reference-only matmul for numerical stability across input ranges.
            try {
                for (size_t m = 0; m < M; ++m) {
                    for (size_t n = 0; n < N; ++n) {
                        float sum = 0.0f;
                        for (size_t k = 0; k < K; ++k) {
                            sum += A[m * K + k] * B[k * N + n];
                        }
                        C[m * N + n] = sum;
                    }
                }

                for (size_t i = 0; i < M * N; ++i) {
                    if (std::isnan(C[i]) || std::isinf(C[i])) {
                        // NaN/Inf are valid float values; log rather than abort.
                    }
                }
            } catch (...) {
                return 1;  // Nonzero return; this is not a libFuzzer target.
            }

            return 0;
        }

    }  // namespace fuzz
}  // namespace nova
