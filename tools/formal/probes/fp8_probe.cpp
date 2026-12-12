// Host probe for the FP8 findings modelled in formal/fp8.py.
// Build from tools/formal:
//   g++ -std=c++17 -I ../../include probes/fp8_probe.cpp -o /tmp/fp8_probe
// This only includes the header; no CUDA runtime or device is used.
#include <cuda/quantize/fp8_types.hpp>

#include <cmath>
#include <cstdint>
#include <cstdio>

using nova::quantize::FP8E4M3;
using nova::quantize::FP8E5M2;

static void report_bit_roundtrip() {
    int e4 = 0;
    int e5 = 0;
    for (int b = 0; b < 256; ++b) {
        const auto bits = static_cast<uint8_t>(b);
        const float d4 = static_cast<float>(FP8E4M3::from_bits(bits));
        if (!std::isnan(d4) && FP8E4M3(d4).to_bits() != bits) {
            ++e4;
        }
        const float d5 = static_cast<float>(FP8E5M2::from_bits(bits));
        if (!std::isnan(d5) && FP8E5M2(d5).to_bits() != bits) {
            ++e5;
        }
    }
    std::printf("bit-roundtrip mismatches (NaN excluded): E4M3=%d E5M2=%d\n", e4, e5);
}

int main() {
    std::printf("E4M3 0x01 decodes to %.9g\n", static_cast<double>(static_cast<float>(FP8E4M3::from_bits(0x01))));
    for (int b = 1; b <= 3; ++b) {
        const float decoded = static_cast<float>(FP8E5M2::from_bits(static_cast<uint8_t>(b)));
        const float spec = static_cast<float>(b) * std::ldexp(1.0f, -16);
        std::printf("E5M2 0x%02x decodes to %.9g (subnormal spec %.9g)\n", b, static_cast<double>(decoded), static_cast<double>(spec));
    }
    const float inputs[] = {1.52587890625e-5f, 1.0e-5f, 1.0e-4f, 0.01f};
    for (const float value : inputs) {
        const FP8E5M2 encoded(value);
        std::printf(
            "E5M2 encode %.9g -> bits 0x%02x -> %.9g\n", static_cast<double>(value), static_cast<unsigned>(encoded.to_bits()), static_cast<double>(static_cast<float>(encoded)));
    }
    report_bit_roundtrip();
    return 0;
}
