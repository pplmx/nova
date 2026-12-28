#include "cuda/numeric/numeric.h"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include "cuda/device/error.h"
#include "cuda/algo/reduce.h"

namespace cuda::numeric {

    MonteCarloResult monte_carlo_integration(float (*func)(float), float a, float b, size_t samples, float tolerance) {
        MonteCarloResult result;
        result.samples = samples;
        result.converged = false;
        result.mean = 0.0f;
        result.variance = 0.0f;
        result.std_error = 0.0f;

        if (samples == 0) {
            return result;
        }
        if (func == nullptr) {
            throw std::invalid_argument("monte_carlo_integration: func must not be null when samples > 0");
        }

        // Draw uniform samples, evaluate on the host, and estimate mean * width.
        memory::Buffer<float> d_func(samples);
        std::vector<float> h_func(samples);

        for (size_t i = 0; i < samples; ++i) {
            const float u = a + (b - a) * (static_cast<float>(rand()) / RAND_MAX);
            h_func[i] = func(u);
        }

        d_func.copy_from(h_func.data(), samples);

        const float sum = cuda::algo::reduce_sum(d_func.data(), samples);
        const float mean = sum / static_cast<float>(samples);
        result.mean = mean * (b - a);

        float variance = 0.0f;
        for (size_t i = 0; i < samples; ++i) {
            const float diff = h_func[i] - mean;
            variance += diff * diff;
        }
        variance /= static_cast<float>(samples);
        result.variance = variance;
        result.std_error = std::abs(b - a) * std::sqrt(variance / static_cast<float>(samples));
        result.converged = result.std_error < tolerance;

        return result;
    }

    IntegrationResult trapezoidal_integration(float (*func)(float), float a, float b, size_t n) {
        IntegrationResult result;

        // n == 0 would divide by zero; an empty integration range is zero.
        if (n == 0) {
            result.value = 0.0f;
            result.intervals = 0;
            result.error_estimate = 0.0f;
            result.converged = true;
            return result;
        }
        if (func == nullptr) {
            throw std::invalid_argument("trapezoidal_integration: func must not be null when n > 0");
        }
        if (n == std::numeric_limits<size_t>::max()) {
            throw std::invalid_argument("trapezoidal_integration: n + 1 overflows size_t");
        }

        const float h = (b - a) / static_cast<float>(n);

        memory::Buffer<float> values(n + 1);
        std::vector<float> h_values(n + 1);

        for (size_t i = 0; i <= n; ++i) {
            float x = a + i * h;
            h_values[i] = func(x);
        }

        CUDA_CHECK(cudaMemcpy(values.data(), h_values.data(), (n + 1) * sizeof(float), cudaMemcpyHostToDevice));

        float sum = cuda::algo::reduce_sum(values.data(), n + 1);
        result.value = h * (sum - 0.5f * (h_values[0] + h_values[n]));
        result.intervals = n;
        result.error_estimate = std::abs(h * h * (b - a) / 12.0f);
        result.converged = result.error_estimate < 1e-5f;

        return result;
    }

    IntegrationResult simpson_integration(float (*func)(float), float a, float b, size_t n) {
        IntegrationResult result;

        // Same division by the interval count as the trapezoidal rule.
        if (n == 0) {
            result.value = 0.0f;
            result.intervals = 0;
            result.error_estimate = 0.0f;
            result.converged = true;
            return result;
        }
        if (func == nullptr) {
            throw std::invalid_argument("simpson_integration: func must not be null when n > 0");
        }
        if (n > std::numeric_limits<size_t>::max() / 2) {
            throw std::invalid_argument("simpson_integration: 2 * n overflows size_t");
        }

        const float h = (b - a) / (2.0f * static_cast<float>(n));

        memory::Buffer<float> f0(n), f1(n), f2(n);
        // std::vector owns the host samples if a CUDA_CHECK copy below throws. This TU
        // includes no Thrust/libcu++ header, so unqualified std:: is ::std::
        // (see docs/include-order.md).
        std::vector<float> h_f0(n), h_f1(n), h_f2(n);

        for (size_t i = 0; i < n; ++i) {
            float x0 = a + (2 * i) * h;
            float x1 = x0 + h;
            float x2 = x0 + 2 * h;
            h_f0[i] = func(x0);
            h_f1[i] = func(x1);
            h_f2[i] = func(x2);
        }

        CUDA_CHECK(cudaMemcpy(f0.data(), h_f0.data(), n * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(f1.data(), h_f1.data(), n * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(f2.data(), h_f2.data(), n * sizeof(float), cudaMemcpyHostToDevice));

        float sum0 = cuda::algo::reduce_sum(f0.data(), n);
        float sum1 = cuda::algo::reduce_sum(f1.data(), n);
        float sum2 = cuda::algo::reduce_sum(f2.data(), n);

        result.value = h / 3.0f * (sum0 + 4.0f * sum1 + sum2);
        result.intervals = n;
        result.error_estimate = std::abs(h * h * h * h * (b - a) / 180.0f);
        result.converged = result.error_estimate < 1e-5f;

        return result;
    }

    RootFindingResult bisection(float (*func)(float), float a, float b, float tolerance, size_t max_iter) {
        RootFindingResult result;
        result.root = 0;
        result.iterations = 0;
        result.residual = std::numeric_limits<float>::infinity();
        result.converged = false;

        if (func == nullptr) {
            throw std::invalid_argument("bisection: func must not be null");
        }
        if (!(tolerance > 0.0f) || !std::isfinite(tolerance)) {
            throw std::invalid_argument("bisection: tolerance must be finite and positive");
        }
        if (a > b) {
            std::swap(a, b);
        }

        float fa = func(a);
        float fb = func(b);
        if (!std::isfinite(fa) || !std::isfinite(fb)) {
            return result;
        }

        // Check endpoints first: the midpoint loop only tests interior points, and the
        // bracket test below would reject an endpoint root.
        if (fa == 0.0f) {
            result.root = a;
            result.residual = 0.0f;
            result.converged = true;
            return result;
        }
        if (fb == 0.0f) {
            result.root = b;
            result.residual = 0.0f;
            result.converged = true;
            return result;
        }

        if ((fa < 0.0f) == (fb < 0.0f)) {
            // No sign change means no bracketed root; residual stays INFINITY.
            return result;
        }

        for (result.iterations = 0; result.iterations < max_iter; ++result.iterations) {
            float c = a + (b - a) * 0.5f;
            float fc = func(c);

            result.residual = std::abs(fc);
            if (!std::isfinite(fc)) {
                result.root = c;
                result.converged = false;
                return result;
            }

            if (result.residual < tolerance || std::abs(b - a) * 0.5f < tolerance) {
                result.root = c;
                result.converged = true;
                return result;
            }

            if ((fa < 0.0f) != (fc < 0.0f)) {
                // fb is only read by the endpoint and bracket checks above.
                b = c;
            } else {
                a = c;
                fa = fc;
            }
        }

        result.root = a + (b - a) * 0.5f;
        result.residual = std::abs(func(result.root));
        result.converged = false;
        return result;
    }

    RootFindingResult newton_raphson(float (*func)(float), float (*deriv)(float), float x0, float tolerance, size_t max_iter) {
        RootFindingResult result;
        result.root = x0;
        result.residual = std::numeric_limits<float>::infinity();
        result.converged = false;

        if (func == nullptr || deriv == nullptr) {
            throw std::invalid_argument("newton_raphson: func and deriv must not be null");
        }
        if (!(tolerance > 0.0f) || !std::isfinite(tolerance)) {
            throw std::invalid_argument("newton_raphson: tolerance must be finite and positive");
        }

        // residual is |f(x)| at the reported root, matching bisection(); the loop still
        // tests convergence on step size, which shrinks quadratically.
        for (result.iterations = 0; result.iterations < max_iter; ++result.iterations) {
            float fx = func(result.root);
            float dfx = deriv(result.root);

            if (!std::isfinite(fx)) {
                result.residual = std::abs(fx);
                result.converged = false;
                return result;
            }
            if (!std::isfinite(dfx) || std::abs(dfx) < 1e-12) {
                // A vanishing derivative means the step is not defined. Report the residual
                // that is actually true at the point we stopped at.
                result.converged = false;
                result.residual = std::abs(fx);
                return result;
            }

            float dx = fx / dfx;
            if (!std::isfinite(dx)) {
                result.converged = false;
                result.residual = std::abs(fx);
                return result;
            }

            if (std::abs(dx) < tolerance) {
                result.root -= dx;
                result.residual = std::abs(func(result.root));
                result.converged = true;
                return result;
            }

            result.root -= dx;
        }

        result.residual = std::abs(func(result.root));
        result.converged = false;
        return result;
    }

    InterpolationResult linear_interpolation(const float* x, const float* y, size_t n) {
        InterpolationResult result;
        result.n = n;

        if (n == 0) {
            result.x = memory::Buffer<float>(0);
            result.y = memory::Buffer<float>(0);
            result.coeffs = memory::Buffer<float>(0);
            return result;
        }
        if (x == nullptr || y == nullptr) {
            throw std::invalid_argument("linear_interpolation: x and y must not be null when n > 0");
        }
        if (n > std::numeric_limits<size_t>::max() / 2) {
            throw std::invalid_argument("linear_interpolation: coefficient count overflows size_t");
        }

        // Fewer than two points describe no segment; also avoids (n - 1) underflow.
        if (n < 2) {
            result.x = memory::Buffer<float>(n);
            result.y = memory::Buffer<float>(n);
            result.coeffs = memory::Buffer<float>(0);
            CUDA_CHECK(cudaMemcpy(result.x.data(), x, n * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(result.y.data(), y, n * sizeof(float), cudaMemcpyHostToDevice));
            return result;
        }

        result.x = memory::Buffer<float>(n);
        result.y = memory::Buffer<float>(n);
        result.coeffs = memory::Buffer<float>((n - 1) * 2);

        CUDA_CHECK(cudaMemcpy(result.x.data(), x, n * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(result.y.data(), y, n * sizeof(float), cudaMemcpyHostToDevice));

        // Repeated or decreasing knots make the segment width zero or negative, so the
        // slope is undefined.
        for (size_t i = 0; i < n - 1; ++i) {
            if (!(x[i + 1] - x[i] > 0.0f)) {
                throw std::invalid_argument(
                    "linear_interpolation: the x values must be strictly increasing; a repeated or decreasing knot makes the segment width zero or negative "
                    "and the slope is not defined (index "
                    + std::to_string(i) + ")");
            }
        }

        // Store coefficients on the local variable t = xv - x[i], so the constant term
        // is the segment's left value y[i].
        std::vector<float> h_coeffs((n - 1) * 2);
        for (size_t i = 0; i < n - 1; ++i) {
            h_coeffs[i * 2] = (y[i + 1] - y[i]) / (x[i + 1] - x[i]);
            h_coeffs[i * 2 + 1] = y[i];
        }

        CUDA_CHECK(cudaMemcpy(result.coeffs.data(), h_coeffs.data(), h_coeffs.size() * sizeof(float), cudaMemcpyHostToDevice));
        return result;
    }

    InterpolationResult cubic_spline_interpolation(const float* x, const float* y, size_t n) {
        if (n > std::numeric_limits<size_t>::max() / 4) {
            throw std::invalid_argument("cubic_spline_interpolation: coefficient count overflows size_t");
        }
        if (n > 0 && (x == nullptr || y == nullptr)) {
            throw std::invalid_argument("cubic_spline_interpolation: x and y must not be null when n > 0");
        }

        InterpolationResult result;
        result.n = n;
        result.x = memory::Buffer<float>(n);
        result.y = memory::Buffer<float>(n);
        result.coeffs = memory::Buffer<float>(n * 4);

        // Fewer than two points describe no segment; avoids n - 1 underflow in the loop.
        // Mirrors linear_interpolation, which returns an empty coefficient buffer.
        if (n < 2) {
            if (n > 0) {
                CUDA_CHECK(cudaMemcpy(result.x.data(), x, n * sizeof(float), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(result.y.data(), y, n * sizeof(float), cudaMemcpyHostToDevice));
            }
            return result;
        }

        CUDA_CHECK(cudaMemcpy(result.x.data(), x, n * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(result.y.data(), y, n * sizeof(float), cudaMemcpyHostToDevice));

        // Natural cubic spline (S'' = 0 at both ends), stored as a*t^3 + b*t^2 + c*t + d.
        std::vector<float> h_i(n - 1);
        bool strictly_increasing = true;
        for (size_t i = 0; i < n - 1; ++i) {
            h_i[i] = x[i + 1] - x[i];
            if (!(h_i[i] > 0.0f)) {
                strictly_increasing = false;
            }
        }
        if (!strictly_increasing) {
            throw std::invalid_argument(
                "cubic_spline_interpolation: the x values must be strictly increasing; a repeated or decreasing knot makes the segment width "
                "zero or negative and the system is not solvable");
        }

        std::vector<float> M(n, 0.0f);
        const size_t interior = n - 2;  // number of unknowns, M[0] and M[n-1] are 0
        if (interior > 0) {
            // Tridiagonal system, solved with the Thomas algorithm in place.
            std::vector<float> diag(interior), upper(interior), lower(interior), rhs(interior);
            for (size_t k = 0; k < interior; ++k) {
                const size_t i = k + 1;  // knot index, 1..n-2
                lower[k] = h_i[i - 1];
                diag[k] = 2.0f * (h_i[i - 1] + h_i[i]);
                upper[k] = h_i[i];
                rhs[k] = 6.0f * ((y[i + 1] - y[i]) / h_i[i] - (y[i] - y[i - 1]) / h_i[i - 1]);
            }
            for (size_t k = 1; k < interior; ++k) {
                const float w = lower[k] / diag[k - 1];
                diag[k] -= w * upper[k - 1];
                rhs[k] -= w * rhs[k - 1];
            }
            std::vector<float> solution(interior, 0.0f);
            solution[interior - 1] = rhs[interior - 1] / diag[interior - 1];
            for (size_t k = interior - 1; k-- > 0;) {
                solution[k] = (rhs[k] - upper[k] * solution[k + 1]) / diag[k];
            }
            for (size_t k = 0; k < interior; ++k) {
                M[k + 1] = solution[k];
            }
        }

        std::vector<float> h_coeffs(n * 4, 0.0f);
        for (size_t i = 0; i < n - 1; ++i) {
            h_coeffs[i * 4 + 0] = (M[i + 1] - M[i]) / (6.0f * h_i[i]);
            h_coeffs[i * 4 + 1] = M[i] / 2.0f;
            h_coeffs[i * 4 + 2] = (y[i + 1] - y[i]) / h_i[i] - h_i[i] * (2.0f * M[i] + M[i + 1]) / 6.0f;
            h_coeffs[i * 4 + 3] = y[i];
        }

        CUDA_CHECK(cudaMemcpy(result.coeffs.data(), h_coeffs.data(), h_coeffs.size() * sizeof(float), cudaMemcpyHostToDevice));
        return result;
    }

}  // namespace cuda::numeric
