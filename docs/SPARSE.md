# Sparse Matrix Operations

Nova exposes one sparse matrix type, `nova::sparse::SparseMatrix<T>`, backed by
CSR storage in `cuda::memory::Buffer` device memory. Legacy format-specialized
classes and the separate `sparse_ops.hpp` wrappers are gone.

## Quick Start

### Creating a Sparse Matrix

```cpp
#include "cuda/sparse/matrix.hpp"
#include "cuda/memory/buffer.h"

std::vector<float> dense = /* your data */;
int rows = 1000, cols = 1000;

// Create from dense (automatically detects zeros)
auto matrix = nova::sparse::SparseMatrix<float>::FromDense(
    dense.data(), rows, cols, 1e-6f);

// Or from explicit CSR data
auto csr_matrix = nova::sparse::SparseMatrix<float>::FromHostData(
    values, row_offsets, col_indices, rows, cols);
```

`FromHostData` validates the CSR shape, offsets, and column indices before
copying to the device. `FromEdgeList` builds a square adjacency matrix from
directed edges.

### Sparse Matrix-Vector Multiply

```cpp
#include "cuda/sparse/matrix.hpp"
#include "cuda/memory/buffer.h"

// Allocate input/output vectors
cuda::memory::Buffer<float> d_x(cols);
cuda::memory::Buffer<float> d_y(rows);

// Copy input data
d_x.copy_from(host_x.data(), cols);

// Perform SpMV: y = A * x
nova::sparse::spmv(*matrix, d_x.data(), d_y.data());

// Copy result back
std::vector<float> host_y(rows);
d_y.copy_to(host_y.data(), rows);
```

`spmv` also has a host-vector overload that validates `x.size() == cols()`,
sizes `y` to `rows()`, and copies through device buffers. Async and transpose
variants are declared in `include/cuda/sparse/matrix.hpp`.

## Iterative Solvers

Krylov subspace solvers operate on `SparseMatrix<T>` and are declared in
`include/cuda/sparse/krylov.hpp`.

### Conjugate Gradient (CG)

For symmetric positive definite matrices:

```cpp
#include "cuda/sparse/matrix.hpp"
#include "cuda/sparse/krylov.hpp"
#include <iostream>

nova::sparse::SolverConfig<float> config{
    .relative_tolerance = 1e-6f,
    .max_iterations = 1000,
    .verbose = true
};

nova::sparse::ConjugateGradient<float> solver(config);
nova::sparse::SolverResult<float> result = solver.solve(*matrix, b, x);

if (result.converged) {
    std::cout << "Converged in " << result.iterations << " iterations\n";
}
```

### GMRES and BiCGSTAB

For non-symmetric systems use `nova::sparse::GMRES<T>` or
`nova::sparse::BiCGSTAB<T>` with the same `SolverConfig<T>` and
`SolverResult<T>` result type.

### Preconditioners

Improve convergence with preconditioners declared in
`include/cuda/sparse/preconditioner.hpp`:

```cpp
nova::sparse::JacobiPreconditioner<float> jacobi;
jacobi.setup(*matrix);
```

`nova::sparse::ILUPreconditioner` is declared, but its `setup()` and `apply()`
throw `PreconditionerError` because the ILU(0) factorization and triangular
solve are not implemented. Use `JacobiPreconditioner`, or drive the cuSPARSE
`csrsm2` path behind the `Preconditioner` interface directly.

## Reordering

RCM reordering reduces matrix bandwidth and is declared in
`include/cuda/sparse/reordering.hpp`:

```cpp
nova::sparse::RCMReorderer<float> reorderer;
auto reorder_result = reorderer.reorder(*matrix);
```

## Error Handling

All operations throw on error with descriptive messages:

```cpp
try {
    nova::sparse::spmv(*matrix, d_x.data(), d_y.data());
} catch (const std::exception& e) {
    std::cerr << "SpMV failed: " << e.what() << "\n";
}
```

## See Also

- [Sparse API](../include/cuda/sparse/) - Detailed API reference
- [Matrix API](../include/cuda/sparse/matrix.hpp) - Unified CSR matrix and SpMV
- [Solver API](../include/cuda/sparse/krylov.hpp) - Iterative solvers
