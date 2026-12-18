# Sparse Matrix Operations

Nova exposes one sparse matrix type, `nova::sparse::SparseMatrix<T>`, backed by
CSR storage in device memory (`cuda::memory::Buffer`).

## Creating a Matrix

```cpp
#include "cuda/sparse/matrix.hpp"

// From dense data
auto matrix = nova::sparse::SparseMatrix<float>::FromDense(dense.data(), rows, cols, 1e-6f);

// Or from explicit CSR arrays
auto csr = nova::sparse::SparseMatrix<float>::FromHostData(
    values, row_offsets, col_indices, rows, cols);
```

`FromHostData` validates shape, offsets, and column bounds before uploading.
`FromEdgeList` builds a square adjacency matrix from directed edges.

## SpMV

```cpp
#include "cuda/sparse/matrix.hpp"
#include "cuda/memory/buffer.h"

cuda::memory::Buffer<float> d_x(cols);
cuda::memory::Buffer<float> d_y(rows);
d_x.copy_from(host_x.data(), cols);

nova::sparse::spmv(*matrix, d_x.data(), d_y.data());
```

Async and transpose variants are declared in `matrix.hpp`. The host-vector overload
validates `x.size() == cols()` and sizes `y` to `rows()`.

## Solvers

Krylov solvers live in `krylov.hpp` and share `SolverConfig<T>` / `SolverResult<T>`.

```cpp
#include "cuda/sparse/matrix.hpp"
#include "cuda/sparse/krylov.hpp"

nova::sparse::SolverConfig<float> config{
    .relative_tolerance = 1e-6f,
    .max_iterations = 1000,
    .verbose = false};

nova::sparse::ConjugateGradient<float> solver(config);
auto result = solver.solve(*matrix, b, x);
```

`GMRES<T>` and `BiCGSTAB<T>` support non-symmetric systems. `JacobiPreconditioner`
is implemented; `ILUPreconditioner` fails fast because ILU(0) is not implemented.

## Reordering

```cpp
#include "cuda/sparse/reordering.hpp"

nova::sparse::RCMReorderer<float> reorderer;
auto result = reorderer.reorder(*matrix);
```

RCM reordering reduces matrix bandwidth and can be applied with
`apply_reordering()`.

## Error Handling

Operations throw `std::invalid_argument`, `std::out_of_range`, or sparse error
types with descriptive messages on invalid input or backend failure.
