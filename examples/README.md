# Nova Examples

Standalone programs demonstrating Nova's public API. They are built by default:

```sh
cmake -S . -B build
cmake --build build --parallel
```

Targets: `neural_net`, `image_processing`, `graph_algorithms`, and
`distributed_training` (NCCL build required for multi-GPU runs).

## neural_net

Fused matmul + bias + ReLU, LayerNorm, and per-row softmax.

```sh
./build/bin/neural_net --batch 32 --seq_len 16 --hidden 128
```

Options: `--batch`, `--seq_len`, `--hidden`, `--help`.

## image_processing

PGM (P5) image processing: Sobel edges, Gaussian blur, and morphology dilation.

```sh
./build/bin/image_processing --generate 64x48 --input in.pgm
./build/bin/image_processing --input in.pgm --output out.pgm --kernel sobel
./build/bin/image_processing --input in.pgm --output out.pgm --kernel blur --iterations 2
```

Options: `--kernel sobel|blur|morphology`, `--input`, `--output`, `--iterations`,
`--generate WIDTHxHEIGHT`, `--help`.

## graph_algorithms

BFS and PageRank over a generated random edge list.

```sh
./build/bin/graph_algorithms --algorithm bfs --nodes 10000 --edges 50000
./build/bin/graph_algorithms --algorithm pagerank --nodes 10000 --iterations 20
```

Options: `--algorithm bfs|pagerank`, `--nodes`, `--edges`, `--source`,
`--iterations`, `--damping`, `--tolerance`, `--help`.

## distributed_training

All-reduce across visible GPUs using `NcclContext` and
`cuda::distributed::DistributedReduce` (one thread per device).

```sh
CUDA_VISIBLE_DEVICES=1,2 ./build/bin/distributed_training --chunk 1024
```

Options: `--chunk`, `--help`.

Build examples through CMake; linking `libcuda_impl.a` manually fails without the
CUDA device-link step. Consuming targets need `CUDA_SEPARABLE_COMPILATION ON`.
