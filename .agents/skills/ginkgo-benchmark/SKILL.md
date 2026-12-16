---
name: ginkgo-benchmark
description: Build and run Ginkgo's benchmark suite and compare performance. Use when measuring the performance of a kernel, format, solver or preconditioner, choosing benchmark inputs and flags, profiling a benchmark, or comparing two branches or commits.
---

# Benchmarking Ginkgo

The full reference is [BENCHMARKING.md](../../../BENCHMARKING.md); every
benchmark binary also prints its options and input format with `--help`.
Configure and build as in the `ginkgo-build` skill, with these changes.

## Build

- `-DCMAKE_BUILD_TYPE=Release`; Debug numbers are meaningless.
- `-DGINKGO_BUILD_BENCHMARKS=ON` (downloads gflags and nlohmann-json).
- Only the backend being measured (e.g. `-DGINKGO_BUILD_OMP=ON`, CUDA off),
  and `-DGINKGO_BUILD_TESTS=OFF -DGINKGO_BUILD_EXAMPLES=OFF` to save time.
- Build only the binary you need: `cmake --build build --target spmv`. It
  lands in `build/benchmark/spmv/spmv`.

## Binaries

Each benchmark exists as `<name>` (double), `<name>_single`,
`<name>_dcomplex` and `<name>_scomplex`, under `build/benchmark/<name>/`:

| Target | Measures |
|---|---|
| `spmv` | SpMV per matrix format (`--formats`), finds the fastest |
| `solver` | iterative solvers (`--solvers`), one repetition by default |
| `preconditioner` | preconditioner generation and apply (`--preconditioners`) |
| `blas` | dense operations (`--operations`: copy, axpy, dot, norm, gemm, ...) |
| `sparse_blas` | SpGEMM, SpGEAM, transpose and other sparse operations |
| `conversion` | conversions between matrix formats |
| `matrix_statistics` | size, nonzeros and row-length statistics |
| `matrix_generator` | generates block-diagonal test matrices |

With `-DGINKGO_BUILD_MPI=ON`, the `distributed/` subdirectories add
`spmv_distributed`, `solver_distributed`, `preconditioner_distributed`,
`sparse_blas_distributed` and `multi_vector_distributed`. `tools/matrix` and
`tools/mtx_to_binary` preprocess matrix files.

## Input

Input is a JSON array of test cases, given on stdin or with `--input` (a
file path or the JSON itself). Most benchmarks take a matrix file (Matrix
Market or Ginkgo binary) or a generated stencil:

```json
[
  {"filename": "matrices/test/ani1.mtx"},
  {"size": 100, "stencil": "7pt"}
]
```

`blas` takes sizes instead (`[{"n": 100}]`). For a single matrix,
`--input_matrix=<file>` replaces the JSON. `solver`
needs `"optimal": {"spmv": "<format>"}` per case, which `spmv` adds to its
output, so the output of `spmv` can be fed to `solver`. Small matrices are in
`matrices/test`; real measurements need larger ones (SuiteSparse via `ssget`,
see BENCHMARKING.md).

## Running

```sh
./build/benchmark/spmv/spmv --executor=omp --formats=csr,coo,ell,sellp \
  --input=input.json > spmv.json 2> spmv.log
```

- `--executor`: `reference`, `omp`, `cuda`, `hip` or `dpcpp`;
  `--device_id` picks the GPU.
- `--warmup` (default 2) and `--repetitions` (default 10, `auto` adapts to
  the runtime); `solver` defaults to one repetition.
- `--gpu_timer` times CUDA/HIP runs with device events.
- `--profile` runs each operation once without warm-up and annotates it for
  an external profiler (`--profiler_hook=nvtx|roctx|vtune|tau|debug`).
- Results are JSON on stdout, progress on stderr. Keep the raw JSON files of
  every run; summaries are derived from them, never typed by hand.

## Comparing two branches or commits

A comparison is only valid when everything except the code is the same:

- same machine, same node type, no other jobs (check the load with `top`,
  `nvidia-smi` or `rocm-smi`);
- same build type, compiler, CMake options and backend;
- same input JSON, matrices, flags and repetitions;
- same thread count and binding for OpenMP (`OMP_NUM_THREADS`,
  `OMP_PROC_BIND`, `OMP_PLACES`), same GPU.

Build each version in its own build directory, run both with identical
commands, then compare:

```sh
python3 benchmark/tools/compare.py baseline.json new.json --output markdown
```

`benchmark/tools/compare.py` prints time, storage and iteration ratios per case;
`--outliers` lists cases deviating more than `--outlier-threshold` percent
(default 10). It needs `pandas`, `tabulate` and `frozendict`. Report the
machine, configuration and commands alongside the numbers, and rerun before
calling a difference under a few percent real.
