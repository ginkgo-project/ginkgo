Running the benchmarks                         {#benchmarking_ginkgo}
----------------------

In addition to the unit tests designed to verify correctness, Ginkgo also
includes an extensive benchmark suite for checking its performance on all Ginkgo
supported systems. The purpose of Ginkgo's benchmarking suite is to allow easy
and complete reproduction of Ginkgo's performance, and to facilitate performance
debugging as well. The [benchmark dashboard](https://cb.gko-project.org) shows
the results of regular benchmark runs of the `develop` branch, which can be
used for performance comparison, see
[Analyzing the results](#5-analyzing-the-results).

The benchmarks are built by default (`-DGINKGO_BUILD_BENCHMARKS=ON`). In
addition, the [`ssget` command-line utility](https://github.com/ginkgo-project/ssget)
can be installed on the system to load matrices. The purpose of this file is to
explain in detail the capacities of this benchmarking suite as well as how to
properly setup everything.

There are two ways to benchmark Ginkgo. When compiling the benchmark suite,
executables are generated for collecting matrix statistics, running
sparse-matrix vector product, solvers (possibly distributed) benchmarks. Thus,
one can run the needed executable for benchmarking
[**manually**](#3-running-benchmarks-manually). Another way to run (almost)
[**all benchmarks**](#4-benchmarking-with-run_all_benchmarkssh)
is through the convenience script `run_all_benchmarks.sh`, but not all features
are exposed through this tool!

Here is a short description of the content of this file:
1. [Ginkgo setup and best practice guidelines](#1-ginkgo-setup-and-best-practice-guidelines)
2. [Using ssget to fetch the matrices](#2-using-ssget-to-fetch-the-matrices)
3. [Running benchmarks manually](#3-running-benchmarks-manually)
4. [Benchmarking with `run_all_benchmarks.sh`](#4-benchmarking-with-run_all_benchmarkssh)
5. [Analyzing the results](#5-analyzing-the-results)
6. [Detailed performance analysis and debugging](#6-detailed-performance-analysis-and-debugging)
7. [Available benchmark options](#7-available-benchmark-options)


### 1: Ginkgo setup and best practice guidelines

Before benchmarking Ginkgo, make sure that you follow the general guidelines in
order to ensure best performance.

1. The code should be compiled in `Release` mode.
2. Make sure the machine has no competing jobs. On a Linux machine multiple
   commands can be used, `last` shows the currently opened sessions, `top` or
   `htop` allows to show the current machine load, and if considering using
   specific GPUs, `nvidia-smi` or `rocm-smi` can be used to check their load.
3. By default, Ginkgo's benchmarks do two warm-up runs (`--warmup`) and
   average every result over 10 runs (`--repetitions`). The solver benchmark
   runs only once by default, as solvers usually take long.
   `--repetitions=auto` picks the number of runs from the runtime of the
   operation instead.

In addition, the following specific options can be considered:
1. When specifically using the adaptive block jacobi preconditioner, enable
   the `GINKGO_JACOBI_FULL_OPTIMIZATIONS` CMake flag. Be careful that this will
   use much more memory and time for the compilation due to compiler performance
   issues with register optimizations, in particular.
2. To measure only Ginkgo's overhead, the solver and preconditioner benchmarks
   can use the special `overhead` solver or preconditioner, which runs the
   library logic on dummy data without doing any computation
   (`--solvers=overhead` or `--preconditioners=overhead`).
3. `GINKGO_BENCHMARK_ENABLE_TUNING` exposes tuning variables of some kernels to
   the benchmarks. It disables the tests and examples, and specific use cases
   may need code changes.


### 2: Using ssget to fetch the matrices

To benchmark `ginkgo`, matrices need to be provided as input in the `Matrix
Market` format. A convenient way is to run benchmark with the [SuiteSparse
matrix collection](https://sparse.tamu.edu/). A helper tool, the [`ssget`
command-line utility](https://github.com/ginkgo-project/ssget) can be used to
facilitate downloading and extracting matrices from the suitesparse collection.
When running the benchmarks with the helper script `run_all_benchmarks.sh` (or
the `benchmark` target), the `ssget` tool is required.

To install `ssget`, access the repository and copy the file `ssget` into a
directory present in your `PATH` variable as per the tool's `README.md`
instructions. The tool can be installed either in a global system path or a
local directory such as `$HOME/.local/bin`. After installing the tool, it is
important to review the `ssget` script and configure as needed the variable
`ARCHIVE_LOCATION`. This is where the matrices will be stored into.
You can also use this script without installing it.

The Ginkgo benchmark can be set to run on only a portion of the SuiteSparse
matrix collection as we will see in the following section. Please note that the
entire collection requires roughly 100GB of disk storage in its compressed
format, and roughly 25GB of additional disk space for intermediate data (such us
uncompressing the archive). Additionally, the benchmark runs usually take a long
time and will stress the system.

Before proceeding, it can be useful in order to save time to download the
matrices as preparation. This can be done by using the `ssget -f -i i` command
where `i` is the ID of the matrix to be downloaded. The IDs start at 1. The
following loop allows to download the full SuiteSparse matrix collection:

```bash
for i in $(seq 1 $(ssget -n)); do
    ssget -f -i ${i}
done
```

Note that `ssget` can also be used to query properties of the matrix and filter
the matrices which are downloaded. For example, the following will download only
positive definite matrices with less than 500M non zero elements and 10M
columns. Please refer to the [`ssget`
documentation](https://github.com/ginkgo-project/ssget/blob/master/README.md)
for more information.

```bash
for i in $(seq 1 $(ssget -n)); do
    posdef=$(ssget -p posdef -i ${i})
    cols=$(ssget -p cols -i ${i})
    nnz=$(ssget -p nonzeros -i ${i})
    if [ "$posdef" -eq 1 -a "$cols" -lt 10000000 -a "$nnz" -lt 500000000 ]; then
        ssget -f -i ${i}
    fi
done
```

For extracting the matrices, `ssget -e -i ${i}` can be used. It downloads the
matrix first if needed and prints the path of the extracted file.

### 3: Running benchmarks manually

As mentioned above, one way to run benchmarks is through the executable of
a certain needed type of benchmarking.

When compiling Ginkgo with the benchmarks, a suite of executables will be
generated in `${ginkgo_build_dir}/benchmark`, depending on the CMake
configuration. These executables are the backbone of the benchmarking suite.
Note that all of these executables describe the available options and the
required input format when running them with the `--help` option. All
executables have multiple variants depending on the precision: by default
`double` precision is used for the values, and the variants with the suffixes
`_single`, `_dcomplex` and `_scomplex` use `float`, `std::complex<double>` and
`std::complex<float>` instead. Here is the list of the available benchmarks:

+ `blas/blas`: supports benchmarking many of Ginkgo's BLAS operations: dot
    products, axpy, copy, etc.
+ `conversion/conversion`: conversion between matrix formats.
+ `matrix_generator/matrix_generator`: mostly allows generating block diagonal
    matrices (to benchmark the block-jacobi preconditioner).
+ `matrix_statistics/matrix_statistics`: computes size and other matrix
    statistics (such as variance, load imbalance, ...).
+ `preconditioner/preconditioner`: benchmarks most Ginkgo preconditioner.
+ `solver/solver`: benchmark most of Ginkgo's solvers in a non distributed
    setting.
+ `sparse_blas/sparse_blas`: benchmarks Sparse BLAS operations, such as SpGEMM,
    SpGEAM, transpose.
+ `spmv/spmv`: benchmarks Ginkgo's matrix formats (Sparse-Matrix Vector
    product).


Optionally when compiling with MPI support:
+ `blas/distributed/multi_vector_distributed`: measures BLAS performance on
    distributed multi-vectors.
+ `preconditioner/distributed/preconditioner_distributed`: distributed
    preconditioner benchmarks.
+ `solver/distributed/solver_distributed`: distributed solver benchmarks.
+ `sparse_blas/distributed/sparse_blas_distributed`: distributed Sparse BLAS
    operations.
+ `spmv/distributed/spmv_distributed`: distributed matrix Sparse-Matrix Vector
    (SpMV) product benchmark.

The `tools` directory has a few helpers: `tools/matrix` applies operations such
as taking the lower triangle or symmetrizing to a matrix, `tools/mtx_to_binary`
converts a Matrix Market file into Ginkgo's binary format, and
`benchmark/tools/compare.py` in the source directory compares the results of two
benchmark runs.


All benchmarks require input data as in a `JSON` format. The json file has to
consist of exactly one array, and within that array the test cases are defined.
The exact syntax can change between executables, the `--help` option will
explain the necessary `JSON` input format. For example for the `spmv` benchmark
case, and many other benchmarks, each test case either names a matrix file or
a stencil matrix to generate (`5pt`, `7pt`, `9pt` or `27pt` with the given
size):

```
[
  {"filename": "path/to/your/matrix.mtx"},
  {"size": 100, "stencil": "7pt"}
]
```

The matrix files can be in Matrix Market or Ginkgo's binary format. For a
single matrix, `--input_matrix=path/to/your/matrix.mtx` can be used instead of
a JSON input.

Some benchmarks require some extra fields. For example, the **solver
benchmarks** require the field `"optimal": {"spmv": "matrix format (such as
csr)"}`. This is automatically populated when running the `spmv` benchmark
which finds the optimal (fastest) format among all requested formats. The
solver benchmarks also read an optional `"rhs"` field with the path of the
right-hand side. Without it, the right-hand side is generated as set by the
`--rhs_generation` flag.

After writing the necessary data in a JSON file, the benchmark can be called by
passing in the input via stdin, or with the `--input` flag:

```
./solver < input.json
./solver --input input.json
```

The output of our benchmarks is again JSON, and it is printed to stdout, while
our status messages are printed to stderr. So, the output can be stored with

```
./solver < input.json > output.json
```

Note that in most cases, the JSON output by our benchmarks is compatible with
other benchmarks, therefore it is possible to first call the `spmv` benchmark,
use the resulting output JSON as input to the `solver` benchmark, and finally
use the resulting solver JSON output as input to the `preconditioner` benchmark.


### 4: Benchmarking with `run_all_benchmarks.sh`

The script `run_all_benchmarks.sh` runs the benchmarks on the SuiteSparse
collection or on generated matrices. CMake copies it to
`${ginkgo_build_dir}/benchmark`, and it has to be run from there, as it calls
the benchmark executables through relative paths:

```bash
cd ${ginkgo_build_dir}/benchmark
VARIABLE="value" ... bash run_all_benchmarks.sh
```

The `benchmark` target (`make benchmark`, `ninja benchmark` or
`cmake --build . --target benchmark`) runs the script in the same way, but
discards its output. The behavior of the suite can be modified using
environment variables. Assuming the `bash` shell is used, these can either be
specified via the `export` command to persist between multiple runs:

```bash
export VARIABLE="value"
...
bash run_all_benchmarks.sh
```

or specified on the fly, on the same line as the command. With the Makefile
generator, `make benchmark VARIABLE="value" ...` also works, since `make` passes
its variables to the commands it runs as environment variables.

A combination of the above approaches is also possible (e.g. it may be useful to
`export` the `SYSTEM_NAME` variable, and specify the others at every benchmark
run).

The benchmark suite can take a number of configuration parameters. Benchmarks
can be run only for `sparse matrix vector products (spmv)`, for full solvers
(with or without preconditioners), or for preconditioners only when supported.
The benchmark suite also allows to target a sub-part of the SuiteSparse matrix
collection. For details, see the
[available benchmark options](#7-available-benchmark-options).
Here are the most important options:
* `BENCHMARK={spmv, conversions, solver, preconditioner}` - allows to select
    the type of benchmark to be run.
* `EXECUTOR={reference,cuda,hip,omp,dpcpp}` - select the executor and platform
    the benchmarks should be run on.
* `SYSTEM_NAME=<name>` - a name which will be used to designate this platform
    (e.g. GH200, MI300A, ...).
* `SEGMENTS=<N>` - Split the benchmarked matrix space into `<N>` segments. If
    specified, `SEGMENT_ID` also has to be set.
* `SEGMENT_ID=<I>` - used in combination with the `SEGMENTS` variable. `<I>`
    should be an integer between 1 and `<N>`, the number of `SEGMENTS`. If
    specified, only the `<I>`-th segment of the benchmark suite will be run.
* `BENCHMARK_PRECISION` - defines the precision the benchmarks are run in.
    Supported values are: "double" (default), "single", "dcomplex" and "scomplex"
* `MATRIX_LIST_FILE=/path/to/matrix_list.file` - allows to list SuiteSparse
    matrix id or name to benchmark. As an example, a matrix list file containing
    the following will ensure that benchmarks are ran for only those three
    matrices:

    ```
    1903
    Freescale/circuit5M
    thermal2
    ```

### 5: Analyzing the results

The previous experiments generated json files for each matrices, each containing
timing, iteration count, achieved precision, ... depending on the type of
benchmark run. These files are available in the directory
`${ginkgo_build_dir}/benchmark/results/`. These files can be analyzed and
processed through any tool (e.g. python). `benchmark/tools/compare.py` compares
two sets of results and prints the ratios as JSON, CSV or Markdown.

The [benchmark dashboard](https://cb.gko-project.org) shows how Ginkgo's
performance changes between the commits of the `develop` branch. Twice a week
(once a week for the distributed benchmarks),
`.github/workflows/benchmark.yml` runs the benchmarks of
`.gitlab/cscs-benchmark.yml` on the newest `develop` commit on the CSCS
machines Daint (NVIDIA GH200) and Beverin (AMD MI300A). The dashboard has
pages for basic operations, solvers, preconditioners, distributed runs and
individual kernels, each showing the history of the results over the commits,
and a page describing the machines. The
[cb-dashboard](https://github.com/ginkgo-project/cb-dashboard) repository has
the scripts that run these benchmarks, the committed results and the code of
the page.

### 6: Detailed performance analysis and debugging

Detailed performance analysis can be run by passing the environment variable
`DETAILED=1` to the benchmarking script. This detailed run is available for
solvers and allows to log the internal residual after every iteration as well as
log the time taken by all operations. These features are also available in the
`performance-debugging` example which can be used instead and modified as needed
to analyze Ginkgo's performance.

These features are implemented thanks to the loggers located in the file
`${ginkgo_src_dir}/benchmark/utils/loggers.hpp`. Ginkgo possesses hooks at all
important code location points which can be inspected thanks to the logger. In
this fashion, it is easy to use these loggers also for tracking memory
allocation sizes and other important library aspects.

To analyze a benchmark with an external profiler, run the benchmark executable
with `--profile`. This runs every operation once without warm-up and annotates
Ginkgo's operations for the profiler of the executor (NVTX for CUDA, ROCTX for
HIP). `--profiler_hook` selects the annotations explicitly, one of `nvtx`,
`roctx`, `vtune`, `tau` or `debug`.

### 7: Available benchmark options

There are a set amount of options available for benchmarking. Most important
options can be configured through the benchmarking script itself thanks to
environment variables. Otherwise, some specific options are not available
through the benchmarking scripts but can be directly configured when running the
benchmarking program itself. For a list of all options, run for example
`${ginkgo_build_dir}/benchmark/solver/solver --help`. Note that the executables
default to `--detailed=true`, while the script turns detailed runs off unless
`DETAILED=1` is set.

The supported environment variables are described in the following list:
* `BENCHMARK={spmv, conversions, solver, preconditioner}` - allows to select
    the type of benchmark to be run. Default is `spmv`.
    *   `spmv` - Runs the sparse matrix-vector product benchmarks on the
                 SuiteSparse collection.
    *   `conversions` - Runs the `spmv` benchmarks and then the benchmarks of
                 the conversions between the formats in `FORMATS` on the
                 SuiteSparse collection.
    *   `solver` - Runs the solver benchmarks on the square matrices of the
                 SuiteSparse collection. The matrix format is determined by
                 running the `spmv` benchmarks first, and using the fastest
                 format determined by that benchmark.
    *   `preconditioner` - Runs the block-Jacobi preconditioner on artificially
                 generated block-diagonal matrices, for all block sizes from 1
                 to 32 and several storage precisions.
* `EXECUTOR={reference,cuda,hip,omp,dpcpp}` - select the executor and platform
    the benchmarks should be run on. Default is `cuda`.
* `SYSTEM_NAME=<name>` - a name which will be used to designate this platform
    (e.g. GH200, MI300A, ...) and not overwrite previous results. Default is
    `unknown`.
* `SEGMENTS=<N>` - Split the benchmarked matrix space into `<N>` segments. If
    specified, `SEGMENT_ID` also has to be set. By default, the whole suite is
    run.
* `SEGMENT_ID=<I>` - used in combination with the `SEGMENTS` variable. `<I>`
    should be an integer between 1 and `<N>`, the number of `SEGMENTS`. If
    specified, only the `<I>`-th segment of the benchmark suite will be run.
* `MATRIX_LIST_FILE=/path/to/matrix_list.file` - allows to list SuiteSparse
    matrix id or name to benchmark. As an example, a matrix list file containing
    the following will ensure that benchmarks are run for only those three
    matrices:
    ```
    1903
    Freescale/circuit5M
    thermal2
    ```
* `BENCHMARK_PRECISION={double, single, dcomplex, scomplex}` - the value type
    of the benchmarks. Default is `double`.
* `DEVICE_ID` - the accelerator device ID to target for the benchmark. The
    default is `0`.
* `DRY_RUN={true, false}` - If set to `true`, prepares the benchmark runs
    (downloads and extracts the matrices and writes the input files in the
    result directory), but does not run the benchmarks themselves and keeps the
    extracted matrices. Default is `false`.
* `REPETITIONS=<number>` - the number of runs to average over, for all
    benchmarks except the solvers. Default is `10`.
* `SOLVER_REPETITIONS=<number>` - the number of runs to average over for the
    solvers. Default is `1`.
* `TIMER_OUTPUT={average, median, min, max}` - how the times of the runs are
    combined into the reported time. Default is `average`.
* `PRECONDS={none,jacobi,ic,ilu,paric,parict,parilu,parilut,ic-isai,ilu-isai,...,mg-pgm,mg-pmis,mg-uniform,sor,overhead}`
    the preconditioners to use in the `solver` benchmarks. Run
    `${ginkgo_build_dir}/benchmark/solver/solver --help` for a full list.
    The `mg-*` names are one V-cycle of AMG with the PGM, PMIS or uniform
    coarsening; their coarse solver is a CG with Jacobi running a fixed number
    of iterations. That number is the `--mg_coarse_iters` flag (default 20) of
    the `solver` and `preconditioner` binaries. This script does not forward
    it, so it always uses 20.
    Multiple options can be passed to this variable. Default is `none`.
* `FORMATS={csr,coo,ell,hybrid,sellp,hybridxx,cusparse_xx,hipsparse_xx,onemkl_xx}`
    the matrix formats to benchmark for the `spmv` phase of the benchmark. Run
    `${ginkgo_build_dir}/benchmark/spmv/spmv --help` for a full list. If needed,
    multiple options for hybrid with different optimization parameters are
    available. Depending on the libraries available at build time, vendor
    library formats (cuSPARSE with `cusparse_` prefix, hipSPARSE with
    `hipsparse_` prefix or oneMKL with `onemkl_` prefix) can be used as well.
    Multiple options can be passed. The default is `csr,coo,ell,hybrid,sellp`.
* `ELL_IMBALANCE_LIMIT=<number>` - the ELL formats are skipped for matrices
    whose storage overhead in ELL exceeds this factor. Default is `100`.
* `SOLVERS={bicgstab,bicg,cg,cgs,fcg,pipe_cg,gmres,cb_gmres_{keep,reduce1,reduce2,integer,ireduce1,ireduce2},idr,ir,minres,lower_trs,upper_trs,...}`
    - the solvers which should be benchmarked. Run
    `${ginkgo_build_dir}/benchmark/solver/solver --help` for a full list,
    which also includes direct solvers. Multiple options can be passed.
    The default is `bicgstab,cg,cgs,fcg,gmres,cb_gmres_reduce1,idr`. Note that
    `lower/upper_trs` by default don't use a preconditioner, as they are by
    default exact direct solvers.
* `SOLVERS_PRECISION=<precision>` - the minimal residual reduction before which
    the solver should stop. The default is `1e-6`.
* `SOLVERS_MAX_ITERATIONS=<number>` - the maximum number of iterations with which
    a solver should be run. The default is `10000`.
* `SOLVERS_WARMUP_MAX_ITERATIONS=<number>` - the maximum number of iterations
    of the warm-up runs of a solver. The default is `100`.
* `SOLVERS_RHS={1, random, sinus}` - whether to use a vector of all ones,
    random values or b = A * (s / |s|) with s(idx) = sin(idx) (for complex
    numbers, s(idx) = sin(2*idx) + i * sin(2*idx+1))
    as the right-hand side in solver benchmarks. Default is `1`.
* `SOLVERS_INITIAL_GUESS={rhs,0,random}` - the initial guess generation of the
    solvers. `rhs` uses the right-hand side, `0` uses a zero vector and `random`
    generates a random vector as the initial guess. Default is `rhs`.
* `DETAILED={0,1}` - selects whether detailed benchmarks should be run. This
    generally provides extra, verbose information at the cost of one or more
    extra benchmark runs. It can be either `0` (off) or `1` (on). Default is
    `0`.
* `GPU_TIMER={true, false}` - If set to `true`, use the gpu timer, which is
    valid for cuda/hip/dpcpp executor, to measure the timing. Default is
    `false`.
* `SOLVERS_JACOBI_MAX_BS` - sets the maximum block size for the Jacobi
    preconditioner (if used, otherwise, it does nothing) in the solvers
    benchmark. The default is '32'.
* `SOLVERS_GMRES_RESTART` - the maximum dimension of the Krylov space to use in
    GMRES. The default is `100`.
