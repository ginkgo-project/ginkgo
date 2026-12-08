  <p align="center"><img src="/assets/logo.png" alt="Ginkgo" width="60%" height="60%"></p>

<div align="center">

[![License](https://img.shields.io/github/license/ginkgo-project/ginkgo.svg)](./LICENSE)|[![c++ standard](https://img.shields.io/badge/c%2B%2B-17-blue.svg)](https://en.wikipedia.org/wiki/C%2B%2B#Standardization)|[![Documentation](https://img.shields.io/badge/Documentation-latest-blue.svg)](https://ginkgo-project.github.io/ginkgo-generated-documentation/doc/develop/)|[![DOI](https://joss.theoj.org/papers/10.21105/joss.02260/status.svg)](https://doi.org/10.21105/joss.02260)|[![OpenSSF Best Practices](https://www.bestpractices.dev/projects/8037/badge)](https://www.bestpractices.dev/projects/8037)|[![pyGinkgo](https://img.shields.io/pypi/v/pyginkgo.svg?label=pyGinkgo)](https://pypi.org/project/pyginkgo/)
|:-:|:-:|:-:|:-:|:-:|:-:|


[![Build status](https://gitlab.com/ginkgo-project/ginkgo-public-ci/badges/develop/pipeline.svg)](https://gitlab.com/ginkgo-project/ginkgo-public-ci/-/pipelines?page=1&scope=branches&ref=develop)|[![GitHub-CI](https://github.com/ginkgo-project/ginkgo/actions/workflows/ci.yml/badge.svg)](https://github.com/ginkgo-project/ginkgo/actions/workflows/ci.yml)|[![codecov](https://codecov.io/gh/ginkgo-project/ginkgo/branch/develop/graph/badge.svg)](https://codecov.io/gh/ginkgo-project/ginkgo)|[![Maintainability Rating](https://sonarcloud.io/api/project_badges/measure?project=ginkgo-project_ginkgo&metric=sqale_rating)](https://sonarcloud.io/dashboard?id=ginkgo-project_ginkgo)|[![Reliability Rating](https://sonarcloud.io/api/project_badges/measure?project=ginkgo-project_ginkgo&metric=reliability_rating)](https://sonarcloud.io/dashboard?id=ginkgo-project_ginkgo)|[![CDash dashboard](https://img.shields.io/badge/CDash-Access-blue.svg)](https://my.cdash.org/index.php?project=Ginkgo+Project)
|:-:|:-:|:-:|:-:|:-:|:-:|

</div>

Ginkgo is a high-performance numerical linear algebra library for many-core
systems, with a focus on solving sparse linear systems. It is written in C++17,
and the same code runs on CPUs and on NVIDIA, AMD and Intel GPUs.

---

**[What Ginkgo provides](#what-ginkgo-provides)** |
**[Architecture](#architecture)** |
**[Ginkgo in a few lines](#ginkgo-in-a-few-lines)** |
**[Getting started](#getting-started)** |
**[Getting help and contributing](#getting-help-and-contributing)**


# What Ginkgo provides

*   Sparse and dense matrix formats: CSR, COO, ELL, hybrid, SELL-P, block CSR and more
*   Iterative solvers (CG, BiCGSTAB, GMRES, IDR, MINRES, …) and sparse direct
    solvers (LU, Cholesky)
*   Preconditioners: (block-)Jacobi, Gauss-Seidel and SOR, incomplete
    factorizations, sparse approximate inverses, algebraic multigrid
*   Reorderings: RCM, AMD, nested dissection, MC64
*   Batched solvers and preconditioners for many small systems at once
*   Distributed matrices, vectors, solvers and preconditioners over MPI
*   Mixed and reduced precision, including half and bfloat16
*   Solver setup from JSON or YAML configuration files

# Architecture

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/readme_architecture_dark.svg">
    <img src="assets/readme_architecture_light.svg" width="960" alt="Ginkgo's architecture: a hardware-independent core of infrastructure and algorithms, and kernels optimized for each backend (Reference, OpenMP, CUDA, HIP, SYCL), chosen at run time">
  </picture>
</p>

# Ginkgo in a few lines

Read a matrix, build a CG solver with a Jacobi preconditioner, and solve:

```cpp
#include <fstream>

#include <ginkgo/ginkgo.hpp>

using Csr = gko::matrix::Csr<double, int>;
using Vec = gko::matrix::MultiVector<double>;
using Cg = gko::solver::Cg<double>;
using Jacobi = gko::preconditioner::Jacobi<double, int>;

auto exec = gko::CudaExecutor::create(0, gko::OmpExecutor::create());
auto A = gko::share(gko::read<Csr>(std::ifstream("A.mtx"), exec));
auto b = gko::read<Vec>(std::ifstream("b.mtx"), exec);
auto x = gko::read<Vec>(std::ifstream("x0.mtx"), exec);

auto solver = Cg::build()
                  .with_preconditioner(Jacobi::build())
                  .with_criteria(gko::stop::Iteration::build().with_max_iters(100u))
                  .on(exec)
                  ->generate(A);
solver->apply(b, x);
```

To run it on other hardware, change only the executor: `ReferenceExecutor`
(sequential CPU), `OmpExecutor` (multicore CPU), `CudaExecutor` (NVIDIA GPU),
`HipExecutor` (AMD GPU) or `DpcppExecutor` (Intel GPU). The
[`examples/`](examples) folder has complete programs, and the [online
documentation](https://ginkgo-project.github.io/ginkgo-generated-documentation/doc/develop/Examples.html)
explains them.

# Getting started

```sh
cmake -B build .
cmake --build build
cmake --install build
```

After installing, add Ginkgo to your CMake project with `find_package(Ginkgo)`
and link against the `Ginkgo::ginkgo` target, as
[`test_install`](test/test_install/CMakeLists.txt) does. [INSTALL.md](INSTALL.md)
lists the requirements and all build options, and [TESTING.md](TESTING.md) and
[BENCHMARKING.md](BENCHMARKING.md) cover the tests and the benchmarks, whose
results you can view in the [Ginkgo Performance
Explorer](https://ginkgo-project.github.io/gpe/). The
[documentation](https://ginkgo-project.github.io/ginkgo-generated-documentation/doc/develop/)
has tutorials and the API reference.

Ginkgo can also be used from Python through
[pyGinkgo](https://github.com/Helmholtz-AI-Energy/pyGinkgo)
(`pip install pyginkgo`), a separate project.

# Getting help and contributing

*   Questions: [GitHub discussions](https://github.com/ginkgo-project/ginkgo/discussions)
*   Bugs and feature requests: [create an issue](https://github.com/ginkgo-project/ginkgo/issues/new),
    or email [contact@gko-project.org](mailto:contact@gko-project.org)
*   Security issues: see the [security policy](SECURITY.md); do not open a public issue
*   Contributing: [CONTRIBUTING.md](CONTRIBUTING.md)
*   License: [3-clause BSD](LICENSE); bundled third-party software is covered in
    [ABOUT-LICENSING.md](ABOUT-LICENSING.md)
*   Citing: [CITING.md](CITING.md)
