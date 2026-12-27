Installation Instructions                      {#install_ginkgo}
-------------------------------------

Ginkgo is configured, built and installed with CMake. This page first lists
what the core library needs and how to build and install it, then describes
each backend with its own requirements and options, and finally the optional
third-party packages.

* [Requirements](#requirements)
* [Building](#building)
* [Backends](#backends): [OpenMP](#openmp), [CUDA](#cuda), [HIP](#hip),
  [SYCL](#sycl), [MPI](#mpi)
* [Third-party libraries and packages](#third-party-libraries-and-packages)
* [Installing Ginkgo](#installing-ginkgo)

### Requirements

The requirements below are for the core library. Each backend adds its own,
listed in its section under [Backends](#backends).

#### Linux and macOS

*   _cmake 3.22+_
*   C++17 compliant compiler, one of:
    *   _gcc 9+_
    *   _clang 8+_
    *   _Apple Clang_ from the newest Xcode is tested. Earlier versions might also work.
    *   _NVHPC Compiler 24.1+_
*   _libstdc++ 9+_ (the C++ standard library of gcc 9+), if the compiler uses it.
    On Linux, clang and NVHPC use the libstdc++ of an installed gcc.

#### Windows

*   _cmake 3.22+_
*   C++17 compliant 64-bit compiler:
    *   _MinGW : gcc 9+_
    *   _Microsoft Visual Studio : VS 2022+_

#### Development tools

If you want to contribute code to Ginkgo, you will also need the following:

*   _pre-commit_, which downloads _clang-format 14_ for the formatting hook
*   _clang-tidy_ (optional, when setting the flag `-DGINKGO_WITH_CLANG_TIDY=ON`)
*   _iwyu_ (Include What You Use, optional, when setting the flag `-DGINKGO_WITH_IWYU=ON`)

### Building

Use the standard CMake build procedure from the Ginkgo source directory:

```sh
cmake -B build [OPTIONS] .
cmake --build build
```

Replace `[OPTIONS]` with the CMake options for your build, described below. The
backends found on the system are enabled automatically, see
[Backends](#backends).

For multi-config generators such as Microsoft Visual Studio, the build type is
chosen when building: `cmake --build build --config <build_type>`, where
`<build_type>` is one of `Debug`, `Release`, `RelWithDebInfo` and `MinSizeRel`.

Ginkgo is known to work with the `Unix Makefiles`, `Ninja`, `MinGW Makefiles`
and `Visual Studio` generators. Other CMake generators are untested.

#### General options

*   `-DCMAKE_BUILD_TYPE=type` specifies which configuration will be used for
    this build of Ginkgo. The default is `Release`. Supported values are CMake's
    standard build types such as `Debug` and `Release` and the Ginkgo specific
    `COVERAGE`, `ASAN` (AddressSanitizer), `LSAN` (LeakSanitizer), `TSAN`
    (ThreadSanitizer) and `UBSAN` (undefined behavior sanitizer) types.
*   `-DBUILD_SHARED_LIBS={ON, OFF}` builds Ginkgo as shared libraries (`ON`)
    or as static libraries (`OFF`), default is `ON`.
*   `-DCMAKE_INSTALL_PREFIX=path` sets the installation path, see
    [Installing Ginkgo](#installing-ginkgo). The default value is usually
    something like `/usr/local`.
*   `-DGINKGO_BUILD_REFERENCE={ON, OFF}` builds the reference implementations of
    the kernels, useful for testing, default is `ON`.
*   `-DGINKGO_COMPONENTS="solver;log"` builds only the given components and those
    they depend on, default is `all`. See `cmake/components.cmake` for the
    components and their dependencies. Tests that need other components are
    skipped. `ctest -L component_solver` runs the tests of one component, the
    target `ginkgo_tests_solver` builds them.
*   `-DGINKGO_BUILD_TESTS={ON, OFF}` builds Ginkgo's tests
    (will download googletest), default is `ON`.
*   `-DGINKGO_FAST_TESTS={ON, OFF}` reduces the input sizes for a few slow tests
    to speed them up, default is `OFF`.
*   `-DGINKGO_BUILD_EXAMPLES={ON, OFF}` builds Ginkgo's examples, default is `ON`.
*   `-DGINKGO_BUILD_EXTLIB_EXAMPLE={ON, OFF}` builds the interfacing example
    with deal.II, default is `OFF`.
*   `-DGINKGO_BUILD_BENCHMARKS={ON, OFF}` builds Ginkgo's benchmarks
    (will download gflags and nlohmann-json), default is `ON`.
*   `-DGINKGO_MIXED_PRECISION={ON, OFF}` compiles true mixed-precision kernels
    instead of converting data on the fly, default is `OFF`.
    Enabling this flag increases the library size, but improves performance of
    mixed-precision kernels.
*   `-DGINKGO_ENABLE_HALF={ON, OFF}` enables half precision support in Ginkgo,
    default is `ON`. It is `OFF` when the compiler is MSVC or MSYS2 system.
*   `-DGINKGO_ENABLE_BFLOAT16={ON, OFF}` enables bfloat16 precision support in
    Ginkgo, default is `ON`. It is `OFF` when the compiler is MSVC or MSYS2 system.
*   `-DGINKGO_VERBOSE_LEVEL=integer` sets the verbosity of Ginkgo.
    * `0` disables all output in the main libraries,
    * `1` enables a few important messages related to unexpected behavior (default).

#### Documentation options

*   `-DGINKGO_BUILD_DOC={ON, OFF}` creates an HTML version of Ginkgo's documentation
    from inline comments in the code. The default is `OFF`.
*   `-DGINKGO_DOC_GENERATE_EXAMPLES={ON, OFF}` generates the documentation of examples
    in Ginkgo. The default is `ON`.
*   `-DGINKGO_DOC_GENERATE_PDF={ON, OFF}` generates a PDF version of Ginkgo's
    documentation from inline comments in the code. The default is `OFF`.
*   `-DGINKGO_DOC_GENERATE_DEV={ON, OFF}` generates the developer version of
    Ginkgo's documentation. The default is `OFF`.

#### Development options

*   `-DGINKGO_DEVEL_TOOLS={ON, OFF}` installs Ginkgo's git hooks with
    `pre-commit install` and adds a `format` target that runs them, default is
    `OFF`. Configuring fails if `pre-commit` is not found.
*   `-DGINKGO_WITH_CLANG_TIDY={ON, OFF}` makes Ginkgo call `clang-tidy` to find
    programming issues. The path can be manually controlled with the CMake
    variable `-DGINKGO_CLANG_TIDY_PATH=<path>`. The default is `OFF`.
*   `-DGINKGO_WITH_IWYU={ON, OFF}` makes Ginkgo call `iwyu` to find include
    issues. The path can be manually controlled with the CMake variable
    `-DGINKGO_IWYU_PATH=<path>`. The default is `OFF`.
*   `-DGINKGO_CHECK_CIRCULAR_DEPS={ON, OFF}` enables compile-time checks for
    circular dependencies between different Ginkgo libraries and self-sufficient
    headers. Should only be used for development purposes. The default is `OFF`.

For example, to build everything in debug mode for development, use:

```sh
cmake -B Debug -DCMAKE_BUILD_TYPE=Debug -DGINKGO_DEVEL_TOOLS=ON \
    -DGINKGO_BUILD_TESTS=ON -DGINKGO_BUILD_REFERENCE=ON -DGINKGO_BUILD_OMP=ON \
    -DGINKGO_BUILD_CUDA=ON -DGINKGO_BUILD_HIP=ON .
cmake --build Debug
```

#### Building on Windows

Depending on the configuration settings, some manual work might be required:

* Debug builds: when you encounter the error message
  `ld: error: export ordinal too large`, add the compilation flag `-O1`
  by adding `-DCMAKE_CXX_FLAGS=-O1` to the CMake invocation.
* _MinGW_: if you encounter the error
  `cc1plus.exe: out of memory allocating 65536 bytes`, follow the workaround in
  this
  [reference](https://www.intel.com/content/www/us/en/programmable/support/support-resources/knowledge-base/embedded/2016/cc1plus-exe--out-of-memory-allocating-65536-bytes.html),
  or try to compile Ginkgo again.

### Backends

The reference backend is always available (see `GINKGO_BUILD_REFERENCE` above).
Each of the other backends is enabled automatically when CMake finds what it
needs, and its `GINKGO_BUILD_<BACKEND>` option overrides that: `ON` makes the
configuration fail if the requirements are missing, `OFF` skips the backend.

#### OpenMP

The OpenMP backend runs optimized kernels on multicore CPUs.

Requirements:

* a compiler with OpenMP 3.1+ support
* Apple Clang does not ship an OpenMP runtime: install `libomp` (for example
  with Homebrew) and add its location to `CMAKE_PREFIX_PATH`, e.g.
  `-DCMAKE_PREFIX_PATH=/opt/homebrew/opt/libomp`
* on Windows, the OpenMP backend needs _MinGW_

Options:

*   `-DGINKGO_BUILD_OMP={ON, OFF}` builds optimized OpenMP versions of the kernels,
    default is `ON` if the selected C++ compiler supports OpenMP, `OFF` otherwise.

#### CUDA

The CUDA backend runs optimized kernels on NVIDIA GPUs.

Requirements:

*   _CUDA 12.2+_ or _NVHPC Package 24.1+_
*   any host compiler restrictions your version of CUDA may impose also apply
    here. For the newest CUDA version, this information can be found in the
    CUDA installation guide for
    [Linux](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/index.html),
    [Mac OS X](https://docs.nvidia.com/cuda/cuda-installation-guide-mac-os-x/index.html)
    or [Windows](https://docs.nvidia.com/cuda/cuda-installation-guide-microsoft-windows/index.html)
*   on Windows, _Microsoft Visual Studio_ as the host compiler

Options:

*   `-DGINKGO_BUILD_CUDA={ON, OFF}` builds optimized CUDA versions of the kernels
    (requires CUDA), default is `ON` if a CUDA compiler could be detected,
    `OFF` otherwise.
*   `-DGINKGO_CUDA_ARCHITECTURES=<list>` where `<list>` is a semicolon (`;`) separated
    list of architectures. Supported values are:

    *   `Auto`, `All`
    *   GPU generation names such as `Volta`, `Turing`, `Ampere`, `Ada` and `Hopper`
    *   `CODE`, `CODE(COMPUTE)`, `(COMPUTE)`

    `Auto` will automatically detect the present CUDA-enabled GPU architectures
    in the system, and `All` adds all architectures the compiler supports. A
    generation name adds flags for all architectures of that NVIDIA GPU
    generation. `COMPUTE` and `CODE` are placeholders that should be replaced
    with compute and code numbers (e.g. for `compute_70` and `sm_70`, `COMPUTE`
    and `CODE` should be replaced with `70`). Default is `Auto`. For a more
    detailed explanation of this option see the
    [`ARCHITECTURES` specification list](https://github.com/ginkgo-project/CudaArchitectureSelector/blob/master/CudaArchitectureSelector.cmake#L58)
    section in the documentation of the CudaArchitectureSelector CMake module.
    If `CMAKE_CUDA_ARCHITECTURES` (or the `CUDAARCHS` environment variable) is
    set, it is used instead.
*   `-DCMAKE_CUDA_HOST_COMPILER=path` instructs the build system to explicitly
    set CUDA's host compiler to the path given as argument. By default, CUDA
    uses its toolchain's host compiler. Setting this option may help if you're
    experiencing linking errors due to ABI incompatibilities.
*   `-DGINKGO_JACOBI_FULL_OPTIMIZATIONS={ON, OFF}` uses all the optimizations
    for the CUDA Jacobi algorithm. `OFF` by default. Setting this option to `ON`
    may lead to very slow compile time (>20 minutes) for the
    `jacobi_generate_kernels.cu` file and high memory usage.

With MSVC, CUDA's C++ libraries advise using the standard conforming
preprocessor, which you can enable with
`-DCMAKE_CUDA_FLAGS="-Xcompiler /Zc:preprocessor"`.

If [cuDSS](https://developer.nvidia.com/cudss) 1.0 or newer is found, Ginkgo
also builds the `Ginkgo::ginkgo_cudss` extension library with its direct solver.

#### HIP

The [HIP](https://github.com/ROCm-Developer-Tools/HIP) backend runs optimized
kernels on AMD GPUs. For NVIDIA GPUs, use the [CUDA](#cuda) backend.

Requirements:

* _ROCm 6.2.0+_
* the HIP, hipBLAS, hipSPARSE, hip/rocRAND and rocThrust packages compiled with
  the ROCm backend
* if the hipFFT package is available, it is used to implement the FFT LinOps.

Ginkgo uses CMake's HIP language support to find the HIP compiler. If it is
not found automatically, or to choose a specific one, set it with
`-DCMAKE_HIP_COMPILER=<path>` (for ROCm, `<rocm>/llvm/bin/clang++`) or the
`HIPCXX` environment variable. If ROCm is not installed in `/opt/rocm`, add its
location to `CMAKE_PREFIX_PATH` so that the ROCm libraries are found, and set
the `ROCM_PATH` environment variable to it.

Options:

*   `-DGINKGO_BUILD_HIP={ON, OFF}` builds optimized HIP versions of the kernels
    (requires HIP), default is `ON` if a HIP compiler could be detected,
    `OFF` otherwise.
*   `-DCMAKE_HIP_ARCHITECTURES="gpuarch1;gpuarch2"` the AMDGPU targets to be
    passed to the compiler, e.g. `gfx90a;gfx942`. If empty, the compiler
    chooses based on the available GPUs.
*   `-DGINKGO_HIP_AMD_UNSAFE_ATOMIC={ON, OFF}` lets the compiler use unsafe
    floating point atomics on AMD GPUs, default is `ON`. Ginkgo allocates with
    `hipMalloc`, which uses coarse-grained memory; turn this option off if
    Ginkgo works on fine-grained memory.

#### SYCL

The SYCL backend runs optimized kernels on Intel GPUs and other SYCL enabled
hardware.

Requirements:

* _oneAPI 2024.2.1+_
* `icpx` or `dpcpp` set as the `CMAKE_CXX_COMPILER`
* the oneMKL and oneDPL oneAPI packages

Options:

*   `-DGINKGO_BUILD_SYCL={ON, OFF}` builds optimized SYCL versions of the
    kernels. The default is `ON` if `CMAKE_CXX_COMPILER` is a SYCL compiler,
    `OFF` otherwise.
*   `-DGINKGO_DPCPP_SINGLE_MODE={ON, OFF}` does not compile the double precision
    kernels of the SYCL backend. The default is `OFF`.

Due to some differences in IEEE 754 floating point number handling in the
Intel SYCL compilers, Ginkgo tests may fail unless compiled with
`-DCMAKE_CXX_FLAGS=-ffp-model=precise`.

#### MPI

The MPI module provides Ginkgo's distributed data structures and solvers.

Requirements:

* MPI 3.1+, ideally GPU-aware for best performance

Options:

*   `-DGINKGO_BUILD_MPI={ON, OFF}` builds the MPI module, default is `ON` if an
    MPI 3.1+ installation could be detected, `OFF` otherwise.
*   `-DGINKGO_FORCE_GPU_AWARE_MPI={ON, OFF}` tells Ginkgo that the MPI library
    is GPU-aware, so that GPU data is passed to MPI directly. Ginkgo does not
    detect this itself: with the default `OFF`, GPU data is copied to the host
    for communication. With `ON` and an MPI library that is not GPU-aware,
    communication fails.

OpenMPI 4.0.x has bugs that force Ginkgo to use slower communication in its
distributed matrix; CMake warns about this, and a newer OpenMPI avoids it.

### Third-party libraries and packages

Ginkgo relies on third party packages in different cases. These third party
packages can be turned off by disabling the relevant options.

+ GINKGO_BUILD_TESTS=ON: Our tests are implemented with [Google
  Test](https://github.com/google/googletest);
+ GINKGO_BUILD_BENCHMARKS=ON: For argument management we use
  [gflags](https://github.com/gflags/gflags) and for JSON parsing we use
  [nlohmann-json](https://github.com/nlohmann/json);
+ GINKGO_BUILD_EXAMPLES=ON:
  [OpenCV](https://opencv.org/) is required for some examples, they are disabled when OpenCV is not available.
+ GINKGO_BUILD_DOC=ON:
  [doxygen](https://www.doxygen.nl/) is required to build the documentation and
  additionally [graphviz](https://graphviz.org/) is required to build the class hierarchy graphs.
+ GINKGO_BUILD_UMPIRE=ON: [Umpire](https://github.com/LLNL/Umpire)-backed
  memory allocators, see below.
+ [METIS](http://glaros.dtc.umn.edu/gkhome/metis/metis/overview) is required
  when using the `NestedDissection` reordering functionality.
  If METIS is not found, the functionality is disabled.
+ [PAPI](https://icl.utk.edu/papi/) (>= 7.0.1, with the SDE component) is required when using the `Papi` logger.
  If PAPI is not found, the functionality is disabled.

Ginkgo attempts to use pre-installed versions of these package if they match
version requirements using `find_package`. Otherwise, the configuration step
will download the files for each of the packages `GTest`, `gflags`, and
`nlohmann-json` and build them internally.

| Package | Needed with | Pre-installed version | Downloaded version |
|---|---|---|---|
| GTest | `GINKGO_BUILD_TESTS` | 1.12.0+ | 1.17.0 |
| gflags | `GINKGO_BUILD_BENCHMARKS` | 2.2.2+ | commit `1ad091e` (shortly before 2.3.0) |
| nlohmann-json | `GINKGO_BUILD_TESTS`, `GINKGO_BUILD_BENCHMARKS` or `GINKGO_BUILD_EXAMPLES` | 3.9.1+ | 3.12.0 |

Note that, if the external packages were not installed to the default location,
the CMake option `-DCMAKE_PREFIX_PATH=<path-list>` needs to be set to the
semicolon (`;`) separated list of install paths of these external packages. For
more Information, see the [CMake documentation for
CMAKE_PREFIX_PATH](https://cmake.org/cmake/help/latest/variable/CMAKE_PREFIX_PATH.html)
for details.

`-DGINKGO_BUILD_UMPIRE={ON, OFF}` enables [Umpire](https://github.com/LLNL/Umpire)-backed
memory allocators, default is `OFF`. Requires CMake >= 3.23, `BUILD_SHARED_LIBS=ON` and a
compiler for Umpire's headers (C++20 for Umpire 2026.07+, C++17 for 2025.09 to 2025.12).
Ginkgo uses an Umpire target from a parent project, otherwise an installation of 2025.09 or
newer (point `-DCMAKE_PREFIX_PATH` or `-Dumpire_DIR` at it); it does not fetch Umpire. To
share pools with an application, build Ginkgo against that application's Umpire.

### Installing Ginkgo

To install Ginkgo into the folder set by `CMAKE_INSTALL_PREFIX`, run

```sh
cmake --install build
```

If the installation prefix is not writable for your user, e.g. when installing
Ginkgo system-wide, it might be necessary to prefix the call with `sudo`.

The following options control the installation:

*   `GINKGO_INSTALL_RPATH` allows setting any RPATH information when installing
    the Ginkgo libraries. If this is `OFF`, the behavior is the same as if all
    other RPATH flags are set to `OFF` as well. The default is `ON`.
*   `GINKGO_INSTALL_RPATH_ORIGIN` adds $ORIGIN (Linux) or @loader_path (MacOS)
    to the installation RPATH. The default is `ON`.
*   `GINKGO_INSTALL_RPATH_DEPENDENCIES` adds the dependencies to the
    installation RPATH, binding the installed Ginkgo shared libraries to the
    path of its dependencies. The default is `OFF`.
*   `-DCMAKE_EXPORT_PACKAGE_REGISTRY={ON,OFF}` if set to `ON` the build directory will
    be stored in the current user's CMake package registry.

After the installation, CMake can find Ginkgo with `find_package(Ginkgo)`.
`find_package(Ginkgo COMPONENTS solver)` also checks that the installation
contains the given components. `Ginkgo::ginkgo` links all installed components,
`Ginkgo::solver` only one component and its dependencies. The config registry is
only part of `Ginkgo::ginkgo`.
An example can be found in the [`test_install`](test/test_install/CMakeLists.txt).
