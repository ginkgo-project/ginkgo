Testing Instructions                            {#testing_ginkgo}
-------------------------------------
### Building the tests

The tests are built by default, with `-DGINKGO_BUILD_TESTS=ON`. Two options
change how they are built:

*   `-DGINKGO_FAST_TESTS=ON` reduces the input sizes of a few slow tests.
*   `-DGINKGO_TEST_NONDEFAULT_STREAM=ON` runs the CUDA and HIP tests on a
    non-default stream and fails a test if it still uses the default stream.

### Running the tests

Run all tests from the build directory with CTest:

```sh
ctest --output-on-failure
```

From the source directory, use `ctest --test-dir build --output-on-failure`.
With the Makefile generator, `make test` does the same.

Each test is named after the path of its executable in the build directory,
for example `core/test/base/executor` or `test/matrix/csr_kernels_omp`. Tests
in `test/` are built once per backend, with the backend in the name.
To select tests, pass a regular expression to `-R` (run) or `-E` (exclude):

```sh
ctest -R 'core/test/matrix' --output-on-failure
```

The `quick_test` target runs only the core and reference tests
(`ctest -R 'core|reference'`). These do not use GPU features except for a few
device property queries, so they may still fail if Ginkgo was compiled with GPU
support, but no such GPU is available.

Every test is a GoogleTest executable that can also be run directly, which
accepts the usual GoogleTest options such as `--gtest_filter`:

```sh
./core/test/matrix/csr --gtest_filter='*CanBeCopied*'
```

### Running the tests in parallel

OpenMP tests use several threads, and GPU tests use a whole device, so running
many of them at once with `ctest -j` oversubscribes the machine. CTest resource
allocation avoids this. Generate a resource file listing the CPU threads and
GPUs of the machine and pass it to CTest:

```sh
./test/tools/resource_file_generator > resources.json
ctest -j 16 --resource-spec-file resources.json --output-on-failure
```

The generator counts as many CPU slots as OpenMP would use threads, so
`OMP_NUM_THREADS` limits them. Each OpenMP test then reserves
`GINKGO_CI_TEST_OMP_PARALLELISM` threads (4 by default), and each CUDA, HIP or
SYCL test reserves one GPU.

### MPI tests

Tests that use MPI carry the `distributed` label and start several processes
through `mpiexec`. Run them separately from the other tests, one at a time,
with few enough OpenMP threads that all ranks fit on the machine:

```sh
ctest -j 16 --resource-spec-file resources.json --label-exclude distributed --output-on-failure
OMP_NUM_THREADS=1 ctest --label-regex distributed --output-on-failure
```

The GitLab CI runs the tests this way through `.gitlab/run-ctest.sh`.

### Testing the installation

These targets build a small program against Ginkgo and run it:

*   `test_install` uses the Ginkgo installed in `CMAKE_INSTALL_PREFIX`, so run
    `cmake --install build` first.
*   `test_exportbuild` uses the build directory, without installing.
*   `test_pkgconfig` uses the installed `ginkgo.pc` file through pkg-config.
    It does not exist for static builds with HIP.

For example, `cmake --build build --target test_install`.

### Submitting results to CDash

From a configured build directory, the following command builds Ginkgo, runs
the tests and submits the results as an `Experimental` run to Ginkgo's
[CDash dashboard](https://my.cdash.org/index.php?project=Ginkgo+Project):

```sh
ctest -T start -T build -T test -T submit
```

`cmake/CTestScript.cmake` also configures Ginkgo before it builds, tests and
submits. It supports coverage, valgrind and sanitizer runs, and the CI uses it
for the sanitizer jobs. Run it from the source directory; it builds in
`./build`:

```sh
ctest -S cmake/CTestScript.cmake -DCTEST_BUILD_CONFIGURATION=ASAN \
      -DCTEST_MEMORYCHECK_TYPE=AddressSanitizer
```

The comment at the top of the script lists all settings.
