ginkgo_add_typed_benchmark_executables(blas "NO" blas.cpp)
if(GKO_BUILD_MPI)
    add_subdirectory(distributed)
endif()
