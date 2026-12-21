ginkgo_add_typed_benchmark_executables(preconditioner "NO" preconditioner.cpp)
if(GKO_BUILD_MPI)
    add_subdirectory(distributed)
endif()
