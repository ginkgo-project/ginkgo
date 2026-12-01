# enable_language(CUDA) caches the compiler's default architectures, which
# would take precedence over GINKGO_CUDA_ARCHITECTURES. CMake treats an empty
# CUDAARCHS as unset.
set(cuda_archs_env "")
if(DEFINED ENV{CUDAARCHS})
    set(cuda_archs_env "$ENV{CUDAARCHS}")
endif()
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND cuda_archs_env STREQUAL "")
    enable_language(CUDA)
    unset(CMAKE_CUDA_ARCHITECTURES CACHE)
else()
    enable_language(CUDA)
endif()

find_package(CUDAToolkit REQUIRED)

include(cmake/Modules/CudaArchitectureSelector.cmake)

if(NOT CMAKE_CUDA_ARCHITECTURES)
    # Detect the CUDA architecture and propagate it to the entire project
    cas_variable_cmake_cuda_architectures(
        CMAKE_CUDA_ARCHITECTURES
        ${GINKGO_CUDA_ARCHITECTURES}
    )
endif()

find_package(NVTX REQUIRED)

if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL 13)
    # The Thrust config is in the cmake directory next to the CUDA libraries.
    # The toolkit root alone is not enough on Debian-based systems, where CMake
    # does not search its lib64 directory.
    find_package(
        Thrust
        REQUIRED
        CONFIG
        HINTS ${CUDAToolkit_LIBRARY_ROOT} ${CUDAToolkit_LIBRARY_DIR}/cmake
    )
    thrust_create_target(Thrust)
endif()

if(
    CMAKE_CUDA_HOST_COMPILER
    AND NOT CMAKE_CXX_COMPILER STREQUAL CMAKE_CUDA_HOST_COMPILER
)
    message(
        WARNING
        "The CMake CXX compiler and CUDA host compiler do not match. "
        "If you encounter any build error, especially while linking, try to use "
        "the same compiler for both.\n"
        "The CXX compiler is ${CMAKE_CXX_COMPILER} with version ${CMAKE_CXX_COMPILER_VERSION}.\n"
        "The CUDA host compiler is ${CMAKE_CUDA_HOST_COMPILER}."
    )
endif()
