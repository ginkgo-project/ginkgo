cmake_minimum_required(VERSION 3.21 FATAL_ERROR)

include(cmake/hip_helpers.cmake)
include(CheckLanguage)
check_language(HIP)

enable_language(HIP)

if(CMAKE_HIP_COMPILER_ID STREQUAL "NVIDIA")
    message(
        FATAL_ERROR
        "The HIP backend only supports AMD GPUs. "
        "Use GINKGO_BUILD_CUDA for NVIDIA GPUs."
    )
endif()
set(GINKGO_HIP_PLATFORM "amd")
set(GINKGO_HIP_PLATFORM_HCC 1)

ginkgo_find_hip_version()

find_package(hipblas REQUIRED)
find_package(hipfft) # optional dependency
find_package(hiprand REQUIRED)
find_package(hipsparse REQUIRED)
# At the moment, for hiprand to work also rocrand is required.
find_package(rocrand REQUIRED)
find_package(rocthrust REQUIRED)
find_package(ROCTX)

if(GINKGO_HIP_AMD_UNSAFE_ATOMIC)
    set(CMAKE_HIP_FLAGS
        "${CMAKE_HIP_FLAGS} -munsafe-fp-atomics -Wno-unused-command-line-argument"
    )
endif()
set(CMAKE_HIP_STANDARD 17)
