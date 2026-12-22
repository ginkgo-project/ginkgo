set(GKO_HAS_OMP OFF)
set(GKO_HAS_MPI OFF)
set(GKO_HAS_CUDA OFF)
set(GKO_HAS_SYCL OFF)
set(GKO_HAS_HIP OFF)

include(CheckLanguage)

if(NOT DEFINED GKO_BUILD_OMP)
    find_package(OpenMP 3.1)
    if(OpenMP_CXX_FOUND)
        message(STATUS "Enabling OpenMP executor")
        set(GKO_HAS_OMP ON)
    endif()
endif()

if(NOT DEFINED GKO_BUILD_MPI)
    find_package(MPI 3.1 COMPONENTS CXX)
    if(MPI_FOUND)
        message(STATUS "Enabling MPI support")
        set(GKO_HAS_MPI ON)
    endif()
endif()

if(NOT DEFINED GKO_BUILD_CUDA)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        message(STATUS "Enabling CUDA executor")
        set(GKO_HAS_CUDA ON)
    endif()
endif()

if(NOT DEFINED GKO_BUILD_HIP)
    check_language(HIP)
    if(CMAKE_HIP_COMPILER)
        message(STATUS "Enabling HIP executor")
        set(GKO_HAS_HIP ON)
    endif()
endif()

if(NOT DEFINED GKO_BUILD_SYCL)
    try_compile(
        GKO_CAN_COMPILE_DPCPP
        ${PROJECT_BINARY_DIR}/dpcpp
        SOURCES ${PROJECT_SOURCE_DIR}/dpcpp/test_dpcpp.dp.cpp
        # try_compile will pass the project CMAKE_CXX_FLAGS so passing -DCMAKE_CXX_FLAGS does not affect it.
        # They append COMPILE_DEFINITIONS into CMAKE_CXX_FLAGS.
        # Note. it is different from try_compile COMPILE_DEFINITIONS affect
        CMAKE_FLAGS -DCOMPILE_DEFINITIONS=-fsycl
        CXX_STANDARD 17
    )
    if(GKO_CAN_COMPILE_DPCPP)
        message(STATUS "Enabling DPCPP executor")
        set(GKO_HAS_SYCL ON)
    endif()
endif()
