# AdaptiveCpp (acpp): the compiler driver itself handles SYCL, no extra flags
if(NOT DEFINED GINKGO_SYCL_ACPP)
    if(CMAKE_CXX_COMPILER MATCHES "acpp|syclcc")
        set(GINKGO_SYCL_ACPP ON)
    else()
        set(GINKGO_SYCL_ACPP OFF)
    endif()
endif()
set(GINKGO_SYCL_ACPP ${GINKGO_SYCL_ACPP} CACHE BOOL "Build the SYCL backend with AdaptiveCpp")
if(GINKGO_SYCL_ACPP)
    set(SYCL_FLAGS "" CACHE STRING "SYCL flags for compiler")
endif()
# IntelSYCL for dpcpp and icpx if the config exists and cmake reaches the requirement
if(CMAKE_CXX_COMPILER MATCHES "dpcpp|icpx")
    if(NOT CMAKE_HOST_WIN32 OR CMAKE_VERSION VERSION_GREATER_EQUAL 3.25)
        find_package(IntelSYCL QUIET)
    endif()
endif()
# If we do not have the config from compiler, try to set components to make it work.
if(NOT COMMAND add_sycl_to_target)
    if(NOT DEFINED SYCL_FLAGS)
        set(SYCL_FLAGS "-fsycl" CACHE STRING "SYCL flags for compiler")
    endif()
endif()

# Provide a uniform way for those package without add_sycl_to_target
function(gko_add_sycl_to_target)
    set(one_value_args TARGET)
    set(multi_value_args SOURCES)
    cmake_parse_arguments(
        SYCL
        ""
        "${one_value_args}"
        "${multi_value_args}"
        ${ARGN}
    )
    if(COMMAND add_sycl_to_target)
        add_sycl_to_target(${ARGN})
        return()
    endif()
    # We handle them by adding SYCL_FLAGS to compile and link to the target
    target_compile_options(${SYCL_TARGET} PRIVATE "${SYCL_FLAGS}")
    target_link_options(${SYCL_TARGET} PRIVATE "${SYCL_FLAGS}")
endfunction()
