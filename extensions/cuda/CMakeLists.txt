if(NOT GINKGO_BUILD_CUDA)
    return()
endif()

if(NOT cudss_FOUND)
    message(
        STATUS
        "cuDSS 1.x (1.0.0 or newer) not found — gko::ext::cuda::solver::Cudss will not be built"
    )
    return()
endif()

message(STATUS "Building ginkgo_cudss extension")

add_library(ginkgo_cudss solver/cudss.cpp)
add_library(Ginkgo::ginkgo_cudss ALIAS ginkgo_cudss)

target_link_libraries(ginkgo_cudss PUBLIC ginkgo)
# cuDSS 1.x depends on NVRTC (libcudss.so.1 NEEDs libnvrtc), but its imported
# target does not declare it, so link it explicitly.
target_link_libraries(ginkgo_cudss PRIVATE cudss CUDA::cudart CUDA::nvrtc)

# Use the standard Ginkgo include path setup (public headers)
ginkgo_default_includes(ginkgo_cudss)

ginkgo_install_library(ginkgo_cudss)
