ginkgo_create_sycl_test(executor)
ginkgo_create_sycl_test(dim3)
ginkgo_create_sycl_test(kernel_launch)
# set correct flags for kernel_launch.hpp
target_compile_definitions(
    sycl_test_base_kernel_launch
    PRIVATE GKO_COMPILING_SYCL GKO_DEVICE_NAMESPACE=sycl
)
