ginkgo_create_test(abstract_factory)
ginkgo_create_test(allocator)
ginkgo_create_test(array EXECUTABLE_NAME array_test) # array collides with C++ stdlib header
ginkgo_create_test(batch_dim)
ginkgo_create_test(batch_lin_op)
ginkgo_create_test(batch_multi_vector)
ginkgo_create_test(bfloat16)
ginkgo_create_test(block_operator)
ginkgo_create_test(combination)
ginkgo_create_test(composition)
ginkgo_create_test(deferred_factory)
ginkgo_create_test(dense_cache)
ginkgo_create_test(dim)
ginkgo_create_test(exception EXECUTABLE_NAME exception_test) # exception collides with C++ stdlib header
ginkgo_create_test(exception_helpers)
ginkgo_create_test(extended_float)
ginkgo_create_test(executor)
ginkgo_create_test(half)
ginkgo_create_test(highest_precision)
ginkgo_create_test(index_range)
ginkgo_create_test(iterator_factory)
# returning device_tuple<int, complex<float>> by value triggers an
# informational note about an ABI change in GCC 4.4
target_compile_options(
    core_test_base_iterator_factory
    PRIVATE $<$<CXX_COMPILER_ID:GNU>:-Wno-psabi>
)
ginkgo_create_test(lin_op)
ginkgo_create_test(math)
ginkgo_create_test(matrix_assembly_data)
ginkgo_create_test(matrix_data)
ginkgo_create_test(multivector)
ginkgo_create_test(mtx_io)
ginkgo_create_test(perturbation)
ginkgo_create_test(polymorphic_object)
ginkgo_create_test(precision)
ginkgo_create_test(sanitizers ADDITIONAL_LIBRARIES Threads::Threads)
ginkgo_create_test(segmented_array LABELS distributed)
ginkgo_create_test(segmented_range)
ginkgo_create_test(temporary_conversion)
ginkgo_create_test(types)
ginkgo_create_test(umpire_allocator)
ginkgo_create_test(utils)
ginkgo_create_test(version EXECUTABLE_NAME version_test) # version collides with C++ stdlib header
