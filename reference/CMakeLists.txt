add_library(ginkgo_reference $<TARGET_OBJECTS:ginkgo_reference_device> "")
target_sources(
    ginkgo_reference
    PRIVATE
        base/batch_multi_vector_kernels.cpp
        base/device_matrix_data_kernels.cpp
        base/event_kernels.cpp
        base/index_set_kernels.cpp
        base/scoped_device_id.cpp
        base/vector_collection_kernels.cpp
        base/version.cpp
        components/absolute_array_kernels.cpp
        components/fill_array_kernels.cpp
        components/format_conversion_kernels.cpp
        components/gather_kernels.cpp
        components/precision_conversion_kernels.cpp
        components/prefix_sum_kernels.cpp
        components/range_minimum_query_kernels.cpp
        components/reduce_array_kernels.cpp
        distributed/assembly_kernels.cpp
        distributed/index_map_kernels.cpp
        distributed/matrix_kernels.cpp
        distributed/partition_helpers_kernels.cpp
        distributed/partition_kernels.cpp
        distributed/vector_kernels.cpp
        factorization/cholesky_kernels.cpp
        factorization/elimination_forest_kernels.cpp
        factorization/factorization_kernels.cpp
        factorization/ic_kernels.cpp
        factorization/ilu_kernels.cpp
        factorization/lu_kernels.cpp
        factorization/par_ic_kernels.cpp
        factorization/par_ict_kernels.cpp
        factorization/par_ilu_kernels.cpp
        factorization/par_ilut_kernels.cpp
        matrix/batch_csr_kernels.cpp
        matrix/batch_dense_kernels.cpp
        matrix/batch_ell_kernels.cpp
        matrix/coo_kernels.cpp
        matrix/csr_kernels.cpp
        matrix/dense_kernels.cpp
        matrix/diagonal_kernels.cpp
        matrix/ell_kernels.cpp
        matrix/fbcsr_kernels.cpp
        matrix/fft_kernels.cpp
        matrix/hybrid_kernels.cpp
        matrix/multivector_kernels.cpp
        matrix/permutation_kernels.cpp
        matrix/scaled_permutation_kernels.cpp
        matrix/sellp_kernels.cpp
        matrix/sparsity_csr_kernels.cpp
        multigrid/pgm_kernels.cpp
        multigrid/pmis_kernels.cpp
        multigrid/rs_kernels.cpp
        multigrid/uniform_coarsening_kernels.cpp
        preconditioner/batch_jacobi_kernels.cpp
        preconditioner/isai_kernels.cpp
        preconditioner/jacobi_kernels.cpp
        preconditioner/sor_kernels.cpp
        reorder/rcm_kernels.cpp
        solver/batch_bicgstab_kernels.cpp
        solver/batch_cg_kernels.cpp
        solver/bicg_kernels.cpp
        solver/bicgstab_kernels.cpp
        solver/cb_gmres_kernels.cpp
        solver/cg_kernels.cpp
        solver/cgs_kernels.cpp
        solver/chebyshev_kernels.cpp
        solver/common_gmres_kernels.cpp
        solver/fcg_kernels.cpp
        solver/gcr_kernels.cpp
        solver/gmres_kernels.cpp
        solver/idr_kernels.cpp
        solver/ir_kernels.cpp
        solver/lower_trs_kernels.cpp
        solver/minres_kernels.cpp
        solver/multigrid_kernels.cpp
        solver/nullspace_kernels.cpp
        solver/pipe_cg_kernels.cpp
        solver/upper_trs_kernels.cpp
        stop/criterion_kernels.cpp
        stop/residual_norm_kernels.cpp
)

# Need to link against ginkgo_cuda for the `raw_copy_to(CudaExecutor ...)` method
target_link_libraries(ginkgo_reference PRIVATE ginkgo_cuda)
# Need to link against ginkgo_hip for the `raw_copy_to(HipExecutor ...)` method
target_link_libraries(ginkgo_reference PRIVATE ginkgo_hip)
# Need to link against ginkgo_dpcpp for the `raw_copy_to(DpcppExecutor ...)` method
target_link_libraries(ginkgo_reference PRIVATE ginkgo_dpcpp)
target_link_libraries(ginkgo_reference PUBLIC ginkgo_device)
target_compile_definitions(
    ginkgo_reference
    PRIVATE GKO_COMPILING_REFERENCE GKO_DEVICE_NAMESPACE=reference
)
ginkgo_compile_features(ginkgo_reference)
ginkgo_default_includes(ginkgo_reference)
ginkgo_install_library(ginkgo_reference)

# Disable warning about ABI changes in GCC 4.4
set_source_files_properties(
    matrix/csr_kernels.cpp
    PROPERTIES COMPILE_OPTIONS $<$<CXX_COMPILER_ID:GNU>:-Wno-psabi>
)

# TODO FIXME: Currently nvhpc 22.7+ optimizations break the reference jacobi's custom
# precision implementation (mantissa segmentation)
#
# We compile with -O1 to disable the offending optimization. As a side effect,
# it also improves compile time.
if(CMAKE_CXX_COMPILER_ID MATCHES "PGI|NVHPC")
    set_source_files_properties(
        preconditioner/jacobi_kernels.cpp
        PROPERTIES COMPILE_FLAGS "-O1"
    )
endif()

if(GINKGO_CHECK_CIRCULAR_DEPS)
    ginkgo_check_headers(ginkgo_reference "")
endif()

if(GINKGO_BUILD_TESTS)
    add_subdirectory(test)
endif()
