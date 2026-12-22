foreach(root_env IN ITEMS MKLROOT MKL_ROOT DPL_ROOT DPLROOT)
    set(${root_env}_hint "")
    if(DEFINED ENV{${root_env}})
        set(${root_env}_hint "$ENV{${root_env}}")
    endif()
endforeach()
find_package(MKL CONFIG REQUIRED HINTS "${MKLROOT_hint}" "${MKL_ROOT_hint}")
find_package(oneDPL REQUIRED HINTS "${DPL_ROOT_hint}" "${DPLROOT_hint}")
# use the parameter from cmake
set(GKO_MKL_ROOT "${MKL_DIR}" PARENT_SCOPE)
set(GKO_DPL_ROOT "${oneDPL_DIR}" PARENT_SCOPE)

include(${PROJECT_SOURCE_DIR}/cmake/template_instantiation.cmake)
add_instantiation_files(
    ${PROJECT_SOURCE_DIR}/common/unified
    matrix/multivector_kernels.instantiate.cpp
    DENSE_INSTANTIATE
)
add_instantiation_files(
    ${CMAKE_CURRENT_SOURCE_DIR}
    solver/batch_bicgstab_launch.instantiate.sycl.cpp
    BATCH_BICGSTAB_INSTANTIATE
)
add_instantiation_files(
    ${CMAKE_CURRENT_SOURCE_DIR}
    solver/batch_cg_launch.instantiate.sycl.cpp
    BATCH_CG_INSTANTIATE
)
add_library(ginkgo_dpcpp $<TARGET_OBJECTS:ginkgo_dpcpp_device> "")
target_sources(
    ginkgo_dpcpp
    PRIVATE
        ${BATCH_BICGSTAB_INSTANTIATE}
        ${BATCH_CG_INSTANTIATE}
        ${DENSE_INSTANTIATE}
        ${GKO_UNIFIED_COMMON_SOURCES}
        base/batch_multi_vector_kernels.sycl.cpp
        base/device_matrix_data_kernels.sycl.cpp
        base/event_kernels.sycl.cpp
        base/executor.sycl.cpp
        base/helper.sycl.cpp
        base/index_set_kernels.sycl.cpp
        base/scoped_device_id.sycl.cpp
        base/timer.sycl.cpp
        base/version.sycl.cpp
        components/prefix_sum_kernels.sycl.cpp
        distributed/assembly_kernels.sycl.cpp
        distributed/index_map_kernels.sycl.cpp
        distributed/matrix_kernels.sycl.cpp
        distributed/partition_helpers_kernels.sycl.cpp
        distributed/partition_kernels.sycl.cpp
        distributed/vector_kernels.sycl.cpp
        factorization/cholesky_kernels.sycl.cpp
        factorization/elimination_forest_kernels.sycl.cpp
        factorization/factorization_kernels.sycl.cpp
        factorization/ic_kernels.sycl.cpp
        factorization/ilu_kernels.sycl.cpp
        factorization/lu_kernels.sycl.cpp
        factorization/par_ic_kernels.sycl.cpp
        factorization/par_ict_kernels.sycl.cpp
        factorization/par_ilu_kernels.sycl.cpp
        factorization/par_ilut_approx_filter_kernel.sycl.cpp
        factorization/par_ilut_filter_kernel.sycl.cpp
        factorization/par_ilut_select_common.sycl.cpp
        factorization/par_ilut_select_kernel.sycl.cpp
        factorization/par_ilut_spgeam_kernel.sycl.cpp
        factorization/par_ilut_sweep_kernel.sycl.cpp
        matrix/batch_csr_kernels.sycl.cpp
        matrix/batch_dense_kernels.sycl.cpp
        matrix/batch_ell_kernels.sycl.cpp
        matrix/coo_kernels.sycl.cpp
        matrix/csr_kernels.sycl.cpp
        matrix/dense_kernels.sycl.cpp
        matrix/diagonal_kernels.sycl.cpp
        matrix/ell_kernels.sycl.cpp
        matrix/fbcsr_kernels.sycl.cpp
        matrix/fft_kernels.sycl.cpp
        matrix/multivector_kernels.sycl.cpp
        matrix/sellp_kernels.sycl.cpp
        matrix/sparsity_csr_kernels.sycl.cpp
        multigrid/pgm_kernels.sycl.cpp
        multigrid/pmis_kernels.sycl.cpp
        preconditioner/batch_jacobi_kernels.sycl.cpp
        preconditioner/isai_kernels.sycl.cpp
        preconditioner/jacobi_advanced_apply_kernel.sycl.cpp
        preconditioner/jacobi_generate_kernel.sycl.cpp
        preconditioner/jacobi_kernels.sycl.cpp
        preconditioner/jacobi_simple_apply_kernel.sycl.cpp
        preconditioner/sor_kernels.sycl.cpp
        reorder/rcm_kernels.sycl.cpp
        solver/batch_bicgstab_kernels.sycl.cpp
        solver/batch_cg_kernels.sycl.cpp
        solver/cb_gmres_kernels.sycl.cpp
        solver/idr_kernels.sycl.cpp
        solver/lower_trs_kernels.sycl.cpp
        solver/multigrid_kernels.sycl.cpp
        solver/upper_trs_kernels.sycl.cpp
        stop/criterion_kernels.sycl.cpp
        stop/residual_norm_kernels.sycl.cpp
)

# TODO: adjust it when dpcpp jacobi supports more block size
set(GKO_DPCPP_JACOBI_BLOCK_SIZES 32)
set(GKO_DPCPP_JACOBI_SOURCES)
foreach(GKO_JACOBI_BLOCK_SIZE IN LISTS GKO_DPCPP_JACOBI_BLOCK_SIZES)
    configure_file(
        preconditioner/jacobi_generate_instantiate.inc.sycl.cpp
        preconditioner/jacobi_generate_instantiate.${GKO_JACOBI_BLOCK_SIZE}.sycl.cpp
    )
    configure_file(
        preconditioner/jacobi_simple_apply_instantiate.inc.sycl.cpp
        preconditioner/jacobi_simple_apply_instantiate.${GKO_JACOBI_BLOCK_SIZE}.sycl.cpp
    )
    configure_file(
        preconditioner/jacobi_advanced_apply_instantiate.inc.sycl.cpp
        preconditioner/jacobi_advanced_apply_instantiate.${GKO_JACOBI_BLOCK_SIZE}.sycl.cpp
    )
    list(
        APPEND
        GKO_DPCPP_JACOBI_SOURCES
        ${CMAKE_CURRENT_BINARY_DIR}/preconditioner/jacobi_generate_instantiate.${GKO_JACOBI_BLOCK_SIZE}.sycl.cpp
        ${CMAKE_CURRENT_BINARY_DIR}/preconditioner/jacobi_simple_apply_instantiate.${GKO_JACOBI_BLOCK_SIZE}.sycl.cpp
        ${CMAKE_CURRENT_BINARY_DIR}/preconditioner/jacobi_advanced_apply_instantiate.${GKO_JACOBI_BLOCK_SIZE}.sycl.cpp
    )
endforeach()
target_sources(ginkgo_dpcpp PRIVATE ${GKO_DPCPP_JACOBI_SOURCES})
string(
    REPLACE
    ";"
    ","
    GKO_DPCPP_JACOBI_BLOCK_SIZES_CODE
    "${GKO_DPCPP_JACOBI_BLOCK_SIZES}"
)
configure_file(
    preconditioner/jacobi_common.hpp.in
    preconditioner/jacobi_common.hpp
)

ginkgo_compile_features(ginkgo_dpcpp)
target_compile_definitions(
    ginkgo_dpcpp
    PRIVATE
        GKO_COMPILING_DPCPP
        GKO_DEVICE_NAMESPACE=dpcpp
        _ONEDPL_COMPILE_KERNEL=0
)

if(NOT DEFINED GKO_DPCPP_FLAGS)
    set(GKO_DPCPP_FLAGS "")
endif()
set(GKO_DPCPP_FLAGS "${GKO_DPCPP_FLAGS}" PARENT_SCOPE)
target_compile_options(ginkgo_dpcpp PRIVATE "${GKO_DPCPP_FLAGS}")
# all file in target ginkgo_dpcpp are necessarily compiled with sycl, so we can ignore the warning.
# If we would like to use SOURCES, please use the new files copied from GKO_UNIFIED_COMMON_SOURCES.
# Otherwise, the source's properties will be changed by add_sycl_to_target
gko_add_sycl_to_target(TARGET ginkgo_dpcpp)

ginkgo_add_sycl_device_lib(ginkgo_dpcpp)
# When building ginkgo as a static library, we need to use dpcpp and per_kernel
# link option when the program uses a dpcpp related function.
if(BUILD_SHARED_LIBS)
    target_link_options(
        ginkgo_dpcpp
        PRIVATE -fsycl-device-code-split=per_kernel
    )
else()
    target_link_options(ginkgo_dpcpp PUBLIC -fsycl-device-code-split=per_kernel)
endif()
# include path for generated headers like jacobi_common.hpp
target_include_directories(ginkgo_dpcpp PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/..)
target_link_libraries(ginkgo_dpcpp PUBLIC ginkgo_device)
target_link_libraries(ginkgo_dpcpp PRIVATE oneDPL)
# MKL 2024.0+ provides the MKL::MKL_SYCL target, while older versions provide *_DPCPP
if(MKL_VERSION_MAJOR VERSION_GREATER_EQUAL 2024)
    target_link_libraries(ginkgo_dpcpp PRIVATE MKL::MKL_SYCL)
else()
    target_link_libraries(ginkgo_dpcpp PRIVATE MKL::MKL_DPCPP)
endif()
if(GKO_DPCPP_SINGLE_MODE)
    target_compile_definitions(ginkgo_dpcpp PRIVATE GKO_DPCPP_SINGLE_MODE=1)
endif()

ginkgo_default_includes(ginkgo_dpcpp)
ginkgo_install_library(ginkgo_dpcpp)

if(GKO_CHECK_CIRCULAR_DEPS)
    ginkgo_check_headers(
        ginkgo_dpcpp
        "GKO_COMPILING_DPCPP;GKO_DEVICE_NAMESPACE=dpcpp"
    )
endif()

if(GKO_BUILD_TESTS)
    add_subdirectory(test)
endif()
