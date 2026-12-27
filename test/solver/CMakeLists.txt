ginkgo_create_common_test(batch_bicgstab_kernels)
ginkgo_create_common_test(batch_cg_kernels)
ginkgo_create_common_test(bicg_kernels)
ginkgo_create_common_test(bicgstab_kernels)
ginkgo_create_common_test(cb_gmres_kernels)
ginkgo_create_common_test(cg_kernels)
ginkgo_create_common_test(cgs_kernels)
ginkgo_create_common_test(chebyshev_kernels)
ginkgo_create_common_test(direct DISABLE_EXECUTORS dpcpp)
ginkgo_create_common_test(fcg_kernels)
ginkgo_create_common_test(pipe_cg_kernels)
ginkgo_create_common_test(gcr_kernels)
ginkgo_create_common_test(gmres_kernels)
ginkgo_create_common_test(idr_kernels)
ginkgo_create_common_test(ir_kernels)
ginkgo_create_common_test(lower_trs_kernels)
ginkgo_create_common_test(minres_kernels COMPONENTS preconditioner)
ginkgo_create_common_test(
    multigrid_kernels
    DISABLE_EXECUTORS
    dpcpp
    COMPONENTS
    preconditioner
)
ginkgo_create_common_test(nullspace COMPONENTS preconditioner)
ginkgo_create_common_test(
    solver
    DISABLE_EXECUTORS
    dpcpp
    COMPONENTS
    preconditioner
)
ginkgo_create_common_test(upper_trs_kernels)
if(TARGET test_solver_idr_kernels_dpcpp)
    gko_add_sycl_to_target(
        TARGET test_solver_idr_kernels_dpcpp
        SOURCES idr_kernels.cpp
    )
endif()
