ginkgo_create_test(convergence COMPONENTS stop)
if(GINKGO_HAVE_PAPI_SDE)
    ginkgo_create_test(papi ADDITIONAL_LIBRARIES PAPI::PAPI COMPONENTS stop)
endif()
