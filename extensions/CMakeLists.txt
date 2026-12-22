if(GKO_BUILD_CUDA)
    find_package(cudss 1.0.0 CONFIG)
endif()

add_subdirectory(cuda)
if(GKO_BUILD_TESTS)
    add_subdirectory(test)
endif()
