# Removed options and their replacements
set(GKO_REMOVED_OPTIONS
    GINKGO_BUILD_DPCPP
    GINKGO_COMPILER_FLAGS
    GINKGO_CUDA_COMPILER_FLAGS
)
set(GKO_REPLACEMENT_OPTIONS GINKGO_BUILD_SYCL CMAKE_CXX_FLAGS CMAKE_CUDA_FLAGS)
foreach(
    removed
    replacement
    IN
    ZIP_LISTS GKO_REMOVED_OPTIONS GKO_REPLACEMENT_OPTIONS
)
    if(DEFINED ${removed})
        message(
            FATAL_ERROR
            "${removed} was removed, use ${replacement} instead. "
            "Remove ${removed} from the cache, e.g. with -U ${removed}."
        )
    endif()
endforeach()
