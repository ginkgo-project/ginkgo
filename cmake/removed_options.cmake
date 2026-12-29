# Removed options and their replacements
set(GKO_REMOVED_OPTIONS
    GINKGO_BUILD_DPCPP
    GINKGO_COMPILER_FLAGS
    GINKGO_CUDA_COMPILER_FLAGS
)
set(GKO_REPLACEMENT_OPTIONS GKO_BUILD_SYCL CMAKE_CXX_FLAGS CMAKE_CUDA_FLAGS)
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

# Options with the old GINKGO_ prefix are moved to the GKO_ prefix
get_directory_property(GKO_OLD_PREFIX_OPTIONS VARIABLES)
list(FILTER GKO_OLD_PREFIX_OPTIONS INCLUDE REGEX "^GINKGO_")
# GINKGO_ROOT is the search path of find_package(Ginkgo), not an option
list(REMOVE_ITEM GKO_OLD_PREFIX_OPTIONS GINKGO_ROOT)
foreach(old_name IN LISTS GKO_OLD_PREFIX_OPTIONS)
    string(REGEX REPLACE "^GINKGO_" "GKO_" new_name "${old_name}")
    string(REGEX REPLACE "^GKO_DPCPP_" "GKO_SYCL_" new_name "${new_name}")
    list(APPEND GKO_NEW_PREFIX_OPTIONS ${new_name})
    set(value "${${old_name}}")
    if(DEFINED ${new_name} AND NOT "${${new_name}}" STREQUAL "${value}")
        message(
            FATAL_ERROR
            "${old_name} was renamed to ${new_name}, but both are set to "
            "different values. Remove ${old_name}, e.g. with -U ${old_name}."
        )
    endif()
    if(DEFINED CACHE{${old_name}})
        get_property(type CACHE ${old_name} PROPERTY TYPE)
        get_property(doc CACHE ${old_name} PROPERTY HELPSTRING)
        set(${new_name} "${value}" CACHE ${type} "${doc}" FORCE)
        unset(${old_name} CACHE)
    else()
        set(${new_name} "${value}")
    endif()
endforeach()
if(GKO_OLD_PREFIX_OPTIONS)
    list(JOIN GKO_OLD_PREFIX_OPTIONS ", " old_prefix_options)
    list(JOIN GKO_NEW_PREFIX_OPTIONS ", " new_prefix_options)
    message(
        WARNING
        "The GINKGO_ prefix of the options was renamed to GKO_. "
        "The values of ${old_prefix_options} were moved to ${new_prefix_options}."
    )
endif()
