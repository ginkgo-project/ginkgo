function(ginkgo_public_header_is_enabled header output)
    if(header MATCHES "^ginkgo/(config\\.hpp$|core/synthesizer/)")
        set(component base)
    elseif(
        header MATCHES "distributed/preconditioner/"
        AND NOT schwarz IN_LIST GINKGO_ALL_COMPONENTS
    )
        # The component schwarz only exists with MPI, the header always does
        set(component distributed)
    else()
        ginkgo_component_of_source("${header}" component)
    endif()
    if(component IN_LIST GINKGO_ENABLED_COMPONENTS)
        set(${output} ON PARENT_SCOPE)
    else()
        set(${output} OFF PARENT_SCOPE)
    endif()
endfunction()

# Adds all Ginkgo headers that the given headers include, directly or not
function(ginkgo_add_included_headers headers output)
    set(pending ${headers})
    set(resolved)
    while(pending)
        list(POP_FRONT pending header)
        if(header IN_LIST resolved)
            continue()
        endif()
        list(APPEND resolved "${header}")
        file(
            STRINGS
            "${Ginkgo_SOURCE_DIR}/include/${header}"
            includes
            REGEX "^#include <ginkgo/core/"
        )
        foreach(include IN LISTS includes)
            string(
                REGEX REPLACE
                "^#include <([^>]+)>.*"
                "\\1"
                include
                "${include}"
            )
            list(APPEND pending "${include}")
        endforeach()
    endwhile()
    set(${output} ${resolved} PARENT_SCOPE)
endfunction()

# Sets GINKGO_INSTALLED_HEADERS to the headers needed by the enabled components
function(ginkgo_generate_ginkgo_hpp)
    file(
        GLOB_RECURSE headers
        CONFIGURE_DEPENDS
        "${Ginkgo_SOURCE_DIR}/include/ginkgo/*.hpp"
    )
    set(GKO_PUBLIC_HEADER_CONTENTS)
    set(enabled_headers)
    set(extension_headers)
    foreach(file IN LISTS headers)
        file(RELATIVE_PATH file "${Ginkgo_SOURCE_DIR}/include" "${file}")
        # just making sure it uses / path separators
        file(TO_CMAKE_PATH file "${file}")
        if(file MATCHES "^ginkgo/extensions(/|\\.hpp)")
            list(APPEND extension_headers "${file}")
            continue()
        endif()
        ginkgo_public_header_is_enabled("${file}" is_enabled)
        if(NOT is_enabled)
            continue()
        endif()
        list(APPEND enabled_headers "${file}")
        set(GKO_PUBLIC_HEADER_CONTENTS
            "${GKO_PUBLIC_HEADER_CONTENTS}#include <${file}>\n"
        )
    endforeach()
    ginkgo_add_included_headers("${enabled_headers}" installed_headers)
    set(GINKGO_INSTALLED_HEADERS
        ${installed_headers}
        ${extension_headers}
        PARENT_SCOPE
    )
    configure_file(
        "${Ginkgo_SOURCE_DIR}/include/ginkgo/ginkgo.hpp.in"
        "${Ginkgo_BINARY_DIR}/include/ginkgo/ginkgo.hpp"
        @ONLY
    )
    if(EXISTS "${Ginkgo_SOURCE_DIR}/include/ginkgo/ginkgo.hpp")
        message(
            FATAL_ERROR
            "ginkgo.hpp is auto-generated and should not be in include/ginkgo"
        )
    endif()
endfunction()
