include(GNUInstallDirs)

# This can't be replaced by `file(GENERATE ... TARGET ...)`, since the generator expressions
# might contain `COMPILE_LANG_AND_ID` which is not allowed in `file(GENERATE ...)`
function(filter_generator_expressions INPUT OUTPUT)
    # See https://gitlab.kitware.com/cmake/cmake/-/blob/v3.22.2/Modules/FindMPI.cmake#L1218
    # and other versions of this file for what we are removing here.
    string(REGEX REPLACE "[$<]+COMPILE.*>:.+[>]+(.+)" "\\1" TMP "${INPUT}")
    # There can be at least two type of SHELL, one with generator $<> form, one
    # without (v3.16.x). Sometimes, it also has extra arguments. We need to do
    # at least a greedy regex also consuming the final `>` if present before
    # doing a non greedy one for the leftovers.
    string(REGEX REPLACE "[$<A-Z_:]+SHELL:(.+)>+" "\\1" TMP "${TMP}")
    string(REGEX REPLACE "[$<A-Z_:]*SHELL:(.+)>*" "\\1" TMP "${TMP}")
    string(REGEX REPLACE ".+INTERFACE:.+>" "" TMP "${TMP}")
    string(REGEX REPLACE "\$<COMMA>" "," TMP "${TMP}")
    # Remove the left : or > 
    string(REGEX REPLACE ":|>" "" TMP "${TMP}")
    set(${OUTPUT} "${TMP}" PARENT_SCOPE)
endfunction()

macro(ginkgo_interface_libraries_recursively INTERFACE_LIBS)
    # always add the interface to the list to keep the order information 
    # Currently, it does not support the circular dependence and MSVC.
    foreach(_lib ${INTERFACE_LIBS})
        # hash library, so we don't get any duplicates, based on
        # https://gitlab.kitware.com/cmake/cmake/-/blob/v3.28.1/Modules/CMakeFindDependencyMacro.cmake#L57
        string(SHA256 _gko_interface_lib_hash "${_lib}")
        if(_GKO_${_gko_interface_lib_hash}_FOUND)
            unset(_gko_interface_lib_hash)
        else()
            set("_GKO_${_gko_interface_lib_hash}_FOUND" ON)
            if(TARGET ${_lib})
                if("${_lib}" MATCHES "ginkgo.*")
                    set(GKO_INTERFACE_LIB_NAME
                        "-l${_lib}$<$<CONFIG:Debug>:${CMAKE_DEBUG_POSTFIX}>"
                    )
                    list(
                        APPEND
                        GKO_INTERFACE_LIBS_FOUND
                        "${GKO_INTERFACE_LIB_NAME}"
                    )
                endif()
                # Get the link flags and treat them
                get_target_property(
                    GKO_INTERFACE_LIBS_LINK_FLAGS
                    "${_lib}"
                    INTERFACE_LINK_OPTIONS
                )
                if(GKO_INTERFACE_LIBS_LINK_FLAGS)
                    filter_generator_expressions(
                        "${GKO_INTERFACE_LIBS_LINK_FLAGS}"
                        GKO_INTERFACE_LIB_NAME
                    )
                endif()
                unset(GKO_INTERFACE_LIBS_LINK_FLAGS)

                # Get the imported library
                get_target_property(_lib_type "${_lib}" TYPE)
                get_target_property(_lib_imported "${_lib}" IMPORTED)
                if(
                    _lib_imported
                    AND NOT ${_lib_type} STREQUAL "INTERFACE_LIBRARY"
                )
                    get_target_property(
                        GKO_LIBS_IMPORTED_LIBS
                        "${_lib}"
                        IMPORTED_LOCATION_RELEASE
                    )
                    if(NOT GKO_LIBS_IMPORTED_LIBS)
                        get_target_property(
                            GKO_LIBS_IMPORTED_LIBS
                            "${_lib}"
                            IMPORTED_LOCATION
                        )
                    endif()
                    if(GKO_LIBS_IMPORTED_LIBS)
                        list(
                            APPEND
                            GKO_INTERFACE_LIBS_FOUND
                            "${GKO_LIBS_IMPORTED_LIBS}"
                        )
                    endif()
                    unset(GKO_LIBS_IMPORTED_LIBS)
                endif()
                unset(_lib_type)
                unset(_lib_imported)

                # Populate the include directories
                get_target_property(
                    GKO_LIBS_INTERFACE_INCS
                    "${_lib}"
                    INTERFACE_INCLUDE_DIRECTORIES
                )
                foreach(_incs ${GKO_LIBS_INTERFACE_INCS})
                    filter_generator_expressions(
                        "${_incs}"
                        GKO_INTERFACE_INC_FILTERED
                    )
                    if(
                        GKO_INTERFACE_INC_FILTERED
                        AND NOT "-I${GKO_INTERFACE_INC_FILTERED}"
                            IN_LIST
                            GKO_INTERFACE_CFLAGS_FOUND
                    )
                        list(
                            APPEND
                            GKO_INTERFACE_CFLAGS_FOUND
                            "-I${GKO_INTERFACE_INC_FILTERED}"
                        )
                    endif()
                    unset(GKO_INTERFACE_INC_FILTERED)
                endforeach()
                unset(GKO_LIBS_INTERFACE_INCS)

                # Populate the compiler options and definitions if needed
                get_target_property(
                    GKO_LIBS_INTERFACE_DEFS
                    "${_lib}"
                    INTERFACE_COMPILE_DEFINITIONS
                )
                if(GKO_LIBS_INTERFACE_DEFS)
                    foreach(def IN LISTS GKO_LIBS_INTERFACE_DEFS)
                        list(APPEND GKO_INTERFACE_CFLAGS_FOUND "-D${def}")
                    endforeach()
                endif()
                unset(GKO_LIBS_INTERFACE_DEFS)

                get_target_property(
                    GKO_LIBS_INTERFACE_OPTS
                    "${_lib}"
                    INTERFACE_COMPILE_OPTIONS
                )
                filter_generator_expressions(
                    "${GKO_LIBS_INTERFACE_OPTS}"
                    GKO_LIBS_INTERFACE_OPTS_FILTERED
                )
                if(GKO_LIBS_INTERFACE_OPTS)
                    list(
                        APPEND
                        GKO_INTERFACE_CFLAGS_FOUND
                        "${GKO_LIBS_INTERFACE_OPTS_FILTERED}"
                    )
                endif()
                unset(GKO_LIBS_INTERFACE_OPTS)

                # Keep recursing through the libraries
                get_target_property(
                    GKO_LIBS_INTERFACE_LIBS
                    "${_lib}"
                    INTERFACE_LINK_LIBRARIES
                )
                # removing $<LINK_ONLY:>
                list(
                    TRANSFORM GKO_LIBS_INTERFACE_LIBS
                    REPLACE "\\$<LINK_ONLY:(.*)>" "\\1"
                )
                ginkgo_interface_libraries_recursively(
                    "${GKO_LIBS_INTERFACE_LIBS}"
                )
                unset(GKO_LIBS_INTERFACE_LIBS)
            elseif(EXISTS "${_lib}")
                list(APPEND GKO_INTERFACE_LIBS_FOUND "${_lib}")
            elseif("${_lib}" STREQUAL "${CMAKE_DL_LIBS}")
                list(APPEND GKO_INTERFACE_LIBS_FOUND "-l${_lib}")
            endif()
        endif()
        unset(_lib)
    endforeach()
endmacro()

macro(ginkgo_pkg_information)
    set(GKO_INTERFACE_LINK_FLAGS "-L\\\${prefix}/${CMAKE_INSTALL_LIBDIR}")
    unset(GKO_INTERFACE_LIBS_FOUND)
    unset(GKO_INTERFACE_CFLAGS_FOUND)
    # Prepare recursively populated library list
    list(
        APPEND
        GKO_INTERFACE_LIBS_FOUND
        "-lginkgo$<$<CONFIG:Debug>:${CMAKE_DEBUG_POSTFIX}>"
    )
    # Prepare recursively populated include directory list
    list(
        APPEND
        GKO_INTERFACE_CFLAGS_FOUND
        "-I\\\${prefix}/${CMAKE_INSTALL_INCLUDEDIR}"
    )

    # Call the recursive interface libraries macro
    get_target_property(
        GKO_INTERFACE_LINK_LIBRARIES
        ginkgo
        INTERFACE_LINK_LIBRARIES
    )
    ginkgo_interface_libraries_recursively("${GKO_INTERFACE_LINK_LIBRARIES}")
    # Format and store the interface libraries found
    list(REMOVE_ITEM GKO_INTERFACE_LIBS_FOUND "")
    # keep it as list 
    set(GKO_INTERFACE_LINK_FLAGS
        ${GKO_INTERFACE_LINK_FLAGS}
        ${GKO_INTERFACE_LIBS_FOUND}
    )
    unset(GKO_INTERFACE_LIBS_FOUND)
    # Format and store the interface cflags found
    list(REMOVE_DUPLICATES GKO_INTERFACE_CFLAGS_FOUND)
    list(REMOVE_ITEM GKO_INTERFACE_CFLAGS_FOUND "")
    # Keep it as list
    set(GKO_INTERFACE_CXX_FLAGS ${GKO_INTERFACE_CFLAGS_FOUND})
    unset(GKO_INTERFACE_CFLAGS_FOUND)
endmacro(ginkgo_pkg_information)

macro(ginkgo_git_information)
    set(GKO_GIT_BRANCH "")
    set(GKO_GIT_REVISION "")
    set(GKO_GIT_SHORTREV "")
    if(EXISTS "${Ginkgo_SOURCE_DIR}/.git")
        find_package(Git QUIET)
        if(GIT_FOUND)
            execute_process(
                COMMAND ${GIT_EXECUTABLE} describe --contains --all HEAD
                WORKING_DIRECTORY ${Ginkgo_SOURCE_DIR}
                OUTPUT_VARIABLE GKO_GIT_BRANCH
                OUTPUT_STRIP_TRAILING_WHITESPACE
            )
            execute_process(
                COMMAND
                    ${GIT_EXECUTABLE} log -1 --format=%H ${Ginkgo_SOURCE_DIR}
                WORKING_DIRECTORY ${Ginkgo_SOURCE_DIR}
                OUTPUT_VARIABLE GKO_GIT_REVISION
                OUTPUT_STRIP_TRAILING_WHITESPACE
            )
            execute_process(
                COMMAND
                    ${GIT_EXECUTABLE} log -1 --format=%h ${Ginkgo_SOURCE_DIR}
                WORKING_DIRECTORY ${Ginkgo_SOURCE_DIR}
                OUTPUT_VARIABLE GKO_GIT_SHORTREV
                OUTPUT_STRIP_TRAILING_WHITESPACE
            )
        endif()
    endif()
endmacro(ginkgo_git_information)
