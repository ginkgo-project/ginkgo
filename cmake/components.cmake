# Components in link order: a component may only depend on earlier ones.
set(GINKGO_ALL_COMPONENTS
    base
    log
    stop
    distributed
    reorder
    factorization
    solver
    direct
    preconditioner
    batch
)
if(GINKGO_BUILD_MPI)
    list(APPEND GINKGO_ALL_COMPONENTS schwarz)
endif()
list(APPEND GINKGO_ALL_COMPONENTS multigrid)

set(GINKGO_log_DEPENDS base)
set(GINKGO_stop_DEPENDS base)
set(GINKGO_distributed_DEPENDS base)
set(GINKGO_reorder_DEPENDS base)
set(GINKGO_factorization_DEPENDS base)
set(GINKGO_solver_DEPENDS stop)
set(GINKGO_direct_DEPENDS factorization solver)
set(GINKGO_preconditioner_DEPENDS factorization solver)
set(GINKGO_batch_DEPENDS base)
set(GINKGO_schwarz_DEPENDS distributed)
set(GINKGO_multigrid_DEPENDS distributed solver)

# Optional dependencies are not added automatically. The component links them
# and defines GKO_HAS_OPTIONAL_DEPENDS only if all of them are enabled.
set(GINKGO_multigrid_OPTIONAL_DEPENDS direct preconditioner)
if(GINKGO_BUILD_MPI)
    list(APPEND GINKGO_multigrid_OPTIONAL_DEPENDS schwarz)
endif()

set(GINKGO_COMPONENTS_WITH_KERNELS
    base
    stop
    batch
    distributed
    reorder
    factorization
    solver
    preconditioner
    multigrid
)

# Backends whose kernels are split into one library per component. All kernels
# of other enabled backends are in the single library ginkgo_<backend>.
set(GINKGO_SPLIT_BACKENDS reference omp cuda)

set(GINKGO_COMPONENTS
    "all"
    CACHE STRING
    "Components to build, dependencies are added automatically. Available: ${GINKGO_ALL_COMPONENTS}"
)

function(ginkgo_resolve_components output)
    if(GINKGO_COMPONENTS STREQUAL "all")
        set(${output} ${GINKGO_ALL_COMPONENTS} PARENT_SCOPE)
        return()
    endif()
    set(pending base ${GINKGO_COMPONENTS})
    set(resolved)
    while(pending)
        list(POP_FRONT pending component)
        if(NOT component IN_LIST GINKGO_ALL_COMPONENTS)
            message(
                FATAL_ERROR
                "Unknown component '${component}', available: ${GINKGO_ALL_COMPONENTS}"
            )
        endif()
        if(NOT component IN_LIST resolved)
            list(APPEND resolved ${component})
            list(APPEND pending ${GINKGO_${component}_DEPENDS})
        endif()
    endwhile()
    set(ordered)
    foreach(component IN LISTS GINKGO_ALL_COMPONENTS)
        if(component IN_LIST resolved)
            list(APPEND ordered ${component})
        endif()
    endforeach()
    set(${output} ${ordered} PARENT_SCOPE)
endfunction()

ginkgo_resolve_components(GINKGO_ENABLED_COMPONENTS)
message(STATUS "Ginkgo components: ${GINKGO_ENABLED_COMPONENTS}")
if(GINKGO_BUILD_TESTS)
    foreach(component IN LISTS GINKGO_ENABLED_COMPONENTS ITEMS ginkgo)
        add_custom_target(ginkgo_tests_${component})
    endforeach()
endif()

# Maps a source, header or test file to its component. The directory decides,
# except for features spread over several directories and for files that would
# otherwise cause cyclic dependencies.
function(ginkgo_component_of_source source output)
    get_filename_component(name "${source}" NAME)
    if(name MATCHES "^batch_")
        set(component batch)
    elseif(name MATCHES "^schwarz")
        set(component schwarz)
    elseif(
        source MATCHES "config/([a-z]+)_([a-z]+_)?config[^/]*$"
        AND CMAKE_MATCH_1 IN_LIST GINKGO_ALL_COMPONENTS
    )
        set(component ${CMAKE_MATCH_1})
    elseif(source MATCHES "solver/multigrid[^/]*$")
        set(component multigrid)
    elseif(source MATCHES "solver/direct[^/]*$")
        set(component direct)
    elseif(source MATCHES "preconditioner/nullspace_projection[^/]*$")
        set(component solver)
    elseif(source MATCHES "SuiteSparse/")
        set(component reorder)
    else()
        get_filename_component(directory "${source}" DIRECTORY)
        get_filename_component(component "${directory}" NAME)
        if(
            component
                MATCHES
                "^(accessor|base|components|config|matrix|mpi|utils)$"
        )
            set(component base)
        endif()
    endif()
    if(NOT component IN_LIST GINKGO_ALL_COMPONENTS)
        message(FATAL_ERROR "No component found for source file ${source}")
    endif()
    set(${output} ${component} PARENT_SCOPE)
endfunction()

# Sets <prefix>_<component> to the sources belonging to each component.
function(ginkgo_split_sources prefix)
    foreach(component IN LISTS GINKGO_ALL_COMPONENTS)
        set(sources_${component})
    endforeach()
    foreach(source IN LISTS ARGN)
        ginkgo_component_of_source("${source}" component)
        list(APPEND sources_${component} "${source}")
    endforeach()
    foreach(component IN LISTS GINKGO_ALL_COMPONENTS)
        set(${prefix}_${component} ${sources_${component}} PARENT_SCOPE)
    endforeach()
endfunction()

function(ginkgo_kernel_target component backend output)
    if(component STREQUAL "base" OR NOT backend IN_LIST GINKGO_SPLIT_BACKENDS)
        set(${output} ginkgo_${backend} PARENT_SCOPE)
    else()
        set(${output} ginkgo_${component}_${backend} PARENT_SCOPE)
    endif()
endfunction()

# Creates the kernel libraries of a split backend for all enabled components.
# The target ginkgo_<backend> with the base kernels has to exist already.
# <configure_function> is called with each target and sets the backend's
# compile options and dependencies.
function(ginkgo_add_kernel_libraries backend configure_function)
    ginkgo_split_sources(kernels ${ARGN})
    foreach(component IN LISTS GINKGO_ENABLED_COMPONENTS)
        if(NOT kernels_${component})
            continue()
        endif()
        ginkgo_kernel_target(${component} ${backend} target)
        if(component STREQUAL "base")
            target_sources(${target} PRIVATE ${kernels_${component}})
        else()
            add_library(${target} ${kernels_${component}})
            target_link_libraries(${target} PUBLIC ginkgo_${backend})
        endif()
        cmake_language(CALL ${configure_function} ${target})
        ginkgo_compile_features(${target})
        ginkgo_default_includes(${target})
        ginkgo_install_library(${target})
    endforeach()
endfunction()

function(ginkgo_backend_is_enabled backend output)
    if(backend STREQUAL "dpcpp")
        set(option GINKGO_BUILD_SYCL)
    else()
        string(TOUPPER "GINKGO_BUILD_${backend}" option)
    endif()
    if(${option})
        set(${output} ON PARENT_SCOPE)
    else()
        set(${output} OFF PARENT_SCOPE)
    endif()
endfunction()

# Creates the library ginkgo_<component> and links it to the kernel libraries
# of all enabled backends. Stubs for the kernels of disabled backends are
# compiled into the component library.
function(ginkgo_add_component component)
    set(target ginkgo_${component})
    add_library(${target} ${ARGN})
    add_library(Ginkgo::${component} ALIAS ${target})
    foreach(dependency IN LISTS GINKGO_${component}_DEPENDS)
        target_link_libraries(${target} PUBLIC ginkgo_${dependency})
    endforeach()
    set(missing_optional_depends ${GINKGO_${component}_OPTIONAL_DEPENDS})
    list(REMOVE_ITEM missing_optional_depends ${GINKGO_ENABLED_COMPONENTS})
    if(missing_optional_depends)
        message(
            STATUS
            "Component ${component} is built without its defaults, which need: ${missing_optional_depends}"
        )
    elseif(GINKGO_${component}_OPTIONAL_DEPENDS)
        foreach(dependency IN LISTS GINKGO_${component}_OPTIONAL_DEPENDS)
            target_link_libraries(${target} PUBLIC ginkgo_${dependency})
        endforeach()
        target_compile_definitions(${target} PRIVATE GKO_HAS_OPTIONAL_DEPENDS)
    endif()
    if(component IN_LIST GINKGO_COMPONENTS_WITH_KERNELS)
        foreach(
            backend
            reference
            omp
            cuda
            hip
            dpcpp
        )
            ginkgo_backend_is_enabled(${backend} is_enabled)
            if(is_enabled OR component STREQUAL "base")
                ginkgo_kernel_target(${component} ${backend} kernel_target)
                target_link_libraries(${target} PUBLIC ${kernel_target})
            else()
                set(GKO_STUB_BACKEND ${backend})
                set(GKO_STUB_COMPONENT ${component})
                set(stub_file
                    ${CMAKE_CURRENT_BINARY_DIR}/device_hooks/${component}_${backend}_stubs.cpp
                )
                configure_file(
                    ${Ginkgo_SOURCE_DIR}/core/device_hooks/component_stubs.cpp.in
                    ${stub_file}
                    @ONLY
                )
                target_sources(${target} PRIVATE ${stub_file})
            endif()
        endforeach()
    endif()
    ginkgo_compile_features(${target})
    ginkgo_default_includes(${target})
    ginkgo_install_library(${target})
endfunction()
