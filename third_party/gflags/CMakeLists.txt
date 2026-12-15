message(STATUS "Fetching external GFlags")
include(FetchContent)
FetchContent_Declare(
    gflags
    GIT_REPOSITORY https://github.com/gflags/gflags.git
    GIT_TAG 1ad091ead028bf54d5ea68d15af343c49d18e507
)
# need to set the variables in CACHE due to CMP0077
set(GFLAGS_BUILD_TESTING OFF CACHE INTERNAL "")
set(GFLAGS_BUILD_PACKAGING OFF CACHE INTERNAL "")
set(GFLAGS_INSTALL_HEADERS OFF CACHE INTERNAL "")
set(GFLAGS_INSTALL_SHARED_LIBS OFF CACHE INTERNAL "")
set(GFLAGS_INSTALL_STATIC_LIBS OFF CACHE INTERNAL "")
FetchContent_MakeAvailable(gflags)
set_property(DIRECTORY "${gflags_SOURCE_DIR}" PROPERTY EXCLUDE_FROM_ALL ON)
