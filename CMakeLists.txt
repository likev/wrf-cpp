cmake_minimum_required(VERSION 3.16)
project(wrf_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(WRF_USE_FLOAT32 "Use float32 matching Fortran WRF" OFF)
option(WRF_OPT_NATIVE "Enable -march=native -funroll-loops and IEEE-safe vectorization flags" OFF)
option(WRF_OPT_LTO "Enable Link-Time Optimization (-flto)" OFF)
option(WRF_PGO_GEN "Enable -fprofile-generate" OFF)
option(WRF_PGO_USE "Enable -fprofile-use -fprofile-correction" OFF)

find_package(OpenMP REQUIRED)

# Locate NetCDF C library (libnetcdf)
find_package(PkgConfig QUIET)
if(PkgConfig_FOUND)
    pkg_check_modules(NETCDF QUIET netcdf)
endif()

if(NETCDF_FOUND)
    set(WRF_NETCDF_INCLUDE_DIRS ${NETCDF_INCLUDE_DIRS})
    set(WRF_NETCDF_LIBRARIES ${NETCDF_LIBRARIES})
    set(WRF_NETCDF_LIBRARY_DIRS ${NETCDF_LIBRARY_DIRS})
else()
    find_path(NETCDF_INCLUDE_DIR netcdf.h
        HINTS /usr/include /usr/local/include /usr/include/hdf5/serial
    )
    find_library(NETCDF_LIBRARY NAMES netcdf
        HINTS /usr/lib /usr/local/lib /usr/lib/x86_64-linux-gnu
    )
    if(NOT NETCDF_INCLUDE_DIR OR NOT NETCDF_LIBRARY)
        message(FATAL_ERROR "libnetcdf (netcdf.h and libnetcdf) not found.")
    endif()
    set(WRF_NETCDF_INCLUDE_DIRS ${NETCDF_INCLUDE_DIR})
    set(WRF_NETCDF_LIBRARIES ${NETCDF_LIBRARY})
    set(WRF_NETCDF_LIBRARY_DIRS "")
endif()

set(WRF_CORE_SOURCES
    src/dynamics.cpp
    src/physics.cpp
    src/boundary.cpp
    src/io_netcdf.cpp
)

function(wrf_configure_target target_name)
    target_include_directories(${target_name} PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${WRF_NETCDF_INCLUDE_DIRS}
    )
    if(WRF_NETCDF_LIBRARY_DIRS)
        target_link_directories(${target_name} PRIVATE ${WRF_NETCDF_LIBRARY_DIRS})
    endif()
    target_link_libraries(${target_name} PRIVATE
        OpenMP::OpenMP_CXX
        ${WRF_NETCDF_LIBRARIES}
    )
    target_compile_options(${target_name} PRIVATE
        -Wall -Wextra -Wpedantic
        $<$<CONFIG:Release>:-O3>
        $<$<CONFIG:Debug>:-O0 -g>
    )
    if(WRF_USE_FLOAT32)
        target_compile_definitions(${target_name} PRIVATE WRF_USE_FLOAT32)
    endif()
    if(WRF_OPT_NATIVE)
        target_compile_options(${target_name} PRIVATE
            -O3 -march=native -funroll-loops -ffp-contract=fast
            -fno-math-errno -fno-trapping-math
        )
    endif()
    if(WRF_OPT_LTO)
        target_compile_options(${target_name} PRIVATE -flto)
        target_link_options(${target_name} PRIVATE -flto)
    endif()
    if(WRF_PGO_GEN)
        target_compile_options(${target_name} PRIVATE -fprofile-generate)
        target_link_options(${target_name} PRIVATE -fprofile-generate)
    endif()
    if(WRF_PGO_USE)
        if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
            target_compile_options(${target_name} PRIVATE -fprofile-use -fprofile-correction)
            target_link_options(${target_name} PRIVATE -fprofile-use -fprofile-correction)
        else()
            target_compile_options(${target_name} PRIVATE -fprofile-use)
            target_link_options(${target_name} PRIVATE -fprofile-use)
        endif()
    endif()
endfunction()

add_executable(wrf_cpp
    src/main.cpp
    ${WRF_CORE_SOURCES}
)
wrf_configure_target(wrf_cpp)

enable_testing()

add_executable(test_correctness
    tests/test_correctness.cpp
    ${WRF_CORE_SOURCES}
)
wrf_configure_target(test_correctness)

add_test(NAME correctness COMMAND test_correctness)
