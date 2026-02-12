cmake_minimum_required(VERSION 3.20)
project(sorting_bench_gpu LANGUAGES Fortran CXX)

option(ENABLE_OMP_TARGET_OFFLOAD "Enable OpenMP target offload" ON)
option(BUILD_ONEDPL "Build oneDPL/SYCL benchmark target" OFF)
set(OMP_TARGET_OFFLOAD_FLAGS "" CACHE STRING "Extra offload flags (e.g. -gpu=ccall, -fopenmp-targets=spir64)")

if(OMP_TARGET_OFFLOAD_FLAGS STREQUAL "" AND
   (CMAKE_Fortran_COMPILER_ID STREQUAL "NVHPC" OR CMAKE_Fortran_COMPILER_ID STREQUAL "PGI"))
  set(OMP_TARGET_OFFLOAD_FLAGS "-gpu=ccall")
endif()

find_package(OpenMP REQUIRED)

add_executable(sort_bench_gpu src/sort_bench_gpu.f90)
target_link_libraries(sort_bench_gpu PRIVATE OpenMP::OpenMP_Fortran)

if(BUILD_ONEDPL)
  add_executable(sort_bench_onedpl src/sort_bench_onedpl.cpp)
  target_link_libraries(sort_bench_onedpl PRIVATE OpenMP::OpenMP_CXX)
endif()

if(ENABLE_OMP_TARGET_OFFLOAD)
  if(CMAKE_Fortran_COMPILER_ID STREQUAL "NVHPC" OR CMAKE_Fortran_COMPILER_ID STREQUAL "PGI")
    target_compile_options(sort_bench_gpu PRIVATE $<$<COMPILE_LANGUAGE:Fortran>:-mp=gpu>)
    target_link_options(sort_bench_gpu PRIVATE -mp=gpu)

    if(TARGET sort_bench_onedpl)
      message(FATAL_ERROR "BUILD_ONEDPL=ON requires IntelLLVM/oneAPI (oneapi/dpl headers are not provided by NVHPC)")
    endif()

    if(NOT OMP_TARGET_OFFLOAD_FLAGS STREQUAL "")
      separate_arguments(_OFFLOAD_FLAGS NATIVE_COMMAND "${OMP_TARGET_OFFLOAD_FLAGS}")
      target_compile_options(sort_bench_gpu PRIVATE ${_OFFLOAD_FLAGS})
      target_link_options(sort_bench_gpu PRIVATE ${_OFFLOAD_FLAGS})
    endif()

    target_link_options(sort_bench_gpu PRIVATE -Wl,-rpath,/opt/mellanox/hcoll/lib)

  elseif(CMAKE_Fortran_COMPILER_ID MATCHES "IntelLLVM")
    target_compile_options(sort_bench_gpu PRIVATE $<$<COMPILE_LANGUAGE:Fortran>:-fiopenmp -fopenmp-targets=spir64>)
    target_link_options(sort_bench_gpu PRIVATE -fiopenmp -fopenmp-targets=spir64)

    if(TARGET sort_bench_onedpl)
      target_compile_options(sort_bench_onedpl PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-fiopenmp -fopenmp-targets=spir64 -fsycl>)
      target_link_options(sort_bench_onedpl PRIVATE -fiopenmp -fopenmp-targets=spir64 -fsycl)
    endif()

    if(NOT OMP_TARGET_OFFLOAD_FLAGS STREQUAL "")
      separate_arguments(_OFFLOAD_FLAGS NATIVE_COMMAND "${OMP_TARGET_OFFLOAD_FLAGS}")
      target_compile_options(sort_bench_gpu PRIVATE ${_OFFLOAD_FLAGS})
      target_link_options(sort_bench_gpu PRIVATE ${_OFFLOAD_FLAGS})
      if(TARGET sort_bench_onedpl)
        target_compile_options(sort_bench_onedpl PRIVATE ${_OFFLOAD_FLAGS})
        target_link_options(sort_bench_onedpl PRIVATE ${_OFFLOAD_FLAGS})
      endif()
    endif()
  else()
    message(FATAL_ERROR "Unsupported compiler for offload benchmark setup")
  endif()
endif()
