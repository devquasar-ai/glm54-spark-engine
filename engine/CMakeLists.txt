# The engine: C++20 + CUDA for GB10 (sm_121a) only.
# Each line of work owns one subdirectory with its own CMakeLists.txt; it is picked up when present.
cmake_minimum_required(VERSION 3.28)
if(NOT DEFINED CMAKE_CUDA_COMPILER AND EXISTS /usr/local/cuda-13.0/bin/nvcc)
  set(CMAKE_CUDA_COMPILER /usr/local/cuda-13.0/bin/nvcc)
endif()
set(GPU_ARCH 121 CACHE STRING "121: GB10 (Spark); 120: RTX PRO 6000, single-GPU kernel tests only")
# Block-scaled MMA needs the arch-specific target: compute_121a/sm_121a (see docs/upstream/findings.md#tensor-cores).
set(CMAKE_CUDA_ARCHITECTURES OFF)
project(glm54 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -gencode arch=compute_${GPU_ARCH}a,code=sm_${GPU_ARCH}a --expt-relaxed-constexpr -lineinfo")
set(CMAKE_CXX_FLAGS_RELEASE "-O3")
set(CMAKE_CUDA_FLAGS_RELEASE "-O3")

include_directories(${CMAKE_CURRENT_SOURCE_DIR})

foreach(dir common weights comm experts attn model server tests)
  if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/${dir}/CMakeLists.txt)
    add_subdirectory(${dir})
  endif()
endforeach()

# An example fleet file beside the binaries that read one by default; --fleet FILE reads another.
foreach(dir server comm model)
  configure_file(${CMAKE_CURRENT_SOURCE_DIR}/../fleet/example.conf ${CMAKE_BINARY_DIR}/${dir}/fleet.conf COPYONLY)
endforeach()

# Tests that need no other Spark and no model: `ctest --test-dir BUILD`; tools/test.sh runs these and the rest.
enable_testing()
find_package(CUDAToolkit REQUIRED)
foreach(t evict pool lookup image disk)
  add_executable(${t}_test server/tests/${t}_test.cpp)
  target_link_libraries(${t}_test PRIVATE CUDA::cudart_static)
endforeach()
target_sources(disk_test PRIVATE server/disk.cpp)
# they write into the build folder, not /tmp: the files are opened with O_DIRECT, which a memory file system refuses
set(T ${CMAKE_BINARY_DIR}/test-files)
file(MAKE_DIRECTORY ${T})
add_test(NAME evict COMMAND evict_test)
add_test(NAME pool COMMAND pool_test)
add_test(NAME lookup COMMAND lookup_test)
add_test(NAME image COMMAND image_test)
set_tests_properties(image PROPERTIES ENVIRONMENT "TMPDIR=${T}")
add_test(NAME disk COMMAND disk_test ${T})
add_test(NAME weight_file_rank COMMAND glw_rank_test ${T})
add_test(NAME ring_segments COMMAND python3 -I ${CMAKE_CURRENT_SOURCE_DIR}/comm/tests/seg_model.py)
add_test(NAME ring_races COMMAND python3 -I ${CMAKE_CURRENT_SOURCE_DIR}/comm/tests/race_model.py)
