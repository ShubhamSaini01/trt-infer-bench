cmake_minimum_required(VERSION 3.20)
project(trt_infer_bench LANGUAGES CXX)

# ---- Options ----
option(BUILD_TESTS "Build unit tests" ON)
option(WARN_AS_ERROR "Treat warnings as errors" OFF)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# ---- CUDA toolkit (for cudart) ----
find_package(CUDAToolkit REQUIRED)

# ---- TensorRT: support both $TRT_DIR and system packages ----
set(_TRT_HINT_INCLUDES
    "$ENV{TRT_DIR}/include"
    /usr/include
    /usr/include/x86_64-linux-gnu
    /usr/include/aarch64-linux-gnu
)
set(_TRT_HINT_LIBS
    "$ENV{TRT_DIR}/lib"
    /usr/lib
    /usr/lib/x86_64-linux-gnu
    /usr/lib/aarch64-linux-gnu
)

find_path(TENSORRT_INCLUDE_DIR NvInfer.h HINTS ${_TRT_HINT_INCLUDES})
if(NOT TENSORRT_INCLUDE_DIR)
  message(FATAL_ERROR "TensorRT headers not found (NvInfer.h). Install libnvinfer-dev or set TRT_DIR to your TensorRT root.")
endif()

find_library(TENSORRT_NVINFER      nvinfer      HINTS ${_TRT_HINT_LIBS} REQUIRED)
find_library(TENSORRT_NVONNXPARSER nvonnxparser HINTS ${_TRT_HINT_LIBS} REQUIRED)
# add more later if needed (e.g., nvinfer_plugin)

message(STATUS "TensorRT include: ${TENSORRT_INCLUDE_DIR}")
message(STATUS "TensorRT libs: nvinfer=${TENSORRT_NVINFER} ; nvonnxparser=${TENSORRT_NVONNXPARSER}")
if(DEFINED ENV{TRT_DIR})
  message(STATUS "Using TRT_DIR=$ENV{TRT_DIR}")
endif()

# ---- Library: trt_converter ----
add_library(trt_converter
    src/Converter.cpp
)
target_include_directories(trt_converter
    PUBLIC
      ${CMAKE_SOURCE_DIR}/include
      ${TENSORRT_INCLUDE_DIR}
)
target_link_libraries(trt_converter
	PUBLIC
	CUDA::cudart
    PRIVATE
      ${TENSORRT_NVONNXPARSER}
      ${TENSORRT_NVINFER}
)
if(MSVC)
  target_compile_options(trt_converter PRIVATE /W4 $<$<BOOL:${WARN_AS_ERROR}>:/WX>)
else()
  target_compile_options(trt_converter PRIVATE -Wall -Wextra $<$<BOOL:${WARN_AS_ERROR}>:-Werror>)
endif()

# If using a tarball via TRT_DIR, help the runtime find libs without fiddling with LD_LIBRARY_PATH
if(DEFINED ENV{TRT_DIR})
  set(_TRT_RPATH "$ENV{TRT_DIR}/lib")
  set_target_properties(trt_converter PROPERTIES BUILD_RPATH "${_TRT_RPATH}" INSTALL_RPATH "${_TRT_RPATH}")
endif()

# ---- Optional app: convert (only if present) ----
if(EXISTS "${CMAKE_SOURCE_DIR}/src/convert_main.cpp")
  add_executable(convert src/convert_main.cpp)
  target_link_libraries(convert PRIVATE trt_converter)
  target_include_directories(convert PRIVATE ${CMAKE_SOURCE_DIR}/include)
  if(DEFINED ENV{TRT_DIR})
    set_target_properties(convert PROPERTIES BUILD_RPATH "${_TRT_RPATH}" INSTALL_RPATH "${_TRT_RPATH}")
  endif()
endif()

# ---- Tests (GoogleTest via FetchContent) ----
if(BUILD_TESTS)
  include(FetchContent)
  FetchContent_Declare(
    googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.14.0.zip
  )
  # keep it simple; pthreads off avoids noise on some envs
  set(gtest_disable_pthreads ON CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(googletest)

  enable_testing()

  add_executable(converter_core_tests
      tests/test_engine_key.cpp
      tests/test_onnx_hash.cpp
  )
  target_link_libraries(converter_core_tests PRIVATE
      trt_converter
      GTest::gtest_main
  )
  target_include_directories(converter_core_tests PRIVATE ${CMAKE_SOURCE_DIR}/include)

  include(GoogleTest)
  gtest_discover_tests(converter_core_tests)
endif()

