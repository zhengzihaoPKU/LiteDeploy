cmake_minimum_required(VERSION 3.19)
project(QwenDeploy)

option(USE_CUDA "Enable CUDA/GPU acceleration" OFF)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

include(CheckCXXCompilerFlag)
if(NOT MSVC)
  check_cxx_compiler_flag("-std=c++17" SUPPORT_CXX17)
  set(CMAKE_CXX_FLAGS "-std=c++17 ${CMAKE_CXX_FLAGS}")
else()
  check_cxx_compiler_flag("/std:c++17" SUPPORT_CXX17)
  set(CMAKE_CXX_FLAGS "/std:c++17 ${CMAKE_CXX_FLAGS}")
endif()

if(USE_CUDA)
  set(ONNXRUNTIME_ROOT_DIR "./3rdparty/onnxruntime-linux-x64-gpu-1.24.4")
  add_definitions(-DUSE_CUDA)
else()
  set(ONNXRUNTIME_ROOT_DIR "./3rdparty/onnxruntime-linux-x64-1.24.4")
endif()

include_directories(${ONNXRUNTIME_ROOT_DIR}/include)
link_directories(${ONNXRUNTIME_ROOT_DIR}/lib)

set(TOKENIZERCPP_ROOT_DIR "./3rdparty/tokenizers-cpp")
add_subdirectory(${TOKENIZERCPP_ROOT_DIR} EXCLUDE_FROM_ALL)

add_executable(QwenDeploy 
    src/main.cpp
    src/model.cpp
    src/chat.cpp
)

target_include_directories(QwenDeploy PRIVATE
    ${ONNXRUNTIME_ROOT_DIR}/include
    ${TOKENIZERCPP_ROOT_DIR}/include
)

target_link_libraries(QwenDeploy
    onnxruntime
    tokenizers_cpp
)
