# Standalone CMake project for the oracle tools (oracle_tok, oracle_acts, oracle_logits).
# It is NOT part of the top-level rue build: it is configured against the read-only llama.cpp tree on the
# development machine and links its shared libraries, so every tool runs the reference implementation itself.
#
#   cmake -S tools/oracle -B build-oracle -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLAMA_TREE=$RUE_LLAMACPP
#   (done for you by tools/oracle/build.sh on the box)
cmake_minimum_required(VERSION 3.25)
project(rue_oracle CXX)

set(LLAMA_TREE "$ENV{RUE_LLAMACPP}" CACHE PATH "llama.cpp source tree with a finished build/ directory (read-only)")
# ON for the Mistral 5 Nano tree (llama.cpp 77ea610b2, $RUE_LLAMACPP_M5N): model default $RUE_M5N_MODEL, no n-gram shard
option(ORACLE_M5N "build the tools for Mistral 5 Nano (nemochonk) against the m5n llama.cpp tree" OFF)
if(NOT EXISTS "${LLAMA_TREE}/build/bin/libllama.so")
  message(FATAL_ERROR "LLAMA_TREE=${LLAMA_TREE} has no build/bin/libllama.so (set -DLLAMA_TREE or RUE_LLAMACPP)")
endif()
set(B "${LLAMA_TREE}/build")

# llama.cpp itself is built as C++17; the headers of this commit are not checked against newer standards.
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(LLAMA_INC
  ${LLAMA_TREE}/tools/server
  ${LLAMA_TREE}/common
  ${LLAMA_TREE}/vendor
  ${LLAMA_TREE}/include
  ${LLAMA_TREE}/ggml/include
  ${LLAMA_TREE}/tools/mtmd)

# Same defines the tree's own tools get (shared libraries, CPU + Vulkan registered; Vulkan is never selected at run time).
set(LLAMA_DEFS GGML_BACKEND_SHARED GGML_SHARED GGML_USE_CPU GGML_USE_VULKAN LLAMA_SHARED LLAMA_SUBPROCESS)

# Link line copied from the tree's own test-chat (it links the server logic statically).
set(LLAMA_LIBS
  ${B}/tools/server/libserver-context.a
  ${B}/bin/libllama-common.so
  ${B}/common/libllama-common-base.a
  ${B}/bin/libmtmd.so
  ${B}/bin/libllama.so
  ${B}/bin/libggml.so
  ${B}/bin/libggml-cpu.so
  ${B}/bin/libggml-vulkan.so
  ${B}/bin/libggml-base.so
  ${B}/vendor/hash/libvendor-hash.a
  pthread)

foreach(t oracle_tok oracle_acts oracle_logits)
  add_executable(${t} ${t}.cpp)
  target_include_directories(${t} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${LLAMA_INC})
  target_compile_definitions(${t} PRIVATE ${LLAMA_DEFS})
  if(ORACLE_M5N)
    target_compile_definitions(${t} PRIVATE ORACLE_M5N=1)
  endif()
  target_compile_options(${t} PRIVATE -O2 -Wall -Wextra -Wno-unused-parameter)
  target_link_libraries(${t} PRIVATE ${LLAMA_LIBS})
  set_target_properties(${t} PROPERTIES BUILD_RPATH "${B}/bin" INSTALL_RPATH "${B}/bin")
endforeach()
