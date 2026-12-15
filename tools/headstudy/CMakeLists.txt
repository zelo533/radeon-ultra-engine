# Standalone project: headdump (x_final recorder) against the read-only llama.cpp tree. Not part of the rue build.
cmake_minimum_required(VERSION 3.25)
project(rue_headstudy CXX)
set(LLAMA_TREE "$ENV{RUE_LLAMACPP}" CACHE PATH "llama.cpp tree with build/")
set(B "${LLAMA_TREE}/build")
set(CMAKE_CXX_STANDARD 17)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
add_executable(headdump headdump.cpp)
target_include_directories(headdump PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../oracle ${LLAMA_TREE}/tools/server ${LLAMA_TREE}/common
  ${LLAMA_TREE}/vendor ${LLAMA_TREE}/include ${LLAMA_TREE}/ggml/include ${LLAMA_TREE}/tools/mtmd)
target_compile_definitions(headdump PRIVATE GGML_BACKEND_SHARED GGML_SHARED GGML_USE_CPU GGML_USE_VULKAN LLAMA_SHARED LLAMA_SUBPROCESS)
target_compile_options(headdump PRIVATE -O2 -Wall -Wextra -Wno-unused-parameter)
target_link_libraries(headdump PRIVATE ${B}/tools/server/libserver-context.a ${B}/bin/libllama-common.so ${B}/common/libllama-common-base.a
  ${B}/bin/libmtmd.so ${B}/bin/libllama.so ${B}/bin/libggml.so ${B}/bin/libggml-cpu.so ${B}/bin/libggml-vulkan.so ${B}/bin/libggml-base.so
  ${B}/vendor/hash/libvendor-hash.a pthread)
set_target_properties(headdump PROPERTIES BUILD_RPATH "${B}/bin")
