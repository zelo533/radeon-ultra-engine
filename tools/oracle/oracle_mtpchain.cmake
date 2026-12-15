# Standalone project for oracle_mtpchain (not part of the rue build). Copied to $RUE_DEV/oracle-mtpchain-src/CMakeLists.txt
# by oracle_mtpchain.sh; same libraries as src/ref/tools/CMakeLists.txt (oracle_mtp).
cmake_minimum_required(VERSION 3.25)
project(rue_oracle_mtpchain CXX)
set(LLAMA_TREE "$ENV{RUE_LLAMACPP}" CACHE PATH "llama.cpp source tree with a finished build/ directory (read-only)")
set(ORACLE_DIR "" CACHE PATH "tools/oracle (for oracle_common.h and the .cpp)")
set(B "${LLAMA_TREE}/build")
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(LLAMA_INC ${LLAMA_TREE}/tools/server ${LLAMA_TREE}/common ${LLAMA_TREE}/vendor ${LLAMA_TREE}/include ${LLAMA_TREE}/ggml/include ${LLAMA_TREE}/tools/mtmd)
set(LLAMA_DEFS GGML_BACKEND_SHARED GGML_SHARED GGML_USE_CPU GGML_USE_VULKAN LLAMA_SHARED LLAMA_SUBPROCESS)
set(LLAMA_LIBS ${B}/tools/server/libserver-context.a ${B}/bin/libllama-common.so ${B}/common/libllama-common-base.a ${B}/bin/libmtmd.so
  ${B}/bin/libllama.so ${B}/bin/libggml.so ${B}/bin/libggml-cpu.so ${B}/bin/libggml-vulkan.so ${B}/bin/libggml-base.so
  ${B}/vendor/hash/libvendor-hash.a pthread)
add_executable(oracle_mtpchain ${ORACLE_DIR}/oracle_mtpchain.cpp)
target_include_directories(oracle_mtpchain PRIVATE ${ORACLE_DIR} ${LLAMA_INC})
target_compile_definitions(oracle_mtpchain PRIVATE ${LLAMA_DEFS})
target_compile_options(oracle_mtpchain PRIVATE -O2 -Wall -Wextra -Wno-unused-parameter)
target_link_libraries(oracle_mtpchain PRIVATE ${LLAMA_LIBS})
set_target_properties(oracle_mtpchain PROPERTIES BUILD_RPATH "${B}/bin" INSTALL_RPATH "${B}/bin")
