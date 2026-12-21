cmake_minimum_required(VERSION 3.25)
project(rue VERSION 1.3.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_C_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
add_compile_options(-Wall -Wextra)

# A built llama.cpp tree (build dir = <tree>/build) enables the oracle tests that compare our code against ggml.
set(RUE_ORACLE_LLAMACPP "" CACHE PATH "built llama.cpp tree used as a correctness oracle (optional)")
# Comma-separated list of components to configure; empty = every component present. Lets a developer build
# only the part they own while other parts of the tree are mid-change.
set(RUE_COMPONENTS "" CACHE STRING "components to configure, comma separated (default: all present)")

list(APPEND CMAKE_MODULE_PATH "${CMAKE_SOURCE_DIR}/cmake")
enable_testing()

# Order = dependency order. A component is src/<name>/ with its own CMakeLists.txt defining target rue_<name>;
# headers are included as "<name>/<file>.hpp" (include root is src/).
set(RUE_ALL_COMPONENTS common json gguf quant tok ref draft vk kernels engine nc server cli)
string(REPLACE "," ";" _rue_want "${RUE_COMPONENTS}")
# src/engine/api.cpp dispatches nemochonk files to rue_nc, which is configured after the engine: tell the engine up front whether it will exist.
set(RUE_HAVE_NC OFF)
if(EXISTS "${CMAKE_SOURCE_DIR}/src/nc/CMakeLists.txt" AND (NOT _rue_want OR "nc" IN_LIST _rue_want))
  set(RUE_HAVE_NC ON)
endif()
foreach(c IN LISTS RUE_ALL_COMPONENTS)
  if(_rue_want AND NOT c IN_LIST _rue_want)
    continue()
  endif()
  if(EXISTS "${CMAKE_SOURCE_DIR}/src/${c}/CMakeLists.txt")
    add_subdirectory(src/${c})
  endif()
endforeach()
if(NOT _rue_want AND EXISTS "${CMAKE_SOURCE_DIR}/tests/CMakeLists.txt")
  add_subdirectory(tests)
endif()
