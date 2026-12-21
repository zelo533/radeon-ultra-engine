# Component nc: Mistral 5 Nano (GGUF architecture nemochonk). make_ref_engine runs the CPU reference (src/ref/nc_ref.*) behind
# the token-level interface; make_gpu_engine the card engine (nc_model, nc_experts, nc_core, nc_engine) when rue_engine is built.
# With the ref, tok and serve targets present it links them (rue_serve links rue_nc in turn: CMake resolves the cycle of the
# two static libraries).
# nc_hostmoe: the host CPU path for routed experts that miss the VRAM cache (research/m5n/DESIGN.md 3.3). Its scalar form
# includes the card twin src/kernels/defs/nc_host.hpp (header only, needs rue_quant); no Vulkan.
include(CheckCXXCompilerFlag)
find_package(Threads REQUIRED)

set(_nc_avx512_flags -mavx512f -mavx512bw -mavx512vl -mavx512dq -mavx512vnni -mf16c -mfma -mbmi2)
check_cxx_compiler_flag("-mavx512f -mavx512bw -mavx512vl -mavx512dq -mavx512vnni -mf16c -mfma -mbmi2" RUE_NC_HAVE_AVX512_FLAGS)

set(_nc_sources nc.cpp nc_hostmoe.cpp)
if(RUE_NC_HAVE_AVX512_FLAGS AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  list(APPEND _nc_sources nc_hostmoe_avx512.cpp)
  set(_nc_defs RUE_NC_HOSTMOE_AVX512=1)
endif()
add_library(rue_nc STATIC ${_nc_sources})
target_include_directories(rue_nc PUBLIC "${CMAKE_SOURCE_DIR}/src")
target_link_libraries(rue_nc PUBLIC rue_common rue_quant Threads::Threads)
target_compile_definitions(rue_nc PRIVATE ${_nc_defs})
if(TARGET rue_ref AND TARGET rue_tok AND TARGET rue_serve)
  target_compile_definitions(rue_nc PRIVATE RUE_NC_HAVE_REF)
  target_link_libraries(rue_nc PUBLIC rue_ref rue_tok rue_gguf rue_serve)
  # the card engine: ExpertStore (nc_experts), the segmented decode (nc_core), the Engine/Session (nc.cpp)
  if(TARGET rue_engine AND TARGET rue_kernels AND TARGET rue_vk)
    target_sources(rue_nc PRIVATE nc_experts.cpp nc_core.cpp nc_spec.cpp)
    # nc_spec: speculative decoding (verify windows of nc_core; the copy drafter is draft::SuffixAutomaton)
    if(NOT TARGET rue_draft)
      message(FATAL_ERROR "component nc (card engine) needs component draft (draft::SuffixAutomaton)")
    endif()
    target_link_libraries(rue_nc PUBLIC rue_draft)
    # the built-in expert rank (data/m5n-rank.u32: u32 [28][512] pick counts of llama.cpp's routing over the m5n corpus,
    # research/m5n/tools/m5n_route.cpp) as a byte list for nc_experts.cpp
    file(READ "${CMAKE_CURRENT_SOURCE_DIR}/data/m5n-rank.u32" _nc_rank_hex HEX)
    string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," _nc_rank_bytes "${_nc_rank_hex}")
    file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/m5n_rank.inc" "${_nc_rank_bytes}\n")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/data/m5n-rank.u32")
    target_include_directories(rue_nc PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
    target_compile_definitions(rue_nc PRIVATE RUE_NC_HAVE_GPU)
    target_link_libraries(rue_nc PUBLIC rue_kernels rue_vk)
    add_executable(rue-ncgpu nc_gpu_tool.cpp nc_spec_bench.cpp)
    target_link_libraries(rue-ncgpu PRIVATE rue_nc)
    # the Session interface under prefix reuse (checkpoints), against fresh reads (research/m5n/CACHE.md)
    add_executable(rue-ncqa nc_qa.cpp)
    target_link_libraries(rue-ncqa PRIVATE rue_nc)
  endif()
endif()
# the host expert kernels must not fuse a multiply and an add that the card does not fuse
set_source_files_properties(nc_hostmoe.cpp nc_hostmoe_avx512.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
if(RUE_NC_HAVE_AVX512_FLAGS AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  set_source_files_properties(nc_hostmoe_avx512.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off;${_nc_avx512_flags};-O3")
endif()

# bit-exactness of the host expert path against the card twin (nc_host.hpp + ref::a32), every type and ISA, and the
# worker pool (thread counts 1, 3, 6, 16 give the same bits; timeout, cancel, empty miss lists)
if(TARGET rue_ref)
  add_executable(rue_nc_hostmoe_test nc_hostmoe_test.cpp)
  target_link_libraries(rue_nc_hostmoe_test PRIVATE rue_nc rue_ref)
  target_compile_options(rue_nc_hostmoe_test PRIVATE -ffp-contract=off)
  add_test(NAME nc_hostmoe COMMAND rue_nc_hostmoe_test)
  set_tests_properties(nc_hostmoe PROPERTIES LABELS unit TIMEOUT 600)
endif()

# the checkpoint table of the card engine's prefix reuse (nc_ckpt.hpp; no card)
add_executable(rue_nc_ckpt_test nc_ckpt_test.cpp)
target_include_directories(rue_nc_ckpt_test PRIVATE "${CMAKE_SOURCE_DIR}/src")
add_test(NAME nc_ckpt COMMAND rue_nc_ckpt_test)
set_tests_properties(nc_ckpt PROPERTIES LABELS unit TIMEOUT 60)

# throughput of the host expert path: GB/s of expert weights read for 1..10 misses per job, per thread count
add_executable(rue-nc-hostbench nc_hostbench.cpp)
target_link_libraries(rue-nc-hostbench PRIVATE rue_nc)
