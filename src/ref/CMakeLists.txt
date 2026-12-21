# rue_ref: the CPU reference forward pass of Qwen4-35B-A3B (the model specification in code) and the rue-ref program.
# Depends on rue_common, rue_gguf, rue_quant. Everything here is checked against llama.cpp's CPU backend, whose float
# arithmetic is part of the contract: no fused multiply-add except where the code writes fmaf (ggml's vector code does).
find_package(Threads REQUIRED)

add_library(rue_ref STATIC ggml_math.cpp ops.cpp a32.cpp state_io.cpp ref.cpp dump.cpp nc_ops.cpp nc_ref.cpp nc_dump.cpp)
target_include_directories(rue_ref PUBLIC "${CMAKE_SOURCE_DIR}/src")
target_link_libraries(rue_ref PUBLIC rue_common rue_gguf rue_quant Threads::Threads)
# -march=native: the integer dot products vectorise (and fmaf is an instruction); the results do not depend on it
set(RUE_REF_ARCH "native" CACHE STRING "-march value for rue_ref (empty = compiler default)")
target_compile_options(rue_ref PRIVATE -ffp-contract=off -O3)
if(RUE_REF_ARCH)
  target_compile_options(rue_ref PRIVATE -march=${RUE_REF_ARCH})
endif()

add_executable(rue_ref_tool main.cpp)
set_target_properties(rue_ref_tool PROPERTIES OUTPUT_NAME rue-ref)
target_link_libraries(rue_ref_tool PRIVATE rue_ref)

# pieces that need no model: hash, rope, delta rule, conv shifting, top-k, quantisers, integer dot products vs the decoders
add_executable(rue_ref_unit_test ref_unit_test.cpp)
target_link_libraries(rue_ref_unit_test PRIVATE rue_ref)
target_compile_options(rue_ref_unit_test PRIVATE -ffp-contract=off)
add_test(NAME ref_unit COMMAND rue_ref_unit_test)
set_tests_properties(ref_unit PROPERTIES LABELS unit)

# Mistral 5 Nano (nemochonk) reference math against fixtures from ggml's own CPU ops (tools/oracle/oracle_ncops.cpp)
add_executable(rue_ref_nc_ops_test nc_ops_test.cpp)
target_link_libraries(rue_ref_nc_ops_test PRIVATE rue_ref)
target_compile_options(rue_ref_nc_ops_test PRIVATE -ffp-contract=off)
target_compile_definitions(rue_ref_nc_ops_test PRIVATE RUE_NCOPS_TESTDATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/testdata/ncops")
add_test(NAME ref_nc_ops COMMAND rue_ref_nc_ops_test)
set_tests_properties(ref_nc_ops PROPERTIES LABELS unit)

# on the real files (CPU only): determinism, mode agreement, state handling. Exit 77 = skipped (no RUE_MODEL).
add_executable(rue_ref_model_test ref_model_test.cpp)
target_link_libraries(rue_ref_model_test PRIVATE rue_ref)
add_test(NAME ref_model COMMAND rue_ref_model_test)
set_tests_properties(ref_model PROPERTIES LABELS model SKIP_RETURN_CODE 77 TIMEOUT 3000)

# our dot products and quantisers against ggml's own, on real weight rows: only with -DRUE_ORACLE_LLAMACPP=<built tree>
if(RUE_ORACLE_LLAMACPP)
  set(_ggml_base "${RUE_ORACLE_LLAMACPP}/build/bin/libggml-base.so")
  set(_ggml_cpu "${RUE_ORACLE_LLAMACPP}/build/bin/libggml-cpu.so")
  if(EXISTS "${_ggml_cpu}")
    add_executable(rue_ref_ggml_test ref_ggml_test.cpp)
    target_link_libraries(rue_ref_ggml_test PRIVATE rue_ref "${_ggml_base}" "${_ggml_cpu}")
    target_include_directories(rue_ref_ggml_test PRIVATE "${RUE_ORACLE_LLAMACPP}/ggml/include")
    set_target_properties(rue_ref_ggml_test PROPERTIES BUILD_RPATH "${RUE_ORACLE_LLAMACPP}/build/bin")
    add_test(NAME ref_ggml COMMAND rue_ref_ggml_test)
    set_tests_properties(ref_ggml PROPERTIES LABELS model SKIP_RETURN_CODE 77 TIMEOUT 1200)
  endif()
endif()

# Mode::Act32 against the kernels' own CPU emulations (needs rue_kernels, which links Vulkan; src/ref itself never does):
# only configured when the kernels component is part of the build.
if(EXISTS "${CMAKE_SOURCE_DIR}/src/kernels/CMakeLists.txt" AND (NOT _rue_want OR "kernels" IN_LIST _rue_want))
  add_executable(rue_ref_a32check tools/a32check.cpp)
  set_target_properties(rue_ref_a32check PROPERTIES OUTPUT_NAME rue-ref-a32check)
  target_link_libraries(rue_ref_a32check PRIVATE rue_ref rue_kernels)
  # label model, CPU only: the quantiser copy against the kernels' act32_quantize on real activations, and the operation families
  # against the kernels' CPU emulations (exit 77 = skipped without RUE_MODEL)
  add_test(NAME ref_a32check COMMAND rue_ref_a32check)
  set_tests_properties(ref_a32check PROPERTIES LABELS model SKIP_RETURN_CODE 77 TIMEOUT 1500)
endif()
