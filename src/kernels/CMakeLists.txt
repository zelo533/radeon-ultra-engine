# rue_kernels: GLSL kernels (compiled and embedded), their registry with CPU references, and rue-kbench.
# Adding a kernel = one .comp file in glsl/ + one .cpp in defs/ (both picked up by GLOB, re-evaluated at every build).
include(RueShaders)

file(GLOB RUE_KERNEL_DEFS CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/defs/*.cpp")
# support/: host-side helpers shared by kernel definitions (activation format, real-data access, CPU references)
file(GLOB RUE_KERNEL_SUPPORT CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/support/*.cpp")
add_library(rue_kernels STATIC kernel.cpp runner.cpp ${RUE_KERNEL_SUPPORT} ${RUE_KERNEL_DEFS})
target_include_directories(rue_kernels PUBLIC "${CMAKE_SOURCE_DIR}/src")
target_link_libraries(rue_kernels PUBLIC rue_vk rue_quant)
# the nemochonk (nc_*) definitions use src/ref/nc_ops as their CPU reference (route, relu2_clamp, gdp_step) and the act32 policy copy a32
if(TARGET rue_ref)
  target_link_libraries(rue_kernels PUBLIC rue_ref)
  target_compile_definitions(rue_kernels PRIVATE RUE_KERNELS_WITH_REF=1)
endif()
rue_add_shaders(rue_kernels SYMBOL rue::kernels::kernel_shaders GLOB "glsl/*.comp"
                INCLUDE_DIRS glsl/include "${CMAKE_SOURCE_DIR}/src/vk/glsl/include")

# The kernel definitions register themselves from static initialisers, so they must be linked whole.
add_executable(rue-kbench kbench_main.cpp)
target_link_libraries(rue-kbench PRIVATE "$<LINK_LIBRARY:WHOLE_ARCHIVE,rue_kernels>")

add_executable(rue_kernels_test kernels_unit_test.cpp)
target_link_libraries(rue_kernels_test PRIVATE "$<LINK_LIBRARY:WHOLE_ARCHIVE,rue_kernels>")
add_test(NAME kernels_unit COMMAND rue_kernels_test)
set_tests_properties(kernels_unit PROPERTIES LABELS unit)

add_executable(rue_kernels_support_test support_test.cpp)
target_link_libraries(rue_kernels_support_test PRIVATE rue_kernels)
add_test(NAME kernels_support COMMAND rue_kernels_support_test)
set_tests_properties(kernels_support PROPERTIES LABELS unit)

add_executable(rue_head_ksample_test head_ksample_test.cpp)
target_include_directories(rue_head_ksample_test PRIVATE "${CMAKE_SOURCE_DIR}/src")
add_test(NAME head_ksample COMMAND rue_head_ksample_test)
set_tests_properties(head_ksample PROPERTIES LABELS unit TIMEOUT 300)

add_executable(rue_head_gumbel_test head_gumbel_test.cpp)
target_include_directories(rue_head_gumbel_test PRIVATE "${CMAKE_SOURCE_DIR}/src")
add_test(NAME head_gumbel COMMAND rue_head_gumbel_test)
set_tests_properties(head_gumbel PROPERTIES LABELS unit TIMEOUT 300)

# GPU: parity of every variant of every kernel on its small awkward shapes, and a short bench of each kernel
add_test(NAME kernels_parity COMMAND rue-kbench parity all)
set_tests_properties(kernels_parity PROPERTIES LABELS gpu TIMEOUT 900)
add_test(NAME kernels_bench_smoke COMMAND rue-kbench bench all --runs 3 --target-us 2000 --pool-mib 512 --warm-ms 20)
set_tests_properties(kernels_bench_smoke PROPERTIES LABELS gpu TIMEOUT 900)
