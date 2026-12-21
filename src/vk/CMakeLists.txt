# rue_vk: the Vulkan core (device, arenas, pipelines, recording, profiling). Depends on rue_common only.
find_package(Vulkan REQUIRED)
include(RueShaders)

add_library(rue_vk STATIC gpu_family.cpp context.cpp memory.cpp cache_policy.cpp pipeline.cpp recorder.cpp probe.cpp)
target_include_directories(rue_vk PUBLIC "${CMAKE_SOURCE_DIR}/src")
target_link_libraries(rue_vk PUBLIC rue_common Vulkan::Vulkan ${CMAKE_DL_LIBS})
# cache_policy.cpp defines ioctl() so that the driver's map calls pass through it: the executable must export that symbol
# (the driver and libdrm are loaded at run time and look it up in the dynamic symbol table of the program first)
target_link_options(rue_vk INTERFACE "LINKER:--export-dynamic-symbol=ioctl")
# Vulkan structs are initialised with {sType}: the remaining members are meant to be zero
target_compile_options(rue_vk PUBLIC -Wno-missing-field-initializers)
rue_add_shaders(rue_vk SYMBOL rue::vk::builtin_shaders GLOB "glsl/*.comp" INCLUDE_DIRS glsl/include)

add_executable(rue-vkinfo vkinfo.cpp)
target_link_libraries(rue-vkinfo PRIVATE rue_vk)

add_executable(rue_vk_test vk_unit_test.cpp)
target_link_libraries(rue_vk_test PRIVATE rue_vk)
add_test(NAME vk_unit COMMAND rue_vk_test)
set_tests_properties(vk_unit PROPERTIES LABELS unit)

add_executable(rue_vk_gpu_test vk_gpu_test.cpp)
target_link_libraries(rue_vk_gpu_test PRIVATE rue_vk)
add_test(NAME vk_gpu COMMAND rue_vk_gpu_test)
set_tests_properties(vk_gpu PROPERTIES LABELS gpu)
add_test(NAME vkinfo_gpu COMMAND rue-vkinfo)
set_tests_properties(vkinfo_gpu PROPERTIES LABELS gpu)
add_test(NAME vk_gpu_nomap COMMAND rue_vk_gpu_test)
set_tests_properties(vk_gpu_nomap PROPERTIES LABELS gpu ENVIRONMENT "RUE_NO_DIRECT_MAP=1")

add_executable(rue_cache_policy_test cache_policy_test.cpp)
target_link_libraries(rue_cache_policy_test PRIVATE rue_vk)
add_test(NAME cache_policy_unit COMMAND rue_cache_policy_test)
set_tests_properties(cache_policy_unit PROPERTIES LABELS unit)

add_executable(rue_gpu_family_test gpu_family_test.cpp)
target_link_libraries(rue_gpu_family_test PRIVATE rue_vk)
add_test(NAME gpu_family_unit COMMAND rue_gpu_family_test)
set_tests_properties(gpu_family_unit PROPERTIES LABELS unit)

add_executable(rue_vram_limit_gpu_test vram_limit_gpu_test.cpp)
target_link_libraries(rue_vram_limit_gpu_test PRIVATE rue_vk)
add_test(NAME vram_limit_gpu COMMAND rue_vram_limit_gpu_test)
set_tests_properties(vram_limit_gpu PROPERTIES LABELS gpu)
