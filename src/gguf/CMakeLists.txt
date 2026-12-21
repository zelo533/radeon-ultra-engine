add_library(rue_gguf STATIC gguf.cpp)
target_include_directories(rue_gguf PUBLIC "${CMAKE_SOURCE_DIR}/src")
target_link_libraries(rue_gguf PUBLIC rue_common)

add_executable(rue_gguf_tool rue_gguf_main.cpp)
set_target_properties(rue_gguf_tool PROPERTIES OUTPUT_NAME rue-gguf)
target_link_libraries(rue_gguf_tool PRIVATE rue_gguf)

add_executable(rue_gguf_test gguf_test.cpp)
target_link_libraries(rue_gguf_test PRIVATE rue_gguf)
add_test(NAME gguf COMMAND rue_gguf_test)
set_tests_properties(gguf PROPERTIES LABELS unit)

add_executable(rue_gguf_model_test gguf_model_test.cpp)
target_link_libraries(rue_gguf_model_test PRIVATE rue_gguf)
add_test(NAME gguf_model COMMAND rue_gguf_model_test)
set_tests_properties(gguf_model PROPERTIES LABELS model SKIP_RETURN_CODE 77)

add_executable(rue_model_kind_test model_kind_test.cpp)
target_link_libraries(rue_model_kind_test PRIVATE rue_gguf)
add_test(NAME model_kind COMMAND rue_model_kind_test)
set_tests_properties(model_kind PROPERTIES LABELS unit)
