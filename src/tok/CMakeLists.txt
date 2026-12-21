add_library(rue_tok STATIC unicode.cpp pretok_tekken.cpp tokenizer.cpp chat.cpp chat_parse.cpp chat_format.cpp chat_mistral.cpp chat_mistral_parse.cpp chat_json.cpp)
target_include_directories(rue_tok PUBLIC "${CMAKE_SOURCE_DIR}/src")
target_link_libraries(rue_tok PUBLIC rue_common rue_gguf rue_json)

add_executable(rue_tok_tool tok_main.cpp)
set_target_properties(rue_tok_tool PROPERTIES OUTPUT_NAME rue-tok)
target_link_libraries(rue_tok_tool PRIVATE rue_tok)

add_executable(rue_tok_test tok_test.cpp)
target_link_libraries(rue_tok_test PRIVATE rue_tok)
target_compile_definitions(rue_tok_test PRIVATE RUE_TOK_TESTDATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/testdata")
add_test(NAME tok COMMAND rue_tok_test)
set_tests_properties(tok PROPERTIES LABELS unit)

add_executable(rue_tok_model_test tok_model_test.cpp)
target_link_libraries(rue_tok_model_test PRIVATE rue_tok)
target_compile_definitions(rue_tok_model_test PRIVATE RUE_TOK_TESTDATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/testdata")
add_test(NAME tok_model COMMAND rue_tok_model_test)
set_tests_properties(tok_model PROPERTIES LABELS model SKIP_RETURN_CODE 77 TIMEOUT 1200)
