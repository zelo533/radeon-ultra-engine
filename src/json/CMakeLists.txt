add_library(rue_json STATIC json.cpp)
target_link_libraries(rue_json PUBLIC rue_common)
target_include_directories(rue_json PUBLIC "${CMAKE_SOURCE_DIR}/src")

add_executable(rue_json_test json_test.cpp)
target_link_libraries(rue_json_test PRIVATE rue_json)
add_test(NAME json COMMAND rue_json_test)
set_tests_properties(json PROPERTIES LABELS unit)
