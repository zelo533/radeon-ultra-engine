add_library(rue_common STATIC common.cpp model_kind.cpp)
target_include_directories(rue_common PUBLIC "${CMAKE_SOURCE_DIR}/src")

add_executable(rue_common_test common_test.cpp)
target_link_libraries(rue_common_test PRIVATE rue_common)
add_test(NAME common COMMAND rue_common_test)
set_tests_properties(common PROPERTIES LABELS unit)
