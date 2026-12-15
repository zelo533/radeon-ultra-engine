find_package(Threads REQUIRED)

add_library(rue_server STATIC http.cpp api.cpp server.cpp dummy_backend.cpp)
target_link_libraries(rue_server PUBLIC rue_common rue_json Threads::Threads)
target_include_directories(rue_server PUBLIC "${CMAKE_SOURCE_DIR}/src")

add_executable(rue-server-dummy dummy_main.cpp)
target_link_libraries(rue-server-dummy PRIVATE rue_server)

add_executable(rue_server_test server_test.cpp)
target_link_libraries(rue_server_test PRIVATE rue_server)
add_test(NAME server COMMAND rue_server_test)
set_tests_properties(server PROPERTIES LABELS unit)

# End-to-end: starts rue-server-dummy on a free port and talks HTTP to it (Python standard library only).
find_program(RUE_PYTHON3 python3)
if(RUE_PYTHON3)
  add_test(NAME server_integration
           COMMAND ${RUE_PYTHON3} ${CMAKE_CURRENT_SOURCE_DIR}/integration_test.py $<TARGET_FILE:rue-server-dummy>)
  set_tests_properties(server_integration PROPERTIES LABELS integration TIMEOUT 300)
endif()
