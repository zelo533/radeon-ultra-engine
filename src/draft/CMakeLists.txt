# rue_draft: drafters and the drafting policy (CPU side): the DFlash2 block drafter's reference implementation,
# the suffix/copy drafter, acceptance statistics and the adaptive policy. Sources are globbed so that several
# people can add files without editing this list: dflash2_*.cpp, suffix*.cpp, policy*.cpp, mtp_*.cpp.
file(GLOB RUE_DRAFT_SRC CONFIGURE_DEPENDS
     "${CMAKE_CURRENT_SOURCE_DIR}/dflash2_*.cpp" "${CMAKE_CURRENT_SOURCE_DIR}/suffix*.cpp"
     "${CMAKE_CURRENT_SOURCE_DIR}/policy*.cpp" "${CMAKE_CURRENT_SOURCE_DIR}/mtp_*.cpp")
list(FILTER RUE_DRAFT_SRC EXCLUDE REGEX "_(test|main)\\.cpp$")
if(RUE_DRAFT_SRC)
  find_package(Threads REQUIRED)
  add_library(rue_draft STATIC ${RUE_DRAFT_SRC})
  target_include_directories(rue_draft PUBLIC "${CMAKE_SOURCE_DIR}/src")
  target_link_libraries(rue_draft PUBLIC rue_ref rue_quant rue_gguf rue_common Threads::Threads)
  target_compile_options(rue_draft PRIVATE -march=native)

  # every *_test.cpp is a test (label from the file name: *_model_test.cpp needs the model files), every *_main.cpp a program
  file(GLOB RUE_DRAFT_TESTS CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/*_test.cpp")
  foreach(t IN LISTS RUE_DRAFT_TESTS)
    get_filename_component(n "${t}" NAME_WE)
    add_executable(rue_draft_${n} "${t}")
    target_link_libraries(rue_draft_${n} PRIVATE rue_draft)
    add_test(NAME draft_${n} COMMAND rue_draft_${n})
    if(n MATCHES "_model_test$")
      set_tests_properties(draft_${n} PROPERTIES LABELS model SKIP_RETURN_CODE 77 TIMEOUT 3000)
    else()
      set_tests_properties(draft_${n} PROPERTIES LABELS unit)
    endif()
  endforeach()
  file(GLOB RUE_DRAFT_MAINS CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/*_main.cpp")
  foreach(m IN LISTS RUE_DRAFT_MAINS)
    get_filename_component(n "${m}" NAME_WE)
    string(REPLACE "_main" "" n "${n}")
    string(REPLACE "_" "-" n "${n}")
    add_executable(rue-${n} "${m}")
    target_link_libraries(rue-${n} PRIVATE rue_draft)
  endforeach()
endif()
