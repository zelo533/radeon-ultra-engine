# The `rue` program: info, load, serve, generate, version (docs/USAGE.md).
# Subcommands are registered in main.cpp; add their sources here.
add_executable(rue main.cpp cli_common.cpp serve_cmd.cpp generate_cmd.cpp)
target_compile_definitions(rue PRIVATE RUE_VERSION="${PROJECT_VERSION}")
target_link_libraries(rue PRIVATE rue_engine rue_serve rue_server rue_tok rue_ref)
