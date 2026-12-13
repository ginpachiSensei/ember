add_library(ember_runtime STATIC
    src/World.cpp
)
add_library(ember::runtime ALIAS ember_runtime)

target_include_directories(ember_runtime PUBLIC include)
target_link_libraries(ember_runtime PUBLIC
    ember::core ember::platform ember::rhi ember::scene ember::asset ember::render ember::debugui)
ember_configure_target(ember_runtime "engine")
