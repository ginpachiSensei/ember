add_library(ember_runtime STATIC
    src/Engine.cpp
    src/EngineArgs.cpp
    src/RemoteControl.cpp
    src/RemoteScene.cpp
    src/World.cpp
)
add_library(ember::runtime ALIAS ember_runtime)

target_include_directories(ember_runtime PUBLIC include)
target_link_libraries(ember_runtime PUBLIC
    ember::core ember::platform ember::rhi ember::scene ember::asset ember::render ember::debugui
    PRIVATE ember::remote)
ember_configure_target(ember_runtime "engine")

if(EMBER_BUILD_TESTS)
    add_executable(ember_runtime_tests ../core/tests/TestMain.cpp tests/EngineArgsTests.cpp
        tests/RemoteSceneTests.cpp)
    target_link_libraries(ember_runtime_tests PRIVATE ember::runtime doctest::doctest)
    target_include_directories(ember_runtime_tests PRIVATE src)
    ember_configure_target(ember_runtime_tests "tests")
    add_test(NAME ember_runtime_tests COMMAND ember_runtime_tests)
endif()
