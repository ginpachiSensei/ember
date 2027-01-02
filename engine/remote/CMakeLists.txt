add_library(ember_remote STATIC src/Server.cpp)
add_library(ember::remote ALIAS ember_remote)

target_include_directories(ember_remote PUBLIC include)
target_link_libraries(ember_remote PUBLIC ember::core PRIVATE ws2_32)
ember_configure_target(ember_remote "engine")

if(EMBER_BUILD_TESTS)
    add_executable(ember_remote_tests ../core/tests/TestMain.cpp tests/ServerTests.cpp)
    target_link_libraries(ember_remote_tests PRIVATE ember::remote doctest::doctest ws2_32)
    ember_configure_target(ember_remote_tests "tests")
    add_test(NAME ember_remote_tests COMMAND ember_remote_tests)
endif()
