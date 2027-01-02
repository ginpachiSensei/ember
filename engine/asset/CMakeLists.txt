find_package(Stb REQUIRED)
find_path(CGLTF_INCLUDE_DIRS "cgltf.h" REQUIRED)
find_package(meshoptimizer CONFIG REQUIRED)

add_library(ember_asset STATIC
    src/Animation.cpp
    src/AssetDatabase.cpp
    src/AssetManager.cpp
    src/Cooked.cpp
    src/GltfLoader.cpp
    src/Meshlets.cpp
    src/Procedural.cpp
    src/StbImpl.cpp
)
add_library(ember::asset ALIAS ember_asset)

target_include_directories(ember_asset PUBLIC include)
target_include_directories(ember_asset SYSTEM PRIVATE ${Stb_INCLUDE_DIR} ${CGLTF_INCLUDE_DIRS})
target_link_libraries(ember_asset PUBLIC ember::core PRIVATE meshoptimizer::meshoptimizer)
ember_configure_target(ember_asset "engine")

if(EMBER_BUILD_TESTS)
    add_executable(ember_asset_tests ../core/tests/TestMain.cpp tests/MeshletTests.cpp tests/ClusterLodTests.cpp tests/AnimationTests.cpp)
    target_link_libraries(ember_asset_tests PRIVATE ember::asset doctest::doctest)
    ember_configure_target(ember_asset_tests "tests")
    add_test(NAME ember_asset_tests COMMAND ember_asset_tests)
endif()
