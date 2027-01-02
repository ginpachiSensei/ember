#include "RemoteScene.h"

#include <doctest/doctest.h>

#include <algorithm>

using namespace ember;
using namespace ember::runtime;

namespace {

RemoteReply call(scene::Scene& scene, const std::string& method, const Json& params = Json::object())
{
    std::optional<RemoteReply> reply = handleSceneMethod(scene, method, params);
    REQUIRE(reply);
    return *reply;
}

usize entityCount(scene::Scene& scene)
{
    return call(scene, "list_entities").result["total"].get<usize>();
}

} // namespace

TEST_CASE("remote: create, edit, move and delete an entity")
{
    scene::Scene scene;
    const Json lamp = call(scene, "create_entity",
                           {{"name", "Lamp"}, {"components", {{"Transform", {{"position", {1, 2, 3}}}}, {"PointLight", {{"intensity", 20}}}}}})
                          .result;
    const std::string id = lamp["id"];
    CHECK(lamp["components"]["Transform"]["position"] == Json{1.0, 2.0, 3.0});
    CHECK(lamp["components"]["PointLight"]["range"] == 6.0); // untouched fields keep their defaults

    // Setting one field leaves the others alone.
    call(scene, "set_component", {{"id", id}, {"component", "PointLight"}, {"values", {{"range", 9}}}});
    const Json light = call(scene, "get_entity", {{"id", id}}).result["components"]["PointLight"];
    CHECK(light["range"] == 9.0);
    CHECK(light["intensity"] == 20.0);

    const std::string post = call(scene, "create_entity", {{"name", "Post"}}).result["id"];
    CHECK(call(scene, "update_entity", {{"id", id}, {"parent", post}, {"name", "Bulb"}}).result["parent"] == post);
    CHECK_FALSE(call(scene, "update_entity", {{"id", post}, {"parent", id}}).error.empty()); // a cycle
    CHECK_FALSE(call(scene, "update_entity", {{"id", id}, {"parent", nullptr}}).result.contains("parent"));

    CHECK(call(scene, "remove_component", {{"id", id}, {"component", "PointLight"}}).error.empty());
    CHECK_FALSE(call(scene, "remove_component", {{"id", id}, {"component", "Transform"}}).error.empty());
    call(scene, "delete_entity", {{"id", id}});
    CHECK_FALSE(call(scene, "get_entity", {{"id", id}}).error.empty());
    CHECK(entityCount(scene) == 1);
}

TEST_CASE("remote: mistakes are reported and change nothing")
{
    scene::Scene scene;
    auto create = [&](const char* component, Json values) {
        return call(scene, "create_entity", {{"name", "x"}, {"components", {{component, std::move(values)}}}}).error;
    };
    CHECK(create("PointLihgt", Json::object()).find("PointLight") != std::string::npos); // names what exists
    CHECK(create("PointLight", {{"brightness", 1}}).find("intensity") != std::string::npos);
    CHECK_FALSE(create("PointLight", {{"intensity", "bright"}}).empty());
    CHECK_FALSE(create("PointLight", {{"intensity", 1e300}}).empty()); // would become infinity
    CHECK_FALSE(create("Transform", {{"position", {1, 2}}}).empty());
    CHECK_FALSE(create("Transform", {{"rotation", {0, 0, 0, 0}}}).empty()); // would become NaN
    CHECK_FALSE(create("Animator", {{"clip", -1}}).empty());
    CHECK_FALSE(create("MeshRenderer", {{"model", "helmet"}}).empty());
    CHECK_FALSE(create("Transform", 5).empty());
    CHECK_FALSE(call(scene, "create_entity").error.empty());
    CHECK_FALSE(call(scene, "create_entity", {{"name", "x"}, {"parent", "nope"}}).error.empty());
    CHECK_FALSE(call(scene, "list_entities", {{"limit", -1}}).error.empty());
    CHECK(entityCount(scene) == 0);
    CHECK_FALSE(handleSceneMethod(scene, "format_disk", Json::object()));
}

TEST_CASE("remote: listing filters, pages and keeps children behind their parent")
{
    scene::Scene scene;
    const scene::Entity a = scene.create("House");
    scene.create("Roof", a);
    scene.create("Door", a);
    const scene::Entity light = scene.create("House light");
    scene.registry().emplace<scene::PointLight>(light);

    const Json houses = call(scene, "list_entities", {{"search", "hOUSE"}}).result;
    CHECK(houses["total"] == 2);
    CHECK(call(scene, "list_entities", {{"component", "PointLight"}}).result["entities"][0]["name"] == "House light");

    const Json page = call(scene, "list_entities", {{"limit", 1}, {"offset", 1}}).result;
    CHECK(page["total"] == 4);
    CHECK(page["entities"].size() == 1);

    std::vector<std::string> names;
    const Json all = call(scene, "list_entities").result;
    for (const Json& e : all["entities"]) {
        names.push_back(e["name"]);
    }
    const auto house = std::find(names.begin(), names.end(), "House");
    REQUIRE(names.end() - house >= 3);
    CHECK(house[1] == "Roof");
    CHECK(house[2] == "Door");
}

TEST_CASE("remote: components describe themselves")
{
    scene::Scene scene;
    const Json components = call(scene, "describe_components").result;
    CHECK(components["SpotLight"]["fields"]["color"]["type"] == "vec3 [x, y, z]");
    CHECK(components["SpotLight"]["defaults"]["outerAngle"] == 25.0);
    CHECK(entityCount(scene) == 0);
}
