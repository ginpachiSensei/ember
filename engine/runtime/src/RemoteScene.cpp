#include "RemoteScene.h"

#include <algorithm>
#include <format>
#include <vector>

namespace ember::runtime {

namespace {

using scene::ComponentType;
using scene::Entity;
using scene::Scene;

constexpr usize kDefaultLimit = 200;

std::string idOf(const Scene& scene, Entity e)
{
    return scene.registry().get<scene::IdComponent>(e).id.toString();
}

const ComponentType* findComponent(const std::string& name)
{
    for (const ComponentType& type : Scene::componentTypes()) {
        if (name == type.name) {
            return &type;
        }
    }
    return nullptr;
}

std::string unknownComponent(const std::string& name)
{
    std::string known;
    for (const ComponentType& type : Scene::componentTypes()) {
        known += (known.empty() ? "" : ", ") + std::string(type.name);
    }
    return std::format("No component '{}'. Registered: {}", name, known);
}

Json describeEntity(Scene& scene, Entity e)
{
    Json json{{"id", idOf(scene, e)}, {"name", scene.name(e)}};
    if (scene.parent(e) != scene::kNullEntity) {
        json["parent"] = idOf(scene, scene.parent(e));
    }
    Json children = Json::array();
    scene.forEachChild(e, [&](Entity child) { children.push_back({{"id", idOf(scene, child)}, {"name", scene.name(child)}}); });
    if (!children.empty()) {
        json["children"] = std::move(children);
    }
    Json components = Json::object();
    for (const ComponentType& type : Scene::componentTypes()) {
        if (const void* data = type.get(scene.registry(), e)) {
            components[type.name] = serialize(data, *type.type);
        }
    }
    json["components"] = std::move(components);
    return json;
}

const char* kindName(FieldKind kind)
{
    switch (kind) {
    case FieldKind::Bool: return "bool";
    case FieldKind::I32: return "i32";
    case FieldKind::U32: return "u32";
    case FieldKind::F32: return "f32";
    case FieldKind::Vec2: return "vec2 [x, y]";
    case FieldKind::Vec3: return "vec3 [x, y, z]";
    case FieldKind::Vec4: return "vec4 [x, y, z, w]";
    case FieldKind::Quat: return "quat [x, y, z, w]";
    case FieldKind::String: return "string";
    case FieldKind::Guid: return "guid";
    case FieldKind::Enum: return "enum";
    case FieldKind::Struct: return "struct";
    }
    return "unknown";
}

Json describeFields(const TypeInfo& type)
{
    Json fields = Json::object();
    for (const FieldInfo& field : type.fields) {
        Json info{{"type", kindName(field.kind)}};
        if (field.kind == FieldKind::Enum) {
            for (const char* name : field.enumNames()) {
                info["values"].push_back(name);
            }
        } else if (field.kind == FieldKind::Struct) {
            info["fields"] = describeFields(field.nested());
        }
        if (field.hints.min != field.hints.max) {
            info["editor_range"] = {field.hints.min, field.hints.max};
        }
        fields[field.name] = std::move(info);
    }
    return fields;
}

RemoteReply describeComponents()
{
    // A throwaway entity, to read each component's defaults from.
    entt::registry scratch;
    const Entity e = scratch.create();
    Json components = Json::object();
    for (const ComponentType& type : Scene::componentTypes()) {
        type.add(scratch, e);
        components[type.name] = {{"fields", describeFields(*type.type)},
                                 {"defaults", serialize(type.get(scratch, e), *type.type)}};
    }
    return {std::move(components), {}};
}

// Case-insensitive, ASCII only.
bool containsText(const std::string& text, const std::string& search)
{
    auto lower = [](char c) { return c >= 'A' && c <= 'Z' ? static_cast<char>(c + 32) : c; };
    return std::search(text.begin(), text.end(), search.begin(), search.end(),
                       [&](char a, char b) { return lower(a) == lower(b); }) != text.end();
}

// params: search (in names), component, limit, offset.
RemoteReply listEntities(Scene& scene, const Json& params)
{
    std::string search;
    if (const auto it = params.find("search"); it != params.end()) {
        if (!it->is_string()) {
            return RemoteReply::fail("search must be a string");
        }
        search = it->get<std::string>();
    }
    const ComponentType* component = nullptr;
    if (const auto it = params.find("component"); it != params.end()) {
        if (!it->is_string()) {
            return RemoteReply::fail("component must be a string");
        }
        component = findComponent(it->get<std::string>());
        if (!component) {
            return RemoteReply::fail(unknownComponent(it->get<std::string>()));
        }
    }
    usize limit = kDefaultLimit;
    usize offset = 0;
    for (auto [key, value] : {std::pair{"limit", &limit}, std::pair{"offset", &offset}}) {
        if (const auto it = params.find(key); it != params.end()) {
            if (!it->is_number_integer() || it->get<f64>() < 0.0) {
                return RemoteReply::fail(std::format("{} must be a whole number, 0 or more", key));
            }
            *value = it->get<usize>();
        }
    }

    Json entities = Json::array();
    usize total = 0;
    // Parents first, children right after them, without recursing.
    std::vector<Entity> stack;
    scene.forEachRoot([&](Entity e) { stack.push_back(e); });
    while (!stack.empty()) {
        const Entity e = stack.back();
        stack.pop_back();
        const usize firstChild = stack.size();
        scene.forEachChild(e, [&](Entity child) { stack.push_back(child); });
        std::reverse(stack.begin() + static_cast<std::ptrdiff_t>(firstChild), stack.end());

        if (!containsText(scene.name(e), search) || (component && !component->has(scene.registry(), e))) {
            continue;
        }
        if (total++ < offset || entities.size() >= limit) {
            continue;
        }
        Json json{{"id", idOf(scene, e)}, {"name", scene.name(e)}};
        if (scene.parent(e) != scene::kNullEntity) {
            json["parent"] = idOf(scene, scene.parent(e));
        }
        for (const ComponentType& type : Scene::componentTypes()) {
            if (type.has(scene.registry(), e)) {
                json["components"].push_back(type.name);
            }
        }
        entities.push_back(std::move(json));
    }
    return {{{"total", total}, {"entities", std::move(entities)}}, {}};
}

// Adds the component if it's missing, then sets the given fields. `values` must have been checked.
void applyComponent(Scene& scene, Entity e, const ComponentType& type, const Json& values)
{
    if (!type.has(scene.registry(), e)) {
        type.add(scene.registry(), e);
    }
    deserialize(type.get(scene.registry(), e), *type.type, values);
}

// params: name, parent (an id), components ({name: {field: value}}).
RemoteReply createEntity(Scene& scene, const Json& params)
{
    const auto name = params.find("name");
    if (name == params.end() || !name->is_string()) {
        return RemoteReply::fail("name is required, as a string");
    }
    Entity parent = scene::kNullEntity;
    std::string error;
    if (params.contains("parent")) {
        parent = entityParam(scene, params, "parent", error);
        if (!error.empty()) {
            return RemoteReply::fail(std::move(error));
        }
    }
    std::vector<std::pair<const ComponentType*, const Json*>> components;
    if (const auto given = params.find("components"); given != params.end()) {
        if (!given->is_object()) {
            return RemoteReply::fail("components must be an object: {\"Transform\": {...}, ...}");
        }
        for (const auto& [key, values] : given->items()) {
            const ComponentType* type = findComponent(key);
            if (!type) {
                return RemoteReply::fail(unknownComponent(key));
            }
            if (error = checkJson(*type->type, values); !error.empty()) {
                return RemoteReply::fail(std::format("{}: {}", key, error));
            }
            components.emplace_back(type, &values);
        }
    }
    const Entity e = scene.create(name->get<std::string>(), parent);
    for (const auto& [type, values] : components) {
        applyComponent(scene, e, *type, *values);
    }
    return {describeEntity(scene, e), {}};
}

// params: id, then name and/or parent (an id, or null to make it a root).
RemoteReply updateEntity(Scene& scene, Entity e, const Json& params)
{
    const auto name = params.find("name");
    if (name != params.end() && !name->is_string()) {
        return RemoteReply::fail("name must be a string");
    }
    if (const auto given = params.find("parent"); given != params.end()) {
        Entity parent = scene::kNullEntity;
        if (!given->is_null()) {
            std::string error;
            parent = entityParam(scene, params, "parent", error);
            if (!error.empty()) {
                return RemoteReply::fail(std::move(error));
            }
        }
        if (!scene.setParent(e, parent)) {
            return RemoteReply::fail("An entity can't be moved under itself or its own descendant");
        }
    }
    if (name != params.end()) {
        scene.registry().get<scene::NameComponent>(e).name = name->get<std::string>();
    }
    return {describeEntity(scene, e), {}};
}

} // namespace

Entity entityParam(const Scene& scene, const Json& params, const char* key, std::string& error)
{
    const auto it = params.find(key);
    if (it == params.end() || !it->is_string()) {
        error = std::format("{} is required: an entity id, from list_entities", key);
        return scene::kNullEntity;
    }
    const std::string text = it->get<std::string>();
    const Entity e = scene.findById(Guid::parse(text).value_or(Guid{}));
    if (e == scene::kNullEntity) {
        error = std::format("No entity with id '{}'", text);
    }
    return e;
}

std::optional<RemoteReply> handleSceneMethod(Scene& scene, const std::string& method, const Json& params)
{
    if (method == "describe_components") {
        return describeComponents();
    }
    if (method == "list_entities") {
        return listEntities(scene, params);
    }
    if (method == "create_entity") {
        return createEntity(scene, params);
    }

    const bool setsComponent = method == "set_component";
    const bool removesComponent = method == "remove_component";
    if (!setsComponent && !removesComponent && method != "get_entity" && method != "update_entity" && method != "delete_entity") {
        return std::nullopt;
    }
    std::string error;
    const Entity e = entityParam(scene, params, "id", error);
    if (!error.empty()) {
        return RemoteReply::fail(std::move(error));
    }
    if (method == "get_entity") {
        return RemoteReply{describeEntity(scene, e), {}};
    }
    if (method == "update_entity") {
        return updateEntity(scene, e, params);
    }
    if (method == "delete_entity") {
        Json result{{"deleted", scene.name(e)}};
        scene.destroy(e);
        return RemoteReply{std::move(result), {}};
    }

    // params: component (its name) and, to set it, values ({field: value}; the others keep theirs).
    const auto component = params.find("component");
    if (component == params.end() || !component->is_string()) {
        return RemoteReply::fail("component is required: a name from describe_components");
    }
    const std::string name = component->get<std::string>();
    const ComponentType* type = findComponent(name);
    if (!type) {
        return RemoteReply::fail(unknownComponent(name));
    }
    if (setsComponent) {
        const Json values = params.value("values", Json::object());
        if (error = checkJson(*type->type, values); !error.empty()) {
            return RemoteReply::fail(std::format("{}: {}", name, error));
        }
        applyComponent(scene, e, *type, values);
    } else {
        if (name == "Transform") {
            return RemoteReply::fail("Every entity needs its Transform");
        }
        if (!type->has(scene.registry(), e)) {
            return RemoteReply::fail(std::format("'{}' has no {}", scene.name(e), name));
        }
        type->remove(scene.registry(), e);
    }
    return RemoteReply{describeEntity(scene, e), {}};
}

} // namespace ember::runtime
