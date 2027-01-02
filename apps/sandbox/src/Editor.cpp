// Debug/editor UI for the sandbox: scene hierarchy, a reflection-driven inspector, and engine stats.

#include "Sandbox.h"

#include "ember/core/Log.h"
#include "ember/debugui/Inspector.h"
#include "ember/render/RenderGraph.h"

#include <IconsFontAwesome6.h>
#include <imgui.h>
#include <imgui_stdlib.h>

#include <filesystem>
#include <fstream>
#include <vector>

namespace sandbox {

namespace {

constexpr const char* kEntityPayload = "EMBER_ENTITY";

void drawEntityNode(Sandbox& app, runtime::Engine& engine, scene::Entity entity)
{
    scene::Scene& scene = engine.world().scene();
    bool hasChildren = false;
    scene.forEachChild(entity, [&](scene::Entity) { hasChildren = true; });

    ImGuiTreeNodeFlags flags = ImGuiTreeNodeFlags_OpenOnArrow | ImGuiTreeNodeFlags_SpanAvailWidth |
                               ImGuiTreeNodeFlags_DefaultOpen;
    if (!hasChildren) {
        flags |= ImGuiTreeNodeFlags_Leaf;
    }
    if (entity == app.selected) {
        flags |= ImGuiTreeNodeFlags_Selected;
    }
    const char* icon = scene.registry().all_of<scene::DirectionalLight>(entity) ? ICON_FA_SUN
                       : scene.registry().all_of<scene::MeshRenderer>(entity) ? ICON_FA_CUBE
                                                                               : ICON_FA_CIRCLE_NODES;
    const bool open = ImGui::TreeNodeEx(reinterpret_cast<void*>(static_cast<uintptr_t>(entt::to_integral(entity))),
                                        flags, "%s  %s", icon, scene.name(entity).c_str());
    if (ImGui::IsItemClicked() && !ImGui::IsItemToggledOpen()) {
        app.selected = entity;
    }
    // Drag an entity onto another to make it a child.
    if (ImGui::BeginDragDropSource()) {
        ImGui::SetDragDropPayload(kEntityPayload, &entity, sizeof(entity));
        ImGui::Text("%s", scene.name(entity).c_str());
        ImGui::EndDragDropSource();
    }
    if (ImGui::BeginDragDropTarget()) {
        if (const ImGuiPayload* payload = ImGui::AcceptDragDropPayload(kEntityPayload)) {
            scene.setParent(*static_cast<const scene::Entity*>(payload->Data), entity);
        }
        ImGui::EndDragDropTarget();
    }
    if (open) {
        std::vector<scene::Entity> children;
        scene.forEachChild(entity, [&](scene::Entity c) { children.push_back(c); });
        for (scene::Entity child : children) {
            drawEntityNode(app, engine, child);
        }
        ImGui::TreePop();
    }
}

void drawScenePanel(Sandbox& app, runtime::Engine& engine)
{
    ImGui::SetNextWindowPos(ImVec2(ImGui::GetIO().DisplaySize.x - 436, 16), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize(ImVec2(420, 300), ImGuiCond_FirstUseEver);
    ImGui::Begin(ICON_FA_SITEMAP "  Scene");
    scene::Scene& scene = engine.world().scene();

    if (ImGui::Button(ICON_FA_PLUS)) {
        app.selected = scene.create("Entity", app.selected);
    }
    ImGui::SetItemTooltip("New entity (child of the selection)");
    ImGui::SameLine();
    ImGui::BeginDisabled(!scene.valid(app.selected));
    if (ImGui::Button(ICON_FA_TRASH)) {
        scene.destroy(app.selected);
        app.selected = scene::kNullEntity;
    }
    ImGui::EndDisabled();
    ImGui::SetItemTooltip("Delete the selection and its children");
    ImGui::SameLine();
    if (ImGui::Button(ICON_FA_FLOPPY_DISK " Save")) {
        scene.saveFile(app.options.scenePath);
    }
    ImGui::SetItemTooltip("%s", app.options.scenePath.string().c_str());
    ImGui::SameLine();
    if (ImGui::Button(ICON_FA_FOLDER_OPEN " Load")) {
        if (scene.loadFile(app.options.scenePath)) {
            app.selected = scene::kNullEntity;
        }
    }
    ImGui::SameLine();
    if (ImGui::Button(ICON_FA_ROTATE_LEFT " Reset")) {
        app.buildDefaultScene(engine);
    }

    if (ImGui::Button(ICON_FA_FILE_IMPORT "  Import model...")) {
        app.openImportDialog(engine);
    }
    ImGui::SetItemTooltip("A .glb or .gltf from anywhere: copied into content/models/, cooked, and placed in\n"
                          "front of the camera. You can also drop model files on the window.");
    ImGui::SameLine();
    if (const u32 cooking = engine.assets().importsInFlight(); cooking > 0) {
        ImGui::TextDisabled("%s  Cooking %u model%s...", ICON_FA_GEARS, cooking, cooking == 1 ? "" : "s");
    } else if (!app.importMessages.empty()) {
        ImGui::TextDisabled("%s", app.importMessages.back().c_str());
    }
    ImGui::SameLine();
    if (ImGui::Button(ICON_FA_CITY " Stress")) {
        app.buildStressScene(engine, 48);
    }
    ImGui::SetItemTooltip("Replace the scene with a 48 x 48 block city (~5.5k draws) to load GPU culling");
    ImGui::Separator();

    std::vector<scene::Entity> roots;
    scene.forEachRoot([&](scene::Entity e) { roots.push_back(e); });
    for (scene::Entity root : roots) {
        drawEntityNode(app, engine, root);
    }
    // Dropping on empty space makes the entity a root again.
    ImGui::InvisibleButton("##drop-root", ImVec2(-1, std::max(ImGui::GetContentRegionAvail().y, 20.0f)));
    if (ImGui::BeginDragDropTarget()) {
        if (const ImGuiPayload* payload = ImGui::AcceptDragDropPayload(kEntityPayload)) {
            scene.setParent(*static_cast<const scene::Entity*>(payload->Data), scene::kNullEntity);
        }
        ImGui::EndDragDropTarget();
    }
    ImGui::End();
}

void drawInspector(Sandbox& app, runtime::Engine& engine)
{
    ImGui::SetNextWindowPos(ImVec2(ImGui::GetIO().DisplaySize.x - 436, 330), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize(ImVec2(420, 420), ImGuiCond_FirstUseEver);
    ImGui::Begin(ICON_FA_SLIDERS "  Inspector");
    scene::Scene& scene = engine.world().scene();
    const scene::Entity e = app.selected;
    if (!scene.valid(e)) {
        ImGui::TextDisabled("Select an entity in the Scene panel.");
        ImGui::End();
        return;
    }
    entt::registry& registry = scene.registry();
    ImGui::InputText("Name", &registry.get<scene::NameComponent>(e).name);
    ImGui::TextDisabled("id %s", registry.get<scene::IdComponent>(e).id.toString().c_str());

    // Every registered component is drawn by the same reflection-driven code.
    for (const scene::ComponentType& type : scene::Scene::componentTypes()) {
        void* data = type.get(registry, e);
        if (!data) {
            continue;
        }
        ImGui::PushID(type.name);
        const bool open = ImGui::CollapsingHeader(type.name, ImGuiTreeNodeFlags_DefaultOpen | ImGuiTreeNodeFlags_AllowOverlap);
        const bool removable = std::string_view(type.name) != "Transform";
        if (removable) {
            ImGui::SameLine(ImGui::GetContentRegionAvail().x - 10);
            if (ImGui::SmallButton(ICON_FA_XMARK)) {
                type.remove(registry, e);
                ImGui::PopID();
                continue;
            }
        }
        if (open) {
            debugui::inspect(data, *type.type);
            if (std::string_view(type.name) == "MeshRenderer") {
                // Offer the cooked models by name, since Guids aren't typable.
                auto& renderer = *static_cast<scene::MeshRenderer*>(data);
                if (ImGui::BeginCombo("Asset", "Pick a model...")) {
                    if (ImGui::Selectable("Test shapes (built in)")) {
                        renderer.model = kTestSceneModel;
                    }
                    for (const asset::ManifestEntry& entry : engine.assets().manifest().entries) {
                        if (entry.type == asset::AssetType::Model && ImGui::Selectable(entry.source.c_str())) {
                            renderer.model = entry.guid;
                        }
                    }
                    ImGui::EndCombo();
                }
            }
            if (std::string_view(type.name) == "Animator") {
                // Clips by name (the field above is the index), with the playhead as a slider.
                auto& animator = *static_cast<scene::Animator*>(data);
                const scene::MeshRenderer* mesh = registry.try_get<scene::MeshRenderer>(e);
                const asset::Rig* rig = mesh ? engine.world().rig(mesh->model) : nullptr;
                if (!rig || rig->animations.empty()) {
                    ImGui::TextDisabled("The model has no animations.");
                } else {
                    const u32 clip = std::min<u32>(animator.clip, static_cast<u32>(rig->animations.size()) - 1);
                    if (ImGui::BeginCombo("Clip", rig->animations[clip].name.c_str())) {
                        for (u32 c = 0; c < rig->animations.size(); ++c) {
                            if (ImGui::Selectable(rig->animations[c].name.c_str(), c == clip)) {
                                animator.clip = c;
                                animator.time = 0.0f;
                            }
                        }
                        ImGui::EndCombo();
                    }
                    ImGui::SliderFloat("Playhead", &animator.time, 0.0f, rig->animations[clip].duration, "%.2f s");
                }
            }
        }
        ImGui::PopID();
    }

    ImGui::Separator();
    if (ImGui::BeginCombo("##add", ICON_FA_PLUS "  Add component")) {
        for (const scene::ComponentType& type : scene::Scene::componentTypes()) {
            if (!type.has(registry, e) && ImGui::Selectable(type.name)) {
                type.add(registry, e);
            }
        }
        ImGui::EndCombo();
    }
    ImGui::End();
}

const char* queueLabel(render::RGQueue queue)
{
    return queue == render::RGQueue::Graphics ? "graphics" : "async compute";
}

// What the renderer's frame graph compiled into: passes, submissions, transient memory.
void drawRenderGraph(runtime::Engine& engine)
{
    const render::RenderGraph& graph = engine.renderer().graph();
    const render::RGStats& stats = graph.stats();
    const rhi::Device::FrameStats deviceStats = engine.device().lastFrameStats();
    constexpr f64 kMiB = 1024.0 * 1024.0;

    ImGui::Text("%u passes (%u culled), %u submissions, %u barriers", stats.passes, stats.culledPasses,
                deviceStats.submissions, deviceStats.barriers);
    ImGui::Text("Transient memory: %.1f MiB, %.1f MiB without aliasing", static_cast<f64>(stats.transientBytesAliased) / kMiB,
                static_cast<f64>(stats.transientBytes) / kMiB);
    ImGui::TextDisabled("Heap per frame in flight: %.1f MiB", static_cast<f64>(stats.heapBytes) / kMiB);
    for (rhi::QueueType q : {rhi::QueueType::Compute, rhi::QueueType::Transfer}) {
        const rhi::Device::QueueInfo info = engine.device().queueInfo(q);
        ImGui::TextDisabled("%s queue: %s (family %u)", q == rhi::QueueType::Compute ? "Compute" : "Transfer",
                            info.dedicated ? "separate" : "shares graphics", info.family);
    }
    ImGui::TextDisabled("Environment bakes on async compute: %u", engine.renderer().stats().environmentBakes);

    if (ImGui::BeginTable("##passes", 3, ImGuiTableFlags_SizingStretchProp | ImGuiTableFlags_RowBg)) {
        ImGui::TableSetupColumn("Pass");
        ImGui::TableSetupColumn("Queue");
        ImGui::TableSetupColumn("Submission");
        ImGui::TableHeadersRow();
        for (const render::RGPassInfo& pass : graph.passes()) {
            ImGui::TableNextColumn();
            ImGui::TextUnformatted(pass.name);
            ImGui::TableNextColumn();
            ImGui::TextUnformatted(queueLabel(pass.queue));
            ImGui::TableNextColumn();
            if (pass.culled) {
                ImGui::TextDisabled("culled");
            } else {
                const render::RGBatchInfo& batch = graph.batches()[pass.batch];
                ImGui::Text("#%u%s%s", pass.batch, batch.final ? " (main list)" : "",
                            batch.waitBatches.empty() ? "" : " waits");
            }
        }
        ImGui::EndTable();
    }
    if (ImGui::BeginTable("##resources", 3, ImGuiTableFlags_SizingStretchProp | ImGuiTableFlags_RowBg)) {
        ImGui::TableSetupColumn("Transient");
        ImGui::TableSetupColumn("Size @ offset");
        ImGui::TableSetupColumn("Passes");
        ImGui::TableHeadersRow();
        for (const render::RGResourceInfo& r : graph.resources()) {
            if (r.imported || r.firstPass == ~0u) {
                continue;
            }
            ImGui::TableNextColumn();
            ImGui::Text("%s%s", r.name, r.aliasable ? "" : " *");
            ImGui::TableNextColumn();
            ImGui::Text("%.1f @ %.1f MiB", static_cast<f64>(r.size) / kMiB, static_cast<f64>(r.offset) / kMiB);
            ImGui::TableNextColumn();
            ImGui::Text("%u-%u", r.firstPass, r.lastPass);
        }
        ImGui::EndTable();
    }
    ImGui::TextDisabled("* used by async compute, never shares memory");
    if (ImGui::Button(ICON_FA_FILE_EXPORT "  Export Graphviz (.dot)")) {
        const std::filesystem::path path = std::filesystem::absolute("render_graph.dot");
        std::ofstream(path) << graph.toGraphviz();
        EMBER_LOG_INFO("Wrote {} (render it with: dot -Tsvg render_graph.dot -o render_graph.svg)", path.string());
    }
}

void drawEnginePanel(Sandbox& app, runtime::Engine& engine)
{
    // Starts collapsed, next to the main panel; expand it from its title bar.
    ImGui::SetNextWindowPos(ImVec2(432, 16), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize(ImVec2(380, 0), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowCollapsed(true, ImGuiCond_FirstUseEver);
    ImGui::Begin(ICON_FA_MICROCHIP "  Engine");

    if (ImGui::CollapsingHeader(ICON_FA_MEMORY "  Memory", ImGuiTreeNodeFlags_DefaultOpen)) {
        if (ImGui::BeginTable("##memory", 3, ImGuiTableFlags_SizingStretchProp)) {
            ImGui::TableSetupColumn("Tag");
            ImGui::TableSetupColumn("Live");
            ImGui::TableSetupColumn("Peak");
            ImGui::TableHeadersRow();
            for (u8 t = 0; t < static_cast<u8>(memory::Tag::Count); ++t) {
                const auto tag = static_cast<memory::Tag>(t);
                const memory::TagStats s = memory::stats(tag);
                if (s.peakBytes == 0) {
                    continue;
                }
                ImGui::TableNextColumn();
                ImGui::TextUnformatted(memory::tagName(tag));
                ImGui::TableNextColumn();
                ImGui::Text("%.1f KB (%lld)", static_cast<f64>(s.bytes) / 1024.0, static_cast<long long>(s.allocations));
                ImGui::TableNextColumn();
                ImGui::Text("%.1f KB", static_cast<f64>(s.peakBytes) / 1024.0);
            }
            ImGui::EndTable();
        }
        const render::RenderStats& stats = engine.renderer().stats();
        ImGui::TextDisabled("Renderer frame scratch: %.1f / %.0f KB", static_cast<f64>(stats.frameMemoryUsed) / 1024.0,
                            static_cast<f64>(stats.frameMemoryCapacity) / 1024.0);
        const rhi::Device::MemoryUsage gpu = engine.device().gpuMemory();
        ImGui::TextDisabled("GPU memory: %.0f / %.0f MB", static_cast<f64>(gpu.usedBytes) / (1024.0 * 1024.0),
                            static_cast<f64>(gpu.budgetBytes) / (1024.0 * 1024.0));
    }

    if (ImGui::CollapsingHeader(ICON_FA_LIST_CHECK "  Jobs")) {
        ImGui::Text("%u threads (main + %u workers)", engine.jobs().threadCount(), engine.jobs().threadCount() - 1);
        ImGui::TextDisabled("World transforms and asset loads run on the workers.");
    }

    if (ImGui::CollapsingHeader(ICON_FA_DIAGRAM_PROJECT "  Render graph", ImGuiTreeNodeFlags_DefaultOpen)) {
        drawRenderGraph(engine);
    }

    if (ImGui::CollapsingHeader(ICON_FA_BOX_ARCHIVE "  Assets", ImGuiTreeNodeFlags_DefaultOpen)) {
        if (ImGui::Button(ICON_FA_FILE_IMPORT "  Import model...")) {
            app.openImportDialog(engine);
        }
        ImGui::SameLine();
        ImGui::TextDisabled("or drop .glb / .gltf files on the window");
        if (const u32 cooking = engine.assets().importsInFlight(); cooking > 0) {
            ImGui::Text("%s  Cooking %u model%s...", ICON_FA_GEARS, cooking, cooking == 1 ? "" : "s");
        }
        for (const std::string& message : app.importMessages) {
            ImGui::TextDisabled("%s", message.c_str());
        }
        ImGui::Separator();
        ImGui::TextDisabled("Edit a file in content/ and it re-cooks and reloads.");
        for (const asset::ManifestEntry& entry : engine.assets().manifest().entries) {
            ImGui::PushID(entry.cooked.c_str());
            const asset::AssetState state = engine.assets().state(entry.guid);
            ImGui::Text("%s", entry.source.c_str());
            ImGui::SameLine();
            ImGui::TextDisabled("%s v%u", asset::assetStateName(state), engine.assets().version(entry.guid));
            if (state != asset::AssetState::Unloaded) {
                ImGui::SameLine();
                if (ImGui::SmallButton(ICON_FA_ROTATE)) {
                    engine.assets().reload(entry.guid);
                }
            }
            ImGui::PopID();
        }
    }
    ImGui::End();
}

void drawRenderPanel(Sandbox& app, runtime::Engine& engine)
{
    const ImGuiIO& io = ImGui::GetIO();
    render::Renderer& renderer = engine.renderer();
    render::RenderSettings& settings = renderer.settings();

    const runtime::EngineStats& engineStats = engine.stats();

    ImGui::SetNextWindowPos(ImVec2(16, 16), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize(ImVec2(400, 0), ImGuiCond_FirstUseEver);
    ImGui::Begin(ICON_FA_FIRE "  Ember");

    if (ImGui::CollapsingHeader(ICON_FA_GAUGE_HIGH "  Performance", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::Text("%.1f FPS", io.Framerate);
        ImGui::SameLine();
        ImGui::TextDisabled("(%.2f ms)", 1000.0f / io.Framerate);
        ImGui::PlotLines("##frametimes", engineStats.frameTimesMs.data(), static_cast<int>(engineStats.frameTimesMs.size()),
                         static_cast<int>(engineStats.frameTimeIndex), "frame time (ms)", 0.0f, 33.3f, ImVec2(-1, 60));
        const render::RenderStats& stats = renderer.stats();
        ImGui::TextDisabled("%s", engine.device().gpuName());
        ImGui::TextDisabled("%u x %u  |  %u point/spot lights", engine.device().backbufferWidth(),
                            engine.device().backbufferHeight(), stats.lights);
        ImGui::TextDisabled("%u indirect calls", stats.indirectCalls);
    }

    if (ImGui::CollapsingHeader(ICON_FA_STOPWATCH "  GPU time per pass")) {
        f32 graphics = 0.0f;
        f32 compute = 0.0f;
        for (const runtime::PassTime& p : engineStats.passTimes) {
            if (p.depth == 0) {
                (p.queue == rhi::QueueType::Graphics ? graphics : compute) += p.smoothedMs;
            }
        }
        ImGui::Checkbox("Async compute", &settings.asyncCompute);
        ImGui::SetItemTooltip("Off: compute passes run on the graphics queue, so the times add up");
        ImGui::Text("Graphics: %.2f ms", graphics);
        ImGui::Text("Async compute: %.2f ms", compute);
        if (ImGui::BeginTable("##gputimes", 2, ImGuiTableFlags_SizingStretchProp | ImGuiTableFlags_RowBg)) {
            for (const runtime::PassTime& p : engineStats.passTimes) {
                ImGui::TableNextColumn();
                const f32 indent = static_cast<f32>(p.depth) * 12.0f; // Indent(0) would use the default width
                if (indent > 0.0f) {
                    ImGui::Indent(indent);
                }
                if (p.queue == rhi::QueueType::Graphics) {
                    ImGui::TextUnformatted(p.name.c_str());
                } else {
                    ImGui::TextDisabled("%s (async)", p.name.c_str());
                }
                if (indent > 0.0f) {
                    ImGui::Unindent(indent);
                }
                ImGui::TableNextColumn();
                ImGui::Text("%.3f", p.smoothedMs);
            }
            ImGui::EndTable();
        }
        ImGui::TextDisabled("Smoothed. Passes overlapping async");
        ImGui::TextDisabled("compute include each other's time.");
    }

    if (ImGui::CollapsingHeader(ICON_FA_FILTER "  GPU culling", ImGuiTreeNodeFlags_DefaultOpen)) {
        const render::RenderStats& stats = renderer.stats();
        const bool hasMeshShaders = engine.device().features().meshShaders;
        ImGui::BeginDisabled(!hasMeshShaders);
        ImGui::Checkbox("Mesh shaders", &settings.meshShaders);
        ImGui::EndDisabled();
        ImGui::SameLine();
        ImGui::TextDisabled(hasMeshShaders ? (stats.meshShaders ? "(task + mesh)" : "(indirect draws)")
                                           : "(not supported: indirect draws)");
        ImGui::Checkbox("Frustum", &settings.frustumCulling);
        ImGui::SameLine();
        ImGui::Checkbox("Occlusion (Hi-Z)", &settings.occlusionCulling);
        ImGui::BeginDisabled(!stats.meshShaders);
        ImGui::Checkbox("Per-meshlet culling", &settings.meshletCulling);
        ImGui::Checkbox("Visibility buffer", &settings.visibilityBuffer);
        ImGui::EndDisabled();
        ImGui::SameLine();
        ImGui::TextDisabled(stats.visibilityBuffer ? "(ids + resolve)" : "(forward)");
        ImGui::BeginDisabled(!stats.meshShaders);
        ImGui::Checkbox("Cluster LOD", &settings.clusterLod);
        ImGui::SameLine();
        ImGui::SetNextItemWidth(120.0f);
        ImGui::BeginDisabled(!settings.clusterLod);
        ImGui::SliderFloat("Error (px)", &settings.lodErrorPixels, 0.25f, 32.0f, "%.2f", ImGuiSliderFlags_Logarithmic);
        ImGui::EndDisabled();
        ImGui::EndDisabled();
        ImGui::BeginDisabled(!stats.visibilityBuffer);
        ImGui::Checkbox("Software raster", &settings.softwareRaster);
        ImGui::SetItemTooltip("Meshlets with pixel-sized triangles are rasterized by a compute shader\n"
                              "(needs the visibility buffer and 64-bit buffer atomics). See view 'Rasterizer'.");
        ImGui::SameLine();
        ImGui::SetNextItemWidth(120.0f);
        ImGui::BeginDisabled(!settings.softwareRaster);
        ImGui::SliderFloat("Edge (px)", &settings.swRasterPixels, 0.5f, 32.0f, "%.1f", ImGuiSliderFlags_Logarithmic);
        ImGui::EndDisabled();
        ImGui::EndDisabled();

        ImGui::Text("Draws: %u", stats.draws);
        if (stats.skinnedDraws > 0) {
            ImGui::TextDisabled("  skinned %u (%u vertices)", stats.skinnedDraws, stats.skinnedVertices);
        }
        ImGui::TextDisabled("  drawn %u early + %u late", stats.drawsEarly, stats.drawsLate);
        ImGui::TextDisabled("  culled %u frustum, %u occluded", stats.drawsFrustumCulled, stats.drawsOccluded);
        if (stats.transparentDraws > 0) {
            ImGui::Text("Transparent: %u of %u drawn", stats.transparentDrawn, stats.transparentDraws);
            ImGui::SetItemTooltip("Alpha-blended draws: culled and sorted back to front on the CPU, drawn after the\n"
                                  "opaque surfaces are shaded. They don't cast shadows.");
        }
        if (stats.meshShaders) {
            ImGui::Text("Meshlets drawn: %u", stats.meshletsDrawn);
            ImGui::TextDisabled("  culled %u frustum, %u occluded", stats.meshletsFrustumCulled, stats.meshletsOccluded);
            ImGui::TextDisabled("  %u back-facing (normal cone)", stats.meshletsBackfacing);
        }
        ImGui::Text("Triangles: %.1fk", static_cast<f32>(stats.triangles) / 1000.0f);
        if (stats.softwareRaster) {
            ImGui::TextDisabled("  software: %u meshlets, %.1fk triangles", stats.swMeshlets,
                                static_cast<f32>(stats.swTriangles) / 1000.0f);
        }
        if (stats.visibilityBuffer) {
            ImGui::TextDisabled("Cluster list: room for %u", stats.clusterCapacity);
        }
        if (stats.ddgiProbes.x > 0) {
            ImGui::Text("DDGI: %u cascades of %ux%ux%u probes, from %.2f m apart (%u updated)", stats.ddgiCascades,
                        stats.ddgiProbes.x, stats.ddgiProbes.y, stats.ddgiProbes.z, stats.ddgiSpacing, stats.ddgiUpdatedProbes);
        }
        if (stats.streamedModels > 0) {
            constexpr f32 kMiB = 1024.0f * 1024.0f;
            ImGui::Text("Streaming: %u of %u groups resident", stats.residentGroups, stats.streamedGroups);
            ImGui::SetItemTooltip("Cluster page streaming: streamed models keep only the LOD DAG groups their cuts\n"
                                  "use in the page pool; finer ones load when the camera wants them, and groups\n"
                                  "unused for a while are evicted when the pool is full.");
            ImGui::TextDisabled("  pool %.1f of %.1f MiB (all pages %.1f MiB)", static_cast<f32>(stats.streamingPoolUsed) / kMiB,
                                static_cast<f32>(stats.streamingPoolBytes) / kMiB,
                                static_cast<f32>(stats.streamingPageBytes) / kMiB);
            ImGui::TextDisabled("  %u loading, %u requests, %.1f MiB loaded, %llu evicted", stats.loadingGroups,
                                stats.streamingRequests, static_cast<f32>(stats.streamingLoadedBytes) / kMiB,
                                static_cast<unsigned long long>(stats.streamingEvictions));
        }
        ImGui::TextDisabled(stats.visibilityBuffer ? "Counts: the camera's visibility passes."
                                                   : "Counts: the camera's depth prepass.");
    }

    if (ImGui::CollapsingHeader(ICON_FA_CAMERA "  Image", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::Checkbox("Auto exposure", &settings.autoExposure);
        ImGui::SliderFloat(settings.autoExposure ? "Compensation (EV)" : "Exposure (EV)", &settings.exposureEv, -6.0f,
                           6.0f, "%.1f");
        if (settings.autoExposure) {
            ImGui::SliderFloat("Adaptation speed", &settings.autoExposureSpeed, 0.1f, 10.0f, "%.1f");
        }
        const char* tonemappers[] = {"None (clip)", "Reinhard", "ACES (fitted)", "AgX", "Khronos PBR Neutral"};
        int tonemapper = static_cast<int>(settings.tonemapper);
        if (ImGui::Combo("Tonemapper", &tonemapper, tonemappers, IM_ARRAYSIZE(tonemappers))) {
            settings.tonemapper = static_cast<render::Tonemapper>(tonemapper);
        }
        const char* views[] = {"Lit",       "Base color", "Normals",           "Roughness",
                               "Metallic",  "Occlusion",  "Shadow",            "Cascades",
                               "Ambient occlusion", "Lights per cluster", "Meshlets", "Triangles",
                               "LOD levels", "Motion vectors", "Rasterizer", "GI", "Ray traced", "DDGI probes"};
        int view = static_cast<int>(settings.debugView);
        if (ImGui::Combo("Debug view", &view, views, IM_ARRAYSIZE(views))) {
            settings.debugView = static_cast<render::DebugView>(view);
        }
        ImGui::Checkbox("TAA", &settings.taa);
        ImGui::SameLine();
        ImGui::Checkbox("Bloom", &settings.bloom);
        if (settings.bloom) {
            ImGui::SliderFloat("Bloom strength", &settings.bloomStrength, 0.0f, 0.3f, "%.3f");
        }
        ImGui::Checkbox("Screen-space GI", &settings.ssgi);
        ImGui::SetItemTooltip("Diffuse light bounced off what is on screen (last frame's image), instead of\n"
                              "the environment's irradiance and SSAO. Needs TAA. See view 'GI'.");
        if (settings.ssgi) {
            ImGui::SliderFloat("GI ray length", &settings.ssgiRadius, 0.25f, 10.0f, "%.2f m");
            ImGui::SliderFloat("GI thickness", &settings.ssgiThickness, 0.02f, 2.0f, "%.2f m");
        }
        ImGui::Checkbox("DDGI", &settings.ddgi);
        ImGui::SetItemTooltip("Ray traced irradiance probes over the scene: light for what screen-space GI\n"
                              "can't see. Needs ray queries.");
        if (settings.ddgi) {
            ImGui::SliderFloat("DDGI hysteresis", &settings.ddgiHysteresis, 0.5f, 0.995f, "%.3f");
            ImGui::Checkbox("DDGI probe relocation", &settings.ddgiRelocation);
            int cascades = static_cast<int>(settings.ddgiCascades);
            if (ImGui::SliderInt("DDGI cascades", &cascades, 1, 4)) {
                settings.ddgiCascades = static_cast<u32>(cascades);
            }
            ImGui::SliderFloat("DDGI spacing (m)", &settings.ddgiSpacing, 0.1f, 2.0f, "%.2f");
            int rays = static_cast<int>(settings.ddgiRaysPerProbe);
            if (ImGui::SliderInt("DDGI rays per probe", &rays, 32, 256)) {
                settings.ddgiRaysPerProbe = static_cast<u32>(rays);
            }
        }
        ImGui::Checkbox("SSAO", &settings.ssao);
        if (settings.ssao) {
            ImGui::SliderFloat("SSAO radius", &settings.ssaoRadius, 0.05f, 3.0f, "%.2f m");
            ImGui::SliderFloat("SSAO intensity", &settings.ssaoIntensity, 0.0f, 4.0f);
        }
        if (ImGui::Button(ICON_FA_IMAGE "  Screenshot (F12)")) {
            engine.requestScreenshot();
        }
    }

    if (ImGui::CollapsingHeader(ICON_FA_SUN "  Environment", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::SliderFloat("IBL intensity", &settings.iblIntensity, 0.0f, 3.0f);
        ImGui::SliderFloat("Sky intensity", &settings.skyIntensity, 0.0f, 3.0f);
        ImGui::BeginDisabled(!app.hdrSky.isValid());
        bool useHdr = engine.world().environment().isValid();
        if (ImGui::Checkbox("HDR sky (hdri/sky.hdr)", &useHdr)) {
            engine.world().setEnvironment(useHdr ? app.hdrSky : Guid{});
        }
        ImGui::EndDisabled();
        ImGui::TextDisabled("The sun is the \"Sun\" entity: rotate it in the Inspector.");
    }

    if (ImGui::CollapsingHeader(ICON_FA_CIRCLE_HALF_STROKE "  Shadows")) {
        static const u32 sizes[] = {512, 1024, 2048, 4096};
        int index = 0;
        for (int i = 0; i < 4; ++i) {
            if (sizes[i] == settings.shadowMapSize) {
                index = i;
            }
        }
        if (ImGui::Combo("Cascade size", &index, "512\0" "1024\0" "2048\0" "4096\0\0")) {
            settings.shadowMapSize = sizes[index];
        }
        int cascades = static_cast<int>(settings.cascadeCount);
        if (ImGui::SliderInt("Cascades", &cascades, 1, 4)) {
            settings.cascadeCount = static_cast<u32>(cascades);
        }
        ImGui::SliderFloat("Shadow distance", &settings.shadowDistance, 5.0f, 200.0f, "%.0f m");
        ImGui::SliderFloat("Split lambda", &settings.cascadeSplitLambda, 0.0f, 1.0f);
        ImGui::SliderFloat("Depth bias", &settings.shadowBiasConstant, 0.0f, 10.0f);
        ImGui::SliderFloat("Slope bias", &settings.shadowBiasSlope, 0.0f, 10.0f);
        ImGui::SliderFloat("Normal bias (texels)", &settings.shadowNormalBias, 0.0f, 5.0f);
    }

    if (ImGui::CollapsingHeader(ICON_FA_CODE "  Shaders")) {
        ImGui::TextDisabled("Edit any file in shaders/ and save: it recompiles live.");
        const std::string& error = renderer.shaderError();
        if (error.empty()) {
            ImGui::TextColored(ImVec4(0.4f, 0.85f, 0.4f, 1.0f), ICON_FA_CHECK "  All shaders compiled");
        } else {
            ImGui::TextColored(ImVec4(1.0f, 0.4f, 0.3f, 1.0f), ICON_FA_TRIANGLE_EXCLAMATION "  Compile error:");
            ImGui::PushTextWrapPos(0.0f);
            ImGui::TextUnformatted(error.c_str());
            ImGui::PopTextWrapPos();
        }
    }
    ImGui::SliderFloat("Camera speed", &app.fly.speed, 0.1f, 50.0f, "%.1f m/s", ImGuiSliderFlags_Logarithmic);
    ImGui::TextDisabled("Hold right mouse + WASD/QE to fly");
    ImGui::End();
}

} // namespace

void drawEditor(Sandbox& app, runtime::Engine& engine)
{
    drawRenderPanel(app, engine);
    drawScenePanel(app, engine);
    drawInspector(app, engine);
    drawEnginePanel(app, engine);
}

} // namespace sandbox
