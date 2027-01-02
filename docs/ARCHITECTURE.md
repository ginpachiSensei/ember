# Ember Architecture

## Decisions

| Topic | Choice | Why |
|---|---|---|
| Language | C++20 | Matches almost all engine/graphics references |
| Graphics API | Vulkan 1.3 (dynamic rendering, synchronization2, timeline semaphores, buffer device address) | Explicit, cross-platform, modern feature set |
| Shaders | Slang (HLSL-compatible), compiled offline to SPIR-V | HLSL syntax used by most references, plus modules and generics |
| Packages | vcpkg manifest (`vcpkg.json`) | Dependencies build automatically on configure |
| ECS | EnTT to start, replaced by our own later | Don't block rendering work on the ECS |
| Windowing | SDL3, hidden inside `platform` | |
| GPU memory | Vulkan Memory Allocator (VMA), hidden inside `rhi` | |

## Principles

1. **Strict layering.** A module only depends on the modules below it.
2. **Data-oriented.** Plain structs in contiguous arrays and systems that loop over them. No deep inheritance.
3. **Handles, not pointers.** Resources are referenced by `Handle<T>` (index + generation), see `core/SlotMap.h`.
4. **Explicit memory.** Hot paths don't call hidden `new`. Allocations go through allocators (coming in phase 2).
5. **Parallel by default.** Work is expressed as jobs, not threads.
6. **Game state and render state are separate.** The game writes, and the renderer reads an extracted snapshot.
7. **Offline work happens offline.** The runtime loads cooked data. Importing and processing live in `tools/`.

Conventions: engine code doesn't throw exceptions (it returns errors or fails fast with `EMBER_VERIFY`), uses no RTTI, no `shared_ptr` and no singletons.

## Layers

```
apps/        sandbox (later: editor, game)
runtime      Engine (services, frame loop), World, Application interface
render       render graph; GPU-driven PBR renderer (visibility buffer or forward): shadows, IBL (async compute), sky, tonemap; shader hot reload
physics / audio / anim                                      (planned)
scene        EnTT world: transforms, hierarchy, scene files
asset        cooked formats, AssetManager (async, ref-counted, hot reload), glTF/HDR importers
debugui      Dear ImGui theme + reflection-driven inspector
rhi          Vulkan device, queues + timelines, swapchain, bindless table, command lists, resources, heaps
platform     window, input, files, threads, time
remote       localhost control port: JSON lines over TCP, on its own thread (transport only)
core         types, log, assert, handles, memory (allocators + tracking), jobs, math, Guid, reflection, JSON

tools/       ember_cooker (links core + asset only), fetch-sample-content.ps1
```

Rules:
- `core` depends on nothing.
- No Vulkan types appear in public `rhi` headers. The backend lives in `rhi/src/vulkan/`.
- `render` never sees the ECS. It consumes a flat **render scene** (instances, lights, cameras) that the runtime fills in.
- Tools never link the renderer or the runtime.

## Repo layout

```
engine/<module>/include/ember/<module>/   public headers  (#include "ember/core/Log.h")
engine/<module>/src/                      implementation
engine/<module>/tests/                    unit tests (doctest)
apps/                                     executables
shaders/                                  Slang sources; shaders/core/ = shared includes
tools/                                    scripts now (fetch-sample-content.ps1), offline tools later
content/                                  source assets (planned)
cmake/                                    build helpers (ember_configure_target)
```

Each module is one static library target: `ember::core`, `ember::platform`, `ember::rhi`, ...

## RHI design

- Thin and explicit, shaped like Vulkan/D3D12 rather than OpenGL.
- **Bindless**: one global descriptor set (sampled images, samplers, storage images) and one pipeline
  layout with 128 bytes of push constants. Shaders index textures by integer and reach buffers
  through 64-bit device addresses (`Vertex* vertices` in Slang). No per-draw descriptor sets.
- Buffers and shaders share **scalar layout** (`-fvk-use-scalar-layout`), so C++ structs in
  `render/src/GpuTypes.h` match `shaders/core/Common.slang` field for field.
- **Resource states**: the RHI tracks each texture's and buffer's state (`ResourceState`) and emits
  the barrier when you ask for a new one. Barriers are batched and recorded together right before the
  next command that needs them. Storage textures stay in GENERAL layout. `discard()` transitions from
  UNDEFINED (contents dropped) and waits for whatever used the same memory before (aliasing).
- **Conventions**: reverse-Z depth (1 = near, clear to 0, `Greater`), flipped viewport so clip
  space is y-up, counter-clockwise front faces (glTF).
- **Queues**: graphics, compute and transfer (`QueueType`). Separate queue families are preferred
  (async compute and the DMA copy engine); without them a type shares the graphics queue. Each queue
  has a **timeline semaphore**; every submission signals the next value and returns it as a
  `SyncPoint`, which other submissions (or the CPU) can wait for. Resources use CONCURRENT sharing
  across the families, so no ownership transfers are needed (the tradeoff: some GPUs then skip
  compression on those images).
- Barriers only name stages their queue supports; stages of other queues are dropped, because that
  work is ordered by the semaphore the submission waits on.
- **Frames in flight** (2): per-frame, per-queue command pools. `beginFrame` waits on the graphics and
  compute timeline values of the frame that last used the slot (no fences). Destruction is deferred
  until that frame and every transfer submitted before the destroy call have finished.
- **Async uploads**: `uploadAsync` copies through one staging buffer on the transfer queue and
  returns a `SyncPoint`; `addFrameWait` makes the frame's graphics work wait on it.
- **Placed resources**: `createHeap` + `createPlacedTexture/Buffer` put resources at chosen offsets
  in one memory block (VMA aliasing), which is what render graph aliasing needs.
- **Optional features** (`Device::features()`): mesh shaders (`VK_EXT_mesh_shader`, task + mesh
  stages) are enabled when the GPU has them; the renderer falls back to indirect draws otherwise.
  Samplers can do min/max reduction (`SamplerDesc::reduction`), which the Hi-Z pyramid uses.
- **GPU timers**: `CommandList::beginTimer/endTimer` write timestamps into a query pool per frame
  slot. When the slot comes around again (its fence has passed), the device reads them back and
  resets the pool from the CPU (`hostQueryReset`). `Device::gpuTimings()` returns them. The render
  graph times every pass, and the editor's "GPU time per pass" panel shows the results.
- The backend is chosen at compile time, so draws don't go through virtual calls.

`rhi::Device` owns the instance, device, swapchain, frame sync and every resource. Resources are handles; destroying one is deferred until the GPU has finished the frames that could use it.

## Renderer design

```
ECS world --extract--> RenderScene --> Render Graph --> RHI
                       (flat arrays)    setup -> compile -> execute
```

- **Render graph** (`render/RenderGraph.h`): rebuilt every frame. Each pass declares what it creates,
  reads and writes, plus a trivially destructible execute lambda. `compile()` then:
  1. culls passes whose writes nobody reads (writes to imported resources always count);
  2. computes each transient resource's lifetime (first..last pass);
  3. places transients in one heap, biggest first, letting resources with disjoint lifetimes share
     memory. Resources touched by async compute are never aliased;
  4. splits passes into per-queue submissions. A pass that needs another queue's results starts a
     new submission that waits on that one's semaphore. Waits on earlier frames' work on imported
     resources are tracked across frames;
  5. creates (or reuses from a per-frame-slot cache) the placed textures and buffers.
  `execute()` records each pass with its barriers, begins/ends rendering for raster passes, submits
  every submission but the last graphics one, which goes into the frame's main list.
- **The frame today** (visibility buffer; async compute passes in brackets):

  ```
  [IBL bake, only when the sky changes]   [light culling: lights -> 16x9x24 clusters]
  skinning (compute: skinned vertices + last frame's positions, only when something is skinned)
  ray tracing scene (new models' BLASes, this frame's TLAS) -> DDGI trace -> DDGI irradiance
  -> DDGI depth (ray queries; only with ray tracing support)
  cull (early) -> visibility (early) -> software raster (early) -> Hi-Z pyramid
  -> cull (late) -> visibility (late) -> software raster (late) -> software raster merge
  -> view depth -> [SSAO -> SSAO blur]
                   [cull (shadows)] -> shadow cascades (4 in one atlas)   <- overlaps SSAO
  -> SSGI trace -> SSGI temporal -> SSGI blur (half res; reads last frame's TAA history)
  material resolve (compute: per pixel, sun + CSM, clustered lights, SSGI / DDGI / IBL diffuse x SSAO,
                    IBL specular, sky; HDR + motion vectors)
  -> transparent (blended draws, CPU sorted back to front, forward lit) -> TAA (history ping-pong) -> bloom (half-res mip chain) -> auto exposure (histogram) -> tonemap -> ImGui
  ```

  Forward shading (`--no-visibility-buffer`, and always without mesh shaders) replaces the
  visibility passes with depth prepasses and the resolve with a main pass that draws the early and
  late lists again and tests GreaterEqual without writing depth, so each pixel is shaded once, plus
  the sky. Push constants only carry addresses and indices.
- **Visibility buffer** (Phase 6). The camera's geometry is rasterized once, into depth plus an
  `R32Uint` id per pixel: `(slot + 1) << 7 | triangle` (0 = background). The task shaders append
  every meshlet they keep to a **visible cluster list** of (draw, meshlet) pairs, one atomic per
  workgroup, and `slot` is the meshlet's place in it; 7 bits cover a meshlet's 124 triangles, 25
  bits the slots. The mesh shader writes the id as `gl_PrimitiveID` (which is why mesh shaders are
  only enabled together with `geometryShader`); opaque fragments just return it, masked ones look up
  their material and alpha test first.
  - *Material resolve* (`material_resolve.slang`, one thread per pixel): id -> cluster -> the
    triangle's three vertices, projected exactly as rasterized; perspective-correct barycentrics
    from 2D homogeneous coordinates (Olano & Greer; no per-vertex divide, so triangles crossing the
    near plane work), and their one-pixel differences, which give position/uv derivatives for
    `SampleGrad` and for normal mapping. Shading is `core/Shading.slang`, the same code the forward
    fragment shader calls.
  - Forward and visibility buffer captures match within 4/255 except along triangle edges
    (fragment `ddx`/`ddy` come from 2x2 quads; the resolve uses exact one-pixel differences). The
    Triangles debug view (11) colors each triangle.
  - *Cost*: on `--stress 64` (big triangles, one cheap material) the visibility passes cost the
    same as the depth prepasses (~0.14 ms), and the resolve costs about the same as the forward
    main pass (~1.0 vs 0.8-1.0 ms; clocks vary from run to run). So nothing is gained yet. The
    payoff comes with dense geometry: tiny triangles make the forward pass shade 2x2 quads that
    are mostly empty, while the resolve shades each pixel once. That is the case the cluster LOD
    DAG and the software rasterizer are for; both feed this same cluster list and id format.
- **Cluster LOD** (Phase 6; [design](design/cluster-lod.md)). Each primitive's meshlets are the
  bottom level of a DAG built by the cooker (meshoptimizer 1.3): group ~16 meshlets
  (`meshopt_partitionClusters`), lock the vertices they share with other groups, simplify the group
  to half (`meshopt_simplifyWithAttributes`, positions + normals + UVs, collapses may cross UV
  seams), split the result into new meshlets, repeat. Simplification never adds vertices, so every
  level uses the primitive's original vertex buffer. The Damaged Helmet goes from 15.5k triangles
  to 29 in 10 levels.
  - Each meshlet stores (`MeshletLod`) the sphere and error of the group it was simplified from
    (*self*) and of the group it is merged into (*parent*). Group errors are at least their
    children's and group spheres contain theirs, so the error seen on screen only grows toward
    the roots.
  - *The cut*: with `DRAW_LOD`, the task shader considers every level of a draw and keeps a meshlet
    when its self error projects under `lodErrorPixels` (default 1) and its parent's doesn't, then
    culls it as before. A meshlet's parent pair is the same numbers as the self pair of what
    replaces its group, and both tests run through one loop body, so two sides of every decision
    always agree: no holes, no overlap. Unit tests check this on the CPU: every cut through a closed
    mesh's DAG uses each edge exactly twice (and they fail if the group borders aren't locked).
  - The cut always uses the camera's view, shadow passes included. The indirect-draw path draws
    level 0. `--no-lod`, `--lod-error <px>`; debug view 12 colors levels.
  - *At scale* (`--stress 64`, Release, RTX 4060): the camera draws 36.9k triangles instead of 476k;
    the visibility pass goes from 0.14 to 0.055 ms and the shadow cascades from 1.62 to 0.41 ms
    (sum of passes 4.28 to 3.66 ms; the GPU clocks down on the lighter frame, as SSAO, which doesn't
    depend on geometry, shows by getting 1.3x slower). At 1 px, captures differ from full detail
    only along silhouettes and in faint shading.
  - Not yet: the flat test launches task workgroups for every level of every visible draw; a
    hierarchy over groups (Nanite's BVH traversal) would skip whole subtrees.
- **Software rasterizer** (Phase 6; [design](design/software-raster.md)). In the visibility
  passes, the task shader sends meshlets whose estimated triangle edge is under `swRasterPixels`
  (default 1) to a compute rasterizer instead of the mesh shaders. These must be opaque or
  double-sided, not skinned, and wholly in front of the near plane. They keep their cluster list
  slots, so ids and the resolve are unchanged.
  - `sw_raster.slang` runs one workgroup per meshlet: 8-bit subpixel fixed point, int64 edge
    functions with the top-left rule, and the hardware's coverage and depth plane. It does a 64-bit
    atomic max of depth and id into a u64 per pixel.
  - One merge pass after the late visibility pass draws a quad per touched 8x8 tile. It writes the
    ids and `SV_Depth` into the visibility and depth buffers (nearest wins) and clears the pixels.
  - Id views match hardware-only captures. On `--stress 64 --no-lod` the geometry passes go from
    0.35 to 0.25 ms. With LOD on the test meshes, few meshlets qualify, and it costs ~0.035 ms.
- **DDGI** (Phase 7; [design](design/ddgi.md)). Irradiance probes in 4 camera-following cascades
  (scrolling toroidal grids, spacing doubling from 0.35 m), updated with hardware ray queries: the
  finest every frame, the coarser ones in turn.
  - Rays trace a fixed-detail proxy of each model: one cut of its cluster LOD DAG, a BLAS per
    mesh. A TLAS is rebuilt per frame.
  - Probes keep octahedral irradiance and distance-moment maps. Sampling blends 8 probes with
    backface and Chebyshev visibility weights, so light doesn't leak through walls.
  - It lights SSGI's misses, transparent surfaces and everything without SSGI. This stops sky light
    leaking into closed rooms.
  - ~0.7-1.0 ms for ~3.8k probes x 128 rays on an RTX 4060.
- **Screen-space GI** (Phase 7; [design](design/ssgi.md)). Diffuse bounce light from what is on
  screen.
  - At half resolution, one cosine-weighted ray per pixel is marched through the view depth.
    A hit reads last frame's lit color (the TAA history, reprojected); a miss reads the
    environment.
  - The result is accumulated over frames (camera reprojection with a depth check) and blurred
    with depth weights.
  - The shading upsamples it, again with depth weights, and uses it in place of the irradiance
    map. SSAO still multiplies it as short-range occlusion.
  - Light bounces once more every frame. It needs TAA. Costs ~0.21 ms at 1600x900 on an
    RTX 4060.
- **Cluster page streaming** (Phase 6; [design](design/cluster-streaming.md)). A streamed model
  keeps only some of its LOD DAG groups in GPU memory: the roots always, finer groups while the
  camera wants them. Each group is a self-contained page in a fixed pool (`--streaming-pool-mb`,
  default 64).
  - The cooker lays out the pages (cooked format v5). The renderer's `ClusterStreamer` owns the
    pool and a per-frame residency table that streamed draws point into.
  - The task shader's cut skips groups that aren't resident and falls back to coarser levels.
    The resident set is kept closed under dependencies, so the cut stays watertight (unit-tested).
  - The camera passes list the groups they draw or lack. The CPU reads the list back, loads the
    missing pages on a worker thread through the transfer queue, and evicts the least recently
    used groups when the pool is full.
  - Skinned and blended models, and the vertex-shader path, keep the full upload.
  - `--no-sw-raster`, `--sw-raster-px <px>`; debug view 14 shows which rasterizer drew each pixel.
    Needs 64-bit buffer atomics.
- **Transparency** (glTF `BLEND` materials). Blended draws go after the binned ones in the Draw
  array, so GPU culling, the depth/visibility passes and everything opaque never see them (scenes
  without glass render exactly as before).
  - The CPU frustum culls them and sorts them back to front by bounding-sphere distance (per draw:
    right for separate objects, wrong where two overlap). The transparent pass draws them over the
    shaded image after the resolve or main pass, with the vertex-shader path on every GPU, alpha
    blending, and depth tested but not written. Double-sided materials draw back faces first, then
    front faces, so a glass sphere's far side shows through its near side.
  - Lighting is `shadePoint`, as for opaque surfaces (sun + cascades, clustered lights, IBL),
    without SSAO, which describes the surface behind. glTF alpha is coverage, so specular fades
    with it too (no transmission or refraction).
  - Motion vectors are blended with alpha 0 or 1: a surface with alpha >= 0.5 replaces the
    background's motion with its own, fainter ones keep the background's.
  - Shadows: each cascade draws its CPU-culled blended casters with a dithered alpha test
    (`psShadowBlend`), so a surface with alpha a blocks about a of the sunlight once the shadow
    filter and TAA average the noise out.
  - Not yet: order-independent transparency, sorting within a draw, transparent objects in SSAO or
    in the Hi-Z pyramid (they never occlude), refraction.
- **Skinning** ([design](design/skinning.md)). The cooker keeps a model's node hierarchy, skins
  and animations (`asset::Rig`) and per-vertex joint weights. Each frame the World samples every
  `Animator`'s clip on the CPU (`asset::sampleAnimation`, step / linear / cubic spline) into node
  and joint matrices, which go to the renderer as `RenderScene::poses`; skinned models without an
  Animator show their rest pose, and rigidly animated nodes just move.
  - The draw list gives each skinned primitive a range of this frame slot's skinned vertex buffers
    and points its Draw there (offset so absolute vertex indices, and so meshlets and index
    buffers, are shared with the static data). A compute pass skins into them first thing in the
    frame, along with each vertex's position under last frame's joints, and every geometry pass
    declares it reads them. Everything downstream (visibility buffer, forward, shadows,
    transparency) treats them as static geometry.
  - Bounds: each joint has a mesh-space sphere around the vertices it moves; moved by its joint
    matrix, the spheres bound the posed mesh (a skinned vertex is a weighted average of points in
    them). Meshlet bounds and the LOD DAG describe the bind pose, so skinned draws skip meshlet
    culling and draw LOD level 0 (`DRAW_FLAG_SKINNED`).
  - Motion vectors use the previous positions, so animated surfaces reproject correctly in TAA
    (debug view 13 shows them). Captures step animations at a fixed 60 Hz.
  - Not yet: morph targets, blending between clips, skinned meshes in the LOD DAG.
- **GPU-driven drawing** (Phase 5). The CPU writes one `gpu::Draw` per primitive instance (transforms,
  this frame's and last frame's, buffer addresses, world bounding sphere, bin) and does no culling.
  - *Culling* (`cull.slang`) tests every draw against every view (camera, each cascade) and appends
    the survivors to **draw lists**, one per view and bin (opaque / double-sided / masked; shadows:
    opaque / masked). A list is a 16-byte header (dispatch size + requested count) in an args buffer
    plus items in a separate buffer, so a draw pass can read one as indirect arguments and the other
    as shader data.
  - *Two-pass occlusion* (camera only): a per-draw visibility bit persists across frames. The early
    pass draws what was visible last frame; its depth builds a **Hi-Z pyramid** (min-reduction
    sampler, reverse-Z, power-of-two size); the late pass tests every draw's projected sphere against
    it, draws the newly visible ones and rewrites the visibility bits.
  - *Mesh shader path*: models are split into **meshlets** (meshoptimizer, 64 vertices / 124
    triangles, with bounding spheres and normal cones), built by the cooker or at upload. Cull passes
    emit task items of up to 32 meshlets; each task workgroup culls its meshlets (frustum, normal
    cone, Hi-Z) and launches one mesh workgroup per survivor. Each task/mesh entry point gets its own
    `.slang` file: with several `TaskPayloadWorkgroupEXT` variables in one SPIR-V module, the NVIDIA
    driver hands mesh shaders an unwritten payload (device lost, validation silent).
  - *Indirect path* (no mesh shaders): the same lists hold `DrawIndirectCommand`s for
    `drawIndirectCount`; vertex shaders pull indices and vertices themselves and get the draw index
    from `firstInstance`.
  - Culling counters go to a readback buffer and show up a frame-slot later in the editor's
    "GPU culling" panel; the Meshlets debug view (10) colors each meshlet.
  - *At scale*: `--stress 64` builds a 64 x 64 block city: 9,901 draws, 288k meshlets, 26.8M
    triangles. From the street-level start camera, frustum culling removes 22% of the draws and Hi-Z
    occlusion 73%. With meshlet culling as well, the depth prepass draws 476k triangles (56x fewer).
    Median GPU times on an RTX 4060 at 1600 x 900 (no vsync, no async compute; sum of the passes):

    | Culling                         | Mesh shaders | Indirect draws |
    |---------------------------------|--------------|----------------|
    | none                            | 16.7 ms      | 32.3 ms        |
    | frustum                         | 9.2 ms       | 17.6 ms        |
    | frustum + occlusion             | 4.2 ms       | 4.5 ms (all)   |
    | + per-meshlet (cone, Hi-Z)      | 3.9 ms       | n/a            |

    Most of the frustum win is in the shadow cascades (7.6 to 1.0 ms), whose views are small; the
    camera passes mostly gain from occlusion (depth prepass 3.4 to 0.15 ms). Light frames leave the
    GPU waiting on the CPU, where it clocks down, so the cheap configurations measure slow; the
    gaps are bigger at equal clocks. Captures are identical across all of them (within 2/255), so
    nothing visible is ever culled.
  The editor's Engine panel shows the compiled graph and can export it as Graphviz.
- **Lighting units**: the sun and IBL are in arbitrary relative units; auto exposure meters the
  scene (10th-90th percentile of log luminance) and maps it to middle grey, then "Compensation (EV)"
  shifts it.
- **Features** (shadows, GI, post) each add passes, so a technique can be swapped (e.g. DDGI to SDF-based GI) without touching the rest.

## Engine loop

A program built on Ember implements `runtime::Application` and calls `runtime::run(app, desc)`.
It never creates a window, a device or a loop of its own:

```cpp
class MyGame final : public runtime::Application {
    bool onInit(runtime::Engine& engine) override;            // build the scene, place the camera
    void onUpdate(runtime::Engine& engine, f32 dt) override;  // game systems
};

int main(int argc, char** argv)
{
    runtime::EngineDesc desc;                                 // title, content paths, settings
    const auto rest = runtime::parseEngineArgs(argc, argv, desc); // what's left is the game's
    MyGame game;
    return runtime::run(game, desc);
}
```

- **`Engine`** owns the services (window, device, renderer, jobs, assets, the ImGui context) and
  shuts them down in one place, in a fixed order. It is passed to every hook; there is no global.
- **`World`** owns the ECS scene and what connects it to the renderer: the GPU copy of each
  referenced model (with hot-reload swaps), the environment, and the render scene snapshot.
- **`Application`** hooks: `onInit`, `onUpdate`, `onImGui`, `onShutdown`.

Each frame, in `Engine::loop`:

1. Platform: input, resize, minimize.
2. Finished asset loads, then hot reload of assets and shaders.
3. `onUpdate`: the game. (A fixed timestep will go here.)
4. Transforms -> model and environment residency -> render scene -> frame stats.
5. `onImGui`.
6. Render, plus screenshots and automated captures (`--capture`).

With `--remote <port>`, step 1 also runs the requests that came in over the control port
(`RemoteControl`): another program, such as the MCP server in `tools/mcp`, can list and edit entities,
take screenshots and save the scene. They run on the main thread between frames, so they never race with
the game, and they go through reflection, so a game's own registered components work too.

`apps/sandbox` is the first such program: its scenes, fly camera and editor panels. A separate
editor or game is a new folder in `apps/` that links `ember::runtime`. The reasoning behind the
module is in [design/runtime-module.md](design/runtime-module.md).

## Frame model (target)

```
Frame N:    [game update N][extract N]
                                     [render-graph build/record N][GPU N]
Frame N+1:                 [game update N+1][extract N+1] ...
```

Fixed timestep for simulation, variable for rendering. Sync points: *extract* and GPU fences.

## Asset pipeline

```
content/ (glb/gltf/hdr + .meta Guid) -> ember_cooker -> build/cooked/<guid>.emodel|.eenv + manifest.json -> AssetManager
                                          (mip chains, meshlets +        (skips sources whose content     (loads on worker threads,
                                           cluster LOD DAG, rig and       hash didn't change and cooker    ref counts, hot reload)
                                           skin weights; BC7 later)       version is the same)
```

- Everything references assets by **Guid**, never by path. The Guid lives in the `.meta` file next to the source.
- The `ember_cook` build target runs the cooker on every build; it's incremental, so it's quick.
- Hot reload: the AssetManager watches the sources of loaded assets, runs the cooker on a changed one
  and reloads it. The game sees a new `version()` and re-uploads.
- Import: `AssetManager::importFile` copies an outside .glb/.gltf (plus a .gltf's buffers and
  images) into `content/models/<name>/`, reusing a folder that already holds the same file, and runs
  the cooker for that one file on a worker. `takeImports()` hands back the Guid (or an error) on the
  main thread; the sandbox then spawns and places the entity (`apps/sandbox/src/Import.cpp`).

## Scene and game state

- `scene::Scene` wraps an EnTT registry. Every entity has an `IdComponent` (Guid), a name, a local
  `Transform`, a computed `WorldTransform` and `Hierarchy` links (parent / first child / siblings).
- Components are plain reflected structs (`EMBER_REFLECT_*`), so scene files, the inspector and
  anything else generic come for free. Register game components with `Scene::registerComponent<T>()`.
- Each frame the game runs systems (plain functions over component views), then *extracts* a flat
  `render::RenderScene`. The renderer never sees entities.

## Memory

- `memory::allocate` counts bytes per `memory::Tag`; `TrackedAllocator` does the same for std containers
  (asset data, job queues and the render scene use it). The Engine panel shows live/peak per tag plus GPU memory.
- `LinearAllocator` / `FrameAllocator` for scratch data (the renderer's draw list lives in frame memory),
  `PoolAllocator<T>` for many same-sized objects.
