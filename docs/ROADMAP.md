# Ember Roadmap

Each phase ends with something you can see or measure. Phases 5–8 build the foundations of UE5's
headline features (Nanite, Lumen, Virtual Shadow Maps, TSR).

## Phase 0: Foundations
- [x] CMake + vcpkg project, module layout
- [x] Logging, asserts, `Handle`/`SlotMap` + unit tests
- [x] SDL3 window
- [x] Vulkan 1.3 device, swapchain, frames in flight, clear screen
- [x] Validation clean (layer comes from vcpkg's `vulkan-validationlayers`, no SDK needed)
- [x] Tracy profiler integration (`EMBER_PROFILE_*` macros in `core/Profile.h`)
- [x] Dear ImGui overlay (SDL3 input in `platform`, Vulkan drawing in `rhi`)

## Phase 1: Basic renderer
- [x] RHI resources: buffers, textures, samplers, pipelines, command lists, deferred destruction
- [x] Slang shader compilation (build step + runtime hot reload)
- [x] glTF meshes (cgltf + stb_image) with a fly camera; procedural test shapes
- [x] PBR materials (GGX), image-based lighting (procedural sky or HDR file)
- [x] Directional shadow map (PCF), tonemapping (AgX, ACES, PBR Neutral, Reinhard)

## Phase 2: Engine core
- [x] Allocators (linear, frame, pool, tracked heap) + per-tag memory stats
- [x] Job system (per-thread queues with stealing, counters, parallelFor)
- [x] ECS (EnTT), transforms and hierarchy (parallel world-transform update)
- [x] Asset GUIDs (.meta files), cooker v1 (incremental, parallel), async loading, hot reload
- [x] Reflection + JSON serialization (scene files, meta/manifest, auto-generated inspector)

## Phase 3: Modern RHI
- [x] Bindless descriptors (done early in phase 1: it's the RHI's only binding model)
- [x] Render graph (culling, barriers, transient aliasing, Graphviz export)
- [x] Async compute (IBL bake) + transfer queues (async model uploads); timeline semaphores

## Phase 4: Lighting at scale
- [x] Clustered forward+ lighting (point + spot lights, 16x9x24 clusters, culled on async compute)
- [x] Cascaded shadow maps (4 cascades in one atlas, stable fitting, dithered blending, per-cascade culling)
- [x] Depth prepass, camera frustum culling, motion vectors
- [x] TAA, bloom, SSAO (async compute), histogram auto-exposure

## Phase 5: GPU-driven rendering (base for Nanite)
- [x] Meshlets (meshoptimizer: 64 verts / 124 tris, bounding spheres + normal cones, cooked)
- [x] GPU frustum + two-pass Hi-Z occlusion culling (camera; cascades frustum-culled on async compute)
- [x] Indirect draws / mesh shaders (task shaders cull meshlets; drawIndirectCount fallback)
- [x] Measured at scale: stress city (`--stress`), per-pass GPU timers, meshlet unit tests

## Phase 6: Virtualized geometry (Nanite core)
- [x] Visibility buffer + material resolve (mesh shader path; forward stays as the fallback)
- [x] Cluster LOD DAG (meshoptimizer partitioning + simplification, GPU cut in the task shader)
      ([design](design/cluster-lod.md))
- [x] Compute software rasterizer for tiny triangles ([design](design/software-raster.md))
- [x] Cluster page streaming ([design](design/cluster-streaming.md))

## Content essentials (before Phase 7)
Everyday content a game needs, which the UE5-feature phases skip. Worth doing before GI and VSM:
without them glass, foliage edges and characters can't render correctly.
- [x] Transparency: a sorted forward pass for glTF blend materials after the resolve (lit with the
      same clustered lights and shadows), plus TAA/motion-vector handling for transparent pixels;
      blended surfaces cast dithered shadows
- [x] Skinning: glTF skins and joints in the cooker, GPU skinning (compute, before culling) feeding
      the visibility buffer and shadows, with last frame's pose for motion vectors; glTF animation
      playback (`Animator`) ([design](design/skinning.md))

## Phase 7: Dynamic global illumination (Lumen core)
- [x] Screen-space GI ([design](design/ssgi.md))
- [x] DDGI (ray-traced probes: relocation, camera-following cascades) ([design](design/ddgi.md))
- [ ] Global SDF + surface cache, hybrid screen/SDF/HW-RT tracing

## Phase 8: Virtual shadow maps + temporal upscaling
- [ ] Sparse paged shadow maps with caching
- [ ] TAA upscaler (TSR-like); FSR/DLSS integration

## Phase 9: Game layer
- [x] `runtime` module: the engine owns its services and the frame loop; apps implement `Application`
      ([design](design/runtime-module.md))
- [x] Tools for AI agents: MCP server (`tools/mcp`) and the remote control port (`engine/remote`)
- [ ] Jolt physics, animation, audio (miniaudio), scripting, ImGui editor

## Phase 10: Scale
- [ ] World streaming + HLOD, virtual texturing, hardware ray tracing, networking

## Key references
- *Real-Time Rendering* (4th ed.), *Game Engine Architecture* (Gregory)
- Karis, "Nanite: A Deep Dive" (SIGGRAPH 2021)
- Wright, "Lumen: Real-time Global Illumination in UE5" (SIGGRAPH 2022)
- Majercik et al., "Dynamic Diffuse Global Illumination"
- O'Donnell, "FrameGraph" (GDC 2017); Haar & Aaltonen, "GPU-Driven Rendering Pipelines" (SIGGRAPH 2015)
- Code to read: Godot 4, The Forge, Wicked Engine, zeux/niagara, UE5 source
