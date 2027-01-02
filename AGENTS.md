# Ember: guide for AI agents

Ember is a game engine in C++20 with Vulkan 1.3 and Slang shaders, built to learn how UE5-class rendering
works. Windows + Visual Studio 2022. Read [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) before a
non-trivial change; each large feature has a design document in `docs/design/`.

## Build, test, look

The `ember` MCP server (`tools/mcp/ember_mcp.py`, set up in `.mcp.json`) has tools for all of this:
`build`, `run_tests`, `screenshot`, `list_assets`, and live scene editing (below). Without it, from the repo root:

```powershell
cmake --preset windows                  # once; the first time builds all dependencies (slow)
cmake --build --preset debug --parallel # also compiles shaders and cooks content/
ctest --preset debug
$env:EMBER_DISPLAY = "off"              # no window popping up over the user's work
.\build\apps\sandbox\Debug\ember_sandbox.exe --capture build\out.png --frames 60
```

A change isn't done until:

1. It builds without new warnings (`/W4`).
2. The unit tests pass. Logic that doesn't need a GPU gets a doctest in `engine/<module>/tests/`.
3. If it can affect the picture: you took a screenshot, **looked at it**, and the log has no new warnings
   or errors. Debug builds run the Vulkan validation layer, which reports there. (`loader_get_json` errors come
   from other software on the machine: ignore them.)

Checking rendering changes:

- Use 300+ frames after touching GPU code. A GPU hang only shows up as a lost device about 2 s later.
- A capture uses the built-in test scene unless you pass a scene. `--room` is a closed room for GI work, and
  `--stress 64` is a large city for performance.
- The log says `Unknown argument` for a mistyped flag and carries on with the defaults. Check for it.
- To compare two captures, use `--no-taa`. Small differences on shiny pixels are TAA jitter.
- Measure performance in Release with `--no-vsync --no-async-compute --gpu-times --frames 1500`.

## Where things go

Modules, lowest first: `core`, `remote`, `platform`, `rhi`, `debugui`, `asset`, `scene`, `render`, `runtime`, then `apps/`.
A module depends only on modules below it.

- `engine/<module>/include/ember/<module>/` public headers, `src/` implementation, `tests/` unit tests.
  New `.cpp` files must be added to the module's `CMakeLists.txt`.
- Game logic goes in an `Application` under `apps/` (`apps/sandbox` is the example). Engine services and the
  frame order live in `engine/runtime`.
- No Vulkan types in public `rhi` headers.
- `render` never sees the ECS. `runtime::World` extracts a flat render scene for it each frame.
- Tools never link the renderer or the runtime.

## Code rules

- No exceptions, RTTI or singletons in engine code. Return errors, or fail fast with `EMBER_VERIFY`.
- Refer to resources by `Handle<T>`, and to assets by Guid, never by path.
- Components are plain data; behavior goes in systems that loop over them.
- Match the surrounding code. Comments explain why, in plain words.

**Adding a component:** declare the struct with `EMBER_REFLECT_DECLARE` in a header, list its fields with
`EMBER_REFLECT_BEGIN` / `EMBER_FIELD` / `EMBER_REFLECT_END` in one `.cpp`, and call
`Scene::registerComponent<T>("Name")` at startup, before a scene is loaded. Scene files and the inspector then support it.

## Scene files

`content/scenes/*.scene.json`: `{"version": 1, "entities": [...]}`. Each entity has a `name`, an optional
`id` and `parent` (Guids; parents come before their children) and `components`, keyed by registered name:

```json
{"name": "Lamp", "components": {
  "Transform": {"position": [0, 2, 0], "rotation": [0, 0, 0, 1], "scale": [1, 1, 1]},
  "PointLight": {"color": [1, 0.85, 0.6], "intensity": 8, "range": 6}}}
```

- Meters, +Y up. Rotations are quaternions in x, y, z, w order. Lights shine along their -Z axis.
- `MeshRenderer.model` is an asset's Guid, from the `.meta` file next to the source or `list_assets`.
- Fields and defaults: `engine/scene/include/ember/scene/Components.h`.

**Editing live** is easier than writing the file by hand: `launch` a sandbox, use `describe_components`,
`list_entities`, `create_entity` and `set_component`, check with `live_screenshot`, then `save_scene` and `stop`.
`import_model` brings in new models, and `gpu_stats` measures. There is no undo, and unsaved edits are lost on `stop`. New methods go in `engine/runtime/src/RemoteScene.cpp`
(only needs the scene; add a test) or `RemoteControl.cpp` (needs the engine), plus a tool in `tools/mcp/ember_mcp.py`.

## Traps

- **Cooked formats:** a change to `kCookedModelVersion` (`asset/Cooked.h`) also needs `kCookerVersion`
  (`tools/cooker/main.cpp`), or the cooker keeps the old files as up to date.
- **Shared GPU structs:** keep `engine/render/src/GpuTypes.h` and `shaders/core/` in sync by hand.
- **Shaders:** one task or mesh entry point per `.slang` file. Several in one module lose the device on
  NVIDIA, with no validation error. In fragment shaders, `SV_Position.w` is 1/w.
- **Render graph:** create textures before `addPass`. Execute lambdas copy their captures before setup runs.
- **Geometry access:** after changing how geometry is addressed, check every shader, including the
  depth-only `meshlet_depth.slang` used for shadows.
- **Not in git:** `content/models/` and `content/hdri/`. `tools/fetch-sample-content.ps1` downloads samples.
  Never delete a `.meta` file: it holds the asset's permanent Guid, which scenes refer to.
