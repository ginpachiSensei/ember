# Ember

A learning-focused, modern game engine in C++20 with Vulkan 1.3.
The long-term goal is to understand and implement the ideas behind UE5-class tech
(GPU-driven rendering, virtualized geometry, dynamic GI, virtual shadow maps).

![A valley of photoscanned rocks and plants, rendered in real time by Ember](docs/images/valley.jpg)
*Photoscanned valley: 36,000 draws and 23 million triangles in this frame, after culling and LOD.*

| | |
|---|---|
| ![A damaged sci-fi helmet under an HDR sky](docs/images/helmet.jpg) **PBR materials** with image-based lighting, clustered lights, cascaded shadows, glass and TAA | ![A closed room lit through a window, with red and green light bouncing off the walls](docs/images/room-gi.jpg) **Dynamic global illumination**: ray-traced probes (DDGI) plus screen-space GI. The only light is the sun through a window |
| ![City blocks and spheres, each meshlet in its own color](docs/images/meshlets.jpg) **GPU-driven geometry**: mesh shaders, Hi-Z occlusion culling, and streamed cluster LOD in the style of Nanite (debug view: meshlets) | ![The same room with its grid of light probes shown as spheres](docs/images/ddgi-probes.jpg) **Built-in debug views** for every major system (here: the DDGI probes) |

![The editor: performance, memory and render graph panels around the viewport, with the scene tree and inspector](docs/images/editor.jpg)

<sub>Valley models: [Poly Haven](https://polyhaven.com) (CC0). Helmet: "Damaged Helmet" by ctxwing, based on
theblueturtle_'s model, from the Khronos [glTF Sample Assets](https://github.com/KhronosGroup/glTF-Sample-Assets)
(CC BY 4.0 / CC BY-NC 4.0).</sub>

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): how the engine is structured
- [docs/ROADMAP.md](docs/ROADMAP.md): phases and what's done

## Prerequisites (Windows)

1. **Visual Studio 2022** with the "Desktop development with C++" workload (includes CMake).
2. **vcpkg** (C++ package manager). One-time setup in PowerShell:
   ```powershell
   git clone https://github.com/microsoft/vcpkg.git $HOME\vcpkg
   & $HOME\vcpkg\bootstrap-vcpkg.bat -disableMetrics
   [Environment]::SetEnvironmentVariable("VCPKG_ROOT", "$HOME\vcpkg", "User")
   ```
   Then restart your terminal / VS Code so `VCPKG_ROOT` is picked up.
3. No Vulkan SDK needed: vcpkg provides the validation layer and the Slang shader compiler.
   (Install the SDK anyway if you want tools like `vkconfig`.)

## Build and run

**VS Code (recommended):** install the recommended extensions (CMake Tools, C/C++).
`.vscode/settings.json` points CMake Tools at the CMake that ships with Visual Studio.
Pick the `windows` configure preset and the `debug` build preset, then use the
Build / Debug / Run buttons in the status bar. The first configure builds the dependencies
with vcpkg, which takes a few minutes.

**Command line (any PowerShell):** the Visual Studio generator finds the compiler itself,
so only `cmake` has to be on PATH (e.g. `winget install Kitware.CMake`):

```powershell
cmake --preset windows
cmake --build --preset debug
.\build\apps\sandbox\Debug\ember_sandbox.exe
ctest --preset debug            # unit tests
```

Optional sample assets (the Damaged Helmet glTF and a CC0 sky HDR), not stored in git:

```powershell
.fetch-sample-content.ps1
```

Building also cooks `content/` into `build/cooked/` (the `ember_cook` target). New source files get a
`.meta` file with a permanent Guid the first time they're cooked.

**Sandbox controls:** hold the right mouse button and use WASD/QE to fly (Shift = faster,
scroll = speed). F12 saves a screenshot to `screenshots/`. Esc quits.
Shaders in `shaders/` recompile when you save them while the sandbox runs, and assets in `content/`
re-cook and reload the same way. The Scene panel shows the entity hierarchy (drag to reparent), the
Inspector edits any component, and Save/Load write `content/scenes/sandbox.scene.json`.
**Import model...** in the Scene panel (or dropping .glb/.gltf files on the window) copies the
model into `content/models/`, cooks it in the background and places it in front of the camera,
scaled to a sensible size if it's tiny or huge. Animated models start playing their first clip;
the Inspector's Animator picks the clip, speed and playhead.

Useful flags: `--hdr` (photo sky instead of the procedural one), `--scene <file>` (also used by
captures, which otherwise use the built-in scene),
`--capture out.png` (render once assets are loaded, save, exit; add `--capture-ui` to include the UI), `--view 2` (debug views;
13 = motion vectors, best with `--no-taa`; 14 = hardware vs software rasterizer; 15 = diffuse
irradiance, to compare GI on and off; 16 = the ray traced scene, as GI rays see it; 17 = the same with the DDGI probes),
`--camera x,y,z,yaw,pitch`, `--sun azimuth,elevation`, `--import <file.glb>` (repeatable), `--no-taa`,
`--no-ssgi` (no screen-space GI), `--no-ddgi` (no ray-traced probe GI; `--ddgi-cascades <n>`, `--ddgi-spacing <m>`), `--room` (a closed room lit
through a window, for GI tests), `--display <n|off>` (open the window on display n, -1 = the last,
or off screen, without taking the focus; also the `EMBER_DISPLAY` environment variable: handy for
automated captures).

Benchmarking GPU-driven rendering: `--stress 64` replaces the scene with a 64 x 64 block city
(~9.9k draws; the Scene panel's Stress button loads a 48 x 48 one). `--gpu-times` logs each render
pass's median GPU time at exit. To isolate the culling stages, use `--no-frustum`, `--no-occlusion`,
`--no-meshlet-culling` and `--no-mesh-shaders`; `--no-visibility-buffer` switches to forward shading
(depth prepass + main pass) to compare it with the visibility buffer + material resolve.
`--no-sw-raster` and `--sw-raster-px <px>` control the software rasterizer for tiny triangles
(try `--no-lod`, which makes most triangles sub-pixel). `--no-streaming` uploads every model whole
instead of streaming cluster pages, and `--streaming-pool-mb <n>` sizes the page pool (fractions
allowed). The sandbox's `--orbit <seconds>` circles the camera around the scene, for streaming and
LOD tests. For stable numbers, add `--no-vsync` (an idle GPU
clocks down) and `--no-async-compute` (overlapping passes inflate each other's times). Example:
`ember_sandbox --stress 64 --no-vsync --no-async-compute --gpu-times --capture out.png --frames 1500`.

## Working with AI agents

[AGENTS.md](AGENTS.md) tells coding agents how the engine is built, laid out and verified. Most agents
read it on their own (Claude Code does through `CLAUDE.md`).

`tools/mcp/ember_mcp.py` is an [MCP](https://modelcontextprotocol.io) server that gives agents tools:

| Tool | What it does |
|---|---|
| `build` | configures if needed, builds, and returns only the errors and warnings |
| `run_tests` | runs the unit tests |
| `screenshot` | renders a scene off screen from any camera or debug view and returns the image |
| `list_assets` | lists cooked assets with their Guids, and scene files |
| `launch`, `connect`, `stop` | keeps a sandbox running for the live tools below |
| `list_entities`, `get_entity`, `create_entity`, `update_entity`, `delete_entity` | reads and edits the running scene |
| `describe_components`, `set_component`, `remove_component` | the same for components, including ones your game registers |
| `live_screenshot`, `set_camera` | looks at the running scene from anywhere |
| `gpu_stats`, `get_logs` | measures GPU time per pass, culling and memory; reads the app's log |
| `import_model` | copies a glTF model into `content/` and cooks it |
| `save_scene` | writes the running scene to `content/scenes/` |

It needs [uv](https://docs.astral.sh/uv/) (`winget install astral-sh.uv`), which fetches Python and the
server's dependencies. Claude Code finds the server through `.mcp.json` and asks before using it the
first time. **[docs/AI_AGENTS.md](docs/AI_AGENTS.md)** covers other agents, using it with your own game, and
what to do when something doesn't work.

To let an agent edit a scene you have open yourself, start the app with `--remote 47800` and ask the agent
to connect to port 47800. Every program built on `ember::runtime` has this flag. It is off by default and only
accepts connections from the same machine, but there is no password: while it is on, any program you
run can change the scene.

Do the first build from a terminal: it compiles every dependency. Full logs and captures go to `build/agent/`.
