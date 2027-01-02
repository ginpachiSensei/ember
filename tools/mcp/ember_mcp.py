# /// script
# requires-python = ">=3.11"
# dependencies = ["mcp>=2.4,<3"]
# ///
"""ember_mcp: lets AI agents build, test and look at an Ember project, over MCP (stdio).

    uv run --script tools/mcp/ember_mcp.py

It is a separate process, not part of the engine, so it survives engine crashes and rebuilds.
stdout carries the MCP protocol: never print() here, and never let a child process inherit it.
"""

import asyncio
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Literal

from mcp.server import MCPServer
from mcp.server.mcpserver import Context, Image
from mcp.server.mcpserver.exceptions import ToolError

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build"
CONTENT = ROOT / "content"
OUTPUT = BUILD / "agent"  # full logs and captures; build/ is not in git

Config = Literal["debug", "release"]

# In the order of render::DebugView (engine/render/include/ember/render/Renderer.h).
View = Literal[
    "lit", "base_color", "normals", "roughness", "metallic", "occlusion", "shadow", "cascades",
    "ambient_occlusion", "light_complexity", "meshlets", "triangles", "lod_levels", "motion_vectors",
    "rasterizer", "global_illumination", "ray_traced", "ddgi_probes",
]
VIEWS: tuple[str, ...] = View.__args__

mcp = MCPServer(
    "ember",
    instructions=(
        "Tools for the Ember game engine (C++20, Vulkan). Read AGENTS.md before changing engine code. "
        "After a code change: build, then run_tests, and for anything visible take a screenshot and look at it. "
        "To work on a scene: launch, edit entities, look with live_screenshot, then save_scene and stop."
    ),
)

# Builds, tests and captures share the build directory and the GPU, so they run one at a time.
busy = asyncio.Lock()


def find_cmake_tool(name: str) -> str:
    """cmake or ctest: from PATH, or the copy inside Visual Studio."""
    if found := shutil.which(name):
        return found
    vswhere = Path(os.environ.get("ProgramFiles(x86)", "")) / "Microsoft Visual Studio/Installer/vswhere.exe"
    if vswhere.is_file():
        result = subprocess.run(
            [vswhere, "-latest", "-products", "*", "-property", "installationPath"],
            stdin=subprocess.DEVNULL, capture_output=True, text=True,
        )
        tool = Path(result.stdout.strip()) / f"Common7/IDE/CommonExtensions/Microsoft/CMake/CMake/bin/{name}.exe"
        if tool.is_file():
            return str(tool)
    raise ToolError(f"{name} not found. Install CMake or Visual Studio 2022 (see README.md).")


async def kill_tree(process: asyncio.subprocess.Process) -> None:
    """Ends a process we started, and its children (cmake runs MSBuild, which runs cl)."""
    if process.returncode is not None:
        return
    if os.name == "nt":
        await asyncio.to_thread(
            subprocess.run, ["taskkill", "/T", "/F", "/PID", str(process.pid)],
            stdin=subprocess.DEVNULL, capture_output=True,
        )
    else:
        process.kill()
    await process.wait()


async def run(ctx: Context, name: str, command: list[str], timeout: float,
              env: dict[str, str] | None = None) -> tuple[int, str, Path]:
    """Runs a command in the repo root. Returns its exit code, its output and the log file holding it."""
    OUTPUT.mkdir(parents=True, exist_ok=True)
    log_path = OUTPUT / f"{name}.log"
    start = time.monotonic()
    environment = {**os.environ, **(env or {})}
    if "TEMP" in environment:  # some MCP clients pass on TEMP but not TMP, and MSBuild then warns in every project
        environment.setdefault("TMP", environment["TEMP"])
    # Output goes to a file, not a pipe: MSBuild leaves worker processes behind that would hold a
    # pipe open, and reading it would hang long after the build is done.
    with log_path.open("wb") as log:
        process = await asyncio.create_subprocess_exec(
            *command, cwd=ROOT, env=environment,
            stdin=asyncio.subprocess.DEVNULL, stdout=log, stderr=asyncio.subprocess.STDOUT,
        )
        try:
            while process.returncode is None:
                try:
                    await asyncio.wait_for(process.wait(), timeout=5)
                except asyncio.TimeoutError:
                    elapsed = time.monotonic() - start
                    if elapsed > timeout:
                        raise ToolError(f"{name}: stopped after {timeout:.0f} s. Output so far:\n"
                                        f"{tail(log_path.read_text('utf-8', 'replace'))}\nFull log: {log_path}")
                    # Also keeps clients from timing out on a long build.
                    await ctx.report_progress(elapsed, message=f"{name}: {elapsed:.0f} s")
        finally:  # timeout, or the client cancelled the call
            await kill_tree(process)
    return process.returncode, log_path.read_text("utf-8", "replace"), log_path


def tail(text: str, lines: int = 30) -> str:
    return "\n".join(text.splitlines()[-lines:])


def diagnostics(output: str, pattern: str) -> list[str]:
    """The lines matching `pattern`. Slang puts the location and details on the lines after the message: join them."""
    lines = output.splitlines()
    found = []
    for i, line in enumerate(lines):
        if re.search(pattern, line):
            if i + 1 < len(lines) and lines[i + 1].lstrip().startswith("-->"):
                details = [re.sub(r"^[\s\d|>-]+", "", detail) for detail in lines[i + 1:i + 5]]
                line = f"{details[0]}: {line.strip()}: " + " ".join(detail for detail in details[1:] if detail)
            found.append(line)
    return found


def unique(lines: list[str], limit: int) -> str:
    """One line per distinct message (MSBuild repeats errors in its summary), at most `limit`."""
    distinct = list(dict.fromkeys(line.strip() for line in lines))
    shown = distinct[:limit]
    if len(distinct) > limit:
        shown.append(f"... and {len(distinct) - limit} more in the log")
    return "\n".join(shown)


def engine_problems(output: str) -> str:
    return unique([line for line in output.splitlines() if re.search(r"\[(warn |error|FATAL)\]", line)], 20)


def find_program(config: str, program: str = "ember_sandbox") -> Path:
    """The .exe of a CMake target under apps/."""
    built = {path.stem: path for path in (BUILD / "apps").glob(f"*/{config.capitalize()}/*.exe")}
    if program not in built:
        raise ToolError(f"{program} isn't built: call build with config={config!r} first. "
                        f"Built in {config}: {', '.join(sorted(built)) or 'nothing'}.")
    return built[program]


def find_scene(scene: str) -> Path:
    """The sandbox quietly shows its built-in scene if this one doesn't load, so check it here."""
    path = (ROOT / scene).resolve()
    if not path.is_file():
        raise ToolError(f"Scene file not found: {path}")
    if path.suffix == ".json":
        try:
            data = json.loads(path.read_text("utf-8"))
        except ValueError as error:
            raise ToolError(f"{path} is not valid JSON: {error}")
        if not isinstance(data, dict) or not isinstance(data.get("entities"), list):
            raise ToolError(f'{path} is not a scene file: it has no "entities" list.')
    return path


@mcp.tool()
async def build(ctx: Context, config: Config = "debug", target: str | None = None) -> str:
    """Build the project (configures CMake first if needed) and cook changed assets.

    Returns compiler errors and warnings only. Shaders compile as part of the build too.
    The very first build of a clone also builds all dependencies and can take many minutes.
    target: a single CMake target such as "ember_sandbox"; default: everything.
    """
    if target is not None and not re.fullmatch(r"\w+", target):
        raise ToolError(f"Not a CMake target name: {target!r}")
    cmake = find_cmake_tool("cmake")
    async with busy:
        if app and app.running():
            raise ToolError("The launched sandbox is running, so its .exe can't be replaced. Save the scene if needed and call stop.")
        if not (BUILD / "CMakeCache.txt").is_file():
            if not os.environ.get("VCPKG_ROOT"):
                raise ToolError("VCPKG_ROOT is not set. Install vcpkg as described in README.md, then restart the agent.")
            code, output, log = await run(ctx, "configure", [cmake, "--preset", "windows"], timeout=3600)
            if code != 0:
                raise ToolError(f"CMake configure failed (exit code {code}):\n{tail(output, 40)}\nFull log: {log}")
        command = [cmake, "--build", "--preset", config, "--parallel"]
        if target:
            command += ["--target", target]
        start = time.monotonic()
        code, output, log = await run(ctx, f"build-{config}", command, timeout=3600)
        seconds = time.monotonic() - start

    errors = diagnostics(output, r"\berror\b[^:]*:|\[error\]|\[FATAL\]")
    # MSB8066 only repeats that a shader or asset step failed; drop it when the real error is there.
    errors = [line for line in errors if "MSB8066" not in line] or errors
    warnings = diagnostics(output, r"\bwarning\b[^:]*:|\[warn \]")
    if code != 0:
        raise ToolError(f"Build failed (exit code {code}):\n{unique(errors, 30) or tail(output)}\nFull log: {log}")
    report = f"Build succeeded ({config}, {seconds:.0f} s)."
    if warnings:
        report += f"\nWarnings:\n{unique(warnings, 20)}"
    return f"{report}\nFull log: {log}"


@mcp.tool()
async def run_tests(ctx: Context, filter: str | None = None) -> str:
    """Run the unit tests (Debug). Build first: this runs whatever was built last.

    filter: only CTest tests whose name matches this regular expression.
    """
    if not (BUILD / "CTestTestfile.cmake").is_file():
        raise ToolError("Nothing is built yet: call build first.")
    # --no-tests=error: a filter that matches nothing must not look like a pass.
    command = [find_cmake_tool("ctest"), "--preset", "debug", "--no-tests=error", "--parallel", str(os.cpu_count() or 1)]
    if filter:
        command += ["--tests-regex", filter]
    async with busy:
        code, output, log = await run(ctx, "tests", command, timeout=900)
    if code != 0:
        raise ToolError(f"Tests failed (exit code {code}):\n{tail(output, 80)}\nFull log: {log}")
    return f"{tail(output, 40)}\nFull log: {log}"


@mcp.tool()
async def screenshot(
    ctx: Context,
    scene: str | None = None,
    camera: list[float] | None = None,
    view: View = "lit",
    frames: int = 60,
    config: Config = "debug",
    include_ui: bool = False,
    extra_args: list[str] | None = None,
) -> list[str | Image]:
    """Render a saved scene in a fresh sandbox, off screen, and return the image plus any warnings and errors.

    For the scene you are editing live, use live_screenshot instead.
    Build first: this runs whatever was built last. Debug builds also report Vulkan validation errors.

    scene: a scene file, relative to the repo root (e.g. "content/scenes/sandbox.scene.json");
        default: the sandbox's built-in test scene.
    camera: [x, y, z, yaw, pitch], in meters and degrees. +Y is up. Yaw 0 looks along -Z, positive yaw
        turns left; positive pitch looks up.
    view: "lit" is the normal picture; the others are debug views.
    frames: frames to render once assets are loaded. Use 300 or more to catch GPU hangs.
    extra_args: more sandbox flags, e.g. ["--room"] or ["--no-taa", "--sun", "45,30"]
        (listed in README.md and engine/runtime/include/ember/runtime/EngineDesc.h).
    """
    exe = find_program(config)
    if not 1 <= frames <= 5000:
        raise ToolError("frames must be between 1 and 5000.")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    image = OUTPUT / f"capture-{time.strftime('%Y%m%d-%H%M%S')}-{time.time_ns() % 1_000_000:06d}.png"
    command = [str(exe), *(extra_args or []), "--view", str(VIEWS.index(view)), "--frames", str(frames)]
    if scene:
        command += ["--scene", str(find_scene(scene))]
    if camera is not None:
        if len(camera) != 5:
            raise ToolError("camera needs 5 numbers: x, y, z, yaw, pitch.")
        command += ["--camera", ",".join(f"{value:.6f}" for value in camera)]
    if include_ui:
        command.append("--capture-ui")
    command += ["--capture", str(image)]

    async with busy:
        # Off screen: no window popping up over the user's work.
        code, output, log = await run(ctx, "sandbox", command, timeout=300, env={"EMBER_DISPLAY": "off"})

    problems = engine_problems(output)
    if code != 0 or not image.is_file():
        raise ToolError(f"The sandbox failed (exit code {code}, {'image saved' if image.is_file() else 'no image'}):\n"
                        f"{problems or tail(output)}\nFull log: {log}")
    report = f"Saved {image}\n" + (f"Warnings and errors:\n{problems}" if problems else "No warnings or errors.")
    return [f"{report}\nFull log: {log}", Image(path=image)]


@mcp.tool()
def list_assets(search: str | None = None) -> str:
    """List cooked assets (guid, type, source file) and scene files. Scenes refer to assets by guid.

    search: only entries whose path contains this text (case-insensitive).
    """
    manifest = BUILD / "cooked/manifest.json"
    if not manifest.is_file():
        raise ToolError("No cooked assets yet: call build first.")
    data = json.loads(manifest.read_text("utf-8"))
    rows = [(entry["source"], f"{entry['guid']}  {entry['type']:<11}  content/{entry['source']}")
            for entry in data["assets"]]
    for path in sorted((CONTENT / "scenes").glob("*.scene.json")):
        relative = path.relative_to(CONTENT).as_posix()
        rows.append((relative, f"{'-' * 32}  {'Scene':<11}  content/{relative}"))
    matching = [text for source, text in rows if not search or search.lower() in source.lower()]
    return "\n".join(matching) or f"Nothing found ({len(rows)} assets and scenes in total)."


# ---------------------------------------------------------------------------------------------
# Live editing: a running app's control port (engine/remote/include/ember/remote/Server.h)
# ---------------------------------------------------------------------------------------------

class App:
    """A connection to a running app, and its process if launch started it."""

    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter,
                 process: asyncio.subprocess.Process | None = None, log: Path | None = None):
        self.reader, self.writer, self.process, self.log = reader, writer, process, log
        self.lock = asyncio.Lock()
        self.next_id = 0
        self.log_read = 0

    def running(self) -> bool:
        return self.process is not None and self.process.returncode is None

    def new_problems(self) -> str:
        """Warnings and errors logged since the last call."""
        if not self.log:
            return ""
        with self.log.open("rb") as file:
            file.seek(self.log_read)
            data = file.read()
        data = data[:data.rfind(b"\n") + 1]  # leave a half-written line for next time
        self.log_read += len(data)
        return engine_problems(data.decode("utf-8", "replace"))

    async def call(self, method: str, params: dict[str, Any], timeout: float = 200) -> Any:
        async with self.lock:
            self.next_id += 1
            request = {"id": self.next_id, "method": method, "params": params}
            try:
                self.writer.write(json.dumps(request).encode() + b"\n")
                await self.writer.drain()
                async with asyncio.timeout(timeout):
                    while True:
                        line = await self.reader.readline()
                        if not line:
                            raise ConnectionError
                        answer = json.loads(line)
                        if answer["id"] == self.next_id:  # else: the answer to a call that was cancelled
                            break
            except TimeoutError:
                raise ToolError(f"The app didn't answer {method} within {timeout:.0f} s.")
            except ConnectionError:
                await disconnect()
                detail = f" Its log ends with:\n{tail(self.log.read_text('utf-8', 'replace'))}" if self.log else ""
                raise ToolError(f"The app is gone: it quit or crashed. Unsaved edits are lost.{detail}")
        if "error" in answer:
            raise ToolError(answer["error"])
        return answer["result"]


app: App | None = None


async def open_port(port: int) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
    return await asyncio.open_connection("127.0.0.1", port, limit=1 << 26)  # one answer is one line


async def disconnect() -> None:
    global app
    if app:
        app.writer.close()
        app = None


async def live(method: str, timeout: float = 200, **params: Any) -> Any:
    """Calls the running app. Parameters that are None are left out."""
    if not app:
        raise ToolError("No app is running: call launch first (or connect, for one the user started).")
    return await app.call(method, {key: value for key, value in params.items() if value is not None}, timeout)


def tidy(value: Any) -> Any:
    """The engine's 32-bit floats without their noise digits: 1.6 instead of 1.600000023841858."""
    if isinstance(value, float):
        return float(f"{value:.7g}")
    if isinstance(value, list):
        return [tidy(item) for item in value]
    if isinstance(value, dict):
        return {key: tidy(item) for key, item in value.items()}
    return value


def report(result: Any) -> str:
    text = json.dumps(tidy(result), ensure_ascii=False)
    problems = app.new_problems() if app else ""
    return f"{text}\n\nNew in the app's log:\n{problems}" if problems else text


def camera_param(position: list[float] | None, target: list[float] | None,
                 yaw: float | None, pitch: float | None) -> dict[str, Any] | None:
    if target is not None and (yaw is not None or pitch is not None):
        raise ToolError("Give either target, or yaw and pitch.")
    values = {"position": position, "target": target, "yaw": yaw, "pitch": pitch}
    return {key: value for key, value in values.items() if value is not None} or None


@mcp.tool()
async def launch(ctx: Context, scene: str | None = None, config: Config = "debug", visible: bool = False,
                 program: str = "ember_sandbox", extra_args: list[str] | None = None) -> str:
    """Start the sandbox, or a game, and keep it running, to look at and edit its scene live. Build first.

    scene: a scene file, relative to the repo root; default: the program's own scene.
    program: the CMake target of an app under apps/. It must pass its arguments to runtime::parseEngineArgs,
        and support --scene itself if you give a scene.
    visible: open a window, when the user wants to watch. It then stays open until stop or the user closes it.
        Off screen (the default), the app ends together with this server.
    extra_args: more sandbox flags, as for screenshot.
    """
    global app
    async with busy:
        if app:
            raise ToolError("An app is already connected. Save the scene if needed and call stop first.")
        command = [str(find_program(config, program)), *(extra_args or []), "--remote", "0"]
        if scene:
            command += ["--scene", str(find_scene(scene))]
        environment = dict(os.environ)
        if not visible:
            environment["EMBER_DISPLAY"] = "off"
            command.append("--remote-exit")
        OUTPUT.mkdir(parents=True, exist_ok=True)
        log_path = OUTPUT / f"live-{time.strftime('%Y%m%d-%H%M%S')}.log"
        with log_path.open("wb") as log:
            process = await asyncio.create_subprocess_exec(
                *command, cwd=ROOT, env=environment,
                stdin=asyncio.subprocess.DEVNULL, stdout=log, stderr=asyncio.subprocess.STDOUT,
            )
        connected = False
        try:
            start = time.monotonic()
            while not (match := re.search(r"Remote control on 127\.0\.0\.1:(\d+)\s", log_path.read_text("utf-8", "replace"))):
                if process.returncode is not None or time.monotonic() - start > 180:
                    raise ToolError(f"{program} didn't start, or doesn't support --remote:\n{tail(log_path.read_text('utf-8', 'replace'))}\nFull log: {log_path}")
                await ctx.report_progress(time.monotonic() - start, message=f"starting {program}")
                await asyncio.sleep(0.2)
            reader, writer = await open_port(int(match[1]))
            app = App(reader, writer, process, log_path)
            connected = True
        finally:  # failed or cancelled: don't leave it running
            if not connected:
                await kill_tree(process)
    return f"Running. Full log: {log_path}\n{report(await live('info'))}"


@mcp.tool()
async def connect(port: int) -> str:
    """Connect to an Ember app that the user started with --remote <port>, to look at and edit its scene live."""
    global app
    async with busy:
        if app:
            raise ToolError("An app is already connected: call stop first.")
        try:
            reader, writer = await open_port(port)
        except OSError as error:
            raise ToolError(f"Nothing answers on port {port}: start the app with --remote {port}. ({error})")
        app = App(reader, writer)
    return report(await live("info", timeout=10))


@mcp.tool()
async def stop() -> str:
    """End the app that launch started. Unsaved scene edits are lost: call save_scene first to keep them.

    An app the user started (see connect) keeps running; this only disconnects from it.
    """
    async with busy:
        if not app:
            return "No app was running."
        process = app.process
        if not process:
            await disconnect()
            return "Disconnected. The app keeps running."
        try:
            await live("quit", timeout=10)
            await disconnect()
            await asyncio.wait_for(process.wait(), timeout=20)
        except (ToolError, TimeoutError):
            await disconnect()
            await kill_tree(process)
        return f"Stopped (exit code {process.returncode})."


@mcp.tool()
async def live_screenshot(
    position: list[float] | None = None,
    target: list[float] | None = None,
    yaw: float | None = None,
    pitch: float | None = None,
    view: View = "lit",
    frames: int = 30,
    include_ui: bool = False,
) -> list[str | Image]:
    """Look at the running app's scene, with every edit so far. Waits for assets to load.

    position, target: where to look from and at, [x, y, z] in meters (+Y up). Instead of target: yaw and
        pitch in degrees (yaw 0 looks along -Z, positive turns left). Default: the app's own camera, which
        never moves for a screenshot.
    view: "lit" is the normal picture; the others are debug views.
    frames: frames to render first. Raise it (200+) after moving lights, so global illumination settles.
    """
    result = await live("screenshot", camera=camera_param(position, target, yaw, pitch),
                        view=VIEWS.index(view), frames=frames, ui=include_ui)
    return [report(result), Image(path=result["path"])]


@mcp.tool()
async def gpu_stats(
    position: list[float] | None = None,
    target: list[float] | None = None,
    yaw: float | None = None,
    pitch: float | None = None,
    frames: int = 120,
) -> str:
    """Measure the running app: median frame time and GPU time per pass, draws and triangles after culling, memory.

    For numbers worth comparing, launch with config="release" and extra_args ["--no-vsync", "--no-async-compute"]:
    with vsync an idle GPU clocks down, and async passes overlap others and inflate their times.
    Measure before and after a change from the same place; differences of a few percent are noise.

    position, target, yaw, pitch: where to measure from, as in live_screenshot. Default: the app's own camera.
    frames: how many frames to take the median of.
    """
    return report(await live("gpu_stats", camera=camera_param(position, target, yaw, pitch), frames=frames))


@mcp.tool()
async def import_model(ctx: Context, file: str) -> str:
    """Copy a .glb or .gltf model (with its textures) into content/models/ and cook it, using the running app.

    Returns its guid, for a MeshRenderer. It isn't placed in the scene: create an entity, then check
    world_bounds with get_entity, because many models aren't made in meters. Large models take minutes.

    file: an absolute path, or relative to the repo root.
    """
    path = (ROOT / file).resolve()
    if not path.is_file():
        raise ToolError(f"File not found: {path}")
    task = asyncio.create_task(live("import_model", timeout=920, file=str(path)))
    start = time.monotonic()
    try:
        while not (await asyncio.wait({task}, timeout=5))[0]:
            await ctx.report_progress(time.monotonic() - start, message=f"importing {path.name}")
    finally:
        task.cancel()  # no effect once it's done
    return report(task.result())


@mcp.tool()
async def get_logs(warnings_only: bool = False, limit: int = 100) -> str:
    """The running app's latest log lines. It keeps its last 1000; the other live tools report new problems themselves."""
    result = await live("log", warnings=warnings_only, limit=limit)
    return "\n".join(result["lines"]) or "Nothing logged."


@mcp.tool()
async def set_camera(position: list[float] | None = None, target: list[float] | None = None,
                     yaw: float | None = None, pitch: float | None = None) -> str:
    """Move the running app's own camera, e.g. to show the user something. Parameters as in live_screenshot."""
    return report(await live("set_camera", camera=camera_param(position, target, yaw, pitch) or {}))


@mcp.tool()
async def describe_components() -> str:
    """Every component type the running app has, including the game's own: fields, types and defaults."""
    return report(await live("describe_components"))


@mcp.tool()
async def list_entities(search: str | None = None, component: str | None = None, limit: int = 200, offset: int = 0) -> str:
    """List the running scene's entities: id, name, parent, component names. Children follow their parent.

    search: only names containing this text. component: only entities that have it, e.g. "PointLight".
    """
    return report(await live("list_entities", search=search, component=component, limit=limit, offset=offset))


@mcp.tool()
async def get_entity(id: str) -> str:
    """One entity's components with all values, its children and, once its model is loaded, its world_bounds in meters."""
    return report(await live("get_entity", id=id))


@mcp.tool()
async def create_entity(name: str, components: dict[str, dict[str, Any]] | None = None, parent: str | None = None) -> str:
    """Add an entity to the running scene. Returns it, with its new id.

    components: by name, each with the fields to set; the rest keep their defaults. For example
        {"Transform": {"position": [0, 2, 0]}, "PointLight": {"color": [1, 0.5, 0.2], "intensity": 20}}
        Rotations are quaternions [x, y, z, w]. MeshRenderer's model is a guid from list_assets.
    parent: an entity id. The transform is then relative to that entity.
    """
    return report(await live("create_entity", name=name, components=components, parent=parent))


@mcp.tool()
async def set_component(id: str, component: str, values: dict[str, Any] | None = None) -> str:
    """Change some fields of an entity's component in the running scene; adds the component if it's missing."""
    return report(await live("set_component", id=id, component=component, values=values))


@mcp.tool()
async def remove_component(id: str, component: str) -> str:
    """Remove a component from an entity in the running scene."""
    return report(await live("remove_component", id=id, component=component))


@mcp.tool()
async def update_entity(id: str, name: str | None = None, parent: str | None = None, make_root: bool = False) -> str:
    """Rename an entity or move it under another parent. It keeps its local transform, so it moves along with the new parent.

    make_root: take it out from under its parent.
    """
    if parent and make_root:
        raise ToolError("Give either parent or make_root.")
    if not app:
        raise ToolError("No app is running: call launch first.")
    params: dict[str, Any] = {"id": id}
    if name is not None:
        params["name"] = name
    if parent or make_root:
        params["parent"] = parent  # null makes it a root, so this can't go through live()
    return report(await app.call("update_entity", params))


@mcp.tool()
async def delete_entity(id: str) -> str:
    """Delete an entity and all its children from the running scene. There is no undo."""
    return report(await live("delete_entity", id=id))


@mcp.tool()
async def save_scene(name: str, overwrite: bool = False) -> str:
    """Save the running scene to content/scenes/<name>.scene.json.

    overwrite: replace an existing file. Ask the user first, unless you created it.
    """
    return report(await live("save_scene", name=name, overwrite=overwrite))


if __name__ == "__main__":
    mcp.run()
