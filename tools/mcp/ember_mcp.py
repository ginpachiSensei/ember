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
from typing import Literal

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
        "After a change: build, then run_tests, and for anything visible take a screenshot and look at it."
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
    """Render the scene in the sandbox, off screen, and return the image plus any warnings and errors.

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
    exe = BUILD / "apps/sandbox" / config.capitalize() / "ember_sandbox.exe"
    if not exe.is_file():
        raise ToolError(f"{exe} doesn't exist: call build with config={config!r} first.")
    if not 1 <= frames <= 5000:
        raise ToolError("frames must be between 1 and 5000.")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    image = OUTPUT / f"capture-{time.strftime('%Y%m%d-%H%M%S')}-{time.time_ns() % 1_000_000:06d}.png"
    command = [str(exe), *(extra_args or []), "--view", str(VIEWS.index(view)), "--frames", str(frames)]
    if scene:
        scene_path = (ROOT / scene).resolve()
        # The sandbox quietly shows its built-in scene if this one doesn't load, so check it here.
        if not scene_path.is_file():
            raise ToolError(f"Scene file not found: {scene_path}")
        try:
            data = json.loads(scene_path.read_text("utf-8"))
        except ValueError as error:
            raise ToolError(f"{scene_path} is not valid JSON: {error}")
        if not isinstance(data, dict) or not isinstance(data.get("entities"), list):
            raise ToolError(f'{scene_path} is not a scene file: it has no "entities" list.')
        command += ["--scene", str(scene_path)]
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

    problems = unique([line for line in output.splitlines() if re.search(r"\[(warn |error|FATAL)\]", line)], 20)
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


if __name__ == "__main__":
    mcp.run()
