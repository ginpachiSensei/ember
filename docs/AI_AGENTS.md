# Using Ember with AI agents

With the setup below, an AI coding agent can build the engine, run its tests, open a scene, change it while
it runs, and look at the result. Two parts make that work:

- [AGENTS.md](../AGENTS.md): what an agent has to know about this codebase. Most agents read it on their own.
- `tools/mcp/ember_mcp.py`: a server for the [Model Context Protocol](https://modelcontextprotocol.io) (MCP),
  which gives agents tools. The agent starts it; you never run it yourself.

## Set up

1. Get Ember to build once from a terminal, as the [README](../README.md) describes. The first build compiles
   every dependency, which takes too long to leave to an agent.
2. Install [uv](https://docs.astral.sh/uv/): `winget install astral-sh.uv`. It fetches Python and the
   server's dependencies by itself.
3. Tell your agent about the server:

**Claude Code**: nothing to do. Run `claude` in the repo and approve the `ember` server. `/mcp` shows its state.

**VS Code (Copilot)**: create `.vscode/mcp.json`:

```json
{"servers": {"ember": {"type": "stdio", "command": "uv",
  "args": ["run", "--script", "${workspaceFolder}/tools/mcp/ember_mcp.py"]}}}
```

**Cursor**: create `.cursor/mcp.json`, with the full path to your clone:

```json
{"mcpServers": {"ember": {"command": "uv",
  "args": ["run", "--script", "C:/path/to/ember/tools/mcp/ember_mcp.py"]}}}
```

**Codex**: add to `~/.codex/config.toml`:

```toml
[mcp_servers.ember]
command = "uv"
args = ["run", "--script", "C:/path/to/ember/tools/mcp/ember_mcp.py"]
```

Any other agent: a stdio server with the same command.

## Things to ask for

- "Make a night scene with three colored lamps around the helmet, and show me."
- "Import `C:/Downloads/chair.glb`, put four of them around the table, and save the scene as `dining`."
- "Which render pass is the most expensive in this scene?"
- "Add a `Health` component, build, run the tests, and check that it shows up in a scene."

To watch, ask for a visible window. To share a scene you already have open, start the app with
`--remote 47800` and ask the agent to connect to port 47800.

Edits to a running scene have **no undo** and are lost unless saved. Saving never replaces a file unless the
agent asks for that explicitly.

## Your own game

Every app that hands its arguments to `runtime::parseEngineArgs` has `--remote` (see "runtime" in
[ARCHITECTURE.md](ARCHITECTURE.md)). Put the app in `apps/<name>/` and ask the agent to launch its CMake target.

- **Components:** the ones you register with `Scene::registerComponent<T>()` can be listed and edited right away.
- **Scene flag:** `--scene` is the sandbox's own flag. Support it in your app if agents should open scene files.
- **Shipping:** leave `--remote` out of what you give to players. Don't call `parseEngineArgs`, or clear
  `EngineDesc::remotePort` after it.

## Security

The control port is off unless the app is started with `--remote`, and only accepts connections from the same
machine. There is no password: while it is on, any program you run can read and change the scene, import
models into `content/`, and save scenes to `content/scenes/`. It can't run code or write anywhere else.

## Other programs

The port doesn't need MCP. It takes one JSON object per line over TCP:

```
-> {"id": 1, "method": "list_entities", "params": {"component": "PointLight"}}
<- {"id": 1, "result": {"total": 1, "entities": [...]}}
```

The methods are listed in `engine/runtime/src/RemoteControl.h` and `RemoteScene.cpp`.

## When something doesn't work

| Symptom | Cause |
|---|---|
| The server doesn't start | `uv` isn't on the PATH of the agent. Restart the agent (and its terminal) after installing it |
| "VCPKG_ROOT is not set" | The agent was started before you set it, or doesn't pass it on. Build once from a terminal |
| "The launched sandbox is running" on a build | Windows can't replace a running .exe. Ask the agent to stop the app first |
| A link error about opening an .exe | The same, for an app you started yourself. Close it |
| Every call says the app is gone | It crashed. The answer shows the end of its log; full logs are in `build/agent/` |
| `loader_get_json` errors | Other software's broken Vulkan layers. Harmless |
| Slow or uneven `gpu_stats` | A Debug build, vsync, or another program using the GPU |
