# Cluster page streaming

Status: in progress (branch `cluster-streaming`).

The cluster LOD DAG ([cluster-lod.md](cluster-lod.md)) makes the cost of drawing a model depend on
its size on screen, but every level of every model still sits in GPU memory. Streaming keeps only
what the current cuts use: the coarsest levels always, finer ones while the camera is close
enough to want them. Nanite does the same with its streaming pages (Karis, "Nanite: A Deep Dive",
2021).

## The unit: a group

The DAG is built from groups. Each group is ~16 meshlets of one level, simplified together into
the next level's meshlets. A group is what streams:

- `group(m)`: the group meshlet `m` is a member of, i.e. the group that its parent pair
  (`parentCenter`, `parentRadius`, `parentError`) describes. Meshlets that no group took (the
  roots) belong to their primitive's **root group**.
- `selfGroup(m)`: the group `m` was simplified from, which its self pair describes. Level 0 has
  none.
- A group's **page** holds everything needed to draw its members: each member's vertices (full
  `Vertex` copies, so a page doesn't need the model's vertex buffer), then each member's triangle
  bytes, padded to 32 bytes.
- A group's **dependencies** are the groups of the meshlets made from it (`selfGroup(q) == G`).

## The cut with missing data

With R the set of resident groups and `acc` the existing on-screen error test, a meshlet is drawn
when:

```
R(group(m))  and  not acc(parent(m))  and  (acc(self(m))  or  not R(selfGroup(m)))
```

When everything is resident, this is the usual cut. When a finer group is missing, the meshlets
made from it stand in. The rule never leaves a hole or draws a region twice, provided:

1. root groups are always resident;
2. R is closed under dependencies: a group is resident only if the groups of the meshlets made from
   it are. The loader loads in that order and evicts in the reverse order.

Unit tests check this on the CPU, on random dependency-closed resident sets: every cut stays
watertight.

## GPU side (planned)

- **Page pool:** one buffer, sub-allocated in 32-byte units (one `Vertex`), so a group's pool offset
  in those units is also the index of its first vertex.
- **Residency table:** one u32 per group of every streamed model, holding the pool offset or "not
  resident". The CPU writes it each frame into a per-frame-slot upload buffer.
- **Streamed draws** (`DRAW_FLAG_STREAMED`) point `vertices` and `meshletTriangles` at the pool, and
  their meshlet headers hold page-local offsets. Loading a meshlet adds its group's pool offset.
  Nothing downstream changes: visibility, forward, shadows, the software rasterizer and the
  resolve all read geometry through `meshletVertex` and `meshletTriangle`.
- **Requests:** when the task shader draws a meshlet whose finer group it wants but lacks, it
  appends that group to a request buffer. A per-group "frame requested" word dedupes requests
  across instances. The buffer is read back like the culling stats.
- **Loader:**
  - The CPU reads requested pages on a worker: from the cooked file, or from memory for models
    built at runtime.
  - It copies them into the pool and marks them resident a frame later.
  - Eviction is least-recently-requested-first, down to a budget, never breaking dependency
    closure.
- **Fallbacks:**
  - Skinned models and the indirect-draw path keep today's full upload.
  - Streaming needs mesh shaders, enabled when the model is uploaded. Without cluster LOD the
    finest resident level is drawn.

## Steps

1. Done. Asset side: group ids in `MeshletLod`, groups and dependencies, pages; cooked format v5;
   residency-aware cut tests.
2. Done. Renderer: streamed models drawn from a pool with every page resident. Captures match
   `--no-streaming` (counts identical, images within the usual run-to-run noise).
   - `ClusterStreamer` (engine/render/src/ClusterStreaming.h) owns the pool, the residency
     table and the loads.
   - Shaders reach meshlet geometry only through `loadMeshlet` and `meshletVertex`.
   - Blended or skinned models, and the vertex-shader path, keep the full upload.
3. Streaming: requests, the loader, eviction, budget, stats; then measurements.
