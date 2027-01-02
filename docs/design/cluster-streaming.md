# Cluster page streaming

Status: done (branch `cluster-streaming`). Code: engine/render/src/ClusterStreaming.h/.cpp,
`streamedInCut` and `streamRequest` in shaders/core/Common.slang.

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

## GPU side

- **Page pool:** one buffer of `--streaming-pool-mb` (default 64), sub-allocated first-fit in 32-byte
  units (one `Vertex`), so a group's pool offset in those units is also the index of its first
  vertex. The pool is a fixed budget, allocated up front.
- **Residency table:** one u32 per group of every streamed model, holding the pool offset or "not
  resident". The CPU writes it each frame into a per-frame-slot upload buffer.
- **Streamed draws** (`DRAW_FLAG_STREAMED`) point `vertices` and `meshletTriangles` at the pool, and
  their meshlet headers hold page-local offsets. `loadMeshlet` adds the group's pool offset.
  Everything downstream reads geometry through `loadMeshlet`, `meshletVertex` and
  `meshletTriangle`: visibility, forward, shadows, the software rasterizer and the resolve.
- **Requests:**
  - In the camera passes (`DRAW_STREAM_REQUESTS`), the task shader lists the group of each
    visible meshlet it draws ("used").
  - When it draws a meshlet only because the finer group is missing, it also lists that group
    ("wanted").
  - A per-group word holding the last frame it was listed dedupes the list across meshlets,
    instances and passes. So the list never holds more entries than there are groups, and it
    can't overflow.
  - The list is emptied with a fill at the start of the frame and copied to a readback buffer at
    the end. The CPU reads it when the frame slot comes around again.
  - Culled meshlets report nothing. Shadow passes use the camera's cut, so they draw what is
    resident.
- **Loader:**
  - Each wanted group is queued with any dependencies it lacks, dependencies first. This is a
    depth-first post-order, so every prefix is closed. At most 16 MiB start per frame.
  - Pool ranges are reserved when a group is queued.
  - Pages of cooked models are read on a worker thread. Models built at runtime upload from
    memory.
  - Copies go through the transfer queue, in order, so a group never becomes resident before its
    dependencies. The table marks a group resident once its copy is done.
  - Models start with only their root groups.
- **Eviction:**
  - Eviction runs when an allocation fails.
  - The candidates are resident groups that are not roots, that no Loading or Resident group
    depends on, and that no cut has used for 16 frames. The least recently used go first.
  - Each eviction can free its dependencies for the next round.
  - Freed ranges are reused after `kFramesInFlight` frames.
  - When the cut's working set is bigger than the pool, nothing is evictable. The loads wait, and
    the view keeps drawing the coarser levels it has. This doesn't thrash.
- **Fallbacks:**
  - Skinned and blended models keep today's full upload.
  - So does the vertex-shader path. Streaming is decided when the model is uploaded, and needs
    mesh shaders enabled then. Turning them off later hides streamed models.
  - Without cluster LOD, the finest resident level is drawn.

## Results

Default scene (helmet plus test shapes, 47 groups, 1.3 MiB of pages), RTX 4060:

| View | Groups resident | Pool used |
|---|---|---|
| Default camera | 36 of 47 | 1.0 MiB |
| Behind the box (occlusion) | 37 of 47 | 1.0 MiB |
| 30 m away | 16 of 47 | 0.3 MiB |

- Draw counts and triangle counts match `--no-streaming` in all seven capture configs.
- With `--no-taa`, the triangle-id view is identical (within 1/255).
- With `--orbit 2 --streaming-pool-mb 1`, 7 groups are evicted and reloaded over 1500 frames,
  without validation errors.
- With 0.3–0.5 MiB, the pool is smaller than the working set: nothing evicts, and the view stays
  at a coarser level.
- Streamed models also skip their vertex, index and meshlet index buffers.
- The test content is small, so the absolute savings are small. The point is that GPU memory
  for geometry is now a fixed budget rather than the sum of every level of every model.

**Follow-ups:**

- Let the pool grow on demand, or start smaller.
- Rank requests by on-screen error rather than arrival order.
- Batch file reads per page run (one open per group today).
- Report requests from shadow passes too, so off-screen casters keep their detail.

## Steps

1. Done. Asset side: group ids in `MeshletLod`, groups and dependencies, pages; cooked format v5;
   residency-aware cut tests.
2. Done. Renderer: streamed models drawn from a pool with every page resident. Captures match
   `--no-streaming` (counts identical, images within the usual run-to-run noise).
   - `ClusterStreamer` (engine/render/src/ClusterStreaming.h) owns the pool, the residency
     table and the loads.
   - Shaders reach meshlet geometry only through `loadMeshlet` and `meshletVertex`.
   - Blended or skinned models, and the vertex-shader path, keep the full upload.
3. Done. Streaming: GPU requests, the loader thread, LRU eviction under the pool budget.
   - Stats in the editor's GPU culling panel and in the capture log ("Streaming: ...").
   - The sandbox's `--orbit <seconds>` flag gives a moving camera for testing.
