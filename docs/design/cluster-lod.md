# Design: the cluster LOD DAG

Status: **implemented** 2026-12-23 (Phase 6, step 2). Written 2026-12-15 as the proposal below.
Where the code differs:

- Simplification uses `meshopt_SimplifyPermissive` (collapses may cross UV seams). Without it the
  Damaged Helmet's DAG stalled at ~1.3k of its 15.5k triangles; with it, it halves down to 29.
- Normal and UV weights are 0.3 x the primitive's radius, not small: they count in the error, and at
  0.02 the helmet's visor reflection turned streaky at 30 m while the geometric error was < 1 px.
- A group that can't be simplified hands its meshlets to the next level, where they are grouped
  with other neighbors, instead of becoming roots at once.
- The self and parent tests run through one loop body in the shader (`precise` alone didn't cover
  every operation), so the two sides of a decision compute with the same instructions.
- No "skipped by LOD" counter: the triangle count shows the effect. Captures log a stats line.
- The procedural UV sphere's seam and poles were a few ulps apart, which made the mesh open there;
  it now lands on exact positions.

## Problem

Every draw is drawn at full detail. A 1M-triangle statue 200 m away still sends all its meshlets
through the task shaders, and if they pass culling, a million triangles to the rasterizer, most of
them smaller than a pixel. Per-object LODs (a few simplified copies, one picked per draw) don't fix
this for big objects: a building you stand next to needs full detail at your feet and very little
at the far end.

Nanite's answer (Karis, "Nanite: A Deep Dive", SIGGRAPH 2021) is to pick detail **per cluster**:
the mesh is stored as a DAG of clusters at many levels of detail, and each frame a *cut* through the
DAG is chosen so that every visible cluster's error projects to under a pixel.

## How the DAG is built (cook time)

Per primitive (meshlets never mix materials), with meshoptimizer 1.3:

```
level 0: meshopt_buildMeshlets on the primitive (as today)      -> clusters, error 0
repeat while more than one cluster is left (and simplification still makes progress):
    group the level's clusters, ~16 per group (meshopt_partitionClusters: shared vertices, then nearness)
    for each group:
        merge its triangles; lock the vertices it shares with other groups
        meshopt_simplifyWithAttributes to half the triangles (positions + normals; absolute error)
        group error  = max(simplifier error, every child's error)    } so the error only grows
        group sphere = sphere around every child's LOD sphere        } towards the root
        split the simplified triangles into new meshlets (64 v / 124 t), which form the next level
    a group that can't be simplified (< 15% fewer triangles) stops: its clusters are roots
```

Locking the group borders is what keeps the DAG crack-free: a group's border edges are shared with
neighbouring groups, and since neither side may move those vertices, any mix of detail levels
across that border still meets edge to edge. The next level's groups are formed from different
clusters, so the borders locked at one level are free to simplify at the next (that is why it is a
DAG and not a tree: a cluster's triangles come from several parents' groups).

No new vertices are made: simplification only removes vertices, so every level indexes the
primitive's original vertex buffer, and the material resolve, shading and motion vectors need no
changes.

## Picking the cut (GPU)

Each cluster C is made from group P (the group whose simplification produced it) and belongs to
group G (the group it was merged into to make the next level). It stores two (sphere, error) pairs:

- `self`   = P's sphere and error (level 0: its own sphere, error 0)
- `parent` = G's sphere and error (roots: error = FLT_MAX)

Projected error of a (sphere, error) pair, for the camera:
`pixels = error * (P11 * height / 2) / max(distance(eye, center) - radius, near)`.

**C is drawn iff `self` projects to <= threshold and `parent` projects to > threshold.**

Because errors grow and spheres grow (contain their children's) toward the root, the projected
error only grows going up, so along any path from a leaf to a root exactly one cluster passes. And
because C's `parent` is *bit for bit* the same pair as the `self` of the clusters that replace its
group, the two sides of every decision evaluate the same test on the same numbers: never both drawn
(overlap), never neither (holes). Each cluster decides alone, so no traversal is needed for
correctness. This flat test is what the first version does; a hierarchy over groups only makes it
cheaper (see "Later").

## Data layout

Asset side (`asset/Model.h`, cooked as is):

```cpp
struct Primitive {           // existing fields unchanged, plus:
    u32 meshletCount;        // level 0 only: the full-detail mesh (what the indirect path and
                             //   --no-lod draw; unchanged meaning)
    u32 lodMeshletCount;     // every level, level 0 first (== meshletCount when there is no DAG)
    u32 lodLevels;
};

struct MeshletLod {          // one per meshlet, parallel to Model::meshlets; 48 bytes
    vec3 center; f32 radius; // self: bounds of the group it was simplified from
    vec3 parentCenter; f32 parentRadius; // parent: bounds of the group it is merged into
    f32 error;               // self error (object space, model units); 0 at level 0
    f32 parentError;         // FLT_MAX at the roots
    u32 level;               // 0 = full detail (debug view)
    u32 pad;
};
AssetVector<MeshletLod> Model::meshletLods;
```

The group data is stored in each of its clusters rather than in a separate group array: the flat
test needs it per cluster, and it costs 48 bytes a meshlet. `Meshlet` itself (48 bytes; the tight
sphere and normal cone for culling) stays as it is. Coarser levels add roughly as many meshlets
again as level 0 (each level has about half the previous one's). The cooked model version goes to 3.

GPU side (`GpuTypes.h` / `Common.slang`):

- `Draw`: `+ u64 meshletLods; u32 lodMeshletCount` (the old `pad`). 224 -> 232 bytes.
- `CullView`: `+ f32 lodScale` (= P11 * height / 2 / threshold; only the camera's view is used),
  plus padding. 192 -> 208 bytes.
- New flags: `CULL_LOD` (the cull pass emits task items over every level) and `DRAW_LOD` (the task
  shader tests the cut before its other tests).
- The visible cluster list is unchanged: entries are (draw, meshlet index), and coarse meshlets are
  just more meshlets of the same draw. Its capacity becomes every meshlet of every level.

Which passes use it: everything drawn through the task shader (visibility passes, the forward main
pass with mesh shaders, the shadow cascades). All of them choose the cut **with the camera's view**,
so shadows are cast by the geometry the camera sees. The indirect-draw path (no mesh shaders) keeps
drawing level 0 from the index buffer.

Settings: `RenderSettings::clusterLod` (`--no-lod`) and `lodErrorPixels` (`--lod-error <px>`,
default 1). Debug view 12 colors pixels by LOD level.

## Step order

1. **DAG at cook time.** `buildMeshlets` also builds the levels; cooked version 3; unit tests for
   the invariants (limits, errors and spheres monotonic, roots) and a crack test: for several error
   thresholds and eye positions, the CPU version of the cut must have no open edges on a closed
   mesh, the same as the full-detail mesh. The GPU still draws level 0 only, so captures must match
   master exactly.
2. **GPU cut.** Upload `meshletLods`, add the fields and flags, test the cut in the task shader,
   size the lists and the cluster list for every level. Captures at 1 px against master (small
   differences only), `--no-lod` against master (identical).
3. **Debug view and stats.** LOD level view, a "skipped by LOD" counter, a culling summary line in
   the log on capture; large thresholds (`--lod-error 16`) to look for cracks by eye.
4. **Measure and document.** `--stress 64` triangles and pass times with and without LOD (Release);
   ARCHITECTURE.md, ROADMAP.md.

## Later

- **Hierarchical traversal.** The flat test launches task workgroups for every cluster of every
  level of every visible draw, though few are kept. Nanite instead walks a BVH over the groups in a
  persistent-thread compute pass, skipping whole subtrees. Worth it once draws have thousands of
  clusters; the per-cluster test stays the same.
- Streaming (Phase 6, step 4) loads and evicts groups: the DAG's groups are the page unit.
- The software rasterizer (step 3) takes the cut's small clusters.
