# Skinning and skeletal animation

Status: in progress (branch `skinning`).

glTF skins and animations, played on the CPU, with skinning on the GPU (compute, before culling).
The skinned vertices then go through every existing path (visibility buffer, forward, shadows,
transparency) as if they were static geometry.

## Data (cook time, `asset::Rig`)

A model's node hierarchy survives cooking (until now it was flattened into instance transforms),
because animation moves nodes:

| Array | What |
|---|---|
| `nodes` | rest pose TRS + parent index, parents before children |
| `skins` | `firstJoint`, `jointCount` into `joints` / `inverseBindMatrices` / `jointBounds` |
| `joints` | node index per joint |
| `inverseBindMatrices` | mesh space -> joint space at bind time |
| `jointBounds` | per joint, a mesh-space sphere around every vertex it influences |
| `animations` | name, duration, a range of `channels` |
| `channels` | node, path (T/R/S), interpolation (step/linear/cubic), ranges of `times` / `values` |

`Model::skinVertices` runs parallel to `vertices`: 4 joint indices (u16) and 4 weights (unorm16,
renormalized). `Instance` gains `node` and `skin`.

## Frame flow

1. **Animate** (`World::updateAnimation`, before extract): each entity with an `Animator` advances
   its clip time, samples the channels into a copy of the rest pose, computes model-space node
   matrices, then joint matrices `nodeWorld[joint] * inverseBind`. The results go into
   `RenderScene::poses`; a `RenderInstance` points at its block (`poseOffset`).
2. **Draw list**: an instance whose node is animated uses that node's matrix instead of the cooked
   one. A skinned instance gets:
   - output ranges in this frame slot's skinned vertex buffers (current, and previous positions);
     `Draw.vertices` / `Draw.prevPositions` point there (offset so that `index + firstVertex`
     still lands right, so meshlets and index buffers are shared with the static data).
   - a bounding sphere from the joint spheres moved by their joint matrices (a skinned vertex is a
     weighted average of points inside those spheres, so it's inside their bounds).
   - `DRAW_FLAG_SKINNED`: no per-meshlet culling (meshlet spheres and cones are bind pose) and no
     LOD cut (the DAG's errors are bind pose too). It draws level 0.
3. **Skinning pass** (compute, graphics queue, first in the frame): one dispatch per skinned draw;
   one thread per vertex writes position, normal and UV, and last frame's position from last
   frame's joints (kept per instance id, like `prevTransforms`).
4. **Motion vectors**: vertex shaders and the resolve read `prevPositions` when it's set, so
   animated surfaces get per-vertex motion.

## Not in this step

Morph targets, animation blending, root motion, GPU-side animation sampling, skinned meshes in the
LOD DAG (needs per-frame bounds per cluster).
