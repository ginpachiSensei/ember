# DDGI: ray-traced irradiance probes

Status: done (branches `ddgi`, `ddgi-relocation`, `ddgi-cascades`). Code:
- engine/rhi/src/vulkan/VulkanRayTracing.cpp: acceleration structures and their builds
- `asset::buildRayTracingProxy` in engine/asset/src/Meshlets.cpp
- engine/render/src/RayTracing.h/.cpp: the ray tracing scene
- shaders/core/RayTracing.slang: ray queries and hit surfaces
- shaders/ddgi.slang and shaders/core/Ddgi.slang: probe update and sampling
- the "DDGI" passes in engine/render/src/Renderer.cpp

This is the second step of Phase 7. Screen-space GI ([ssgi.md](ssgi.md)) only knows what the camera
sees. Its rays that leave the screen, or pass behind the first layer of depth, fell back to the sky.
Inside a closed room, that meant sky light leaking in through the walls. Transparent surfaces got no
bounce light at all. DDGI fixes both with a grid of probes that see the whole scene through
hardware ray tracing. It follows the DDGI papers (Majercik et al. 2019 and 2021, RTXGI).

## Ray tracing scene

The RHI exposes acceleration structures and ray queries as an optional feature
(`Features::rayQuery`). Shaders reach the top-level structure through a new bindless binding,
`gScenes`. Ray queries run from ordinary compute shaders, so there is no ray tracing pipeline or
shader binding table.

**Proxies.** Rays trace a fixed-detail copy of each model, not what the rasterizer draws.
- `asset::buildRayTracingProxy` picks one cut of each primitive's cluster LOD DAG: the meshlets with
  `error <= E < parentError`, where E is 0.5% of the primitive's bounding radius.
- A DAG cut is watertight (the LOD unit tests check it for the proxy too) and much smaller than full
  detail. The default scene has 30k proxy triangles.
- The proxy is built from the CPU copy of the model, so streamed models are covered without their
  pages.

**Bottom level.** Each mesh of the proxy becomes one BLAS, with one geometry per primitive.
- The hit's geometry index finds the primitive's material (`RtGeometry`).
- Alpha-masked primitives are non-opaque: the ray query loop runs their alpha test.
- Blended primitives are left out, and so are skinned nodes at instance time.
- BLASes are built once, when the model's upload has landed.

**Top level.** One TLAS per frame slot is rebuilt every frame from the draw list's instances.
- Each instance's `customIndex` points to an `RtInstance`: the proxy's vertices and indices, its
  geometries and its materials.
- The TLAS is only built when something traces it (DDGI, or the ray traced debug view).
- Instances never cull back faces. The side a ray hits is worked out from the triangle's winding
  (`RtSurface::backFace`), because DDGI needs to know when a probe sits inside geometry.

## Probe cascades

**Placement.** The probes follow the camera in `ddgiCascades` (4) nested grids.
- Every cascade has the same counts, `ddgiProbeCounts` (16x8x16, 2048 probes).
- The spacing doubles from one cascade to the next, starting at `ddgiSpacing` (0.35 m). So the
  cascades reach ±2.8, 5.6, 11.2 and 22.4 m sideways and half that up and down.
- Each grid is centered on the camera's cell and snapped to whole cells, so it only moves in steps
  of one cell.
- **Toroidal storage:** world cell `w` of a cascade lives in slot `w mod counts`. When the grid
  scrolls, only the probes of the cells that entered it are new: their slots held the cells that
  left. Each cascade keeps the origin it had at its last update (`prevOriginCell`). A probe whose
  slot held the same cell then keeps its history; a new one starts from scratch (no blending, no
  relocation offset).

**Update schedule.** Each frame updates whole cascades:
- cascade 0, every frame;
- one coarse cascade, in turn (so each coarse one every 3 frames);
- any cascade that scrolled, or has no history yet, at once (its new slots would be wrong
  otherwise).

A still camera updates 4096 probes a frame. The first frame, or a settings change, updates all
of them. The dispatches have one row per updated probe, and `DdgiPush::updateCascades` says which
cascade each block of rows belongs to.

Each frame has four passes over the updated cascades:

1. **Trace** (`csTrace`): `ddgiRaysPerProbe` (128) rays per probe, in a spherical Fibonacci spiral
   that gets a new random rotation every frame.
   - **Hit:** shaded with the sun (with a ray traced shadow), emission, and last frame's probes at
     the hit point. That last term gives one more bounce every frame.
   - **Miss:** the environment, times `iblIntensity`, like the irradiance map.
   - **Back face of a single-sided surface:** a negative, shortened distance and no light.
2. **Irradiance** (`csUpdateIrradiance`): one 10x10 group per probe. The probe's rays go into
   groupshared memory once.
   - Each texel of the probe's 8x8 octahedral map averages the rays, cosine weighted around its
     direction.
   - The result is blended into last frame's value with `ddgiHysteresis` (0.97).
   - Border texels compute the interior texel they mirror across the octahedron's fold, so
     bilinear filtering wraps correctly with no separate border pass.
   - A probe with more than a quarter of its rays on back faces is inside something. Alpha 0 marks
     it, and sampling leaves it out.
3. **Relocation** (`csRelocate`, RTXGI's rules): one thread per probe, from this frame's rays. The
   probe keeps an offset from its grid position (at most 45% of a cell, an ellipsoid):
   - **Inside geometry** (over a quarter of its rays on back faces): it moves through the closest
     back face, a little past it.
   - **Closer than `ddgiMinFrontDistance`** (30% of the spacing) to a surface: it moves towards its
     farthest hit, if that points away from the closest one, one step per frame.
   - **Otherwise:** back towards the grid, as far as the clearance allows.

   Only cascade 0 relocates; the others keep their probes on the grid. A coarse cell's 45% is more
   than a wall is thick, and a probe inside one was pushed out the far side: a sunlit probe
   outdoors then leaked a bright band along the base of the room's walls. Coarse cascades shade
   far surfaces, and classification already switches off their probes inside geometry.

   A probe's offset starts at zero when it enters its grid. Tracing and sampling use the moved
   positions; the cell a point falls in is still picked on the grid.
4. **Depth** (`csUpdateDepth`): the same over a 16x16 map, storing the mean and mean square of the
   hit distance.
   - The lobe is much sharper: cos^50.
   - Distances are clamped to 1.5 probe diagonals (per cascade).

One pair of persistent atlases holds every cascade: RGBA16F irradiance and RG16F depth moments,
probe `k * probesPerCascade + slot`. The updates blend in place: each texel reads only its own old
value. So the trace reads the atlases before the updates and the shading reads them after, with no
ping-pong copy.

## Sampling

`ddgiIrradiance(frame, P, N, V)` picks the finest cascade that contains P.
- Its weight is P's distance to the cascade's edge, in cells, clamped to 1. The rest of the weight
  goes to the next cascade out, so cascades blend over one cell with no seam.
- Past the last cascade it fades to the irradiance map.

Within a cascade it blends the 8 probes of the cell around P.
- P is first pushed off the surface along the normal (5% of the spacing) and towards the viewer
  (20%).
- **Trilinear** by position.
- **Backface:** `((dot(dirToProbe, N) + 1) / 2)^2 + 0.2`. Probes behind the surface count less,
  with no hard seam.
- **Chebyshev visibility** from the probe's distance moments. This stops light leaking through
  walls.
- Tiny weights are crushed.
- Inactive probes (inside geometry) are skipped.

The output is in the same units as the irradiance map times `iblIntensity`, and in the same units
as SSGI's output. It's used in three places:
- **Where SSGI has no data:** `shadePoint` uses it in place of the irradiance map. This covers
  transparent surfaces, `--no-ssgi`, no TAA, and the first frame.
- **SSGI misses:** a missed ray takes DDGI's irradiance at the pixel instead of the sky. If every
  ray misses, the result is exactly DDGI; if every ray hits, it's pure screen-space GI.
- **Ray tracing hits:** the ray traced debug view and DDGI's own hits use it for ambient.

SSAO still multiplies it, as short-range occlusion.

## Results

- **`--room`** (a closed room lit through a window): this is where DDGI matters.
  - Without it, the interior is lit by a blue sky it can't see.
  - With it, the room gets warm bounced sunlight, red and green bleed from the side walls, and the
    corners darken.
  - SSGI on top adds contact detail.
- **Default scene** (open sky): the change is subtle. The sunlit floor lifts the undersides of
  objects, and the red spheres tint the floor.
- **Sync validation:** the 7-config capture suite, plus room captures, are clean (300-400
  frames): orbiting camera (scrolling cascades), views 16 and 17, one cascade, and no relocation.
- **Cost (single grid, before cascades):** in Release at 1600x900 on an RTX 4060 (`--gpu-times`),
  with ~3.6k-3.9k probes and 128 rays each:

  | Pass | Time |
  | --- | --- |
  | Trace | 0.16-0.38 ms |
  | Irradiance | 0.14-0.16 ms |
  | Depth | 0.33-0.52 ms |
  | TLAS build | 0.04 ms |

  The times vary from run to run. In total it's about 0.7-1.0 ms.
  - The depth update is the biggest share: 324 threads per probe each loop over every ray.
    Skipping rays outside the cos^50 lobe and packing the shared ray data didn't change it much.
  - Shading samples DDGI only where SSGI has nothing, so the resolve cost is within noise.
    Transparent surfaces pay about 0.08 ms.
- **Cost with cascades** (`--room`, 4096 probes updated a frame, `--no-async-compute` so passes
  don't overlap):

  | Pass | Single grid (3564 probes) | Cascades (4096 probes) |
  | --- | --- | --- |
  | Trace | 0.26 ms | 0.48 ms |
  | Irradiance | 0.14 ms | 0.20 ms |
  | Depth | 0.34 ms | 0.49 ms |
  | SSGI trace | 0.24 ms | 0.27 ms |
  | Material resolve | 1.06 ms | 0.86 ms |

  The trace costs more per probe: coarse probes' rays travel farther. The cascade loop in
  sampling costs little.

## Limits

- **Streaks on faces that cut through the grid.** In the room, view 16 shows faint, jagged
  vertical bands on the two boxes' side faces (rotated 15-20 degrees to the grid). Measured as
  horizontal-gradient energy on each face:

  | Change | Tall box | Small box |
  | --- | --- | --- |
  | Single grid, 0.59 m, no relocation | 0.77 | 0.56 |
  | Single grid, relocation | 0.76 | 0.65 |
  | 256 rays, hysteresis 0.995 | 0.52 | 0.45-0.51 |
  | RG32F depth moments | no change | no change |
  | Larger normal bias | worse (faceted) | worse |
  | 8x the probes (0.28 m) | 0.83 (blobs along a probe column) | 0.33 |
  | **Cascades, 0.35 m** | **0.45-0.52** | **0.64-0.67** |

  They follow the grid: where a face crosses a cell plane, the 8 probes around a point change, and
  probes just in front of the face are weighted by a grazing-angle visibility test. It's a known
  DDGI limit at this density. The cascades' finer near probes cut the tall box's bands by a third.
  In the lit image SSGI covers these surfaces, so they aren't visible there. Next option:
  RTXGI-style "probe variability" to skip probes that disagree.
- **Vertical reach.** Cascade 0 is 8 probes tall: ±1.4 m around the camera. At standing height the
  floor falls in cascade 1 (0.7 m). More vertical probes would cost update time linearly.
- **Lighting at ray hits.** Only the sun is shaded; local point and spot lights aren't.
- **Probes don't know about transparent surfaces.** Glass is left out of the scene, and skinned
  meshes are too (a static proxy of the bind pose would be wrong).
- **Update rate.** Coarse cascades update every third frame, so far lighting changes reach them
  a little later. A cascade that scrolls updates whole, even though only one slab is new.

## Flags and views

- **Flags:** `--no-ddgi`, `--no-ddgi-relocation`, `--ddgi-rays <n>`, `--ddgi-cascades <n>`,
  `--ddgi-spacing <m>`, `--ddgi-hysteresis <h>`. Settings: `ddgi`, `ddgiRaysPerProbe`,
  `ddgiCascades`, `ddgiSpacing`, `ddgiProbeCounts`, `ddgiHysteresis`, `ddgiRelocation`.
  The editor has a DDGI checkbox and sliders, and shows the cascades and probes updated in the
  stats.
- **Views:** view 15 ("GI") shows the diffuse irradiance. View 16 ("Ray traced") shows primary rays
  against the ray tracing scene, lit by the sun, DDGI and emission: exactly what GI rays see. View
  17 ("DDGI probes") adds cascade 0's probes as spheres showing its irradiance map, at its relocated
  position: blue if relocation moved it, red if it's inactive (inside geometry; hidden by the
  surface it's in).
- **Test scene:** sandbox `--room` builds the room scene.

## References

- Majercik, Guertin, Nowrouzezahrai, McGuire, "Dynamic Diffuse Global Illumination with Ray-Traced
  Irradiance Fields", JCGT 2019.
- Majercik, Marrs, Spjut, McGuire, "Scaling Probe-Based Real-Time Dynamic Global Illumination for
  Production", JCGT 2021 (RTXGI: probe classification and relocation).
- Cigolle et al., "A Survey of Efficient Representations for Independent Unit Vectors", JCGT 2014
  (octahedral maps).
