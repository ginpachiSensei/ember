# DDGI: ray-traced irradiance probes

Status: done (branch `ddgi`). Code:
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

## Probe grid

**Placement.** The grid is fitted to the bounds of the scene's instances.
- Cells are cubic. The spacing grows until the grid has at most `ddgiMaxProbes` (4096) probes.
- There is a small margin around the bounds.
- It's only refitted when the scene leaves the grid, or shrinks to well inside it. A moving object
  doesn't throw the probes away every frame. A refit starts over.
- The default scene gets 24x6x27 probes 2 m apart; `--room` gets 18x11x18 probes 0.59 m apart.

Each frame has three passes:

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

   Offsets start at zero when the grid is refitted. Tracing and sampling use the moved positions;
   the cell a point falls in is still picked on the grid.
4. **Depth** (`csUpdateDepth`): the same over a 16x16 map, storing the mean and mean square of the
   hit distance.
   - The lobe is much sharper: cos^50.
   - Distances are clamped to 1.5 probe diagonals.

The atlases are persistent and ping-ponged: RGBA16F irradiance and RG16F depth moments. Shading
reads this frame's atlases; the trace reads last frame's.

## Sampling

`ddgiIrradiance(frame, P, N, V)` blends the 8 probes of the cell around P.
- P is first pushed off the surface along the normal (5% of the spacing) and towards the viewer
  (20%).
- **Trilinear** by position.
- **Backface:** `((dot(dirToProbe, N) + 1) / 2)^2 + 0.2`. Probes behind the surface count less,
  with no hard seam.
- **Chebyshev visibility** from the probe's distance moments. This stops light leaking through
  walls.
- Tiny weights are crushed.
- Inactive probes (inside geometry) are skipped.
- Outside the grid, the result fades to the irradiance map over one spacing.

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
- **Sync validation:** the 7-config capture suite, plus room captures, are clean (300 frames):
  orbiting camera, `--no-taa`, `--no-mesh-shaders`, view 16, and `--hdr`.
- **Cost:** in Release at 1600x900 on an RTX 4060 (`--gpu-times`), with ~3.6k-3.9k probes and 128
  rays each:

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

## Limits

- **Streaks on faces that cut through the grid.** In the room, view 16 shows faint, jagged
  vertical bands on the two boxes' side faces (rotated 15-20 degrees to the grid). Relocation
  doesn't remove them. Measured as horizontal-gradient energy on each face:

  | Change | Result |
  | --- | --- |
  | Relocation on | no change |
  | 256 rays, hysteresis 0.995 | ~30% less (part of it is noise) |
  | RG32F depth moments | no change |
  | Larger normal bias | worse (faceted patterns) |
  | 8x the probes (0.28 m) | small box halved; tall box's band breaks into blobs along a probe column |

  They follow the grid: where a face crosses a cell plane, the 8 probes around a point change, and
  probes just in front of the face are weighted by a grazing-angle visibility test. It's a known
  DDGI limit at this density. In the lit image SSGI covers these surfaces, so they aren't visible
  there. Options: a denser grid near the camera (cascades), or RTXGI-style "probe variability" to
  skip probes that disagree.
- **One grid.** It stretches over the whole scene, so large scenes get coarse probes. Camera-
  following cascades (scrolling grids) would fix that.
- **Lighting at ray hits.** Only the sun is shaded; local point and spot lights aren't.
- **Probes don't know about transparent surfaces.** Glass is left out of the scene, and skinned
  meshes are too (a static proxy of the bind pose would be wrong).
- **Update rate.** Every probe updates every frame. Spreading the updates over several frames would
  cut the cost for large grids.

## Flags and views

- **Flags:** `--no-ddgi`, `--no-ddgi-relocation`, `--ddgi-rays <n>`, `--ddgi-max-probes <n>`,
  `--ddgi-hysteresis <h>`. Settings: `ddgi`, `ddgiRaysPerProbe`, `ddgiMaxProbes`,
  `ddgiHysteresis`, `ddgiRelocation`.
  The editor has a DDGI checkbox and sliders, and shows the grid size in the stats.
- **Views:** view 15 ("GI") shows the diffuse irradiance. View 16 ("Ray traced") shows primary rays
  against the ray tracing scene, lit by the sun, DDGI and emission: exactly what GI rays see. View
  17 ("DDGI probes") adds every probe as a sphere showing its irradiance map, at its relocated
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
