# Software rasterizer for small triangles

Status: implemented (branch `sw-raster`). Code: `shaders/meshlet_task.slang` (which meshlets),
`shaders/sw_raster.slang` (raster + merge), the "Software raster" passes in `Renderer.cpp`.

Hardware rasterizers shade in 2x2 quads and set up every triangle at a fixed cost, so triangles
covering a pixel or two waste most of that work. Nanite rasterizes such clusters in a compute
shader instead (Karis, "Nanite: A Deep Dive", 2021). Ember does the same for the visibility buffer.

## Which meshlets

The task shader (visibility passes only, `DRAW_SW_RASTER`) already decides per meshlet whether it
is drawn. A surviving meshlet goes to software when:

- its draw's bin is opaque or double-sided (alpha-masked ones need texture lookups per pixel), and
  it isn't skinned (meshlet bounds are bind pose);
- its bounding sphere is entirely in front of the near plane (at least 2x the near distance), so
  nothing needs clipping;
- its estimated triangle edge, the sphere's projected diameter (seen from its nearest point) over
  sqrt(triangle count), is under `swRasterPixels` (default 1, `--sw-raster-px`).

Software meshlets still get a slot in the visible cluster list, so their pixels point into it the
same way, right after the hardware ones of the same task workgroup (one atomic for both). The high
bit of the entry's meshlet index marks them (debug view 14). The slot goes on the **software
list** (a count, then slots). The same workgroup raises the raster's indirect dispatch size to
`min(count, 1024)` with an atomic max, so an empty list dispatches nothing.

## Rasterizing (`csRaster`)

One workgroup per listed meshlet; past 1024 meshlets the workgroups loop over the list. Its 64
threads transform the meshlet's vertices into shared memory exactly as the visibility pass does,
then take one triangle each:

- snap to 8 bits of subpixel precision; twice the signed area in int64 (counter-clockwise in NDC,
  the glTF front face, comes out negative in y-down pixels); back faces and degenerate triangles
  are dropped in the opaque bin, and double-sided ones are turned around;
- integer edge functions over the triangle's pixel bounds, stepped per pixel, with the top-left
  rule: the same coverage as the hardware, so edges shared between hardware and software meshlets
  neither crack nor double up;
- depth as a screen-space plane through the snapped vertices (z/w is linear in screen space);
- per covered pixel, a 64-bit atomic max of `asuint(depth) << 32 | visibility id` into a buffer of
  one u64 per pixel. Reverse-Z: larger is nearer, and positive floats order like their bits.

The meshlet's screen bounds also mark the 8x8 pixel tiles it covers, once per meshlet. Each tile
newly set in a bit mask is appended to a tile list, which is the instance count of the merge's
indirect draw. Marking per triangle was a third slower: the atomics on shared mask words cost more
than the raster.

Vertices beyond a 16k-pixel guard band would overflow the fixed point. A triangle reaching that far
isn't small, and the task shader only sends meshlets inside the frustum when meshlet culling is on,
so such triangles are skipped.

## Merging

`csReset` empties the list after each software raster pass. After the last visibility pass, one
merge draws a quad per touched tile. Its fragment shader reads the pixel, zeroes it, and writes the
id to the visibility buffer and the depth through `SV_Depth`, depth tested Greater, so the nearer
of the hardware and software surfaces wins. Keeping the nearer doesn't depend on order, so one
merge serves both visibility passes. The cost is that the Hi-Z pyramid between them sees only the
hardware pixels: small far geometry doesn't occlude anything, which keeps culling conservative.

An earlier version merged after each visibility pass with a fullscreen triangle. That cost
0.053 ms per merge even with nothing to merge: 1.44M fragment invocations that export depth.
The tile quads cost 0.004 ms when empty.

Needs mesh shaders, `shaderBufferInt64Atomics` and `fragmentStoresAndAtomics`; otherwise nothing
changes. `--no-sw-raster` turns it off.

## Results

Correctness: with `--no-taa`, captures with and without it match within 1/255 in the meshlet (10)
and triangle (11) id views across the default, far and stress scenes and at `--lod-error 8`. The
only exception is one pixel in the stress scene, probably a depth tie. Sync validation is clean.
Lit captures differ in a few hundred pixels, but by the same amount as the forward and indirect
paths, which never use it. That noise comes from the dithered transparent shadows: their noise is
seeded with the frame index, which depends on how long loading took.

Cost, RTX 4060, 1600 x 900, `--stress 64`: medians of three runs of the visibility and software
raster passes together.

| Scene                                      | Hardware only | `--sw-raster-px 1` | `2`      |
|--------------------------------------------|---------------|--------------------|----------|
| no LOD (478k triangles, mostly sub-pixel)  | 0.352 ms      | 0.251 ms           | 0.242 ms |
| cluster LOD (37k triangles)                | 0.104 ms      | 0.140 ms           | 0.149 ms |

- The software raster does ~410k tiny triangles in ~0.10-0.13 ms; the hardware needs ~0.24 ms more
  for the same ones.
- With cluster LOD on these smooth test meshes, few meshlets qualify (68 at 1 px). They cost
  +0.035 ms: ~0.02 ms of fixed pass overhead, plus a few latency-bound workgroups.
- From 4 px up, the software raster is slower than the hardware it replaces.
- The default of 1 px sends only sub-pixel meshlets its way. Dense content (scans, sculpts) is where
  it pays, since there the LOD cut bottoms out at pixel-sized triangles.

Not yet:
- Hi-Z from software pixels.
- Splitting large meshlets' triangles between threads. One thread per triangle is latency-bound
  when few meshlets qualify.
- Alpha-masked and skinned meshlets.
- Shadows. Virtual shadow maps would want the same rasterizer.
