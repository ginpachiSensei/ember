# Screen-space global illumination

Status: done (branch `gi`). Code: shaders/ssgi.slang; `screenGi` and `diffuseIrradiance` in
shaders/core/Shading.slang; the "SSGI" passes in engine/render/src/Renderer.cpp.

This is the first step of Phase 7. Until now, the diffuse ambient light came only from the
environment: the irradiance map, darkened by SSAO. Light bounced off other surfaces was missing.
For example, a sunlit floor lighting the underside of a sphere, or a red wall tinting the floor
next to it. Screen-space GI adds that bounce light for whatever the camera sees. Later steps
(DDGI, then a surface cache) cover what the screen doesn't show.

## How it works

The work runs at half resolution, after the view depth pass and before shading.

1. **Trace** (`csTrace`). Each half-resolution texel takes one of its four full-resolution pixels,
   in turn from frame to frame.
   - It rebuilds the pixel's normal from depth, the same way SSAO does.
   - It picks one cosine-weighted direction around that normal and marches 16 steps through the
     view depth, up to `ssgiRadius` (3 m). The steps get longer with distance and are jittered.
   - A ray hits where it passes behind the depth buffer by less than `ssgiThickness` (0.3 m,
     growing with distance).
   - **Hit:** the hit point is reprojected into last frame's image (the TAA history) and that
     lit color is read.
   - **Miss** (including rays that leave the screen): DDGI's irradiance at the pixel when DDGI is
     on ([ddgi.md](ddgi.md)), otherwise the prefiltered environment in the ray's direction.
   - Very bright samples are clamped to luminance 16, so a sun highlight doesn't ring through
     the temporal filter.
2. **Temporal** (`csTemporal`). Each texel's point is reprojected with the camera, and it blends
   about 8% new data into last frame's GI. A history texel only counts if its stored depth matches
   the point's depth last frame. Otherwise the texel starts over.
3. **Blur** (`csBlur`): a 5x5 Gaussian, weighted by depth.
4. **Shading** (`screenGi`). Each pixel takes the 4 nearest half-resolution texels, weighted
   bilinearly and by depth, and uses the result as the diffuse irradiance in place of the
   irradiance map.
   - SSAO and the material's occlusion map still multiply it, as short-range contact occlusion.
     Half resolution plus the blur loses that detail; Lumen keeps a short-range AO for the same
     reason.
   - Specular is unchanged: prefiltered environment times occlusion.

Last frame's lit color already includes last frame's GI, so light keeps bouncing, one bounce per
frame. Surface albedo is below 1, so this converges.

**Units.** The TAA history is scene-referred HDR, before exposure. A hit sample is the radiance
leaving the surface toward the camera. The mean over cosine-weighted rays is irradiance / π. That
is what the irradiance map stores (times `iblIntensity`), so with or without GI the diffuse term is
`irradiance * albedo`. On open floor in the default scene, GI and the irradiance map agree within
about 3%.

## Limits

- **Needs TAA.** It reads the TAA history. With `--no-taa`, or on the first frame after a resize,
  the diffuse term falls back to the irradiance map times SSAO.
- **Off-screen and hidden geometry don't exist** for it: rays that leave the screen or go behind
  the first layer of depth count as misses. A sunlit wall behind the camera bounces nothing.
- **Reflected light is view-dependent.** Hits read the color seen from the camera, including
  specular highlights, not the surface's diffuse radiance.
- **No motion vectors in the reprojection.** The temporal pass reprojects with the camera only.
  The depth test rejects most of the history on moving objects, but their GI lags a few frames.
- **Transparent surfaces** keep the irradiance map: the screen data belongs to the opaque surface
  behind them.

## Flags and views

- `--no-ssgi` turns it off.
- The editor's Image panel has "Screen-space GI" with ray length and thickness sliders.
- Debug view 15 ("GI") shows the diffuse irradiance a surface gets, with or without GI, so you
  can toggle GI and compare.

## References

- Ritschel, Grosch, Seidel, "Approximating Dynamic Global Illumination in Image Space" (I3D 2009).
- McGuire, Mara, "Efficient GPU Screen-Space Ray Tracing" (JCGT 2014).
- Wright, "Radiance Caching for Real-Time Global Illumination" (SIGGRAPH 2021): Lumen's screen
  traces and short-range AO.
