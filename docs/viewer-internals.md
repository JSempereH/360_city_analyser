# How the viewer works

This page explains the viewer at the level of its code: the coordinate frames, the shader that draws the panorama, how masks and OSM walls are overlaid, how a click becomes an OSM building, and what the server does for each request. The user guide covers how to use it.

![Viewer architecture](assets/viewer/architecture.svg)

## 1. Shape of the system

The viewer is a static web page served by `city-analyser-viewer` (`local_viewer.py`, built on Python's standard `http.server`). There is no build step: `viewer/index.html` loads `app.js` and a handful of ES modules, and Leaflet is vendored under `viewer/vendor/`.

| Part | Files | Role |
|---|---|---|
| Panorama renderer | `app.js` (shader, textures, input) | Draws the current view with WebGL from the equirectangular JPEG and up to three mask textures |
| Geometry helpers | `navigation.mjs`, `map-geometry.mjs`, `wall-projection.mjs`, `deep-link.mjs` | Pure functions: distances, bearings, the leveling matrix, the wall guide, URL state. Tested with `node --test` |
| Map | Leaflet in `app.js`, `map-window.js` | Footprints, capture points, the view beam. A detached map window stays in sync through a `BroadcastChannel` |
| Panels | `building-card.mjs`, `review-queue.mjs`, `attribute-map.mjs`, `assistant.mjs`, `presentation*.mjs` | Pure helpers that turn API responses into rows, colors and scripts; `app.js` renders them |
| Server | `local_viewer.py`, `building_analysis.py` (masks, picking), `attributes/` | Validates artifacts, encodes masks, answers picks, runs jobs |

Everything that decides a building's identity happens on the server, from validated artifacts. The browser only draws and asks.

## 2. Coordinate frames

Four frames appear in the code, and most bugs in this area come from mixing two of them.

1. **Geographic.** WGS84 longitude and latitude, from the manifest (`selected_geometry`, then `computed_geometry`) and from OSM.
2. **Local metric.** East and north meters around a camera. The analysis uses an azimuthal equidistant projection through pyproj (`facade_geometry.local_transformer`). The browser uses the equirectangular approximation `east = Δλ cos φ R`, `north = Δφ R` (`wall-projection.mjs:localMeters`), which differs from it by less than a centimeter within 100 m.
3. **Level camera frame.** x right, y up, z toward the recorded compass heading (`computed_compass_angle_deg`), with y along true vertical. OSM walls and navigation targets are placed here.
4. **Panorama frame.** The same axes as the physical camera, which may be tilted. The JPEG is stored in this frame. `camera_up` in the manifest is world up expressed in it.

The panorama's center column always faces the recorded heading, so a bearing `β` sits at longitude `β - heading`. The viewer keeps `yaw` and `pitch` in radians relative to that center, and the horizontal field of view `fov` in degrees.

## 3. Drawing the panorama

`initializeRenderer` creates one program and a buffer with two triangles that cover the canvas. All the work happens in the fragment shader, once per screen pixel:

![From a screen pixel to a panorama texel](assets/viewer/screen-to-panorama.svg)

1. **Screen ray.** With `(x, y)` in `[-1, 1]`, aspect `a = width / height` and `f = tan(fov / 2) / a`, the view direction is `normalize(x a f, y f, 1)`. The field of view is horizontal, so resizing the side panels changes how much you see vertically, not the zoom.
2. **Pitch, then yaw.** The direction is pitched about the view's own right axis and then yawed about world up. The order matters: yawing first would pitch about a fixed world axis and roll the horizon as you turn.
3. **Tilt.** The level direction `w` is mapped into the camera's frame with `p = L w`, where `L` comes from `camera_up` (section 4).
4. **Texel.** `lon = atan2(p.x, p.z)`, `lat = asin(p.y)`, `u = 0.5 + lon / 2π`, `v = 0.5 - lat / π`.

This is exact ray casting into a sphere, not a textured mesh, so there are no seams or polar pinching from geometry. The horizontal wrap uses `TEXTURE_WRAP_S = REPEAT`, so the `u = 0 / 1` seam is continuous. Pitch stops at `π/2 - 0.08` to stay away from the pole, where longitude is undefined.

**Textures.** `uploadTexture` caps the panorama at 4096 px wide even when the GPU reports more. An 8K RGBA texture takes about 128 MB and loses the WebGL context on many integrated GPUs. Under WebGL 1, a non-power-of-two image is resized to the largest power of two that does not upscale it. The texture uses `LINEAR` filtering without mipmaps: a 4096 px panorama shown at a wide field of view is minified with aliasing, which a mipmap chain would remove at a cost of 33 % more texture memory.

**Input.** A drag changes `yaw` and `pitch` by 0.006 rad per CSS pixel. The wheel and a two-finger pinch change `fov` between 45 and 110 degrees. A pointer that moved less than 3 px between down and up counts as a click (section 6).

## 4. Leveling tilted captures

![Leveling a tilted panorama](assets/viewer/leveling.svg)

Handheld and bike-mounted cameras are often tilted by 5 to 15 degrees. In a tilted panorama the horizon is a sine wave and walls lean. Mapillary's `computed_rotation` gives the tilt, which the downloader stores as `camera_up` (world up in the panorama frame).

`navigation.mjs:levelMatrix` builds the smallest rotation taking `(0, 1, 0)` to `camera_up = (x, y, z)`. This is Rodrigues' formula about the axis `v = (0, 1, 0) × up = (z, 0, -x)`:

```text
L = I + [v]x + [v]x² / (1 + y)
```

It is the smallest rotation, so the image center keeps its heading: leveling never turns the view. The shader applies `p = L w`. The analysis uses the same matrix in the other direction. `wall_rendering._level_lookup` renders OSM walls for a level camera and resamples them into the tilted frame with `w = Lᵀ p`, so masks, walls and the JPEG share pixel coordinates. Both sides skip leveling when `y < 0.5` (a camera pointing up or down has no horizon worth restoring), and the analysis also skips tilts below 0.5 degrees.

The 2D overlays (wall guide, navigation arrows) are computed in the level frame and only un-yawed and un-pitched. They never need `L`, because `L` only decides which texel colors a screen pixel.

## 5. Mask overlays

Each panorama analysis publishes three uint16 PNGs at the analysis resolution (at most 2048 × 1024), written by `building_analysis.mask_png` with run-length deflate (masks are long runs of one label):

| File | Content |
|---|---|
| `<id>-ids.png` | OSM building ordinal per pixel, from direct image evidence |
| `<id>-facades.png` | Ordinals completed behind trees (the blue "inferred" layer) |
| `<id>-instances.png` | Visual instance label per pixel (Grounding DINO + SAM 2) |

The browser never receives the uint16 PNGs. It asks for `GET /api/datasets/{d}/analysis/{image}/mask` with `building_id=`, `layer=inferred` or `layer=instances`. The server decodes the PNG, checks it against the SHA-256 recorded in the analysis JSON, and encodes either a binary 8-bit mask (255 inside the building) or an RGBA instance overlay with golden-angle hues (137.5 degrees apart, so neighboring labels differ). Encodings are memoized by `(path, sha256, ordinal)` in an `lru_cache`, and these PNGs use `compress_level=1`: selection latency matters more than bytes on localhost.

The shader samples these textures with the same `(u, v)` as the panorama, so a mask can never drift from the image. Colors are composed in a fixed order:

```text
color = panorama
color = mix(color, instance color, 0.38 · instance alpha)   # instances layer
color = mix(color, blue, 0.18 · vegetation)                 # facade behind trees
color = mix(color, orange, fillStrength · selected)         # building mask
```

When one building is selected, a pixel inside the mask whose four neighbors 1.5 texels away are not all inside is drawn in a light outline color. That is a one-pass morphological edge, `inside ∧ ¬(N ∧ S ∧ E ∧ W)`, evaluated in the shader. The instance overlay uses `NEAREST` filtering so labels do not blend into colors that belong to no instance. The selection mask uses `LINEAR`, which antialiases its edge. A new selection fades in over 500 ms through `maskOpacity`.

## 6. From a click to an OSM building

1. `panoramaUvAt` repeats the shader's chain (screen ray, pitch, yaw, `L`) in JavaScript and returns `(u, v)`.
2. `POST /api/datasets/{d}/analysis/{image}/pick` with `{u, v}`.
3. `building_analysis.pick_building` loads the analysis (validating `ANALYSIS_VERSION`, the input fingerprint and the mask hashes), reads `ids[floor(v H), floor(u W)]`, and returns the building record of that ordinal, plus the visual instance under the click when the instance mask exists.
4. The browser checks that the dataset and image did not change while the request was in flight, then selects the building: it loads its mask, highlights its footprint on the map and opens its card.

The pick reads the same pixels that are drawn, so what you click is what you get. A click on a pixel no building claims selects nothing.

## 7. OSM walls in the panorama

The footprint editor draws the walls of the footprint being edited over the panorama, next to the OSM original, so an outline can be dragged onto the real facade. `wall-projection.mjs` runs the shader's chain backwards for each wall point:

![Wall projection](assets/viewer/wall-projection.svg)

```text
(east, north) = localMeters(camera, point)
azimuth   = atan2(east, north) - heading
elevation = atan2(height - 1.7, hypot(east, north))
direction = (cos e sin a, sin e, cos e cos a)       # level frame
direction = Rx(-pitch) · Ry(-yaw) · direction        # undo the view
screen    = (x / (z a f), y / (z f))                 # perspective divide, z > 0 only
```

Only walls whose outer face looks at the camera are drawn. `facingWalls` decides this with the ring's signed area: the camera must lie on the outer side of each edge. Each wall is sampled 16 times along its length at the base and at the top, and a polyline is split where it passes behind the viewer, because the perspective divide is invalid there. The camera is the analysis' refined pose when one exists (`projectionCamera`), so the guide shows what the analysis projected.

The analysis rasterizes the same walls exactly, into an owner and depth buffer per panorama pixel (`facade_geometry.render_facade`). It casts one ray per panorama column, intersects it with each wall segment to get a per-column depth `d(c)`, fills the rows between `atan2(top - 1.7, d)` and `atan2(bottom - 1.7, d)`, and keeps the nearest wall per pixel. Only walls that face the camera, are not shared with a neighbor (party walls), and have a clear line of sight are drawn.

## 8. Moving between captures

![Navigation arrows](assets/viewer/navigation.svg)

The numbered arrows on the street are other captures of the same Mapillary sequence, 1 to 30 m away. A capture qualifies only if the straight line to it crosses no footprint on the map, and each arrow must be at least 10 degrees of bearing from a nearer one. Each target is a point on a flat ground plane 2.1 m below the camera, projected with the same pitch and field of view as the shader (`projectGroundPanoramaToView`). The manifests carry no elevation, so the arrows sit slightly off on slopes.

## 9. The map

Leaflet draws the dataset's footprints, the capture points and a view beam: a 22 degree wedge along `heading + yaw`, 20 m long, cut short and turned orange at the first footprint edge it crosses (`viewObstructionDistance`). Segment intersections are computed in raw latitude and longitude. That is safe because the fraction along a segment is unchanged by the locally affine map from degrees to meters. Footprints merge the base OSM layer with the exact geometries that analyzed buildings recorded (`mergeBuildingFootprints`), so the map shows the polygon that produced each mask, even after OSM changes. In evaluation mode (`?references=1`), the building card also shows the cadastre. Otherwise no reference data reaches the page. In blind mode (`?blind=1`, which wins over `references=1`), the server sends `attributes.card.blind_card` instead of the card, with no provider's values, and the page skips the attribute summary, so neither the card nor the map carries an answer.

The map can be detached into its own window (`map-window.html`). Both windows exchange `select`, `building-select` and `request-state` messages over the `panorama-viewer-map` `BroadcastChannel`.

## 10. State, cards and the assistant

**Deep links.** `deep-link.mjs` reads and writes `?dataset=&image=&building=&yaw=&pitch=&fov=`, using stable IDs instead of list positions. Values are clamped (yaw wrapped to ±180 degrees, pitch below the pole, fov between 45 and 110 degrees) and building IDs are validated against the OSM pattern, so a pasted link cannot inject an arbitrary path.

**Building card.** `GET .../building-attributes/{id}` returns the card that `attributes.card.building_card` merges from every provider's file, with one fixed rule: a review wins, then an OSM tag, then the newest model answer, then the geometric measurement (`image-geometry`). The other providers' values stay under `others`, so disagreements are visible. `building-card.mjs` turns the card into rows. GEM codes keep their code next to the readable name.

**Review queue.** `review-queue.mjs` orders footprint proposals, suspected footprint problems (by how many panoramas support them), buildings without a footprint, and weak model answers into one list. Each item is keyed so a deep link can reopen it.

**Assistant.** `POST .../analyze` and `.../chat` stream server-sent events. `assistant.mjs:parseEvents` splits the buffer on blank lines, ignores malformed events, and keeps the unfinished tail for the next chunk. The assistant is optional. Without `ATTRIBUTES_VLM_URL` or `ATTRIBUTES_VLM_BACKEND`, `/api/assistant` reports it unavailable and the tab says so. Everything else in the viewer works without a model.

**Presentation mode.** `presentation.mjs` plays a script built by `presentation-script.mjs` from the attribute summary: walk to each building's best capture, turn the camera to the crop the model read, show its views and reasoning, then color the map. It writes nothing.

## 11. What the server guarantees

* **No mixed generations.** Masks are replaced atomically and the analysis JSON is published last. `load_analysis` rejects an analysis whose version, input fingerprint or mask hash does not match, so the viewer never draws a mask from one run with metadata from another.
* **Identity from geometry, not from the client.** Picks, masks and cards are computed from stored artifacts. The client sends only IDs and `(u, v)`.
* **Bounded work per request.** Mask encodings and decoded masks are memoized by content hash. The attribute summary is cached under a signature of the attribute files' modification times, so a running survey shows up without a reload.
* **Caching.** Map tiles go through a local tile cache and are served with `Cache-Control: max-age=86400`. Viewer files use `no-cache` (revalidated on every load, so an update is picked up at once), and API responses use `no-cache` or `no-store`.

## 12. Known limitations

| Limitation | Effect | Possible fix |
|---|---|---|
| Mask requests add `t=Date.now()` | Every reselection re-downloads a mask that is content-addressed by its SHA-256 | Put the hash in the URL and serve it with `Cache-Control: immutable` |
| No mipmaps on the panorama texture | Aliasing on fine facade detail at wide fields of view | `generateMipmap` under WebGL 2 (power-of-two textures under WebGL 1) |
| Camera height 2.1 m for arrows, 1.7 m for walls | Arrows and walls use different ground planes | One constant, ideally estimated per panorama (see [deterministic attributes](deterministic-attributes.md)) |
| Drag speed ignores the field of view | At 45 degrees the image moves faster than the pointer | Scale the 0.006 rad/px by `fov / 90` |
| Flat ground everywhere | Arrows and walls drift on slopes | Terrain elevation per capture |
